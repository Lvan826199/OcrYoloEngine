"""模型注册表:从配置读规格,懒加载 + LRU 缓存 + 卸载/重载 + 整批换规格,线程安全。"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from ocr_yolo_engine.errors import EngineError, ErrorCode

# 模型种类:决定注册表用哪种方式加载权重(封闭词汇 YOLO / 开放词汇 YOLO-World)。
ModelKind = Literal["yolo", "yolo_world"]


@dataclass
class ModelSpec:
    name: str
    path: str
    version: str
    classes: dict[int, str] = field(default_factory=dict)
    kind: ModelKind = "yolo"
    # 开放词汇默认提示词(仅 kind=yolo_world 用),请求未传 classes 时的回退,保序。
    default_classes: list[str] = field(default_factory=list)


@dataclass
class SpecChanges:
    """换上一批新规格之后,相对原来变了什么(都是模型名,按字母序)。"""

    added: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.added or self.changed or self.removed)


class ModelRegistry:
    def __init__(
        self,
        specs: dict[str, ModelSpec],
        loader_fn: Callable[[ModelSpec], Any],
        cache_size: int,
    ) -> None:
        self._specs = specs
        self._loader = loader_fn
        self._cache_size = cache_size
        self._cache: OrderedDict[str, Any] = OrderedDict()
        self._lock = threading.RLock()
        # per-name 加载锁:慢加载只串行同名模型,不阻塞其他模型的取用。
        self._load_locks: dict[str, threading.Lock] = {}

    def spec(self, name: str) -> ModelSpec:
        if name not in self._specs:
            raise EngineError(
                ErrorCode.MODEL_NOT_FOUND, f"模型 {name} 未注册", details={"model": name}
            )
        return self._specs[name]

    def list_models(self) -> list[str]:
        return list(self._specs.keys())

    def list_specs(self) -> list[ModelSpec]:
        """登记着的全部规格,一次取齐:每一项的名字、版本出自同一时刻。

        要列出「名字 + 版本」时用它,不要先 `list_models()` 再逐个 `spec()`:
        两步之间配置换了、模型被删了,后一步就会抛「模型未注册」。
        """
        with self._lock:
            return list(self._specs.values())

    def loaded_names(self) -> list[str]:
        with self._lock:
            return list(self._cache.keys())

    def get(self, name: str) -> Any:
        return self.resolve(name)[0]

    def resolve(self, name: str) -> tuple[Any, ModelSpec]:
        """取模型实例,连同加载它时用的那份规格。

        两者保证配套:即使这期间配置被换掉(`replace_specs`),拿到的也是「旧实例 + 旧规格」
        或「新实例 + 新规格」,不会是旧权重配新的类别表。
        """
        with self._lock:
            spec = self.spec(name)
            if name in self._cache:
                self._cache.move_to_end(name)
                return self._cache[name], spec
            load_lock = self._load_locks.setdefault(name, threading.Lock())
        # 加载在全局锁外进行(仅同名串行):加载权重可达数秒,
        # 持全局锁会阻塞所有已缓存模型的取用。
        with load_lock:
            with self._lock:
                # 等锁期间可能已被并发加载;配置换过的话缓存里是新规格的实例,不能拿来配旧规格
                if self._specs.get(name) is spec and name in self._cache:
                    self._cache.move_to_end(name)
                    return self._cache[name], spec
            obj = self._loader(spec)
            with self._lock:
                # 加载期间这个模型的规格被换掉或删掉了:这次照常用,但不留下——
                # 留下的话之后的请求会一直用到已经被换掉的权重。
                if self._specs.get(name) is spec:
                    self._cache[name] = obj
                    self._cache.move_to_end(name)
                    while len(self._cache) > self._cache_size:
                        self._cache.popitem(last=False)
            return obj, spec

    def replace_specs(self, specs: dict[str, ModelSpec]) -> SpecChanges:
        """整批换上新的规格(重新读取配置文件之后调用),返回相对原来的变化。

        内容没变的模型保持加载状态;内容变了的和被删掉的,丢弃已加载的实例,
        下次用到时按新规格重新加载。
        """
        with self._lock:
            old = self._specs
            changes = SpecChanges(
                added=sorted(specs.keys() - old.keys()),
                changed=sorted(n for n in specs.keys() & old.keys() if specs[n] != old[n]),
                removed=sorted(old.keys() - specs.keys()),
            )
            # 没变的沿用原来的规格对象:正在加载中的请求靠「还是不是同一个对象」判断配置变没变
            self._specs = {
                name: old[name] if name in old and old[name] == spec else spec
                for name, spec in specs.items()
            }
            for name in (*changes.changed, *changes.removed):
                self._cache.pop(name, None)
            return changes

    def unload(self, name: str) -> None:
        with self._lock:
            self._cache.pop(name, None)
            spec = self._specs.get(name)
            if spec is not None:
                # 换成内容相同的另一个对象:此刻正加载到一半的那次(读的可能是旧的权重文件)
                # 加载完不会被留下,随后的 get / reload 一定重新读文件。
                self._specs[name] = replace(spec)

    def reload(self, name: str) -> Any:
        self.unload(name)
        return self.get(name)
