"""模板库:从配置读规格,按需加载模板图并缓存,带版本。"""

from __future__ import annotations

import math
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from ocr_yolo_engine.errors import EngineError, ErrorCode

# 单个模板最多配置的尺度档数:每一档都是一次全图匹配,封顶防止配置失误拖垮请求。
MAX_TEMPLATE_SCALES = 16
# 单档缩放倍数上限(模板放大 10 倍以上没有实际意义)。
MAX_TEMPLATE_SCALE = 10.0


@dataclass
class TemplateSpec:
    name: str
    path: str
    version: str
    # 可选参数:threshold(匹配阈值)、scales(匹配尺度列表,不配则用识别器默认五档)。
    params: dict[str, Any] = field(default_factory=dict)


def normalize_scales(value: object) -> list[float]:
    """把模板 params.scales 规范化为 float 列表(去重、保持首次出现的顺序)。

    接受单个数或数的列表;每档须为有限正数且不超过 MAX_TEMPLATE_SCALE,
    去重后最多 MAX_TEMPLATE_SCALES 档。非法时抛 ValueError。
    """
    if isinstance(value, bool):
        raise ValueError("scales 必须是数字或数字列表")
    items = [value] if isinstance(value, (int, float)) else value
    if not isinstance(items, (list, tuple)) or not items:
        raise ValueError("scales 必须是非空的数字列表")
    scales: list[float] = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"scales 含非数字项:{item!r}")
        scale = float(item)
        if not math.isfinite(scale) or not 0 < scale <= MAX_TEMPLATE_SCALE:
            raise ValueError(f"scales 每档须大于 0 且不超过 {MAX_TEMPLATE_SCALE:g}:{item!r}")
        if scale not in scales:
            scales.append(scale)
    if len(scales) > MAX_TEMPLATE_SCALES:
        raise ValueError(f"scales 最多 {MAX_TEMPLATE_SCALES} 档,实际 {len(scales)} 档")
    return scales


def normalize_template_params(params: Mapping[str, Any] | None) -> dict[str, Any]:
    """规范化模板 params,返回新字典;目前只有 scales 需要校验。非法时抛 ValueError。"""
    out = dict(params or {})
    if out.get("scales") is None:
        out.pop("scales", None)  # yaml 里写了空值等同于没配
    else:
        out["scales"] = normalize_scales(out["scales"])
    return out


class TemplateStore:
    def __init__(self, specs: dict[str, TemplateSpec]) -> None:
        self._specs = specs
        self._cache: dict[str, np.ndarray] = {}
        self._gray_cache: dict[str, np.ndarray] = {}
        self._lock = threading.RLock()

    def spec(self, name: str) -> TemplateSpec:
        if name not in self._specs:
            raise EngineError(
                ErrorCode.TEMPLATE_NOT_FOUND, f"模板 {name} 未注册", details={"template": name}
            )
        return self._specs[name]

    def list_templates(self) -> list[str]:
        return list(self._specs.keys())

    def register(self, spec: TemplateSpec) -> None:
        """运行时登记(或更新)模板:同名重注册时必须失效旧图缓存。"""
        with self._lock:
            self._specs[spec.name] = spec
            self._cache.pop(spec.name, None)
            self._gray_cache.pop(spec.name, None)

    def unregister(self, name: str) -> None:
        """运行时移除模板并清缓存;不存在时静默(幂等,由上层决定是否 404)。"""
        with self._lock:
            self._specs.pop(name, None)
            self._cache.pop(name, None)
            self._gray_cache.pop(name, None)

    def versions(self, names: list[str]) -> dict[str, str]:
        return {n: self.spec(n).version for n in names}

    def get_image(self, name: str) -> np.ndarray:
        spec = self.spec(name)
        with self._lock:
            if name in self._cache:
                return self._cache[name]
            # 显式注解:不同 opencv 发行包的存根对返回值标注不一(Any/ndarray)。
            img: np.ndarray | None = cv2.imread(spec.path, cv2.IMREAD_COLOR)
            if img is None:
                raise EngineError(
                    ErrorCode.TEMPLATE_NOT_FOUND,
                    f"模板图无法读取:{spec.path}",
                    details={"template": name},
                )
            self._cache[name] = img
            return img

    def get_gray(self, name: str) -> np.ndarray:
        """模板灰度图,按名缓存:模板匹配每次请求都用,避免重复转换。"""
        with self._lock:
            if name in self._gray_cache:
                return self._gray_cache[name]
            gray: np.ndarray = cv2.cvtColor(self.get_image(name), cv2.COLOR_BGR2GRAY)
            self._gray_cache[name] = gray
            return gray
