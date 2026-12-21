"""从 yaml 读取模型/模板规格。"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable, Hashable
from typing import Any, cast, get_args

import yaml

from ocr_yolo_engine.errors import ConfigError
from ocr_yolo_engine.models.registry import ModelKind, ModelSpec
from ocr_yolo_engine.templates.store import TemplateSpec, normalize_template_params

logger = logging.getLogger(__name__)

_INDEX = re.compile(r"[0-9]+")  # 类别索引的写法:只认 ASCII 数字(str.isdigit 连全角数字都认)


def _resolve_config_path(path: str) -> str | None:
    """解析配置文件路径:实际文件优先,不存在则回退到 `<path>.example` 模板。

    设计意图:实际配置文件(如 configs/models.yaml)不入库、由用户复制 .example
    后自行维护;若用户尚未复制,则回退读取入库的 .example,保证开箱即用。
    两者都不存在时返回 None(视为无配置,服务照常启动但无内置资产)。
    """
    if os.path.isfile(path):
        return path
    example = f"{path}.example"
    if os.path.isfile(example):
        logger.info("配置文件 %s 不存在,回退使用示例模板 %s", path, example)
        return example
    return None


_NULL_TAG = "tag:yaml.org,2002:null"
_MERGE_TAG = "tag:yaml.org,2002:merge"


class _RepeatedKey(Exception):
    def __init__(self, key: str, first_line: int, second_line: int) -> None:
        super().__init__(key)
        self.key, self.first_line, self.second_line = key, first_line, second_line


def _text(node: yaml.ScalarNode) -> str | None:
    """写在文件里的那段文字;什么都没写、或写的是没加引号的 `~`(YAML 里的「空」),是 None。"""
    nothing = node.tag == _NULL_TAG and node.value in ("", "~")
    return None if nothing else node.value


class _Loader(yaml.SafeLoader):
    """与 yaml.safe_load 相同,有两处不同——都是为了「写的是什么,读到的就是什么」:

    - 表里的键按写的原样取文字:`on` 就是 "on"、`007` 就是 "007"、`1.10` 就是 "1.10"。
      这两份文件里的键都是名字(模型名、模板名、字段名、类别索引),YAML 却会把它们认成
      布尔、八进制数、小数;
    - 同一张表里同一个键写了两次时报错,而不是悄悄只留后一个。
    """

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        if not isinstance(node, yaml.MappingNode):
            return super().construct_mapping(node, deep=deep)  # 交给 YAML 自己报错
        seen: dict[str, int] = {}
        for key_node, _value in node.value:
            if not isinstance(key_node, yaml.ScalarNode) or key_node.tag == _MERGE_TAG:
                continue  # `<<: *别的条目` 是合并,不是键
            line = key_node.start_mark.line + 1
            if key_node.value in seen:
                raise _RepeatedKey(key_node.value, seen[key_node.value], line)
            seen[key_node.value] = line
        self.flatten_mapping(node)  # 把 `<<` 合并进来的键排在前面,自己写的在后面(后面的算数)
        mapping: dict[Any, Any] = {}
        for key_node, value_node in node.value:
            if isinstance(key_node, yaml.ScalarNode):
                key: Any = _text(key_node) or ""
            else:
                key = self.construct_object(key_node, deep=deep)
                if not isinstance(key, Hashable):
                    raise yaml.constructor.ConstructorError(
                        "while constructing a mapping",
                        node.start_mark,
                        "found unhashable key",
                        key_node.start_mark,
                    )
            mapping[key] = self.construct_object(value_node, deep=deep)
        return mapping


def _or_text(construct: Callable[[Any, Any], Any]) -> Callable[[Any, Any], Any]:
    def lenient(loader: Any, node: Any) -> Any:
        try:
            return construct(loader, node)
        except (ValueError, KeyError, AttributeError):  # PyYAML 各个类型转不出来时抛的各不相同
            return node.value

    return lenient


# 转不出来的值当成一段文字,不让配置因此读不出来:
# - 样子像日期、整数,其实不是(`2026-02-30` 没有这一天、`0x_` 没有数字)。YAML 光看样子就认了,
#   转的时候才出错——按日期起的版本号很常见;
# - 明说了类型、内容却对不上(`!!bool maybe`)。
# 拿到文字之后,该是数的字段(模板参数)由各自的校验点名报错。
for _kind in ("bool", "int", "float", "timestamp"):
    _Loader.add_constructor(
        f"tag:yaml.org,2002:{_kind}",
        _or_text(getattr(yaml.SafeLoader, f"construct_yaml_{_kind}")),
    )


def _as_written(node: yaml.Node) -> Any:
    """这个节点原来的写法:每个值都是写在文件里的那段文字(没写的是 None),表和列表照结构展开。
    版本号、类别名这些「文字」从这里取,不经过 YAML 对数字、布尔的解读。

    被 `*别名` 引用多次的节点只转一次、各处共用同一份——别名套别名的文件不会被成倍展开。
    """
    done: dict[int, Any] = {}
    unfinished: set[int] = set()

    def convert(node: yaml.Node) -> Any:
        if isinstance(node, yaml.ScalarNode):
            return _text(node)
        if id(node) in done:
            return done[id(node)]
        if id(node) in unfinished:
            raise ValueError("里有绕回自己的引用(&锚点 / *别名)")
        unfinished.add(id(node))
        if isinstance(node, yaml.SequenceNode):
            result: Any = [convert(child) for child in node.value]
        else:
            result = {
                _text(key) or "": convert(value)
                for key, value in node.value
                if isinstance(key, yaml.ScalarNode)
            }
        unfinished.discard(id(node))
        done[id(node)] = result
        return result

    return convert(node)


def _read_section(
    resolved: str, key: str, what: str, item: str
) -> tuple[dict[str, object], dict[str, Any]]:
    """读出配置文件里 key 下面的那张表,返回(按 YAML 规则读出的值, 原来的写法),两者的键相同。

    文件是空的、或没有这个键,都算「什么都没登记」。
    """
    try:
        with open(resolved, encoding="utf-8") as fh:
            loader: Any = _Loader(fh)
            try:
                root = loader.get_single_node()
                data = loader.construct_document(root) if root is not None else None
            finally:
                loader.dispose()
    except yaml.YAMLError as exc:
        raise ConfigError(f"{what} {resolved} 不是合法的 YAML:{exc}", resolved) from exc
    except _RepeatedKey as exc:
        where = f"第 {exc.first_line} 行和第 {exc.second_line} 行"
        raise ConfigError(
            f"{what} {resolved} 里 {exc.key} 写了两次({where}),"
            "同一张表里一个名字只能出现一次。请去掉一个,或者改名",
            resolved,
        ) from None
    except UnicodeDecodeError as exc:
        # 在 Windows 上用记事本存成 ANSI(GBK)、里面又有中文时会走到这里
        raise ConfigError(
            f"{what} {resolved} 不是 UTF-8 编码,请另存为 UTF-8 再试({exc})", resolved
        ) from exc
    except OSError as exc:
        raise ConfigError(f"{what} {resolved} 读不出来:{exc}", resolved) from exc
    if data is None:
        return {}, {}
    if not isinstance(data, dict):
        raise ConfigError(f"{what} {resolved} 的最外层应该是「{key}: ...」这样的键值结构", resolved)
    section = data.get(key)
    if section is None:
        return {}, {}
    if not isinstance(section, dict):
        raise ConfigError(f"{what} {resolved} 里 {key} 下面应该是「{item}: 配置」", resolved)
    for name in section:
        if not name.strip():
            raise ConfigError(f"{what} {resolved} 里有一个条目没有名字:{item}不能为空", resolved)
    try:
        written = _as_written(root)
    except ValueError as exc:
        raise ConfigError(f"{what} {resolved} {exc}", resolved) from None
    return section, written[key]


def _version(owner: str, written: Any) -> str:
    """版本号按写的原样取(`1.10` 不会变成 1.1);没写、或者留空,是 unknown。"""
    version = written.get("version") if isinstance(written, dict) else None
    if version is None or version == "":
        return "unknown"
    if not isinstance(version, str):
        raise ValueError(f"{owner} 的 version 应该是一段文字(如 v1)")
    return version


def load_model_specs(path: str) -> dict[str, ModelSpec]:
    """读模型配置。写错的地方在这里点名报错(ConfigError),不拖到请求时才出问题。"""
    resolved = _resolve_config_path(path)
    if resolved is None:
        return {}
    models, written = _read_section(resolved, "models", "模型配置", "模型名")
    try:
        return {name: _model_spec(name, cfg, written[name]) for name, cfg in models.items()}
    except ValueError as exc:
        raise ConfigError(str(exc), resolved) from None


def _model_spec(name: str, cfg: object, written: Any) -> ModelSpec:
    if not isinstance(cfg, dict):
        raise ValueError(f"模型 {name} 的配置应该是键值结构(path / version / classes 等)")
    path = cfg.get("path")
    if not isinstance(path, str) or not path:
        raise ValueError(f"模型 {name} 缺少 path(权重文件的路径)")
    kind = str(cfg.get("kind", "yolo"))
    if kind not in get_args(ModelKind):
        raise ValueError(f"模型 {name} 的 kind 非法: {kind!r},可选 {'/'.join(get_args(ModelKind))}")
    return ModelSpec(
        name=name,
        path=path,
        version=_version(f"模型 {name}", written),
        classes=_classes(name, written.get("classes")),
        kind=cast(ModelKind, kind),
        default_classes=_default_classes(name, written.get("default_classes")),
    )


def _classes(name: str, written: Any) -> dict[int, str]:
    """类别表「类别索引: 类别名」。索引是不小于 0 的整数;名字按写的原样取(`on` 不会变成 True)。"""
    if written is None or written == "":
        return {}
    shape = f"模型 {name} 的 classes 应该是「类别索引: 类别名」,索引是不小于 0 的整数(如 0: boss)"
    if not isinstance(written, dict):
        raise ValueError(shape)
    classes: dict[int, str] = {}
    for index_text, label in written.items():
        if not _INDEX.fullmatch(index_text):
            raise ValueError(f"{shape},现在有一个是 {index_text!r}")
        index = int(index_text)
        if index in classes:
            raise ValueError(f"模型 {name} 的 classes 里类别索引 {index} 出现了两次")
        if label is None or label == "":
            raise ValueError(f"模型 {name} 的类别 {index} 没有写名字")
        if not isinstance(label, str):
            raise ValueError(f"模型 {name} 的类别 {index} 应该是一个名字(一段文字)")
        classes[index] = label
    return classes


def _default_classes(name: str, written: Any) -> list[str]:
    if written is None or written == "":
        return []
    shape = f"模型 {name} 的 default_classes 应该是一列文字(如 [person, coin])"
    if not isinstance(written, list):
        raise ValueError(shape)
    if not all(isinstance(item, str) and item for item in written):
        raise ValueError(f"{shape},里面不能有空的、也不能再套一层")
    return list(written)


def load_template_specs(path: str) -> dict[str, TemplateSpec]:
    """读模板配置。写错的地方同样在这里点名报错(ConfigError)。"""
    resolved = _resolve_config_path(path)
    if resolved is None:
        return {}
    templates, written = _read_section(resolved, "templates", "模板配置", "模板名")
    try:
        return {name: _template_spec(name, cfg, written[name]) for name, cfg in templates.items()}
    except ValueError as exc:
        raise ConfigError(str(exc), resolved) from None


def _template_spec(name: str, cfg: object, written: Any) -> TemplateSpec:
    if not isinstance(cfg, dict):
        raise ValueError(f"模板 {name} 的配置应该是键值结构(path / version / params)")
    path = cfg.get("path")
    if not isinstance(path, str) or not path:
        raise ValueError(f"模板 {name} 缺少 path(模板图片的路径)")
    params = cfg.get("params")
    if params is not None and not isinstance(params, dict):
        raise ValueError(f"模板 {name} 的 params 应该是键值结构(如 threshold: 0.9)")
    try:
        normalized = normalize_template_params(params)
    except ValueError as exc:
        raise ValueError(f"模板 {name} 的 params 非法:{exc}") from exc
    return TemplateSpec(
        name=name,
        path=path,
        version=_version(f"模板 {name}", written),
        params=normalized,
    )
