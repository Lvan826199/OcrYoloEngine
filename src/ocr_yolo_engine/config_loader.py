"""从 yaml 读取模型/模板规格。"""

from __future__ import annotations

import logging
import os
from typing import cast, get_args

import yaml

from ocr_yolo_engine.errors import ConfigError
from ocr_yolo_engine.models.registry import ModelKind, ModelSpec
from ocr_yolo_engine.templates.store import TemplateSpec, normalize_template_params

logger = logging.getLogger(__name__)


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


def _read_section(resolved: str, key: str, what: str, item: str) -> dict[object, object]:
    """读出配置文件里 key 下面的那张表。文件是空的、或没有这个键,都算「什么都没登记」。"""
    try:
        with open(resolved, encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        raise ConfigError(f"{what} {resolved} 不是合法的 YAML:{exc}", resolved) from exc
    except UnicodeDecodeError as exc:
        # 在 Windows 上用记事本存成 ANSI(GBK)、里面又有中文时会走到这里
        raise ConfigError(
            f"{what} {resolved} 不是 UTF-8 编码,请另存为 UTF-8 再试({exc})", resolved
        ) from exc
    except OSError as exc:
        raise ConfigError(f"{what} {resolved} 读不出来:{exc}", resolved) from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{what} {resolved} 的最外层应该是「{key}: ...」这样的键值结构", resolved)
    section = data.get(key)
    if section is None:
        return {}
    if not isinstance(section, dict):
        raise ConfigError(f"{what} {resolved} 里 {key} 下面应该是「{item}: 配置」", resolved)
    return section


def load_model_specs(path: str) -> dict[str, ModelSpec]:
    """读模型配置。写错的地方在这里点名报错(ConfigError),不拖到请求时才出问题。"""
    resolved = _resolve_config_path(path)
    if resolved is None:
        return {}
    models = _read_section(resolved, "models", "模型配置", "模型名")
    try:
        return {str(name): _model_spec(str(name), cfg) for name, cfg in models.items()}
    except ValueError as exc:
        raise ConfigError(str(exc), resolved) from None


def _model_spec(name: str, cfg: object) -> ModelSpec:
    if not isinstance(cfg, dict):
        raise ValueError(f"模型 {name} 的配置应该是键值结构(path / version / classes 等)")
    path = cfg.get("path")
    if not isinstance(path, str) or not path:
        raise ValueError(f"模型 {name} 缺少 path(权重文件的路径)")
    kind = str(cfg.get("kind", "yolo"))
    if kind not in get_args(ModelKind):
        raise ValueError(f"模型 {name} 的 kind 非法: {kind!r},可选 {'/'.join(get_args(ModelKind))}")
    raw_classes = cfg.get("classes") or {}
    try:
        if not isinstance(raw_classes, dict):
            raise TypeError
        classes = {int(index): str(label) for index, label in raw_classes.items()}
    except (TypeError, ValueError):
        raise ValueError(
            f"模型 {name} 的 classes 应该是「类别索引: 类别名」,索引是整数(如 0: boss)"
        ) from None
    default_classes = cfg.get("default_classes") or []
    if not isinstance(default_classes, list):
        raise ValueError(f"模型 {name} 的 default_classes 应该是列表(如 [person, coin])")
    return ModelSpec(
        name=name,
        path=path,
        version=str(cfg.get("version", "unknown")),
        classes=classes,
        kind=cast(ModelKind, kind),
        default_classes=[str(c) for c in default_classes],
    )


def load_template_specs(path: str) -> dict[str, TemplateSpec]:
    """读模板配置。写错的地方同样在这里点名报错(ConfigError)。"""
    resolved = _resolve_config_path(path)
    if resolved is None:
        return {}
    templates = _read_section(resolved, "templates", "模板配置", "模板名")
    try:
        return {str(name): _template_spec(str(name), cfg) for name, cfg in templates.items()}
    except ValueError as exc:
        raise ConfigError(str(exc), resolved) from None


def _template_spec(name: str, cfg: object) -> TemplateSpec:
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
        version=str(cfg.get("version", "unknown")),
        params=normalized,
    )
