"""启动时预加载:服务开始接请求之前,把指定的模型加载好。

默认是第一次用到时才加载:头一个文字识别请求要等引擎加载(全新的机器上还要先下载模型),
头一个检测请求要等读权重。配了 OYE_PRELOAD_OCR / OYE_PRELOAD_MODELS 之后,`ocr-yolo serve`
在打开端口之前把这些做完;做不成就不启动——比起启动成功、第一个请求才报错,问题暴露得更早。
取舍见 docs/设计与决策.md 的 ADR 0018。
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

from ocr_yolo_engine.errors import EngineError
from ocr_yolo_engine.models.registry import ModelSpec
from ocr_yolo_engine.recognizers.base import InferContext
from ocr_yolo_engine.service.deps import AppContext

# 试着推理一次用的图的边长。内容无所谓(全黑),要的是模型把第一次推理才做的准备做掉:
# 实测 yolov8n 在 CPU 上不这样做时头一个检测请求 0.22 秒,做了之后 0.09 秒。
_TRIAL_IMAGE_SIDE = 64
# 开放词汇模型没有登记默认提示词时,试推理用的占位提示词(真正的提示词等请求来了再换)
_PLACEHOLDER_PROMPT = "object"


class PreloadError(Exception):
    """预加载做不成。消息是给启动服务的人看的一两行说明。"""


def preload(ctx: AppContext, report: Callable[[str], None]) -> None:
    """按配置预加载文字识别引擎与点了名的模型;每一项开始、完成时各向 report 说一句。

    什么都没配时什么都不做。做不成时抛 PreloadError。
    """
    specs = _specs_to_preload(ctx)
    if ctx.settings.preload_ocr:
        _preload_ocr(ctx, report)
    for spec in specs:
        _preload_model(ctx, spec, report)


def _specs_to_preload(ctx: AppContext) -> list[ModelSpec]:
    """点了名的模型的规格。先把名字和个数核对完再开始加载:写错一个名字,不用白等前面的加载。"""
    names = list(dict.fromkeys(ctx.settings.preload_models))  # 写了两次的只算一次,顺序不变
    registered = {spec.name: spec for spec in ctx.registry.list_specs()}
    for name in names:
        if name not in registered:
            known = "、".join(registered) if registered else "一个都没有"
            raise PreloadError(f"OYE_PRELOAD_MODELS 里的「{name}」不是登记过的模型(已登记:{known})")
    limit = ctx.settings.model_cache_size
    if len(names) > limit:
        raise PreloadError(
            f"要预加载 {len(names)} 个模型,但内存里最多同时留 {limit} 个"
            "(OYE_MODEL_CACHE_SIZE):先加载的会被后加载的挤掉。"
            "请调大 OYE_MODEL_CACHE_SIZE,或者少预加载几个"
        )
    return [registered[name] for name in names]


def _preload_ocr(ctx: AppContext, report: Callable[[str], None]) -> None:
    workers = ctx.settings.ocr_workers
    report("预加载文字识别(OCR)……")
    started = time.perf_counter()
    try:
        ctx.recognizers["ocr"].warm_up()
    except EngineError as exc:
        raise _failed("文字识别(OCR)", exc) from exc
    where = f"({workers} 个工作进程)" if workers else ""
    report(f"文字识别(OCR)已就绪{where},用时 {time.perf_counter() - started:.1f} 秒")


def _preload_model(ctx: AppContext, spec: ModelSpec, report: Callable[[str], None]) -> None:
    report(f"预加载模型 {spec.name}……")
    started = time.perf_counter()
    # 开放词汇模型第一次用时最慢的一步是加载文字编码器(没下载过还要先下载约 350 MB):
    # 登记了默认提示词的按默认提示词来(识别器自己会取);没登记的用一个占位提示词。
    placeholder = spec.kind == "yolo_world" and not spec.default_classes
    request = InferContext(
        conf_threshold=ctx.settings.default_conf_threshold,
        model=spec.name,
        classes=[_PLACEHOLDER_PROMPT] if placeholder else [],
    )
    image = np.zeros((_TRIAL_IMAGE_SIDE, _TRIAL_IMAGE_SIDE, 3), dtype=np.uint8)
    try:
        # 与请求走同一条路:读权重、(开放词汇模型)设好提示词,再真的推理一次
        ctx.recognizers[spec.kind].infer(image, request)
    except EngineError as exc:
        raise _failed(f"模型 {spec.name} ", exc) from exc
    report(f"模型 {spec.name} 已就绪,用时 {time.perf_counter() - started:.1f} 秒")


def _failed(what: str, error: EngineError) -> PreloadError:
    lines = [f"{what}加载不了({error.code.value}):{error.message}"]
    reason = error.details.get("reason")
    if reason:
        lines.append(f"  原因:{reason}")
    return PreloadError("\n".join(lines))
