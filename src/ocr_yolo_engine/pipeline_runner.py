"""核心识别管线:与 HTTP 解耦,串起加载/预处理/并发/识别/回映射/组装。"""

from __future__ import annotations

import base64
import time
from dataclasses import replace

import cv2
import numpy as np

from ocr_yolo_engine.cache import CachedResult, compute_cache_key
from ocr_yolo_engine.errors import EngineError, ErrorCode
from ocr_yolo_engine.image.loader import decode_image_bytes, read_path_bytes
from ocr_yolo_engine.merge import merge_detections
from ocr_yolo_engine.observability import metrics
from ocr_yolo_engine.observability.logging import current_request_id
from ocr_yolo_engine.preprocessing.annotate import draw_detections
from ocr_yolo_engine.preprocessing.pipeline import (
    crop_roi,
    enforce_byte_limit,
    finalize_detections,
    to_rgb,
)
from ocr_yolo_engine.recognizers.base import InferContext, RawDetection
from ocr_yolo_engine.schemas import (
    Detection,
    Method,
    MethodResult,
    RecognizeRequest,
    RecognizeResponse,
)
from ocr_yolo_engine.service.deps import AppContext


def _template_versions(ctx: AppContext, names: list[str]) -> dict[str, str]:
    """收集模板版本作为元数据;缺失模板不阻断主流程,跳过即可。"""
    versions: dict[str, str] = {}
    for name in names:
        try:
            versions[name] = ctx.template_store.spec(name).version
        except EngineError:
            continue
    return versions


def _load_bytes(ctx: AppContext, req: RecognizeRequest) -> bytes:
    """按请求的图片来源取原始(压缩态)字节,不解码。"""
    if req.image.base64 is not None:
        import binascii

        payload = (
            req.image.base64.split(",", 1)[1]
            if req.image.base64.startswith("data:")
            else req.image.base64
        )
        try:
            return base64.b64decode(payload, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise EngineError(ErrorCode.INVALID_IMAGE, "base64 解码失败") from exc
    assert req.image.path is not None
    return read_path_bytes(
        req.image.path, ctx.settings.allowed_path_roots, max_bytes=ctx.settings.max_image_bytes
    )


def run_recognition(
    ctx: AppContext,
    req: RecognizeRequest,
    raw_bytes: bytes | None = None,
) -> RecognizeResponse:
    """执行识别。

    raw_bytes 不为 None 时直接把它当作图片原始字节(上传接口用),不再读取 req.image。
    """
    request_id = current_request_id()
    raw = raw_bytes if raw_bytes is not None else _load_bytes(ctx, req)
    # 字节上限先于哈希与解码。
    enforce_byte_limit(raw, max_bytes=ctx.settings.max_image_bytes)

    # 结果缓存守卫(外挂,不改核心计算):仅在缓存开启且非 off、非 debug 时生效。
    cache_on = ctx.settings.result_cache_size > 0 and req.cache != "off" and not req.debug
    key = compute_cache_key(raw, req) if cache_on else None
    # 记下此刻缓存清空过几次:算的过程中资产变了(换模型、换模板,缓存随之清空),
    # 这次的结果是按变之前的资产算的,写入时不算数。
    generation = ctx.cache.generation() if cache_on else 0
    # 读:仅 auto 模式读缓存(refresh 强制重算)。缓存键只依赖原始字节与请求参数,
    # 所以查缓存放在图像解码之前——命中时省掉整图解码(命中路径上最贵的一步)。
    if cache_on and key is not None and req.cache == "auto":
        hit = ctx.cache.get(key)
        if hit is not None:
            metrics.cache_event("hit")
            return RecognizeResponse(
                request_id=request_id,
                image_size=hit.image_size,
                method_results=hit.method_results,
                debug_image=None,
                from_cache=True,
                merged=hit.merged,
            )

    # 格式与分辨率在解码之前按文件头校验(解码后再复核一次):超限的图不占解码的内存。
    bgr = decode_image_bytes(
        raw,
        max_pixels=ctx.settings.max_image_pixels,
        allow_unchecked_formats=ctx.settings.allow_unchecked_image_formats,
    )
    full_h, full_w = bgr.shape[:2]

    # 先裁 ROI 再转通道:只转换真正要识别的区域,且识别器拿到的是连续内存。
    region, offset = crop_roi(bgr, req.roi)
    cropped = to_rgb(region)

    conf = (
        req.conf_threshold
        if req.conf_threshold is not None
        else ctx.settings.default_conf_threshold
    )
    infer_ctx = InferContext(
        conf_threshold=conf,
        model=req.model,
        templates=req.templates or [],
        classes=req.classes or [],
    )

    method_results: dict[Method, MethodResult] = {}
    merged: list[Detection] | None = None

    if req.merge == "priority":
        # priority 短路:按 methods 顺序逐个跑,遇首个非空 detections 即停;
        # method_results 仅含已跑方法;merged = 命中方法的检测(全程无命中则 [])。
        merged = []
        for method in req.methods:
            result = _run_single_method(
                ctx, req, infer_ctx, cropped, offset, full_w, full_h, method
            )
            method_results[method] = result
            if result.detections:
                merged = list(result.detections)
                break
    else:
        # none/concat/dedup:维持"跑所有 methods"循环,算完后统一合并。
        for method in req.methods:
            method_results[method] = _run_single_method(
                ctx, req, infer_ctx, cropped, offset, full_w, full_h, method
            )
        merged = merge_detections(req.merge, method_results)

    debug_image = _build_debug_image(bgr, method_results) if req.debug else None

    # 写:auto/refresh 均在算完后写入(off 时 cache_on 为 False,完全绕过)。
    if cache_on and key is not None:
        metrics.cache_event("miss")
        ctx.cache.set(
            key, CachedResult(method_results, [full_w, full_h], merged), generation=generation
        )

    return RecognizeResponse(
        request_id=request_id,
        image_size=[full_w, full_h],
        method_results=method_results,
        debug_image=debug_image,
        from_cache=False,
        merged=merged,
    )


def _run_single_method(
    ctx: AppContext,
    req: RecognizeRequest,
    infer_ctx: InferContext,
    cropped: np.ndarray,
    offset: tuple[int, int],
    full_w: int,
    full_h: int,
    method: Method,
) -> MethodResult:
    """跑单个方法:并发提交推理、回映射、组装 MethodResult。供普通循环与 priority 短路共用。"""
    recognizer = ctx.recognizers[method]
    # 基于注册表的识别器(yolo/yolo_world/...)按模型名加锁,识别器自述能力,不按方法名硬编码。
    model_key = req.model if recognizer.uses_model_registry and req.model else method
    started = time.perf_counter()
    # 每个方法一份上下文:里面的 model_version 记的是这次推理实际用的模型版本。
    # 服务随后重新读取了模型配置(换了版本,甚至删了这个模型),这个请求照常算完,
    # 报告的仍是它实际用的那个版本。
    method_ctx = replace(infer_ctx)

    def _infer() -> list[RawDetection]:
        if recognizer.uses_model_registry and req.model:
            # 推理开始时先按当前配置填上;识别器取到模型后,会改成与那份权重配套的版本号。
            method_ctx.model_version = ctx.registry.spec(req.model).version
        return recognizer.infer(cropped, method_ctx)

    try:
        raws = ctx.executor.submit(
            model_key,
            _infer,
            serialize=recognizer.requires_serial_inference,
            max_concurrency=recognizer.max_concurrency,
        )
    except Exception:
        # 失败(超时/过载/识别器异常)同样要进指标,否则 status="error" 永不出现。
        metrics.record(method, (time.perf_counter() - started) * 1000, ok=False)
        raise
    elapsed_ms = (time.perf_counter() - started) * 1000
    metrics.record(method, elapsed_ms, ok=True)
    detections = finalize_detections(list(raws), offset=offset, full_w=full_w, full_h=full_h)

    template_versions = (
        _template_versions(ctx, req.templates) if method == "template" and req.templates else None
    )
    return MethodResult(
        detections=detections,
        model_version=method_ctx.model_version,
        template_versions=template_versions,
        elapsed_ms=elapsed_ms,
    )


def _build_debug_image(bgr: np.ndarray, method_results: dict[Method, MethodResult]) -> str:
    """汇总所有方法的检测框,在原始全图 BGR 副本上画框,返回 base64 编码的 PNG。"""
    detections: list[Detection] = []
    for result in method_results.values():
        detections.extend(result.detections)
    annotated = draw_detections(bgr, detections)
    ok, buf = cv2.imencode(".png", annotated)
    if not ok:
        raise EngineError(ErrorCode.INTERNAL, "调试标注图 PNG 编码失败")
    return base64.b64encode(buf.tobytes()).decode()
