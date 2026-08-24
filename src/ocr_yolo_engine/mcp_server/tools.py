"""MCP 工具纯业务层:零 SDK 依赖,复用 AppContext + run_recognition。

每个工具函数签名为 (ctx: AppContext, ...) -> dict,由 server.py 用闭包注入 ctx 后
注册为 MCP 工具;错误统一抛 McpToolError,消息格式
"{error_code}: {message} | details={json}"(error_code 在最前,便于 Agent 判定是否重试)。
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from ocr_yolo_engine.errors import EngineError
from ocr_yolo_engine.observability.logging import bind_caller, bind_request_id, new_request_id
from ocr_yolo_engine.pipeline_runner import run_recognition
from ocr_yolo_engine.schemas import ROI, ImageInput, Method, RecognizeRequest
from ocr_yolo_engine.service.deps import AppContext


class McpToolError(RuntimeError):
    """MCP 工具错误:SDK 层原样抛出,协议侧表现为 isError 的工具结果。"""


def _tool_error_from_engine(exc: EngineError, request_id: str) -> McpToolError:
    body = exc.to_body(request_id)
    details = json.dumps(body.get("details") or {}, ensure_ascii=False)
    return McpToolError(f"{body['error_code']}: {body['message']} | details={details}")


def _validation_error(message: str) -> McpToolError:
    return McpToolError(f"VALIDATION_ERROR: {message} | details={{}}")


def _run(ctx: AppContext, **req_kwargs: Any) -> dict[str, Any]:
    """构造请求并执行识别:每次调用绑定新 request_id(对齐 HTTP 中间件与 CLI infer)。"""
    request_id = new_request_id()
    bind_request_id(request_id)
    bind_caller("mcp-local")
    try:
        req = RecognizeRequest(**req_kwargs)
    except ValidationError as exc:
        first = exc.errors()[0]
        raise _validation_error(str(first.get("msg", "请求参数不合法"))) from exc
    try:
        resp = run_recognition(ctx, req)
    except EngineError as exc:
        raise _tool_error_from_engine(exc, request_id) from exc
    data = resp.model_dump()
    # debug_image 是整张 base64 标注图,进 Agent 上下文是灾难,MCP 出参一律剔除。
    data.pop("debug_image", None)
    return data


def _image_input(image_path: str | None, image_base64: str | None) -> ImageInput:
    try:
        return ImageInput(path=image_path, base64=image_base64)
    except ValidationError as exc:
        raise _validation_error("image_path 与 image_base64 必须且只能提供一个") from exc


def _roi(roi: dict[str, int] | None) -> ROI | None:
    if roi is None:
        return None
    try:
        return ROI.model_validate(roi)
    except ValidationError as exc:
        raise _validation_error("roi 必须是 {x, y, w, h} 的整数对象") from exc


def tool_ocr(
    ctx: AppContext,
    image_path: str | None = None,
    image_base64: str | None = None,
    roi: dict[str, int] | None = None,
    conf_threshold: float | None = None,
) -> dict[str, Any]:
    return _run(
        ctx,
        image=_image_input(image_path, image_base64),
        methods=["ocr"],
        roi=_roi(roi),
        conf_threshold=conf_threshold,
    )


def tool_detect(
    ctx: AppContext,
    model: str,
    image_path: str | None = None,
    image_base64: str | None = None,
    roi: dict[str, int] | None = None,
    conf_threshold: float | None = None,
) -> dict[str, Any]:
    return _run(
        ctx,
        image=_image_input(image_path, image_base64),
        methods=["yolo"],
        model=model,
        roi=_roi(roi),
        conf_threshold=conf_threshold,
    )


def tool_detect_open(
    ctx: AppContext,
    classes: list[str],
    model: str = "yolov8s-world",
    image_path: str | None = None,
    image_base64: str | None = None,
    roi: dict[str, int] | None = None,
    conf_threshold: float | None = None,
) -> dict[str, Any]:
    if not classes:
        raise _validation_error("classes 至少要有一个提示词")
    return _run(
        ctx,
        image=_image_input(image_path, image_base64),
        methods=["yolo_world"],
        model=model,
        classes=classes,
        roi=_roi(roi),
        conf_threshold=conf_threshold,
    )


def tool_match(
    ctx: AppContext,
    templates: list[str],
    image_path: str | None = None,
    image_base64: str | None = None,
    roi: dict[str, int] | None = None,
    conf_threshold: float | None = None,
) -> dict[str, Any]:
    return _run(
        ctx,
        image=_image_input(image_path, image_base64),
        methods=["template"],
        templates=templates,
        roi=_roi(roi),
        conf_threshold=conf_threshold,
    )


def tool_recognize(
    ctx: AppContext,
    methods: list[Method],
    model: str | None = None,
    templates: list[str] | None = None,
    classes: list[str] | None = None,
    merge: str = "none",
    image_path: str | None = None,
    image_base64: str | None = None,
    roi: dict[str, int] | None = None,
    conf_threshold: float | None = None,
) -> dict[str, Any]:
    return _run(
        ctx,
        image=_image_input(image_path, image_base64),
        methods=methods,
        model=model,
        templates=templates,
        classes=classes,
        merge=merge,
        roi=_roi(roi),
        conf_threshold=conf_threshold,
    )


def tool_list_models(ctx: AppContext) -> dict[str, Any]:
    bind_request_id(new_request_id())
    return {
        "models": [
            {"name": name, "version": ctx.registry.spec(name).version}
            for name in ctx.registry.list_models()
        ]
    }


def tool_list_templates(ctx: AppContext) -> dict[str, Any]:
    bind_request_id(new_request_id())
    return {
        "templates": [
            {"name": name, "version": ctx.template_store.spec(name).version}
            for name in ctx.template_store.list_templates()
        ]
    }
