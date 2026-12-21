"""/v1 路由:单方法 + 合并 + 上传 + 资产列表 + 健康检查。"""

from __future__ import annotations

import json
from typing import Any, Literal, cast

from fastapi import APIRouter, Depends, File, Form, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError

from ocr_yolo_engine.config_loader import load_model_specs
from ocr_yolo_engine.errors import ConfigError, EngineError, ErrorCode
from ocr_yolo_engine.models.registry import ModelRegistry
from ocr_yolo_engine.observability import metrics
from ocr_yolo_engine.pipeline_runner import run_recognition
from ocr_yolo_engine.preprocessing.pipeline import enforce_byte_limit
from ocr_yolo_engine.schemas import (
    ROI,
    DetectRequest,
    ImageInput,
    MatchRequest,
    Method,
    OpenDetectRequest,
    RecognizeRequest,
    RecognizeResponse,
)
from ocr_yolo_engine.service.auth import require_api_key
from ocr_yolo_engine.service.deps import AppContext
from ocr_yolo_engine.templates.store import normalize_scales

router = APIRouter()

# 各受保护路由共用的鉴权依赖
_AUTH = [Depends(require_api_key)]

# 上传接口的图片走原始字节直传管线,请求模型里的 image 字段只是占位(管线不读取它):
# 省掉「为过 schema 把整个文件再 base64 编码一遍」的无用功。
_UPLOADED_IMAGE = ImageInput(base64="uploaded-file")


def _ctx(request: Request) -> AppContext:
    return cast(AppContext, request.app.state.ctx)


def _run(
    request: Request,
    req: RecognizeRequest,
    response: Response,
    raw_bytes: bytes | None = None,
) -> RecognizeResponse:
    ctx = _ctx(request)
    result = run_recognition(ctx, req, raw_bytes=raw_bytes)
    # X-Cache 头:缓存关闭或本次 off → BYPASS;命中 → HIT;算了且缓存开 → MISS。
    if ctx.settings.result_cache_size == 0 or req.cache == "off":
        response.headers["X-Cache"] = "BYPASS"
    elif result.from_cache:
        response.headers["X-Cache"] = "HIT"
    else:
        response.headers["X-Cache"] = "MISS"
    return result


async def read_upload(file: UploadFile, max_bytes: int) -> bytes:
    """读出上传文件的内容;超过字节上限的不读进内存。

    框架解析表单时已经把文件存进了临时文件并记下大小:大小超限直接拒绝;
    没有大小信息时最多读「上限 + 1」个字节就能下结论。
    """
    if file.size is not None and file.size > max_bytes:
        raise EngineError(
            ErrorCode.IMAGE_TOO_LARGE,
            "图片字节数超过上限",
            details={"bytes": file.size, "max_bytes": max_bytes},
        )
    data = await file.read(max_bytes + 1)
    enforce_byte_limit(data, max_bytes=max_bytes)
    return data


def _parse_upload_roi(raw: str | None) -> ROI | None:
    """解析 upload 表单里的 roi JSON 字符串,统一转成 FastAPI 422 校验错误。"""
    if raw is None or not raw.strip():
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RequestValidationError(
            [
                {
                    "type": "value_error",
                    "loc": ("body", "roi"),
                    "msg": "roi 必须是 JSON 对象",
                    "input": raw,
                }
            ]
        ) from exc
    try:
        return ROI.model_validate(data)
    except ValidationError as exc:
        raise RequestValidationError(exc.errors()) from exc


def _parse_upload_scales(raw: str | None) -> list[float] | None:
    """解析模板上传表单里逗号分隔的 scales;空串视为未提供,非法统一转 422。"""
    if raw is None or not raw.strip():
        return None
    try:
        return normalize_scales([float(part) for part in raw.split(",")])
    except ValueError as exc:
        raise RequestValidationError(
            [
                {
                    "type": "value_error",
                    "loc": ("body", "scales"),
                    "msg": f"scales 必须是逗号分隔的正数,如 1.0 或 0.9,1.0,1.1({exc})",
                    "input": raw,
                }
            ]
        ) from exc


@router.post(
    "/v1/ocr",
    response_model=RecognizeResponse,
    dependencies=_AUTH,
    tags=["识别"],
    summary="文字识别（OCR）",
    description="传入截图，识别图中所有文字，返回每段文字的内容、坐标和置信度。"
    "不需要提前准备模型，内置模型首次使用时自动下载。"
    '\n\n**请求体直接传图片**（`{"base64": "..."}`），不需要套 `image` 字段。',
)
def ocr(request: Request, body: ImageInput, response: Response) -> RecognizeResponse:
    return _run(request, RecognizeRequest(image=body, methods=["ocr"]), response)


@router.post(
    "/v1/detect",
    response_model=RecognizeResponse,
    dependencies=_AUTH,
    tags=["识别"],
    summary="目标检测（YOLO）",
    description="传入截图和模型名，检测图中的目标物体，返回每个目标的类别、坐标和置信度。"
    "\n\n需要在 `configs/models.yaml` 里登记模型。"
    "仓库自带通用模型 `yolov8n`（能识别人、车、动物等 80 类）。",
)
def detect(request: Request, body: DetectRequest, response: Response) -> RecognizeResponse:
    return _run(request, body.to_recognize_request(), response)


@router.post(
    "/v1/detect/open",
    response_model=RecognizeResponse,
    dependencies=_AUTH,
    tags=["识别"],
    summary="开放词汇检测（YOLO-World）",
    description="传入截图和一组文字提示词（`classes`），无需训练即可检测你描述的目标，"
    "返回每个目标的类别、坐标和置信度。"
    '\n\n提示词用英文效果最好，如 `["red button", "health bar"]`；'
    "提示词顺序即类别下标，同图不同提示词的结果互不干扰（缓存自动区分）。"
    "\n\n需要在 `configs/models.yaml` 里登记 `kind: yolo_world` 的模型"
    "（示例配置自带 `yolov8s-world`，首次使用自动下载权重）。",
)
def detect_open(request: Request, body: OpenDetectRequest, response: Response) -> RecognizeResponse:
    return _run(request, body.to_recognize_request(), response)


@router.post(
    "/v1/match",
    response_model=RecognizeResponse,
    dependencies=_AUTH,
    tags=["识别"],
    summary="模板匹配",
    description="传入截图和模板名，在图中查找与模板相似的区域，返回匹配位置的坐标和置信度。"
    "\n\n需要在 `configs/templates.yaml` 里登记模板。"
    "仓库自带示例模板 `demo_block`，安装后即可体验。",
)
def match(request: Request, body: MatchRequest, response: Response) -> RecognizeResponse:
    return _run(request, body.to_recognize_request(), response)


@router.post(
    "/v1/recognize",
    response_model=RecognizeResponse,
    dependencies=_AUTH,
    tags=["识别"],
    summary="多方式混合识别",
    description="一次请求同时使用多种识别方式（OCR / YOLO / 模板匹配），各方式结果分组返回。"
    "\n\n支持 4 种合并策略（`merge` 字段）："
    "\n- `none`（默认）：各方式结果分开"
    "\n- `priority`：按顺序试，有结果就停"
    "\n- `dedup`：合并后去除重叠的重复项"
    "\n- `concat`：全部合在一起按置信度排序",
)
def recognize(request: Request, body: RecognizeRequest, response: Response) -> RecognizeResponse:
    return _run(request, body, response)


@router.post(
    "/v1/recognize/upload",
    response_model=RecognizeResponse,
    dependencies=_AUTH,
    tags=["文件上传"],
    summary="文件上传识别",
    description="用文件上传方式发送图片（不用 base64 编码），功能和 `/v1/recognize` 一样。"
    "\n\n`methods` 用逗号分隔，如 `ocr,template`；`templates` 同理。"
    '\n\n`roi` 用 JSON 字符串，如 `{"x":0,"y":0,"w":100,"h":100}`。',
)
async def recognize_upload(
    request: Request,
    response: Response,
    file: UploadFile = File(description="要识别的图片文件"),
    methods: str = Form(description="识别方式，逗号分隔：ocr / yolo / yolo_world / template"),
    model: str | None = Form(default=None, description="模型名（用 yolo / yolo_world 时必填）"),
    templates: str | None = Form(
        default=None, description="模板名，逗号分隔（用 template 时必填）"
    ),
    classes: str | None = Form(
        default=None, description="开放词汇提示词，逗号分隔（仅 yolo_world 用，保序）"
    ),
    conf_threshold: float | None = Form(
        default=None, description="置信度门槛 0~1（可选，不填用默认值）"
    ),
    roi: str | None = Form(default=None, description="ROI JSON 字符串（可选）"),
    debug: bool = Form(default=False, description="是否返回调试标注图"),
    cache: Literal["auto", "refresh", "off"] = Form(
        default="auto", description="缓存行为：auto / refresh / off"
    ),
    merge: Literal["none", "priority", "dedup", "concat"] = Form(
        default="none", description="合并策略：none / priority / dedup / concat"
    ),
) -> RecognizeResponse:
    # 字节上限最先校验(先于参数校验与解码);解码下沉到管线,缓存命中时可整个跳过。
    data = await read_upload(file, _ctx(request).settings.max_image_bytes)
    method_list = cast(list[Method], [m.strip() for m in methods.split(",") if m.strip()])
    template_list = [t.strip() for t in templates.split(",") if t.strip()] if templates else None
    class_list = [c.strip() for c in classes.split(",") if c.strip()] if classes else None
    try:
        req = RecognizeRequest(
            image=_UPLOADED_IMAGE,
            methods=method_list,
            model=model,
            templates=template_list,
            classes=class_list,
            conf_threshold=conf_threshold,
            roi=_parse_upload_roi(roi),
            debug=debug,
            cache=cache,
            merge=merge,
        )
    except ValidationError as exc:
        # 手工构造模型的校验失败不会被 FastAPI 自动接管,
        # 显式转成 RequestValidationError,与 JSON 接口一样返回 422。
        raise RequestValidationError(exc.errors()) from exc
    return _run(request, req, response, raw_bytes=data)


@router.get(
    "/v1/models",
    dependencies=_AUTH,
    tags=["资产管理"],
    summary="查看已登记的模型",
    description="返回 `configs/models.yaml` 中登记的所有 YOLO 模型名称和版本。",
)
def list_models(request: Request) -> dict[str, Any]:
    return {"models": _model_list(_ctx(request).registry)}


def _model_list(registry: ModelRegistry) -> list[dict[str, str]]:
    # 名字与版本一次取齐:这期间配置被换掉(reload-config)也不会列到一半报「模型未注册」
    return [{"name": spec.name, "version": spec.version} for spec in registry.list_specs()]


@router.post(
    "/v1/models/reload-config",
    dependencies=_AUTH,
    tags=["资产管理"],
    summary="重新读取模型配置",
    description="不重启服务,重新读取 `configs/models.yaml`:新登记的模型马上能用,"
    "删掉的不再提供,内容变了的(路径、版本、类别等)下次用到时按新配置重新加载;"
    "没变的模型保持加载状态。"
    "\n\n配置文件写错时返回 `422`,服务继续使用原来的配置,`details.reason` 里说明错在哪。"
    "\n\n用法:训练出新模型并登记之后调一次(`training/register_model.py --notify` 会替你调)。",
)
def reload_models_config(request: Request) -> dict[str, Any]:
    ctx = _ctx(request)
    try:
        specs = load_model_specs(ctx.settings.models_config_path)
    except ConfigError as exc:
        raise EngineError(
            ErrorCode.VALIDATION_ERROR,
            "模型配置有误,服务继续使用原来的配置",
            details={"reason": str(exc)},
        ) from exc
    changes = ctx.registry.replace_specs(specs)
    if changes:
        # 缓存里可能有旧模型算出来的结果,整体清空(关闭态为 no-op)。
        ctx.cache.clear()
    return {
        "status": "reloaded" if changes else "unchanged",
        "added": changes.added,
        "changed": changes.changed,
        "removed": changes.removed,
        "models": _model_list(ctx.registry),
    }


@router.post(
    "/v1/models/{name}/unload",
    dependencies=_AUTH,
    tags=["资产管理"],
    summary="卸载模型（释放内存）",
    description="把指定模型从内存中卸载，释放内存/显存。模型名未登记返回 404。"
    "已登记但没有加载过的模型调了也不会报错。",
)
def unload_model(request: Request, name: str) -> dict[str, Any]:
    reg = _ctx(request).registry
    reg.spec(name)  # 未注册抛 MODEL_NOT_FOUND → 全局异常处理器转 404
    reg.unload(name)
    # 资产变更,旧缓存可能失效,整体清空(关闭态为 no-op)。
    _ctx(request).cache.clear()
    return {"name": name, "status": "unloaded", "loaded": reg.loaded_names()}


@router.post(
    "/v1/models/{name}/reload",
    dependencies=_AUTH,
    tags=["资产管理"],
    summary="重新加载模型",
    description="重新加载指定模型的权重文件。"
    "用法：更新了模型文件后调一次 reload，不用重启服务就能让新版本生效。",
)
def reload_model(request: Request, name: str) -> dict[str, Any]:
    reg = _ctx(request).registry
    reg.spec(name)  # 未注册抛 MODEL_NOT_FOUND → 全局异常处理器转 404
    reg.reload(name)
    # 资产变更,旧缓存作废,整体清空(关闭态为 no-op)。
    _ctx(request).cache.clear()
    return {"name": name, "version": reg.spec(name).version, "status": "reloaded"}


@router.get(
    "/v1/templates",
    dependencies=_AUTH,
    tags=["资产管理"],
    summary="查看已登记的模板",
    description="返回 `configs/templates.yaml` 中登记的所有模板名称和版本。",
)
def list_templates(request: Request) -> dict[str, Any]:
    # 名字与版本一次取齐:这期间有模板被删掉也不会列到一半报「模板未注册」
    specs = _ctx(request).template_store.list_specs()
    return {"templates": [{"name": spec.name, "version": spec.version} for spec in specs]}


@router.post(
    "/v1/templates",
    dependencies=_AUTH,
    tags=["资产管理"],
    summary="上传并登记模板（远程管理）",
    description="上传模板图并立即生效,供跨机调用方(如多机 device_agent)远程登记自己的图标模板。"
    "\n\n模板名只允许字母/数字/下划线/连字符(1~64);同名再次上传视为更新(传新 version)。"
    "\n\n与 `configs/templates.yaml` 静态配置同名会返回 409(静态条目只能改配置文件)。"
    "\n\n上传的模板持久化在服务端 `templates_store/managed/`,重启不丢。",
)
async def upload_template(
    request: Request,
    file: UploadFile = File(description="模板图文件(PNG/JPG)"),
    name: str = Form(description="模板名,字母/数字/下划线/连字符"),
    version: str = Form(default="v1", description="版本号,同名更新时递增"),
    threshold: float | None = Form(
        default=None, ge=0.0, le=1.0, description="匹配阈值(可选;深色/低对比模板建议 0.95+)"
    ),
    scales: str | None = Form(
        default=None,
        description="匹配尺度,逗号分隔(可选;不填用默认 0.8,0.9,1.0,1.1,1.2)。"
        "模板与截图同分辨率时填 1.0,只算一档,最快",
    ),
) -> dict[str, Any]:
    ctx = _ctx(request)
    manager = ctx.template_manager
    if manager is None:
        raise EngineError(ErrorCode.INTERNAL, "模板远程管理未启用(上下文未装配托管注册表)")
    scale_list = _parse_upload_scales(scales)
    data = await read_upload(file, ctx.settings.max_image_bytes)
    # 静态条目(在库但不在托管注册表)不可被 API 覆盖。
    if name in ctx.template_store.list_templates() and name not in manager.load():
        raise EngineError(
            ErrorCode.TEMPLATE_CONFLICT,
            f"模板 {name} 来自静态配置文件,不能经 API 覆盖",
            details={"template": name},
        )
    params: dict[str, Any] = {"threshold": threshold} if threshold is not None else {}
    if scale_list is not None:
        params["scales"] = scale_list
    spec = manager.save_template(name, version, params, data)
    ctx.template_store.register(spec)
    # 资产变更,旧缓存作废(同名更新时尤其重要)。
    ctx.cache.clear()
    return {"name": spec.name, "version": spec.version, "status": "registered"}


@router.delete(
    "/v1/templates/{name}",
    dependencies=_AUTH,
    tags=["资产管理"],
    summary="删除托管模板",
    description="删除经 API 上传的模板(登记与图片文件一并删除)。"
    "静态配置(`configs/templates.yaml`)里的模板不能删,返回 409。",
)
def delete_template(request: Request, name: str) -> dict[str, Any]:
    ctx = _ctx(request)
    manager = ctx.template_manager
    if manager is None:
        raise EngineError(ErrorCode.INTERNAL, "模板远程管理未启用(上下文未装配托管注册表)")
    if name in ctx.template_store.list_templates() and name not in manager.load():
        raise EngineError(
            ErrorCode.TEMPLATE_CONFLICT,
            f"模板 {name} 来自静态配置文件,不能经 API 删除",
            details={"template": name},
        )
    manager.delete_template(name)
    ctx.template_store.unregister(name)
    ctx.cache.clear()
    return {"name": name, "status": "deleted"}


@router.get(
    "/health",
    tags=["运维"],
    summary="健康检查",
    description='检查服务是否存活。返回 `{"status": "ok"}` 表示正常。不需要密钥。',
)
def health() -> dict[str, Any]:
    return {"status": "ok"}


@router.get(
    "/ready",
    tags=["运维"],
    summary="就绪检查",
    description="检查服务是否准备好接收请求。返回已配置的模型列表。不需要密钥。",
)
def ready(request: Request) -> dict[str, Any]:
    ctx = _ctx(request)
    return {"status": "ready", "models": ctx.registry.list_models()}


@router.get(
    "/metrics",
    tags=["运维"],
    summary="运行指标",
    description="返回各识别方式的请求次数和累计耗时，Prometheus 文本格式。不需要密钥。",
)
def metrics_endpoint() -> Response:
    return Response(content=metrics.render(), media_type="text/plain; version=0.0.4; charset=utf-8")
