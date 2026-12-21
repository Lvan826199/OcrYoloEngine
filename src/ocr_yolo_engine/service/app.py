"""FastAPI 应用装配:DI 容器、异常处理、路由。"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse

from ocr_yolo_engine import __version__
from ocr_yolo_engine.errors import EngineError, ErrorCode
from ocr_yolo_engine.observability.logging import (
    bind_request_id,
    current_request_id,
    new_request_id,
    setup_logging,
)
from ocr_yolo_engine.runtime import preload_package_if_available, prepare_package_dll_directory
from ocr_yolo_engine.service.body_limit import BodyLimitMiddleware
from ocr_yolo_engine.service.deps import AppContext, build_context
from ocr_yolo_engine.service.routes import router
from ocr_yolo_engine.settings import Settings

_access_logger = logging.getLogger("ocr_yolo_engine.access")
_logger = logging.getLogger(__name__)

# 这些错误的根因在服务这边(资产、环境),答复里只带一句原因;完整的调用栈(连同原始异常)
# 在这里记一次日志,运维凭 request_id 查。其余业务错误是调用方的问题或已在抛出处记过。
_LOGGED_WITH_TRACEBACK = frozenset({ErrorCode.MODEL_LOAD_FAILED})


def create_app(ctx: AppContext | None = None, settings: Settings | None = None) -> FastAPI:
    setup_logging()
    # Windows 下 torch 的 DLL 需要在推理工作线程启动前进入搜索路径。
    prepare_package_dll_directory("torch")
    # 若同时安装 OCR 与 YOLO,先让 torch 占好底层 DLL,避免 PaddleOCR 先加载后再导入 torch 失败。
    preload_package_if_available("torch")

    @asynccontextmanager
    async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
        yield
        # 服务停止时关停推理线程池与识别工作进程,不留孤儿。
        app.state.ctx.close()

    app = FastAPI(
        lifespan=_lifespan,
        title="OcrYoloEngine",
        version=__version__,
        description="面向自动化测试的视觉识别服务——截图发过来，返回文字和目标的坐标。",
        openapi_tags=[
            {"name": "识别", "description": "核心识别接口：文字识别、目标检测、模板匹配"},
            {"name": "文件上传", "description": "用文件上传方式（而非 base64）发送图片"},
            {"name": "资产管理", "description": "查看和管理已登记的模型与模板"},
            {"name": "运维", "description": "健康检查、就绪检查、运行指标"},
        ],
    )
    app.state.ctx = ctx or build_context(settings)

    # 请求体总大小上限。先加的中间件在里层:它在「请求上下文」中间件之内,
    # 所以它答复的 413 同样带 X-Request-ID、同样记访问日志。
    app.add_middleware(
        BodyLimitMiddleware, max_body_bytes=app.state.ctx.settings.max_request_body_bytes
    )

    # request_id 必须在 async 中间件里绑定:同步路由跑在线程池,
    # 线程内对 contextvar 的修改传不回事件循环,异常处理器会取到占位 "-"。
    # 同一中间件顺带:给所有响应(含错误)加 X-Request-ID 头 + 记结构化访问日志。
    @app.middleware("http")
    async def _request_context(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = new_request_id()
        bind_request_id(request_id)
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:  # noqa: BLE001 - 没预料到的异常也走统一错误体,细节只进日志
            _logger.exception("处理请求时出现未预期的异常")
            error = EngineError(ErrorCode.INTERNAL, "服务内部错误,请凭 request_id 查服务日志")
            response = JSONResponse(
                status_code=error.http_status, content=error.to_body(request_id)
            )
        elapsed_ms = (time.perf_counter() - started) * 1000
        response.headers["X-Request-ID"] = request_id
        _access_logger.info(
            "access",
            extra={
                "extra_fields": {
                    "method": request.method,
                    "path": request.url.path,
                    "status": response.status_code,
                    "elapsed_ms": round(elapsed_ms, 2),
                }
            },
        )
        return response

    @app.exception_handler(EngineError)
    async def _engine_error_handler(request: Request, exc: EngineError) -> JSONResponse:
        if exc.code in _LOGGED_WITH_TRACEBACK:
            _logger.error("%s", exc.message, exc_info=exc)
        headers = {}
        if exc.code.value == "OVERLOADED":
            headers["Retry-After"] = str(exc.details.get("retry_after", 1))
        return JSONResponse(
            status_code=exc.http_status, content=exc.to_body(current_request_id()), headers=headers
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        err = EngineError(
            ErrorCode.VALIDATION_ERROR,
            "请求格式有误",
            details={"errors": jsonable_encoder(exc.errors())},
        )
        return JSONResponse(status_code=err.http_status, content=err.to_body(current_request_id()))

    @app.get("/", include_in_schema=False)
    async def _root() -> RedirectResponse:
        return RedirectResponse(url="/docs")

    app.include_router(router)
    return app
