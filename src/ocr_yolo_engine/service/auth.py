"""API Key 鉴权:api_keys 为空时关闭(本地友好)。"""

from __future__ import annotations

import secrets

from fastapi import Header, Request

from ocr_yolo_engine.errors import EngineError, ErrorCode
from ocr_yolo_engine.observability.logging import bind_caller
from ocr_yolo_engine.settings import Settings, get_settings


def verify_api_key(provided: str | None, settings: Settings) -> str:
    """校验 API Key 并返回调用方名(归因用):命名 key→名字,未命名→"unnamed",鉴权关闭→"anonymous"。"""
    if not settings.auth_enabled:
        return "anonymous"
    # compare_digest:常数时间比较,避免计时侧信道猜测 key;全部比完再取名,不提前短路。
    matched = None
    if provided is not None:
        for key in settings.api_keys:
            if secrets.compare_digest(provided, key):
                matched = key
    if matched is None:
        raise EngineError(ErrorCode.UNAUTHORIZED, "无效或缺失的 API Key")
    return settings.api_key_names.get(matched, "unnamed")


def _settings_for(request: Request) -> Settings:
    """优先使用注入到 app.state 的上下文配置,缺失时回退全局配置。"""
    ctx = getattr(request.app.state, "ctx", None)
    if ctx is not None:
        return ctx.settings  # type: ignore[no-any-return]
    return get_settings()


async def require_api_key(request: Request, x_api_key: str | None = Header(default=None)) -> None:
    caller = verify_api_key(x_api_key, _settings_for(request))
    # 绑定调用方归因:此后本请求的所有日志与指标自动带 caller。
    bind_caller(caller)
