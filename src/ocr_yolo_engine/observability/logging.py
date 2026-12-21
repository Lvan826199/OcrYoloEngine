"""结构化(JSON)日志 + request_id 贯穿。"""

from __future__ import annotations

import json
import logging
import uuid
from contextvars import ContextVar, Token
from datetime import UTC, datetime

_request_id: ContextVar[str] = ContextVar("request_id", default="-")
# 调用方归因:鉴权层按 api_key_names 解析后绑定;未绑定(如内部调用)为 "-"。
_caller: ContextVar[str] = ContextVar("caller", default="-")


def new_request_id() -> str:
    return uuid.uuid4().hex


def bind_request_id(request_id: str) -> Token[str]:
    return _request_id.set(request_id)


def current_request_id() -> str:
    return _request_id.get()


def bind_caller(caller: str) -> Token[str]:
    return _caller.set(caller)


def reset_caller(token: Token[str]) -> None:
    _caller.reset(token)


def current_caller() -> str:
    return _caller.get()


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "time": datetime.fromtimestamp(record.created, tz=UTC).isoformat(
                timespec="milliseconds"
            ),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": current_request_id(),
            "caller": current_caller(),
        }
        # 结构化扩展字段(如访问日志的 method/path/status)并入顶层。
        fields = getattr(record, "extra_fields", None)
        if isinstance(fields, dict):
            payload.update(fields)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def setup_logging(level: int = logging.INFO) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)
    # 本项目的日志级别单独钉在自己的命名空间上,不跟着根日志器走:第三方库会在导入时改根日志器
    # 的级别(paddlepaddle 2.6 的 paddle.distributed 把它设成 WARNING),否则第一次 OCR 请求之后
    # 访问日志等 INFO 记录就全没了。
    logging.getLogger("ocr_yolo_engine").setLevel(level)
