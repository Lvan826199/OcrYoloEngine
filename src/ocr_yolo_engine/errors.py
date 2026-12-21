"""统一错误码、异常与 HTTP 映射。"""

from __future__ import annotations

from enum import StrEnum
from typing import Any


class ErrorCode(StrEnum):
    INVALID_IMAGE = "INVALID_IMAGE"
    IMAGE_TOO_LARGE = "IMAGE_TOO_LARGE"
    PATH_NOT_ALLOWED = "PATH_NOT_ALLOWED"
    UNAUTHORIZED = "UNAUTHORIZED"
    VALIDATION_ERROR = "VALIDATION_ERROR"
    DEPENDENCY_NOT_INSTALLED = "DEPENDENCY_NOT_INSTALLED"
    MODEL_NOT_FOUND = "MODEL_NOT_FOUND"
    MODEL_LOAD_FAILED = "MODEL_LOAD_FAILED"
    TEMPLATE_NOT_FOUND = "TEMPLATE_NOT_FOUND"
    TEMPLATE_CONFLICT = "TEMPLATE_CONFLICT"
    OVERLOADED = "OVERLOADED"
    TIMEOUT = "TIMEOUT"
    INTERNAL = "INTERNAL"


_STATUS: dict[ErrorCode, int] = {
    ErrorCode.INVALID_IMAGE: 400,
    ErrorCode.IMAGE_TOO_LARGE: 413,
    ErrorCode.PATH_NOT_ALLOWED: 403,
    ErrorCode.UNAUTHORIZED: 401,
    ErrorCode.VALIDATION_ERROR: 422,
    ErrorCode.DEPENDENCY_NOT_INSTALLED: 503,
    ErrorCode.MODEL_NOT_FOUND: 404,
    # 模型登记了,权重文件却读不出来:服务这边的资产有问题,调用方重试没有用
    ErrorCode.MODEL_LOAD_FAILED: 500,
    ErrorCode.TEMPLATE_NOT_FOUND: 404,
    ErrorCode.TEMPLATE_CONFLICT: 409,
    ErrorCode.OVERLOADED: 503,
    ErrorCode.TIMEOUT: 504,
    ErrorCode.INTERNAL: 500,
}


class EngineError(Exception):
    """业务异常:携带错误码、可读信息与结构化细节。"""

    def __init__(
        self, code: ErrorCode, message: str, details: dict[str, Any] | None = None
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    @property
    def http_status(self) -> int:
        return _STATUS[self.code]

    def to_body(self, request_id: str) -> dict[str, Any]:
        return {
            "request_id": request_id,
            "error_code": self.code.value,
            "message": self.message,
            "details": self.details,
        }


class ConfigError(ValueError):
    """配置文件(模型 / 模板的 yaml)写错了。消息点名错在哪,path 是出错的那份文件。

    启动命令据此只给一句说明、不给调用栈;运行中重新读取配置时据此保留原来的配置。
    """

    def __init__(self, message: str, path: str) -> None:
        super().__init__(message)
        self.path = path


def brief_reason(exc: BaseException, limit: int = 300) -> str:
    """异常的一句话原因:类型名 + 消息的第一行,最长 limit 个字符。

    放进答复的 `details.reason`:第三方库的报错可能很长、后面还跟着一串建议,答复里只留第一行;
    完整的调用栈由服务记进日志。
    """
    lines = str(exc).strip().splitlines()
    first = lines[0].strip() if lines else ""
    return f"{type(exc).__name__}: {first}".rstrip(": ")[:limit]
