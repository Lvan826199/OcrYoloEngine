"""请求体总大小上限(纯 ASGI 中间件)。

没有它,超大的 JSON 或上传会先被完整接收(进内存或临时文件),然后才轮到图片字节上限来拒绝。
这里在接收阶段就拦住:

- 带 Content-Length 且超限:不交给应用。客户端先问了 `Expect: 100-continue` 的直接答 413,
  它一个字节都不用传;已经在传的,把数据读掉丢弃(不存)再答 413。
- 分块传输(没有 Content-Length):边收边数,超限后同样读掉丢弃再答 413,并让应用以为
  客户端断开了;应用随后发出的任何响应都丢弃。
- 声明或实际大小超过上限很多倍的:不陪它读完,直接答复。

为什么要「读掉再答复」:不复用连接的客户端(请求带 `Connection: close`,Nginx 转发给上游时默认
就是这样)还在发数据时,服务端一答复就会关连接,对方看到的是「连接断开」而不是这个 413
(实测:6 MiB 的超限请求,不读掉时 8 次里 8 次如此)。

必须放在「请求上下文」中间件的里层,这样 413 响应同样带 X-Request-ID、同样记访问日志。
"""

from __future__ import annotations

import json

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ocr_yolo_engine.errors import EngineError, ErrorCode
from ocr_yolo_engine.observability.logging import current_request_id

# 超限的请求体最多再读掉(并丢弃)上限的这么多倍;再大就不等了。
_DRAIN_FACTOR = 8


class BodyLimitMiddleware:
    def __init__(self, app: ASGIApp, max_body_bytes: int) -> None:
        self._app = app
        self._max = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        headers = dict(scope["headers"])
        declared = _parse_length(headers.get(b"content-length"))
        if declared is not None and declared > self._max:
            asked_first = headers.get(b"expect", b"").strip().lower() == b"100-continue"
            if not asked_first and declared <= self._max * _DRAIN_FACTOR:
                await self._drain(receive, already=0)
            await self._reject(send, declared)
            return

        received = 0
        cut_off = False  # 请求体已经超限:不再往应用里递数据
        answered = False  # 中间件已经自己答复了 413:应用之后发的响应一律丢弃
        response_started = False

        async def limited_receive() -> Message:
            nonlocal received, cut_off, answered
            if cut_off:
                return {"type": "http.disconnect"}
            message = await receive()
            if message["type"] != "http.request":
                return message
            received += len(message.get("body", b""))
            if received <= self._max:
                return message
            cut_off = True
            if not response_started:  # 应用已经开始答复的,只能让它把自己的响应发完
                answered = True
                if message.get("more_body", False):
                    received = await self._drain(receive, already=received)
                await self._reject(send, received)
            return {"type": "http.disconnect"}

        async def guarded_send(message: Message) -> None:
            nonlocal response_started
            if answered:
                return
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        await self._app(scope, limited_receive, guarded_send)

    async def _drain(self, receive: Receive, *, already: int) -> int:
        """把剩下的请求体读掉丢弃,返回累计收到的字节数;超过预算就不再读。"""
        total = already
        budget = self._max * _DRAIN_FACTOR
        while total <= budget:
            message = await receive()
            if message["type"] != "http.request":
                break
            total += len(message.get("body", b""))
            if not message.get("more_body", False):
                break
        return total

    async def _reject(self, send: Send, body_bytes: int) -> None:
        error = EngineError(
            ErrorCode.IMAGE_TOO_LARGE,
            "请求体超过上限",
            details={"body_bytes": body_bytes, "max_body_bytes": self._max},
        )
        payload = json.dumps(error.to_body(current_request_id()), ensure_ascii=False).encode()
        await send(
            {
                "type": "http.response.start",
                "status": error.http_status,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(payload)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": payload})


def _parse_length(raw: bytes | None) -> int | None:
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError:
        return None
