"""请求体上限中间件单独拿出来测:外面没有别的中间件兜着时,它自己也得守住 ASGI 的规矩。

里层是真实的小 ASGI 应用,经 Starlette 的 TestClient 驱动(请求体在这里是一整块送达的)。
分多块到达的请求体、真实连接上的表现见 tests/contract/test_input_limits_service.py。
"""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator, Iterator

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient
from starlette.types import Receive, Scope, Send

from ocr_yolo_engine.service.body_limit import BodyLimitMiddleware

LIMIT = 100


async def _read_body(receive: Receive) -> tuple[int, bool]:
    """把请求体读完,返回 (收到的字节数, 是否读到了「客户端断开」)。"""
    total = 0
    while True:
        message = await receive()
        if message["type"] == "http.disconnect":
            return total, True
        total += len(message.get("body", b""))
        if not message.get("more_body", False):
            return total, False


async def _respond(send: Send, text: str, *, start: bool = True) -> None:
    if start:
        await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": text.encode()})


async def count_app(scope: Scope, receive: Receive, send: Send) -> None:
    """读完请求体再答复收到了多少字节;读到「客户端断开」也照样答复(看中间件丢不丢)。"""
    total, disconnected = await _read_body(receive)
    await _respond(send, f"{total}:{'断开' if disconnected else '读完'}")


async def eager_app(scope: Scope, receive: Receive, send: Send) -> None:
    """先开始答复,再去读请求体。"""
    await send({"type": "http.response.start", "status": 200, "headers": []})
    total, disconnected = await _read_body(receive)
    await _respond(send, f"{total}:{'断开' if disconnected else '读完'}", start=False)


def _chunks(size: int) -> Iterator[bytes]:
    """不带 Content-Length 的请求体(客户端会用分块传输)。"""
    yield b"x" * (size // 2)
    yield b"x" * (size - size // 2)


@pytest.mark.parametrize("declared", [True, False], ids=["带长度", "分块传输"])
def test_body_at_the_limit_passes_and_one_more_byte_is_refused(declared):
    client = TestClient(BodyLimitMiddleware(count_app, max_body_bytes=LIMIT))

    def post(size: int):
        return client.post("/", content=b"x" * size if declared else _chunks(size))

    accepted = post(LIMIT)
    assert (accepted.status_code, accepted.text) == (200, f"{LIMIT}:读完")

    refused = post(LIMIT + 1)
    assert refused.status_code == 413
    body = refused.json()
    assert body["error_code"] == "IMAGE_TOO_LARGE"
    assert body["message"] == "请求体超过上限"
    assert body["details"] == {"body_bytes": LIMIT + 1, "max_body_bytes": LIMIT}


def test_headers_of_the_request_decide_which_path_is_taken():
    """确认上面两种情形走的确实是两条路:带长度的请求有 Content-Length,分块的没有。"""
    seen: list[dict[bytes, bytes]] = []

    async def record_headers(scope: Scope, receive: Receive, send: Send) -> None:
        seen.append(dict(scope["headers"]))
        await count_app(scope, receive, send)

    client = TestClient(BodyLimitMiddleware(record_headers, max_body_bytes=LIMIT))
    client.post("/", content=b"x" * 10)
    client.post("/", content=_chunks(10))

    assert seen[0][b"content-length"] == b"10"
    assert b"content-length" not in seen[1]
    assert seen[1][b"transfer-encoding"] == b"chunked"


def test_response_of_the_app_after_a_rejection_is_dropped():
    """中间件答复 413 之后告诉应用「客户端断开了」;应用这时再发响应,不能漏到服务器那边去
    (同一个请求发两次响应是协议错误)。"""
    client = TestClient(BodyLimitMiddleware(count_app, max_body_bytes=LIMIT))

    refused = client.post("/", content=_chunks(LIMIT + 50))

    assert refused.status_code == 413
    assert refused.json()["details"] == {"body_bytes": LIMIT + 50, "max_body_bytes": LIMIT}


def test_body_cut_off_after_the_app_started_responding_lets_it_finish():
    """应用已经开始答复了才发现请求体超限:413 发不出去了,只截断请求体,让应用把响应发完。"""
    client = TestClient(BodyLimitMiddleware(eager_app, max_body_bytes=LIMIT))

    response = client.post("/", content=_chunks(LIMIT + 50))

    assert (response.status_code, response.text) == (200, "0:断开")


def test_other_scopes_pass_through_untouched():
    """启动 / 关停事件(lifespan)不是 HTTP 请求,原样交给应用。"""
    events: list[str] = []

    @contextlib.asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        events.append("启动")
        yield
        events.append("关停")

    with TestClient(BodyLimitMiddleware(Starlette(lifespan=lifespan), max_body_bytes=LIMIT)):
        assert events == ["启动"]
    assert events == ["启动", "关停"]
