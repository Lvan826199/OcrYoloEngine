"""输入上限在真实服务进程上的表现(`ocr-yolo serve` 同一条启动路径 + 真实 HTTP 连接)。

这些行为只有真实的服务器才能验证:分块传输的请求体、客户端先发 `Expect: 100-continue`、
声明了很大的长度却不发数据,以及「服务启动时给 OpenCV 设解码上限」(只在加载 OpenCV 之前有效)。
"""

from __future__ import annotations

import base64
import http.client
import json
import time

import cv2
import numpy as np
import pytest

from tests.fixtures.big_images import patch_tiff_size, tiff_with_huge_tile
from tests.fixtures.http_service import ServiceProcess

MIB = 1024 * 1024
IMAGE_LIMIT = 4096  # 这一组用例把图片字节上限压到 4 KB,请求体上限随之约为 1 MiB


@pytest.fixture(scope="module")
def small_limit_service(tmp_path_factory):
    service = ServiceProcess(
        tmp_path_factory.mktemp("limits"), {"OYE_MAX_IMAGE_BYTES": str(IMAGE_LIMIT)}
    )
    try:
        service.wait_ready()
        yield service
    finally:
        service.stop()


def _read_error(response: http.client.HTTPResponse) -> dict:
    body = json.loads(response.read())
    assert set(body) == {"request_id", "error_code", "message", "details"}
    assert body["request_id"] == response.getheader("X-Request-ID")
    return body


_JSON_HEAD = b'{"templates": ["missing"], "image": {"base64": "'
_FORM_HEAD = (
    b"--frontier\r\n"
    b'Content-Disposition: form-data; name="file"; filename="big.png"\r\n'
    b"Content-Type: image/png\r\n\r\n"
)


@pytest.mark.parametrize(
    ("path", "content_type", "head"),
    [
        ("/v1/match", "application/json", _JSON_HEAD),
        ("/v1/recognize/upload", "multipart/form-data; boundary=frontier", _FORM_HEAD),
    ],
    ids=["json", "上传表单"],
)
def test_chunked_body_over_the_limit_gets_a_clean_413(
    small_limit_service, path, content_type, head
):
    """分块传输没有 Content-Length:服务边收边数,超限后不再保存,读完丢弃再回 413。

    客户端带 `Connection: close`(Nginx 转发给上游时默认如此):服务答复后会立刻关连接,
    所以必须先把对方还在发的数据读掉,否则对方看到的是连接断开而不是 413。
    """
    service = small_limit_service
    chunk = b"A" * (64 * 1024)
    conn = http.client.HTTPConnection("127.0.0.1", service.port, timeout=60)
    try:
        conn.putrequest("POST", path)
        conn.putheader("Content-Type", content_type)
        conn.putheader("Transfer-Encoding", "chunked")
        conn.putheader("Connection", "close")
        conn.endheaders()
        conn.send(b"%x\r\n" % len(head) + head + b"\r\n")
        for _ in range(48):  # 共 3 MiB
            conn.send(b"%x\r\n" % len(chunk) + chunk + b"\r\n")
        conn.send(b"0\r\n\r\n")
        response = conn.getresponse()
        body = _read_error(response)
    finally:
        conn.close()

    assert response.status == 413
    assert body["error_code"] == "IMAGE_TOO_LARGE"
    assert body["message"] == "请求体超过上限"
    assert body["details"] == {"body_bytes": len(head) + 3 * MIB, "max_body_bytes": 5464 + MIB}
    assert (path, 413) in service.access_log()


def test_declared_oversized_body_gets_413_after_upload(small_limit_service):
    """带 Content-Length 的超限请求:客户端把数据发完后拿到的是 413,而不是连接断开
    (同样用不复用连接的客户端,理由见上一个用例)。"""
    service = small_limit_service
    payload = b"B" * (3 * MIB)
    conn = http.client.HTTPConnection("127.0.0.1", service.port, timeout=60)
    try:
        conn.request(
            "POST",
            "/v1/match",
            body=payload,
            headers={"Content-Type": "application/json", "Connection": "close"},
        )
        response = conn.getresponse()
        body = _read_error(response)
    finally:
        conn.close()

    assert response.status == 413
    assert body["details"] == {"body_bytes": 3 * MIB, "max_body_bytes": 5464 + MIB}


def test_connection_stays_usable_after_a_rejection(small_limit_service):
    """复用连接的客户端:超限请求被拒绝之后,同一条连接上的下一个请求照常处理
    (没发完的请求体不会被当成下一个请求来解析)。"""
    service = small_limit_service
    conn = http.client.HTTPConnection("127.0.0.1", service.port, timeout=60)
    try:
        conn.request(
            "POST", "/v1/match", body=b"C" * (2 * MIB), headers={"Content-Type": "application/json"}
        )
        refused = conn.getresponse()
        refused_body = _read_error(refused)
        sock = conn.sock
        conn.request("GET", "/health")
        health = conn.getresponse()
        health_body = json.loads(health.read())
        same_connection = sock is not None and conn.sock is sock
    finally:
        conn.close()

    assert (refused.status, refused_body["error_code"]) == (413, "IMAGE_TOO_LARGE")
    assert same_connection, "被拒绝之后连接应当还能复用"
    assert (health.status, health_body) == (200, {"status": "ok"})


def test_absurd_declared_length_is_answered_without_waiting_for_the_body(small_limit_service):
    """声明 10 GB 却一个字节都不发:服务不等它,立刻回 413。"""
    service = small_limit_service
    conn = http.client.HTTPConnection("127.0.0.1", service.port, timeout=30)
    try:
        conn.putrequest("POST", "/v1/match")
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", str(10 * 1024 * MIB))
        conn.endheaders()
        started = time.monotonic()
        response = conn.getresponse()
        body = _read_error(response)
        elapsed = time.monotonic() - started
    finally:
        conn.close()

    assert response.status == 413
    assert body["error_code"] == "IMAGE_TOO_LARGE"
    assert elapsed < 10


def test_expect_continue_client_is_refused_before_it_uploads(small_limit_service):
    """先问「可以发吗」的客户端(curl 发大文件就是这样):直接答 413,不让它白传一遍。"""
    service = small_limit_service
    conn = http.client.HTTPConnection("127.0.0.1", service.port, timeout=30)
    try:
        conn.putrequest("POST", "/v1/match")
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", str(3 * MIB))
        conn.putheader("Expect", "100-continue")
        conn.endheaders()
        response = conn.getresponse()  # 没有发请求体
        body = _read_error(response)
    finally:
        conn.close()

    assert response.status == 413
    assert body["details"] == {"body_bytes": 3 * MIB, "max_body_bytes": 5464 + MIB}


def test_image_exactly_at_the_byte_limit_passes_the_size_checks(small_limit_service):
    """恰好等于字节上限的图不受影响:走到识别这一步(这里没登记模板,所以是 404 而不是 413)。"""
    rng = np.random.default_rng(4096)
    image = None
    for side in range(30, 60):  # 找一张 PNG 编码后不超过 4096 字节的噪点图,再补齐到恰好 4096
        ok, buf = cv2.imencode(".png", rng.integers(0, 255, (side, side, 3), dtype=np.uint8))
        if ok and len(buf) <= IMAGE_LIMIT:
            image = buf.tobytes()
    assert image is not None
    padded = image + bytes(IMAGE_LIMIT - len(image))  # PNG 结束块之后的字节解码器不看

    status, body = small_limit_service.request(
        "POST",
        "/v1/match",
        {"image": {"base64": base64.b64encode(padded).decode()}, "templates": ["missing"]},
    )
    assert (status, body["error_code"]) == (404, "TEMPLATE_NOT_FOUND")

    status, body = small_limit_service.request(
        "POST",
        "/v1/match",
        {"image": {"base64": base64.b64encode(padded + b"\0").decode()}, "templates": ["missing"]},
    )
    assert (status, body["error_code"]) == (413, "IMAGE_TOO_LARGE")


def test_rejections_leave_no_errors_in_the_service_log(small_limit_service):
    """上面几种拒绝都是正常处理:服务日志里不该有异常堆栈,也不该有 ERROR 级别的记录
    (比如中间件答复 413 之后,应用又试图发一次响应而引发的协议错误)。本用例须排在它们之后。"""
    service = small_limit_service
    rejected = [entry for entry in service.access_log() if entry[1] == 413]
    assert len(rejected) >= 7, service.access_log()
    assert "Traceback" not in service.log_text()
    errors = [r for r in service.log_records() if r.get("level") in ("ERROR", "CRITICAL")]
    assert errors == []


def test_formats_that_cannot_be_checked_are_refused_by_the_real_service(small_limit_service):
    """默认配置下的真实服务:TIFF 不解码,400 且说明接受哪些格式。"""
    status, body = small_limit_service.request(
        "POST",
        "/v1/match",
        {
            "image": {"base64": base64.b64encode(tiff_with_huge_tile()).decode()},
            "templates": ["missing"],
        },
    )

    assert (status, body["error_code"]) == (400, "INVALID_IMAGE")
    assert body["details"] == {"accepted_formats": ["png", "jpeg", "bmp", "gif", "webp"]}


def test_serve_caps_the_decoder_for_formats_it_is_told_to_accept(tmp_path):
    """放开其他格式(OYE_ALLOW_UNCHECKED_IMAGE_FORMATS=true)之后,它们靠 OpenCV 自己的解码上限
    把关——`ocr-yolo serve` 启动时把它设成与 OYE_MAX_IMAGE_PIXELS 相同(必须赶在加载 OpenCV
    之前,所以要用真实进程验证)。

    一张文件头声明 6000x5000、实际只有 64x48 数据的 TIFF:解码器在分配内存之前就拒绝,
    返回 413,且错误详情里没有「实际像素数」(因为根本没有解码)。
    """
    ok, small = cv2.imencode(".tiff", np.zeros((48, 64, 3), dtype=np.uint8))
    assert ok
    image = patch_tiff_size(small.tobytes(), 6000, 5000)
    service = ServiceProcess(tmp_path, {"OYE_ALLOW_UNCHECKED_IMAGE_FORMATS": "true"})
    try:
        service.wait_ready()
        status, body = service.request(
            "POST",
            "/v1/match",
            {"image": {"base64": base64.b64encode(image).decode()}, "templates": ["missing"]},
        )
    finally:
        service.stop()

    assert (status, body["error_code"]) == (413, "IMAGE_TOO_LARGE")
    assert body["details"] == {"max_pixels": 4096 * 4096}
