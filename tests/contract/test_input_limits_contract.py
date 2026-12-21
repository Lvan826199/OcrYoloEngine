"""输入上限的 HTTP 契约:超限与畸形输入一律返回统一错误体,不出现裸 500。

真实应用 + 真实识别器 + 真实图片文件;「声明很大」的图见 tests/fixtures/big_images.py。
"""

from __future__ import annotations

import base64
import json

import cv2
import numpy as np
from starlette.testclient import TestClient

from ocr_yolo_engine.service.app import create_app
from ocr_yolo_engine.settings import Settings
from tests.conftest import TEMPLATE_NAME, make_client
from tests.fixtures.big_images import (
    patch_tiff_size,
    png_with_lying_chunk,
    solid_png,
    tiff_with_huge_tile,
)

DEFAULT_MAX_PIXELS = 4096 * 4096


def _tiff(width: int, height: int) -> bytes:
    ok, buf = cv2.imencode(".tiff", np.zeros((height, width, 3), dtype=np.uint8))
    assert ok
    return bytes(buf.tobytes())


def _match(client: TestClient, image: bytes):
    body = {"image": {"base64": base64.b64encode(image).decode()}, "templates": [TEMPLATE_NAME]}
    return client.post("/v1/match", json=body)


def _assert_unified_error(response, status: int, code: str) -> dict:
    assert response.status_code == status, response.text[:300]
    body = response.json()
    assert body["error_code"] == code
    assert set(body) == {"request_id", "error_code", "message", "details"}
    assert body["request_id"] == response.headers["X-Request-ID"]
    return body


def test_oversized_resolution_returns_413(client):
    body = _assert_unified_error(_match(client, solid_png(6000, 5000)), 413, "IMAGE_TOO_LARGE")
    assert body["details"] == {"pixels": 30_000_000, "max_pixels": DEFAULT_MAX_PIXELS}


def test_resolution_beyond_the_decoder_limit_returns_413_not_500(client):
    """声明 16 亿像素的 PNG(文件不到 1 KB):以前解码器的异常直接冒出去,返回纯文本 500。"""
    response = _match(client, solid_png(40000, 40000, rows=2))
    body = _assert_unified_error(response, 413, "IMAGE_TOO_LARGE")
    assert body["details"] == {"pixels": 1_600_000_000, "max_pixels": DEFAULT_MAX_PIXELS}


def test_formats_that_cannot_be_checked_return_400_by_default(client):
    """TIFF 这类解码前核对不了的格式默认不解码:0.4 KB 的 TIFF 就能让解码器占 1 GB。"""
    for image in (tiff_with_huge_tile(), _tiff(64, 48)):
        body = _assert_unified_error(_match(client, image), 400, "INVALID_IMAGE")
        assert body["message"] == "不支持的图片格式:只接受 PNG / JPEG / BMP / GIF / WebP"
        assert body["details"] == {"accepted_formats": ["png", "jpeg", "bmp", "gif", "webp"]}


def test_unchecked_formats_can_be_allowed_and_the_decoder_limit_is_reported_as_413():
    """OYE_ALLOW_UNCHECKED_IMAGE_FORMATS=true 之后 TIFF 照常识别;超过解码器自身上限的
    (文件头声明 30 亿像素)仍是统一的 413,而不是解码器的异常冒出去。"""
    allowing = make_client(
        settings=Settings(api_keys=[], allowed_path_roots=[], allow_unchecked_image_formats=True)
    )

    accepted = _match(allowing, _tiff(64, 48))
    assert accepted.status_code == 200, accepted.text[:300]

    response = _match(allowing, patch_tiff_size(_tiff(64, 48), 60000, 50000))
    body = _assert_unified_error(response, 413, "IMAGE_TOO_LARGE")
    assert body["details"] == {"max_pixels": DEFAULT_MAX_PIXELS}

    uploaded = allowing.post(
        "/v1/templates",
        files={"file": ("t.tiff", _tiff(16, 16), "image/tiff")},
        data={"name": "tiff_template"},
    )
    assert uploaded.status_code == 200, uploaded.text[:300]


def test_png_with_a_lying_chunk_length_returns_400(client):
    """块长度字段被改坏的 PNG(一百来字节就能让解码器去要 2 GB):不交给解码器,直接 400。"""
    ok, png = cv2.imencode(".png", np.zeros((48, 64, 3), dtype=np.uint8))
    assert ok
    body = _assert_unified_error(
        _match(client, png_with_lying_chunk(png.tobytes(), 1, 0x7FFFFFF0)), 400, "INVALID_IMAGE"
    )
    assert body["message"] == "无法解码为图片"


def test_template_upload_refuses_unchecked_formats_with_the_reason(client):
    response = client.post(
        "/v1/templates",
        files={"file": ("t.tiff", _tiff(16, 16), "image/tiff")},
        data={"name": "tiff_template"},
    )
    body = _assert_unified_error(response, 400, "INVALID_IMAGE")
    assert body["details"] == {
        "template": "tiff_template",
        "reason": "不支持的图片格式:只接受 PNG / JPEG / BMP / GIF / WebP",
    }


def test_empty_upload_returns_400(client):
    response = client.post(
        "/v1/recognize/upload",
        files={"file": ("empty.png", b"", "image/png")},
        data={"methods": "template", "templates": TEMPLATE_NAME},
    )
    _assert_unified_error(response, 400, "INVALID_IMAGE")


def test_template_upload_with_oversized_resolution_returns_413(client):
    response = client.post(
        "/v1/templates",
        files={"file": ("big.png", solid_png(6000, 5000), "image/png")},
        data={"name": "too_big"},
    )
    body = _assert_unified_error(response, 413, "IMAGE_TOO_LARGE")
    assert body["details"]["pixels"] == 30_000_000
    assert "too_big" not in json.dumps(client.get("/v1/templates").json())


def test_request_body_over_the_limit_returns_413():
    """请求体上限由图片字节上限推出(base64 膨胀 4/3 + 1 MiB 余量):超过就不再往里读。"""
    client = make_client(settings=Settings(api_keys=[], allowed_path_roots=[], max_image_bytes=64))
    limit = Settings(max_image_bytes=64).max_request_body_bytes
    payload = json.dumps(
        {"image": {"base64": "A" * (2 * 1024 * 1024)}, "templates": [TEMPLATE_NAME]}
    ).encode()

    response = client.post(
        "/v1/match", content=payload, headers={"content-type": "application/json"}
    )

    body = _assert_unified_error(response, 413, "IMAGE_TOO_LARGE")
    assert body["message"] == "请求体超过上限"
    assert body["details"] == {"body_bytes": len(payload), "max_body_bytes": limit}


def test_request_body_limit_follows_the_image_limit():
    assert Settings().max_request_body_bytes == 13_981_016 + 1024 * 1024
    assert Settings(max_image_bytes=3).max_request_body_bytes == 4 + 1024 * 1024
    # 恰好等于上限的图,base64 编码后的请求体必须装得下
    for size in (1, 2, 3, 1000, 10 * 1024 * 1024):
        encoded = len(base64.b64encode(bytes(size)))
        assert Settings(max_image_bytes=size).max_request_body_bytes >= encoded + 1024 * 1024


def test_unexpected_error_returns_unified_500(tmp_path):
    """托管模板的登记表被手工改坏:读它时抛的不是业务异常。
    以前这类异常返回纯文本 500、没有请求编号;现在是统一错误体,细节只进日志。"""
    managed = tmp_path / "managed"
    managed.mkdir()
    (tmp_path / "templates.yaml").write_text("templates: {}\n", encoding="utf-8")
    (tmp_path / "models.yaml").write_text("models: {}\n", encoding="utf-8")
    settings = Settings(
        api_keys=[],
        templates_config_path=str(tmp_path / "templates.yaml"),
        models_config_path=str(tmp_path / "models.yaml"),
        managed_templates_dir=str(managed),
    )
    client = TestClient(create_app(settings=settings))
    (managed / "registry.yaml").write_text("templates: [不是, 映射\n", encoding="utf-8")
    ok, png = cv2.imencode(".png", np.zeros((8, 8, 3), dtype=np.uint8))
    assert ok

    response = client.post(
        "/v1/templates",
        files={"file": ("t.png", png.tobytes(), "image/png")},
        data={"name": "anything"},
    )

    body = _assert_unified_error(response, 500, "INTERNAL")
    assert body["details"] == {}
    assert "registry.yaml" not in response.text, "内部细节不应出现在响应里"
