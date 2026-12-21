"""模板远程管理契约测试:真实 multipart 上传 + 真实模板匹配端到端,零 mock。"""

from __future__ import annotations

import tempfile

import cv2
import numpy as np
from fastapi.testclient import TestClient
from starlette.requests import Request

from ocr_yolo_engine.service import routes
from ocr_yolo_engine.service.app import create_app
from ocr_yolo_engine.service.deps import build_context as build_prod_context
from ocr_yolo_engine.settings import Settings
from ocr_yolo_engine.templates.store import TemplateSpec
from tests.conftest import SCENE_H, SCENE_W, TEMPLATE_NAME, make_client
from tests.fixtures.concurrency import keep_doing
from tests.fixtures.factory import make_scene_with_patch, scene_b64


def _png_bytes(w: int = 12, h: int = 12, color: int = 0) -> bytes:
    ok, buf = cv2.imencode(".png", np.full((h, w, 3), color, dtype=np.uint8))
    assert ok
    return buf.tobytes()


def _upload(client, name: str, png: bytes, version: str = "v1", threshold: str = "0.6"):
    return client.post(
        "/v1/templates",
        files={"file": (f"{name}.png", png, "image/png")},
        data={"name": name, "version": version, "threshold": threshold},
    )


def test_upload_then_match_end_to_end(client):
    """上传真实模板图后,/v1/match 立即可用并返回真实坐标。"""
    r = _upload(client, "up_btn", _png_bytes())
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["name"] == "up_btn"
    assert body["version"] == "v1"
    assert body["status"] == "registered"

    listed = client.get("/v1/templates").json()["templates"]
    assert any(t["name"] == "up_btn" for t in listed)

    scene = scene_b64(make_scene_with_patch(SCENE_W, SCENE_H, (30, 40, 12, 12)))
    m = client.post("/v1/match", json={"image": {"base64": scene}, "templates": ["up_btn"]})
    assert m.status_code == 200, m.text
    dets = m.json()["method_results"]["template"]["detections"]
    assert dets
    cx, cy = dets[0]["center"]
    assert abs(cx - 36) <= 3
    assert abs(cy - 46) <= 3


def test_upload_persists_across_context_rebuild():
    """持久化:上传后用同一配置重建真实生产装配(模拟重启),模板仍在且可匹配。"""
    managed_dir = tempfile.mkdtemp(prefix="oye_managed_persist_")
    settings = Settings(api_keys=[], allowed_path_roots=[], managed_templates_dir=managed_dir)

    ctx1 = build_prod_context(settings)
    c1 = TestClient(create_app(ctx=ctx1))
    assert _upload(c1, "persist_btn", _png_bytes()).status_code == 200
    ctx1.executor.shutdown()

    ctx2 = build_prod_context(settings)
    c2 = TestClient(create_app(ctx=ctx2))
    listed = c2.get("/v1/templates").json()["templates"]
    assert any(t["name"] == "persist_btn" for t in listed)
    scene = scene_b64(make_scene_with_patch(SCENE_W, SCENE_H, (30, 40, 12, 12)))
    m = c2.post("/v1/match", json={"image": {"base64": scene}, "templates": ["persist_btn"]})
    assert m.status_code == 200
    assert m.json()["method_results"]["template"]["detections"]
    ctx2.executor.shutdown()


def test_upload_conflicts_with_static_template(client):
    """与静态配置(configs yaml)同名:409 TEMPLATE_CONFLICT,静态条目不可被 API 覆盖。"""
    r = _upload(client, TEMPLATE_NAME, _png_bytes())
    assert r.status_code == 409
    assert r.json()["error_code"] == "TEMPLATE_CONFLICT"


def test_upload_rejects_undecodable_image(client):
    r = client.post(
        "/v1/templates",
        files={"file": ("x.png", b"not-a-png", "image/png")},
        data={"name": "bad_img"},
    )
    assert r.status_code == 400
    assert r.json()["error_code"] == "INVALID_IMAGE"


def test_upload_rejects_illegal_name(client):
    r = _upload(client, "../evil", _png_bytes())
    assert r.status_code == 422
    assert r.json()["error_code"] == "VALIDATION_ERROR"


def test_upload_enforces_byte_limit():
    c = make_client(settings=Settings(api_keys=[], allowed_path_roots=[], max_image_bytes=64))
    r = _upload(c, "big", _png_bytes(64, 64))
    assert r.status_code == 413
    assert r.json()["error_code"] == "IMAGE_TOO_LARGE"


def test_upload_requires_api_key():
    c = make_client(settings=Settings(api_keys=["sk"], allowed_path_roots=[]))
    r = _upload(c, "authy", _png_bytes())
    assert r.status_code == 401


def test_delete_managed_template_lifecycle(client):
    """删除:managed 可删且随即 match 404;静态 409;不存在 404。"""
    assert _upload(client, "to_del", _png_bytes()).status_code == 200
    r = client.delete("/v1/templates/to_del")
    assert r.status_code == 200
    assert r.json()["status"] == "deleted"

    scene = scene_b64(make_scene_with_patch(SCENE_W, SCENE_H, (30, 40, 12, 12)))
    m = client.post("/v1/match", json={"image": {"base64": scene}, "templates": ["to_del"]})
    assert m.status_code == 404

    assert client.delete(f"/v1/templates/{TEMPLATE_NAME}").status_code == 409
    assert client.delete("/v1/templates/never_existed").status_code == 404


def test_listing_templates_never_fails_while_templates_come_and_go(client):
    """有人在上传、删除模板的同时查模板列表:每次都要拿到一份完整的列表,不能报 404「模板未注册」。

    竞态窗口只有几微秒,所以不走 HTTP、直接调路由函数几千遍。
    """
    request = Request({"type": "http", "app": client.app})
    store = client.app.state.ctx.template_store
    spec = TemplateSpec(name="flicker", path="unused.png", version="v7")

    def flicker() -> None:
        store.register(spec)
        store.unregister("flicker")

    with keep_doing(flicker):
        for _ in range(3000):
            listed = {t["name"]: t["version"] for t in routes.list_templates(request)["templates"]}
            assert TEMPLATE_NAME in listed
            assert listed.get("flicker", "v7") == "v7"

    assert client.get("/v1/templates").status_code == 200


def test_upload_with_scales_limits_search_and_persists():
    """上传时指定 scales:匹配只算指定尺度;重建上下文(模拟重启)后仍生效。"""
    managed_dir = tempfile.mkdtemp(prefix="oye_managed_scales_")
    settings = Settings(api_keys=[], allowed_path_roots=[], managed_templates_dir=managed_dir)
    scene = scene_b64(make_scene_with_patch(SCENE_W, SCENE_H, (30, 40, 12, 12)))

    def upload(client, name: str, png: bytes, scales: str):
        return client.post(
            "/v1/templates",
            files={"file": (f"{name}.png", png, "image/png")},
            data={"name": name, "threshold": "0.99", "scales": scales},
        )

    def detections(client, name: str):
        m = client.post("/v1/match", json={"image": {"base64": scene}, "templates": [name]})
        assert m.status_code == 200, m.text
        return m.json()["method_results"]["template"]["detections"]

    ctx1 = build_prod_context(settings)
    c1 = TestClient(create_app(ctx=ctx1))
    # 12x12 黑块模板:原尺度精确命中场景里的 12x12 黑块。
    assert upload(c1, "same_size", _png_bytes(12, 12), "1.0").status_code == 200
    # 15x15 黑块模板:只有缩到 0.8(=12x12)才精确命中;限定只算原尺度则找不到。
    assert upload(c1, "bigger_only_native", _png_bytes(15, 15), "1.0").status_code == 200
    assert upload(c1, "bigger_scaled", _png_bytes(15, 15), "0.8, 1.0").status_code == 200

    hit = detections(c1, "same_size")
    assert hit and hit[0]["bbox"] == [30.0, 40.0, 42.0, 52.0]
    assert detections(c1, "bigger_only_native") == []
    scaled = detections(c1, "bigger_scaled")
    assert scaled and scaled[0]["bbox"] == [30.0, 40.0, 42.0, 52.0]
    ctx1.executor.shutdown()

    ctx2 = build_prod_context(settings)
    c2 = TestClient(create_app(ctx=ctx2))
    assert detections(c2, "bigger_only_native") == []
    assert detections(c2, "bigger_scaled")
    ctx2.executor.shutdown()


def test_upload_rejects_invalid_scales(client):
    """scales 写错:统一校验契约 422,且模板不会被登记。"""
    for bad in ("abc", "0", "-1", "1.0,,x", "1.0,", "11", "nan"):
        r = client.post(
            "/v1/templates",
            files={"file": ("bad.png", _png_bytes(), "image/png")},
            data={"name": "bad_scales", "scales": bad},
        )
        assert r.status_code == 422, (bad, r.text)
    names = [t["name"] for t in client.get("/v1/templates").json()["templates"]]
    assert "bad_scales" not in names


def test_upload_blank_scales_means_default(client):
    """scales 传空串视为未提供(与 roi 表单字段一致):照常登记,走默认尺度。"""
    r = client.post(
        "/v1/templates",
        files={"file": ("blank.png", _png_bytes(), "image/png")},
        data={"name": "blank_scales", "threshold": "0.6", "scales": "  "},
    )
    assert r.status_code == 200
    scene = scene_b64(make_scene_with_patch(SCENE_W, SCENE_H, (30, 40, 12, 12)))
    m = client.post("/v1/match", json={"image": {"base64": scene}, "templates": ["blank_scales"]})
    assert m.status_code == 200
    assert m.json()["method_results"]["template"]["detections"]
