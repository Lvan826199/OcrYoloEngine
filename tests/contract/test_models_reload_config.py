"""`POST /v1/models/reload-config`:服务不重启,重新读取模型配置文件。

训练出新模型、登记进 configs/models.yaml 之后调一次,新模型马上能用;
配置写错了服务不受影响(继续用原来的配置),并说清楚错在哪。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from ocr_yolo_engine.service.app import create_app
from ocr_yolo_engine.service.deps import build_context
from ocr_yolo_engine.settings import Settings
from tests.conftest import TEMPLATE_NAME
from tests.fixtures.factory import make_scene_with_patch, scene_b64, write_png

ONE_MODEL = """\
models:
  game_a:
    path: models_store/game_a-v1.pt
    version: v1
    classes:
      0: boss
"""
TWO_MODELS = """\
models:
  game_a:
    path: models_store/game_a-v2.pt
    version: v2
    classes:
      0: boss
      1: coin
  game_b:
    path: models_store/game_b-v1.pt
    version: v1
"""


@pytest.fixture
def config(tmp_path: Path) -> Path:
    path = tmp_path / "models.yaml"
    path.write_text(ONE_MODEL, encoding="utf-8")
    return path


def _client(config: Path, **settings: object) -> TestClient:
    """真实装配的服务(与 `ocr-yolo serve` 同一个 build_context);配置都指向临时目录里的真实文件:
    模型配置就是 config,模板配置里登记一张真实的模板图(12x12 的黑块)。"""
    workdir = config.parent
    template = workdir / "patch.png"
    write_png(str(template), make_scene_with_patch(12, 12, (0, 0, 12, 12), patch_color=(0, 0, 0)))
    (workdir / "templates.yaml").write_text(
        f"templates:\n  {TEMPLATE_NAME}:\n    path: {json.dumps(str(template))}\n"
        "    version: v1\n    params:\n      threshold: 0.6\n",
        encoding="utf-8",
    )
    options = {
        "api_keys": [],
        "allowed_path_roots": [],
        "templates_config_path": str(workdir / "templates.yaml"),
        "managed_templates_dir": str(workdir / "managed"),
        **settings,
    }
    ctx = build_context(Settings(models_config_path=str(config), **options))
    return TestClient(create_app(ctx=ctx))


def _models(client: TestClient) -> dict[str, str]:
    return {m["name"]: m["version"] for m in client.get("/v1/models").json()["models"]}


def test_newly_registered_and_updated_models_take_effect_without_a_restart(config):
    client = _client(config)
    assert _models(client) == {"game_a": "v1"}
    config.write_text(TWO_MODELS, encoding="utf-8")
    assert _models(client) == {"game_a": "v1"}, "只改文件、不通知服务,服务不会自己变"

    response = client.post("/v1/models/reload-config")

    assert response.status_code == 200
    assert response.json() == {
        "status": "reloaded",
        "added": ["game_b"],
        "changed": ["game_a"],
        "removed": [],
        "models": [{"name": "game_a", "version": "v2"}, {"name": "game_b", "version": "v1"}],
    }
    assert _models(client) == {"game_a": "v2", "game_b": "v1"}
    assert client.get("/ready").json()["models"] == ["game_a", "game_b"]


def test_models_deleted_from_the_config_are_removed(config):
    client = _client(config)
    config.write_text("models: {}\n", encoding="utf-8")

    body = client.post("/v1/models/reload-config").json()

    assert (body["added"], body["changed"], body["removed"]) == ([], [], ["game_a"])
    assert _models(client) == {}
    gone = client.post("/v1/models/game_a/unload")
    assert gone.status_code == 404 and gone.json()["error_code"] == "MODEL_NOT_FOUND"


def test_reloading_an_unchanged_config_reports_no_changes(config):
    client = _client(config)

    body = client.post("/v1/models/reload-config").json()

    assert (body["status"], body["added"], body["changed"], body["removed"]) == (
        "unchanged",
        [],
        [],
        [],
    )
    assert body["models"] == [{"name": "game_a", "version": "v1"}]


@pytest.mark.parametrize(
    ("broken", "reason"),
    [
        ("models:\n  game_a:\n    version: v9\n", "模型 game_a 缺少 path"),
        ("models:\n  game_a:\n    path: a.pt\n  oops: [\n", "不是合法的 YAML"),
        ("models:\n  game_a:\n    path: a.pt\n    kind: onnx\n", "kind 非法"),
    ],
)
def test_broken_config_is_reported_and_the_service_keeps_the_old_one(config, broken, reason):
    client = _client(config)
    config.write_text(broken, encoding="utf-8")

    response = client.post("/v1/models/reload-config")

    assert response.status_code == 422
    body = response.json()
    assert set(body) == {"request_id", "error_code", "message", "details"}
    assert body["error_code"] == "VALIDATION_ERROR"
    assert "继续使用原来的配置" in body["message"]
    assert reason in body["details"]["reason"]
    assert _models(client) == {"game_a": "v1"}

    config.write_text(TWO_MODELS, encoding="utf-8")  # 改对之后再来一次就好了
    assert client.post("/v1/models/reload-config").status_code == 200
    assert _models(client) == {"game_a": "v2", "game_b": "v1"}


def test_reload_config_requires_the_api_key_when_auth_is_on(config):
    client = _client(config, api_keys=["secret"])
    config.write_text(TWO_MODELS, encoding="utf-8")

    refused = client.post("/v1/models/reload-config")
    assert refused.status_code == 401
    assert _models_with_key(client) == {"game_a": "v1"}

    allowed = client.post("/v1/models/reload-config", headers={"X-API-Key": "secret"})
    assert allowed.status_code == 200
    assert _models_with_key(client) == {"game_a": "v2", "game_b": "v1"}


def _models_with_key(client: TestClient) -> dict[str, str]:
    listed = client.get("/v1/models", headers={"X-API-Key": "secret"}).json()["models"]
    return {m["name"]: m["version"] for m in listed}


def _match(client: TestClient) -> str:
    scene = make_scene_with_patch(200, 150, (30, 40, 12, 12))
    body = {"image": {"base64": scene_b64(scene)}, "templates": [TEMPLATE_NAME]}
    response = client.post("/v1/match", json=body)
    assert response.status_code == 200, response.text
    return response.headers["X-Cache"]


def test_cached_results_are_dropped_only_when_the_models_actually_changed(config):
    """结果缓存里可能有旧模型算出来的结果:模型变了就整体清空;配置没变则不动缓存。"""
    client = _client(config, result_cache_size=16)
    assert _match(client) == "MISS"
    assert _match(client) == "HIT"

    assert client.post("/v1/models/reload-config").json()["status"] == "unchanged"
    assert _match(client) == "HIT"

    config.write_text(TWO_MODELS, encoding="utf-8")
    assert client.post("/v1/models/reload-config").json()["status"] == "reloaded"
    assert _match(client) == "MISS"
