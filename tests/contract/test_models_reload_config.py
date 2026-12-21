"""`POST /v1/models/reload-config`:服务不重启,重新读取模型配置文件。

训练出新模型、登记进 configs/models.yaml 之后调一次,新模型马上能用;
配置写错了服务不受影响(继续用原来的配置),并说清楚错在哪。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from starlette.requests import Request
from starlette.testclient import TestClient

from ocr_yolo_engine.config_loader import load_model_specs
from ocr_yolo_engine.service import routes
from ocr_yolo_engine.service.app import create_app
from ocr_yolo_engine.service.deps import build_context
from ocr_yolo_engine.settings import Settings
from tests.conftest import TEMPLATE_NAME
from tests.fixtures.concurrency import keep_doing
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


def test_listing_models_never_fails_while_the_config_is_being_replaced(config):
    """配置被换掉的同时有人在查模型列表(或另一个人也在重读配置):每次都要拿到一份完整的列表。

    列表里的每一项是「名字 + 版本」。先列名字、再逐个取版本的话,两步之间配置换了、
    模型被删了,列表接口就会报 404「模型未注册」。竞态窗口只有几微秒,所以这里不走 HTTP、
    直接调两个路由函数几千遍(HTTP 一来一回太慢,撞不上几次)。
    """
    client = _client(config)
    request = Request({"type": "http", "app": client.app})
    registry = client.app.state.ctx.registry
    full = load_model_specs(str(config))
    listed = ([], [{"name": "game_a", "version": "v1"}])

    def swap() -> None:
        registry.replace_specs({})
        registry.replace_specs(dict(full))

    with keep_doing(swap):
        for _ in range(3000):
            assert routes.list_models(request)["models"] in listed
        for _ in range(200):
            assert routes.reload_models_config(request)["models"] in listed

    assert client.get("/v1/models").status_code == 200


def test_a_result_computed_before_the_cache_was_cleared_is_not_kept(config):
    """请求算到一半时资产变了、缓存被清空:这次的结果是按变之前的资产算的,不能再留进缓存。

    留下的话,之后同一张图的请求会一直拿到旧模型算出来的结果(默认不过期)。
    """
    client = _client(config, result_cache_size=16)
    ctx = client.app.state.ctx
    template = ctx.recognizers["template"]
    real_infer = template.infer
    calls: list[int] = []

    def infer_then_assets_change(image, infer_ctx):
        detections = real_infer(image, infer_ctx)
        calls.append(1)
        if len(calls) == 1:  # 第一次识别刚算完、还没写缓存:这时资产变了
            config.write_text(TWO_MODELS, encoding="utf-8")
            body = reload_models_config_of(ctx)
            assert body["status"] == "reloaded"
        return detections

    template.infer = infer_then_assets_change

    assert _match(client) == "MISS"
    assert _match(client) == "MISS", "清空之前开始算的结果被留在了缓存里"
    assert _match(client) == "HIT"
    assert len(calls) == 2


def reload_models_config_of(ctx) -> dict:
    """在同一份服务上下文上走一遍重读配置的接口(另起一个客户端,等同于另一个调用方)。"""
    return TestClient(create_app(ctx=ctx)).post("/v1/models/reload-config").json()


# ---------------------------------------------------------------------------
# 真实的服务进程 + 真实的登记脚本
# ---------------------------------------------------------------------------


@pytest.fixture
def service(tmp_path: Path):
    from tests.fixtures.http_service import ServiceProcess

    workdir = tmp_path / "service"
    workdir.mkdir()
    process = ServiceProcess(workdir)
    try:
        process.wait_ready()
        yield process, workdir
    finally:
        process.stop()


def _register(*args: object):
    from tests.fixtures.training_tools import run_tool

    return run_tool("register_model.py", *args)


def test_register_script_tells_the_running_service_and_the_model_is_available(service, tmp_path):
    """训练完的最后一步:登记脚本带 --notify,正在运行的服务不重启就认得新模型。"""
    process, workdir = service
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    assert process.request("GET", "/v1/models") == (200, {"models": []})

    done = _register(
        "--weights", weights, "--name", "game_a", "--classes", "boss,coin",
        "--models-config", workdir / "models.yaml", "--store", workdir / "store",
        "--notify", process.base,
    )  # fmt: skip

    assert done.returncode == 0, done.stdout + done.stderr
    assert "服务已重新读取配置,game_a(版本 v1)现在就能用" in done.stdout
    assert process.request("GET", "/v1/models") == (
        200,
        {"models": [{"name": "game_a", "version": "v1"}]},
    )

    again = _register(
        "--weights", weights, "--name", "game_a", "--classes", "boss,coin",
        "--models-config", workdir / "models.yaml", "--store", workdir / "store",
        "--notify", process.base,
    )  # fmt: skip
    assert again.returncode == 0, again.stdout
    assert process.request("GET", "/v1/models")[1] == {
        "models": [{"name": "game_a", "version": "v2"}]
    }


def test_register_script_says_so_when_the_service_reads_a_different_config(service, tmp_path):
    """常见的坑:登记写进了一份配置文件,服务读的却是另一份。脚本要说出来,而不是报「成功」。"""
    process, _workdir = service
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")

    done = _register(
        "--weights", weights, "--name", "game_a", "--classes", "boss",
        "--models-config", tmp_path / "elsewhere" / "models.yaml",
        "--store", tmp_path / "elsewhere" / "store",
        "--notify", process.base,
    )  # fmt: skip

    assert done.returncode == 2, done.stdout
    assert "服务也重新读取了配置,但它那边没有 game_a(版本 v1)" in done.stdout
    assert "OYE_MODELS_CONFIG_PATH" in done.stdout
    assert process.request("GET", "/v1/models") == (200, {"models": []})
