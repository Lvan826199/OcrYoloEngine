"""登记的权重文件读不出来(不存在、不完整、不是权重)时,要说清是哪个模型、哪个文件、为什么。

改之前这些情况一律落到统一的 500「服务内部错误,请凭 request_id 查服务日志」——刚把模型登记上、
路径写错一个字的人只能去翻日志。

默认环境里没有训练框架(ultralytics 是可选的重依赖),所以这里把「读权重」换成一个真的去打开文件、
真的解析内容的读取函数:文件不存在由操作系统自己报错,内容不对由解析器自己报错,都不是编出来的异常。
框架本身遇到这两种文件的表现,由 tests/smoke/test_real_recognition.py 里的
test_missing_or_broken_weights_are_reported_clearly_real 用真实的 ultralytics 兜底。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from ocr_yolo_engine.errors import EngineError, ErrorCode
from ocr_yolo_engine.models.registry import ModelRegistry, ModelSpec
from ocr_yolo_engine.recognizers.yolo import YoloRecognizer, read_weights
from ocr_yolo_engine.service.app import create_app
from tests.conftest import build_context
from tests.fixtures.factory import make_scene_with_patch, scene_b64


def _read_json(path: str) -> Any:
    """真的打开、真的解析:替默认环境里没有的训练框架读「权重」。"""
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _spec(path: str | Path) -> ModelSpec:
    return ModelSpec(name="game_a", path=str(path), version="v1", classes={0: "boss"})


def test_missing_weights_name_the_model_and_the_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    with pytest.raises(EngineError) as caught:
        read_weights(_read_json, _spec("models_store/game_a-v1.pt"))

    error = caught.value
    assert error.code is ErrorCode.MODEL_LOAD_FAILED
    assert error.http_status == 500
    assert error.message == (
        "模型 game_a 的权重文件不存在:models_store/game_a-v1.pt(相对路径从服务的启动目录找起)"
    )
    assert error.details["model"] == "game_a"
    assert error.details["path"] == "models_store/game_a-v1.pt"
    assert error.details["reason"].startswith("FileNotFoundError:")
    assert isinstance(error.__cause__, FileNotFoundError), "原始异常要留着,日志里才有完整调用栈"


def test_missing_weights_with_an_absolute_path_need_no_hint_about_relative_paths(tmp_path):
    path = tmp_path / "nope.pt"

    with pytest.raises(EngineError) as caught:
        read_weights(_read_json, _spec(path))

    assert caught.value.message == f"模型 game_a 的权重文件不存在:{path}"


def test_unreadable_weights_say_why(tmp_path):
    path = tmp_path / "broken.pt"
    path.write_bytes(b"this is not a weights file")

    with pytest.raises(EngineError) as caught:
        read_weights(_read_json, _spec(path))

    error = caught.value
    assert error.code is ErrorCode.MODEL_LOAD_FAILED
    assert error.message == f"模型 game_a 的权重文件加载失败:{path}"
    assert error.details == {
        "model": "game_a",
        "path": str(path),
        "reason": "JSONDecodeError: Expecting value: line 1 column 1 (char 0)",
    }


def test_a_long_multi_line_reason_is_cut_to_its_first_line(tmp_path):
    """训练框架的报错往往是好几行的英文(后面跟着一串建议),只取第一行、限制长度。"""
    path = tmp_path / "weights.pt"
    path.write_text("{}", encoding="utf-8")

    def complains_at_length(_path: str) -> Any:
        raise TypeError("不是能加载的权重\n" + "建议:重新导出\n" * 200)

    with pytest.raises(EngineError) as caught:
        read_weights(complains_at_length, _spec(path))

    assert caught.value.details["reason"] == "TypeError: 不是能加载的权重"

    def one_very_long_line(_path: str) -> Any:
        raise TypeError("x" * 5000)

    with pytest.raises(EngineError) as caught:
        read_weights(one_very_long_line, _spec(path))

    assert len(caught.value.details["reason"]) <= 300


def test_readable_weights_are_returned_as_they_are(tmp_path):
    path = tmp_path / "weights.pt"
    path.write_text('{"layers": 3}', encoding="utf-8")

    assert read_weights(_read_json, _spec(path)) == {"layers": 3}


def test_errors_that_already_explain_themselves_pass_through(tmp_path):
    """读权重的过程里已经给出明确说法的错误(如缺依赖),原样往上传,不改写成「加载失败」。"""
    explained = EngineError(ErrorCode.DEPENDENCY_NOT_INSTALLED, "YOLO 依赖未安装")

    def needs_a_package(_path: str) -> Any:
        raise explained

    with pytest.raises(EngineError) as caught:
        read_weights(needs_a_package, _spec(tmp_path / "weights.pt"))

    assert caught.value is explained


# ---------------------------------------------------------------------------
# 经 HTTP:检测请求与「重新加载模型」都给同一个明确的答复
# ---------------------------------------------------------------------------


@pytest.fixture
def client(tmp_path) -> TestClient:
    """真实装配的服务,只把模型注册表换成「权重在临时目录里」的两条登记:
    gone 的文件不存在,broken 的文件内容不对。"""
    broken = tmp_path / "broken.pt"
    broken.write_bytes(b"this is not a weights file")
    registry = ModelRegistry(
        {
            "gone": ModelSpec(name="gone", path=str(tmp_path / "gone.pt"), version="v1"),
            "broken": ModelSpec(name="broken", path=str(broken), version="v1"),
        },
        loader_fn=lambda spec: read_weights(_read_json, spec),
        cache_size=2,
    )
    ctx = build_context()
    ctx.registry = registry
    ctx.recognizers["yolo"] = YoloRecognizer(registry=registry)
    return TestClient(create_app(ctx=ctx))


def _detect(client: TestClient, model: str):
    image = scene_b64(make_scene_with_patch(64, 64, (10, 10, 22, 22)))
    return client.post("/v1/detect", json={"image": {"base64": image}, "model": model})


def test_detect_with_missing_weights_answers_with_the_reason(client, tmp_path):
    response = _detect(client, "gone")

    assert response.status_code == 500
    body = response.json()
    assert body["error_code"] == "MODEL_LOAD_FAILED"
    assert body["message"] == f"模型 gone 的权重文件不存在:{tmp_path / 'gone.pt'}"
    assert body["details"]["model"] == "gone"
    assert body["request_id"] == response.headers["X-Request-ID"]


def test_detect_with_unreadable_weights_answers_with_the_reason(client, tmp_path):
    response = _detect(client, "broken")

    assert response.status_code == 500
    body = response.json()
    assert body["error_code"] == "MODEL_LOAD_FAILED"
    assert body["message"] == f"模型 broken 的权重文件加载失败:{tmp_path / 'broken.pt'}"
    assert body["details"]["reason"].startswith("JSONDecodeError:")


def test_reload_with_missing_weights_answers_the_same_way(client):
    response = client.post("/v1/models/gone/reload")

    assert response.status_code == 500
    assert response.json()["error_code"] == "MODEL_LOAD_FAILED"


def test_the_model_works_once_the_file_is_put_in_place_without_a_restart(client, tmp_path):
    """加载失败不会被记住:把文件放到位之后,下一次请求照常加载。"""
    assert client.post("/v1/models/gone/reload").status_code == 500

    (tmp_path / "gone.pt").write_text('{"layers": 3}', encoding="utf-8")

    reloaded = client.post("/v1/models/gone/reload")
    assert reloaded.status_code == 200, reloaded.text
    assert reloaded.json()["status"] == "reloaded"


def test_the_service_logs_the_failure_once_with_the_original_traceback(client, tmp_path, caplog):
    """答复里只有一句原因;完整的调用栈(连同训练框架抛的原始异常)在服务日志里记一次,
    运维凭 request_id 查。读权重的函数自己不记——命令行单图识别也用它,那里只该给一两行说明。"""
    with caplog.at_level(logging.ERROR, logger="ocr_yolo_engine"):
        response = _detect(client, "broken")

    assert response.status_code == 500
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert [r.name for r in errors] == ["ocr_yolo_engine.service.app"]
    assert errors[0].getMessage() == f"模型 broken 的权重文件加载失败:{tmp_path / 'broken.pt'}"
    assert errors[0].exc_info is not None
    caught = errors[0].exc_info[1]
    assert isinstance(caught, EngineError)
    assert type(caught.__cause__).__name__ == "JSONDecodeError", "原始异常要在调用栈里"


def test_mistakes_by_the_caller_are_not_logged_as_errors(client, caplog):
    """模型名写错之类是调用方的问题:不往错误日志里写,免得日志被刷屏。"""
    with caplog.at_level(logging.ERROR, logger="ocr_yolo_engine"):
        assert _detect(client, "no_such_model").status_code == 404

    assert [r for r in caplog.records if r.levelno >= logging.ERROR] == []
