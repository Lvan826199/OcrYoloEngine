"""启动时预加载(OYE_PRELOAD_OCR / OYE_PRELOAD_MODELS):开始接请求之前把指定的模型加载好。

默认是第一次用到时才加载:头一个文字识别请求要等引擎加载(全新的机器上还要先下载模型),
头一个检测请求要等读权重。预加载把这些挪到服务开端口之前。

替身说明:默认环境不装 paddleocr / ultralytics。文字识别用 tests/fixtures/standin_paddleocr
顶替第三方的引擎类;目标检测的「权重」由一个最小的模型对象顶替,只记下它收到了什么。被测的
预加载、识别器、模型注册表、配置项、命令行都是真实的。真实模型上的兜底见 tests/smoke/ 的
test_serve_preloads_real_models_before_listening。
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ocr_yolo_engine.models.registry import ModelRegistry, ModelSpec
from ocr_yolo_engine.preload import PreloadError, preload
from ocr_yolo_engine.recognizers.base import InferContext
from ocr_yolo_engine.recognizers.yolo import YoloRecognizer
from ocr_yolo_engine.recognizers.yolo_world import YoloWorldRecognizer
from ocr_yolo_engine.service.deps import AppContext
from ocr_yolo_engine.settings import Settings
from tests.conftest import build_context
from tests.fixtures import standin_paddleocr
from tests.fixtures.standin_paddleocr import DOWNLOAD_FAILURE
from tests.fixtures.standin_yolo_world import (
    ENCODER_DOWNLOAD_FAILURE,
    ENCODER_DOWNLOAD_REASON,
    YoloWorldStandIn,
)

_ROOT = Path(__file__).resolve().parents[2]


class _Weights:
    """顶替训练框架的模型对象:记下每次推理收到的图的形状、每次设置的提示词。"""

    def __init__(self, spec: ModelSpec) -> None:
        self.spec = spec
        self.images: list[tuple[int, ...]] = []
        self.prompts: list[list[str]] = []

    def predict(self, image: np.ndarray, conf: float, verbose: bool) -> list[Any]:
        self.images.append(image.shape)
        return []

    def set_classes(self, prompts: list[str]) -> None:
        self.prompts.append(list(prompts))


def _context(*specs: ModelSpec, **options: Any) -> tuple[AppContext, list[_Weights]]:
    """真实装配的服务上下文,模型注册表里登记 specs;返回它和「加载过的权重」清单。"""
    loaded: list[_Weights] = []

    def load(spec: ModelSpec) -> _Weights:
        loaded.append(_Weights(spec))
        return loaded[-1]

    settings = Settings(api_keys=[], **options)
    ctx = build_context(settings)
    registry = ModelRegistry(
        {spec.name: spec for spec in specs}, loader_fn=load, cache_size=settings.model_cache_size
    )
    ctx.registry = registry
    ctx.recognizers["yolo"] = YoloRecognizer(registry=registry)
    ctx.recognizers["yolo_world"] = YoloWorldRecognizer(registry=registry)
    return ctx, loaded


def _yolo(name: str) -> ModelSpec:
    return ModelSpec(name=name, path=f"{name}.pt", version="v1", classes={0: "boss"})


def _world(name: str, prompts: list[str]) -> ModelSpec:
    return ModelSpec(
        name=name, path=f"{name}.pt", version="v1", kind="yolo_world", default_classes=prompts
    )


# ---------------------------------------------------------------------------
# 配置项
# ---------------------------------------------------------------------------


def test_nothing_is_preloaded_by_default():
    settings = Settings()

    assert settings.preload_ocr is False
    assert settings.preload_models == []


def test_preload_options_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("OYE_PRELOAD_OCR", "true")
    monkeypatch.setenv("OYE_PRELOAD_MODELS", '["game_a", "world"]')

    settings = Settings()

    assert settings.preload_ocr is True
    assert settings.preload_models == ["game_a", "world"]


# ---------------------------------------------------------------------------
# 预加载做了什么
# ---------------------------------------------------------------------------


def test_nothing_configured_means_nothing_happens():
    ctx, loaded = _context(_yolo("game_a"))
    said: list[str] = []
    try:
        preload(ctx, said.append)
    finally:
        ctx.close()

    assert loaded == [] and said == []
    assert ctx.registry.loaded_names() == []


def test_listed_models_are_loaded_and_run_once_before_any_request():
    """点了名的模型:权重读进来,并且真的推理一次(第一次推理要做的准备也一并做掉)。
    之后的请求用的就是这一份,不再加载。"""
    ctx, loaded = _context(_yolo("game_a"), _yolo("game_b"), preload_models=["game_a"])
    said: list[str] = []
    try:
        preload(ctx, said.append)

        assert ctx.registry.loaded_names() == ["game_a"]
        assert [weights.spec.name for weights in loaded] == ["game_a"]
        assert len(loaded[0].images) == 1 and loaded[0].images[0][2] == 3  # 一张小的三通道图

        request = InferContext(conf_threshold=0.25, model="game_a")
        ctx.recognizers["yolo"].infer(np.zeros((32, 32, 3), dtype=np.uint8), request)
        assert len(loaded) == 1, "请求来了不该再加载一次"
    finally:
        ctx.close()

    assert len(said) == 2 and "game_a" in said[0] and "game_a" in said[1]
    assert "用时" in said[1]


def test_open_vocabulary_model_gets_its_default_prompts_set_ahead():
    """开放词汇模型第一次用时最慢的一步是加载文字编码器、设置提示词;有默认提示词的,
    预加载时就按默认提示词推理一次。"""
    ctx, loaded = _context(_world("world", ["person", "car"]), preload_models=["world"])
    try:
        preload(ctx, lambda _line: None)

        assert loaded[0].prompts == [["person", "car"]]
        assert len(loaded[0].images) == 1
        ctx.recognizers["yolo_world"].infer(
            np.zeros((32, 32, 3), dtype=np.uint8), InferContext(conf_threshold=0.25, model="world")
        )
        assert loaded[0].prompts == [["person", "car"]], "默认提示词已经设过,不该再设一遍"
    finally:
        ctx.close()


def test_open_vocabulary_model_without_default_prompts_is_tried_with_a_placeholder():
    """没登记默认提示词:真正的提示词要等请求给。文字编码器照样要提前加载(没下载过的话,
    提前下载),所以用一个占位提示词试推理一次;请求带着自己的提示词来时再换上。"""
    ctx, loaded = _context(_world("world", []), preload_models=["world"])
    try:
        preload(ctx, lambda _line: None)

        assert ctx.registry.loaded_names() == ["world"]
        assert len(loaded[0].prompts) == 1 and len(loaded[0].prompts[0]) == 1
        assert len(loaded[0].images) == 1

        request = InferContext(conf_threshold=0.25, model="world", classes=["kart", "tree"])
        ctx.recognizers["yolo_world"].infer(np.zeros((32, 32, 3), dtype=np.uint8), request)
        assert loaded[0].prompts[1:] == [["kart", "tree"]]
    finally:
        ctx.close()


def test_a_model_listed_twice_is_loaded_once():
    ctx, loaded = _context(_yolo("game_a"), preload_models=["game_a", "game_a"])
    try:
        preload(ctx, lambda _line: None)
    finally:
        ctx.close()

    assert len(loaded) == 1 and len(loaded[0].images) == 1


def test_a_model_that_is_not_registered_stops_the_preload_before_loading_anything():
    """名字先核对完再开始加载:写错一个名字,不用白等前面的模型加载。答复里列出登记了哪些。"""
    ctx, loaded = _context(_yolo("game_a"), preload_models=["game_a", "typo"])
    try:
        with pytest.raises(PreloadError, match="OYE_PRELOAD_MODELS 里的「typo」.*已登记:game_a"):
            preload(ctx, lambda _line: None)
    finally:
        ctx.close()

    assert loaded == []


def test_more_models_than_the_cache_holds_is_refused_before_loading_anything():
    """内存里最多留 OYE_MODEL_CACHE_SIZE 个模型:预加载的比它多,先加载的会被后加载的挤掉,
    等于白加载。直接说出来,而不是悄悄只留下最后几个。"""
    specs = [_yolo(name) for name in ("a", "b", "c")]
    ctx, loaded = _context(*specs, preload_models=["a", "b", "c"], model_cache_size=2)
    try:
        with pytest.raises(PreloadError, match="OYE_MODEL_CACHE_SIZE"):
            preload(ctx, lambda _line: None)
    finally:
        ctx.close()

    assert loaded == []


def test_text_recognition_engine_is_built_ahead(monkeypatch):
    engine = standin_paddleocr.install(monkeypatch)
    ctx, _ = _context(preload_ocr=True)
    said: list[str] = []
    try:
        preload(ctx, said.append)
        assert len(engine.built) == 1

        ctx.recognizers["ocr"].infer(
            np.zeros((32, 32, 3), dtype=np.uint8), InferContext(conf_threshold=0.25)
        )
        assert len(engine.built) == 1, "请求来了不该再建一次引擎"
    finally:
        ctx.close()

    assert len(said) == 2 and "文字识别" in said[0] and "用时" in said[1]


def test_an_engine_that_cannot_be_loaded_stops_the_preload_with_the_reason(monkeypatch):
    engine = standin_paddleocr.install(monkeypatch)
    engine.fail_at = "load"
    ctx, _ = _context(preload_ocr=True)
    try:
        with pytest.raises(PreloadError) as caught:
            preload(ctx, lambda _line: None)
    finally:
        ctx.close()

    message = str(caught.value)
    assert "文字识别" in message and "MODEL_LOAD_FAILED" in message
    assert DOWNLOAD_FAILURE in message  # 原因要在这一句里:启动时看到的只有它


def test_a_text_encoder_that_cannot_be_loaded_stops_the_preload_with_the_reason():
    """开放词汇模型的文字编码器加载不了(第一次用要联网下载约 350 MB,机器不能联网):
    预加载报出是哪个模型、什么原因。改之前这里抛出的是下载那一步的原始异常,
    `ocr-yolo serve` 因此打印几十行调用栈。"""

    class _CannotBuild(YoloWorldStandIn):
        def __init__(self) -> None:
            super().__init__()
            self.model.fail_build = ENCODER_DOWNLOAD_FAILURE

    settings = Settings(api_keys=[], preload_models=["world"])
    ctx = build_context(settings)
    registry = ModelRegistry(
        {"world": _world("world", ["boss"])}, loader_fn=lambda spec: _CannotBuild(), cache_size=1
    )
    ctx.registry = registry
    ctx.recognizers["yolo_world"] = YoloWorldRecognizer(registry=registry)
    said: list[str] = []
    try:
        with pytest.raises(PreloadError) as caught:
            preload(ctx, said.append)
    finally:
        ctx.close()

    lines = str(caught.value).splitlines()
    assert lines[0].startswith("模型 world 加载不了(MODEL_LOAD_FAILED):")
    assert "文字编码器" in lines[0]
    assert f"  原因:{ENCODER_DOWNLOAD_REASON}" in lines
    assert said == ["预加载模型 world……"]


# ---------------------------------------------------------------------------
# 命令行:预加载不成就不启动,只给一两行说明
# ---------------------------------------------------------------------------


def _serve(tmp_path: Path, **env: str) -> subprocess.CompletedProcess[str]:
    """真的运行 `ocr-yolo serve`。只用于「预加载不成、启动不了」的情形:它自己会退出。"""
    (tmp_path / "models.yaml").write_text(
        "models:\n  game_a:\n    path: game_a.pt\n", encoding="utf-8"
    )
    (tmp_path / "templates.yaml").write_text("templates: {}\n", encoding="utf-8")
    return subprocess.run(
        [sys.executable, "-m", "ocr_yolo_engine.cli", "serve", "--host", "127.0.0.1"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join([str(_ROOT / "src"), os.environ.get("PYTHONPATH", "")]),
            "PYTHONIOENCODING": "utf-8",
            "OYE_MODELS_CONFIG_PATH": str(tmp_path / "models.yaml"),
            "OYE_TEMPLATES_CONFIG_PATH": str(tmp_path / "templates.yaml"),
            "OYE_MANAGED_TEMPLATES_DIR": str(tmp_path / "managed"),
            **env,
        },
        cwd=tmp_path,
        timeout=180,
        stdin=subprocess.DEVNULL,
        check=False,
    )


def test_serve_does_not_start_when_a_preloaded_model_is_unknown(tmp_path):
    done = _serve(tmp_path, OYE_PRELOAD_MODELS='["typo"]')

    assert done.returncode == 2, done.stdout + done.stderr
    assert "预加载失败,无法启动:OYE_PRELOAD_MODELS 里的「typo」" in done.stderr
    assert "已登记:game_a" in done.stderr
    assert "Traceback" not in done.stderr
    assert "浏览器打开" not in done.stdout  # 没有启动成功的提示


@pytest.mark.skipif(
    importlib.util.find_spec("ultralytics") is not None,
    reason="装了 ultralytics 的环境里权重文件不存在是另一种报错,由冒烟用例覆盖",
)
def test_serve_does_not_start_when_a_preloaded_model_cannot_be_loaded(tmp_path):
    """默认环境没有训练框架:登记了的模型也加载不了,启动时就说出来,不等到第一个请求。"""
    done = _serve(tmp_path, OYE_PRELOAD_MODELS='["game_a"]')

    assert done.returncode == 2, done.stdout + done.stderr
    assert "预加载失败,无法启动:模型 game_a" in done.stderr
    assert "uv sync --extra yolo" in done.stderr
    assert "Traceback" not in done.stderr


@pytest.mark.skipif(
    importlib.util.find_spec("paddleocr") is not None,
    reason="装了 paddleocr 的环境里文字识别真的会加载,由冒烟用例覆盖",
)
def test_serve_does_not_start_when_text_recognition_is_not_installed(tmp_path):
    done = _serve(tmp_path, OYE_PRELOAD_OCR="true")

    assert done.returncode == 2, done.stdout + done.stderr
    assert "预加载失败,无法启动:文字识别" in done.stderr
    assert "uv sync --extra ocr" in done.stderr
    assert "Traceback" not in done.stderr
