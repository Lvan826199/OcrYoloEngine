"""开放词汇识别器怎么把提示词设到模型上:文字编码器加载一次,留着复用;加载不了时说清楚。

ultralytics 8.4.251 的 `YOLOWorld.set_classes` 每次都从磁盘重新加载文字编码器(约 350 MB 的 CLIP):
真实模型上实测每换一组提示词 3.1 秒。项目此前锁定的 8.4.60 是加载一次、留在模型里,0.25 秒。
识别器因此直接调内层模型的 `set_classes(…, cache_clip_model=True)`,编码器由它自己留着。

替身说明:默认环境不装 ultralytics,模型对象用 tests/fixtures/standin_yolo_world 顶替(照 8.4.251 的
两层结构写,模仿了哪几件事见那个文件)。被测的识别器与模型注册表是真实的。真实模型上的兜底见
tests/smoke/ 的 test_yolo_world_prompt_switch_reuses_the_text_encoder_real 与
test_yolo_world_text_encoder_that_cannot_be_loaded_real。
"""

from __future__ import annotations

import gc
from typing import Any

import numpy as np
import pytest

from ocr_yolo_engine.errors import EngineError, ErrorCode
from ocr_yolo_engine.models.registry import ModelRegistry, ModelSpec
from ocr_yolo_engine.recognizers.base import InferContext
from ocr_yolo_engine.recognizers.yolo_world import YoloWorldRecognizer
from tests.fixtures.standin_yolo_world import (
    ENCODER_DOWNLOAD_FAILURE,
    ENCODER_DOWNLOAD_REASON,
    WorldModelStandIn,
    YoloWorldStandIn,
)

_IMAGE = np.zeros((32, 32, 3), dtype=np.uint8)


def _setup(
    default_classes: tuple[str, ...] = (), model_type: type = YoloWorldStandIn
) -> tuple[ModelRegistry, YoloWorldRecognizer, list[Any]]:
    """真实的注册表与识别器,登记一个开放词汇模型 world;返回它们和「加载出来的模型对象」清单。"""
    loaded: list[Any] = []

    def load(spec: ModelSpec) -> Any:
        loaded.append(model_type())
        return loaded[-1]

    spec = ModelSpec(
        name="world",
        path="w.pt",
        version="v1",
        kind="yolo_world",
        default_classes=list(default_classes),
    )
    registry = ModelRegistry({"world": spec}, loader_fn=load, cache_size=1)
    return registry, YoloWorldRecognizer(registry=registry), loaded


def _ask(recognizer: YoloWorldRecognizer, *prompts: str) -> None:
    recognizer.infer(
        _IMAGE, InferContext(conf_threshold=0.25, model="world", classes=list(prompts))
    )


def test_changing_prompts_builds_the_text_encoder_once():
    """请求带着各自的提示词来回换:文字编码器只建一次。改之前这里是换几次建几次。"""
    _, recognizer, loaded = _setup()

    for prompts in (["kart"], ["person", "car"], ["tree"], ["kart"]):
        _ask(recognizer, *prompts)

    assert loaded[0].model.encoders_built == 1
    assert len(loaded[0].model.live) == 1  # 那一个留着,下次换提示词接着用


def test_every_inference_uses_the_prompts_of_its_own_request():
    """换了提示词就重建 predictor:每次推理生效的都是这次请求的提示词,类别名也跟着换。"""
    _, recognizer, loaded = _setup()
    asked = [["kart"], ["person", "car"], ["tree"], ["kart"]]

    for prompts in asked:
        _ask(recognizer, *prompts)

    assert [used for used, _ in loaded[0].predicted] == asked
    assert loaded[0].model.names == ["kart"]


def test_the_encoder_is_not_on_the_model_when_the_predictor_is_rebuilt():
    """编码器留在模型外面:重建 predictor 时内层模型上没有它,不会被一起拷贝。"""
    _, recognizer, loaded = _setup()

    for prompts in (["kart"], ["person", "car"], ["tree"]):
        _ask(recognizer, *prompts)

    assert [copied for _, copied in loaded[0].predicted] == [False, False, False]


def test_default_prompts_and_request_prompts_share_the_encoder():
    _, recognizer, loaded = _setup(default_classes=("boss", "coin"))

    _ask(recognizer)  # 请求没带提示词:用登记的默认提示词
    _ask(recognizer, "kart")
    _ask(recognizer)

    assert [used for used, _ in loaded[0].predicted] == [
        ["boss", "coin"],
        ["kart"],
        ["boss", "coin"],
    ]
    assert loaded[0].model.encoders_built == 1


def test_the_same_prompts_again_do_not_touch_the_model():
    _, recognizer, loaded = _setup()

    _ask(recognizer, "kart", "tree")
    rebuilt_for = loaded[0].predictor
    _ask(recognizer, "kart", "tree")

    assert loaded[0].predictor is rebuilt_for  # predictor 没有被重置
    assert loaded[0].model.encoders_built == 1


def test_the_encoder_goes_away_together_with_the_model():
    """编码器跟着模型实例走:模型被卸载(或被挤出内存),它占的那几百 MB 也一起释放,
    不会留在识别器里。"""
    registry, recognizer, loaded = _setup()
    _ask(recognizer, "kart")
    live = loaded[0].model.live
    assert len(live) == 1

    registry.unload("world")
    loaded.clear()
    gc.collect()

    assert len(live) == 0


class _InnerWithoutTheSwitch:
    """内层接口对不上的模型对象(将来的版本可能改):set_classes 没有「留着编码器」这个开关。"""

    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.names: list[str] = []

    def set_classes(self, text: list[str]) -> None:
        self.prompts = list(text)


class _YoloWorldWithOtherInner(YoloWorldStandIn):
    def __init__(self) -> None:
        super().__init__()
        self.model = _InnerWithoutTheSwitch()


def test_an_inner_model_without_the_switch_falls_back_to_the_public_call():
    """内层接口对不上时退回 ultralytics 公开的 set_classes:慢,但结果一样。"""
    _, recognizer, loaded = _setup(model_type=_YoloWorldWithOtherInner)

    for prompts in (["kart"], ["tree"]):
        _ask(recognizer, *prompts)

    assert loaded[0].public_calls == 2
    assert [used for used, _ in loaded[0].predicted] == [["kart"], ["tree"]]


# ---------------------------------------------------------------------------
# 文字编码器加载不了
# ---------------------------------------------------------------------------


def test_an_encoder_that_cannot_be_built_is_reported_as_model_load_failed():
    """编码器建不出来(最常见:第一次用要联网下载,而机器不能联网):说清楚是什么、为什么。
    改之前调用方收到的是一个含糊的 INTERNAL「服务内部错误」。"""
    registry, recognizer, loaded = _setup()
    model = registry.get("world")  # 先让注册表把模型对象加载出来,好在它上面布置故障
    model.model.fail_build = ENCODER_DOWNLOAD_FAILURE

    with pytest.raises(EngineError) as caught:
        _ask(recognizer, "kart")

    assert caught.value.code is ErrorCode.MODEL_LOAD_FAILED
    assert "文字编码器" in caught.value.message
    assert caught.value.details["method"] == "yolo_world"
    assert caught.value.details["reason"] == ENCODER_DOWNLOAD_REASON
    assert caught.value.__cause__ is ENCODER_DOWNLOAD_FAILURE  # 原始异常留着,日志里有完整的调用栈
    assert loaded == [model]  # 权重没有因此重新读


def test_building_the_encoder_is_tried_again_once_the_cause_is_gone():
    """失败不记住:原因消除之后(文件拷过来了、网络通了),下一个请求照常加载,不用重启。"""
    registry, recognizer, _ = _setup()
    model = registry.get("world")
    model.model.fail_build = ENCODER_DOWNLOAD_FAILURE
    with pytest.raises(EngineError):
        _ask(recognizer, "kart")

    model.model.fail_build = None
    _ask(recognizer, "kart")

    assert [used for used, _ in model.predicted] == [["kart"]]
    assert model.model.encoders_built == 1


class _WorldModelThatFailsOnOnePrompt(WorldModelStandIn):
    """编码器建得出来,但处理某个提示词时出错。"""

    def set_classes(self, text: list[str], batch: int = 80, cache_clip_model: bool = False) -> None:
        super().set_classes(text, batch, cache_clip_model)
        if "boom" in text:
            raise RuntimeError("处理提示词时出错")


class _YoloWorldThatFailsOnOnePrompt(YoloWorldStandIn):
    def __init__(self) -> None:
        super().__init__()
        self.model = _WorldModelThatFailsOnOnePrompt()


def test_a_failure_after_the_encoder_is_built_is_not_called_a_load_failure():
    """编码器已经在了、是别的地方出错:原样抛出,不说成「模型加载失败」;编码器照样留着。"""
    _, recognizer, loaded = _setup(model_type=_YoloWorldThatFailsOnOnePrompt)

    with pytest.raises(RuntimeError, match="处理提示词时出错"):
        _ask(recognizer, "boom")
    _ask(recognizer, "kart")

    assert loaded[0].model.encoders_built == 1
    assert [used for used, _ in loaded[0].predicted] == [["kart"]]
