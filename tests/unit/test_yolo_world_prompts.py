"""开放词汇识别器怎么把提示词设到模型上:文字编码器加载一次,留着复用。

ultralytics 8.4.251 的 `YOLOWorld.set_classes` 每次都从磁盘重新加载文字编码器(约 350 MB 的 CLIP):
真实模型上实测每换一组提示词 3.1 秒。项目此前锁定的 8.4.60 是加载一次、留在模型里,0.25 秒。
识别器因此直接调内层模型的 `set_classes(…, cache_clip_model=True)`,编码器由它自己留着。

替身说明:默认环境不装 ultralytics。这里的替身照着 8.4.251 的两层结构写(外层 YOLOWorld、内层
WorldModel),只模仿与本题有关的三件事——都是在真实模型上逐条试出来的:
- 内层没被要求留着编码器时,每次都新建一个;
- 换了提示词必须重建 predictor 才生效(它用的是重建那一刻拷贝的模型;只改提示词不重建,
  检出的还是上一组提示词的结果);
- 重建 predictor 时编码器要是还挂在内层模型上,会被一起拷贝(实测每次多 0.25 秒)。
被测的识别器是真实的。真实模型上的兜底(编码器只建一次、检出与公开接口逐项一致)见 tests/smoke/
的 test_yolo_world_prompt_switch_reuses_the_text_encoder_real。
"""

from __future__ import annotations

import gc
import weakref
from typing import Any

import numpy as np

from ocr_yolo_engine.models.registry import ModelRegistry, ModelSpec
from ocr_yolo_engine.recognizers.base import InferContext
from ocr_yolo_engine.recognizers.yolo_world import YoloWorldRecognizer

_IMAGE = np.zeros((32, 32, 3), dtype=np.uint8)


class _TextEncoder:
    """顶替文字编码器(真实的是约 350 MB 的 CLIP,从磁盘加载一次约 2.9 秒)。"""


class _WorldModel:
    """顶替内层的 WorldModel。"""

    def __init__(self) -> None:
        self.encoders_built = 0
        self.live: weakref.WeakSet[_TextEncoder] = weakref.WeakSet()  # 还没被释放的编码器
        self.prompts: list[str] = []
        self.names: list[str] = []

    def set_classes(self, text: list[str], batch: int = 80, cache_clip_model: bool = False) -> None:
        if cache_clip_model:
            if getattr(self, "clip_model", None) is None:
                self.clip_model = self._build()
        else:
            self._build()  # 用完就丢
        self.prompts = list(text)

    def _build(self) -> _TextEncoder:
        self.encoders_built += 1
        encoder = _TextEncoder()
        self.live.add(encoder)
        return encoder


class _YoloWorld:
    """顶替外层的 YOLOWorld:公开的 set_classes 不让内层留编码器,设完重置 predictor。"""

    def __init__(self) -> None:
        self.model: Any = _WorldModel()
        self.predictor: dict[str, Any] | None = None
        # 每次推理记一条:(实际生效的提示词, 这次重建 predictor 时内层模型上是否挂着编码器)
        self.predicted: list[tuple[list[str], bool]] = []
        self.public_calls = 0

    def set_classes(self, classes: list[str]) -> None:
        self.public_calls += 1
        self.model.set_classes(classes)
        self.model.names = list(classes)
        self.predictor = None

    def predict(self, image: np.ndarray, conf: float, verbose: bool) -> list[Any]:
        copied_encoder = False
        if self.predictor is None:
            copied_encoder = getattr(self.model, "clip_model", None) is not None
            self.predictor = {"prompts": list(self.model.prompts)}
        self.predicted.append((self.predictor["prompts"], copied_encoder))
        return []


def _setup(
    default_classes: tuple[str, ...] = (), model_type: type = _YoloWorld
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


class _YoloWorldWithOtherInner(_YoloWorld):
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
