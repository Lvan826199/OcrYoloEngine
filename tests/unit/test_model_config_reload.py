"""服务运行中换模型配置时,正在处理的请求不能张冠李戴。

场景:自己训练的模型登记了新版本(类别表可能也变了),服务重新读取配置的那一刻,
旧版本的请求还在处理。它要么整个按旧版本算(旧权重 + 旧类别表 + 报告旧版本号),
要么整个按新版本算,不能混着来。

替身说明:默认测试环境不装 torch / ultralytics,这里用一个最小的对象顶替**第三方模型对象**
(只有 predict,返回一条固定检出),好让「模型加载」「模型推理」停在指定的时刻;
被测的注册表、识别器、管线、执行器都是真实的。真实权重从训练到登记、重新读取配置、
再到检出的整条链路,由 tests/smoke/ 的真实训练用例兜底。
"""

from __future__ import annotations

import threading
from typing import Any

import numpy as np

from ocr_yolo_engine.concurrency.executor import InferenceExecutor
from ocr_yolo_engine.models.registry import ModelRegistry, ModelSpec
from ocr_yolo_engine.pipeline_runner import run_recognition
from ocr_yolo_engine.recognizers.base import InferContext
from ocr_yolo_engine.recognizers.yolo import YoloRecognizer
from ocr_yolo_engine.recognizers.yolo_world import YoloWorldRecognizer
from ocr_yolo_engine.schemas import ImageInput, RecognizeRequest, RecognizeResponse
from ocr_yolo_engine.service.deps import AppContext
from ocr_yolo_engine.settings import Settings
from tests.conftest import build_template_store
from tests.fixtures.factory import make_scene_with_patch, scene_b64

V1 = ModelSpec(name="game", path="game-v1.pt", version="v1", classes={0: "boss"})
V2 = ModelSpec(name="game", path="game-v2.pt", version="v2", classes={0: "coin", 1: "boss"})


class _Host:
    def __init__(self, values: list) -> None:
        self._values = values

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self._values, dtype=dtype)

    def __len__(self) -> int:
        return len(self._values)


class _Boxes:
    xyxy = _Host([[10.0, 20.0, 60.0, 80.0]])
    conf = _Host([0.9])
    cls = _Host([0.0])  # 类别索引 0:在 v1 里叫 boss,在 v2 里叫 coin

    def cpu(self) -> _Boxes:
        return self

    def numpy(self) -> _Boxes:
        return self


class _Result:
    boxes = _Boxes()


class _Model:
    """顶替 ultralytics 的模型对象:predict 返回一条类别索引为 0 的检出,可以让它停在半路。"""

    def __init__(self, spec: ModelSpec, hold: threading.Event | None = None) -> None:
        self.spec = spec
        self.entered = threading.Event()
        self._hold = hold

    def predict(self, image: Any, conf: float, verbose: bool) -> list[_Result]:
        self.entered.set()
        if self._hold is not None:
            assert self._hold.wait(10)
        return [_Result()]


def test_labels_come_from_the_class_table_of_the_weights_actually_used():
    """权重加载到一半时配置换成了新版本:检出的类别名必须出自旧版本自己的类别表。"""
    entered, release = threading.Event(), threading.Event()

    def loader(spec: ModelSpec) -> _Model:
        if spec.version == "v1":
            entered.set()
            assert release.wait(10)
        return _Model(spec)

    registry = ModelRegistry({"game": V1}, loader_fn=loader, cache_size=1)
    recognizer = YoloRecognizer(registry=registry)
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    found: list[list[str | None]] = []
    thread = threading.Thread(
        target=lambda: found.append(
            [
                d.label
                for d in recognizer.infer(image, InferContext(conf_threshold=0.25, model="game"))
            ]
        )
    )
    thread.start()
    assert entered.wait(10)

    registry.replace_specs({"game": V2})
    release.set()
    thread.join(10)

    assert found == [["boss"]], "旧权重的类别 0 是 boss;配上新类别表就成了 coin"
    after = recognizer.infer(image, InferContext(conf_threshold=0.25, model="game"))
    assert [d.label for d in after] == ["coin"]  # 之后的请求整个按新版本算


def _context(registry: ModelRegistry) -> AppContext:
    settings = Settings(api_keys=[], allowed_path_roots=[])
    return AppContext(
        settings=settings,
        registry=registry,
        template_store=build_template_store(),
        executor=InferenceExecutor(max_workers=2, max_queue=8, timeout_s=20),
        recognizers={"yolo": YoloRecognizer(registry=registry)},
    )


def _request() -> RecognizeRequest:
    scene = make_scene_with_patch(200, 150, (30, 40, 12, 12))
    return RecognizeRequest(
        image=ImageInput(base64=scene_b64(scene)), methods=["yolo"], model="game"
    )


def _run_while_config_changes(new_specs: dict[str, ModelSpec]) -> RecognizeResponse:
    """发一个请求,等它进入推理之后换配置,再放它算完;返回这个请求的响应。"""
    release = threading.Event()
    models: list[_Model] = []

    def loader(spec: ModelSpec) -> _Model:
        models.append(_Model(spec, hold=release if spec.version == "v1" else None))
        return models[-1]

    registry = ModelRegistry({"game": V1}, loader_fn=loader, cache_size=1)
    ctx = _context(registry)
    responses: list[RecognizeResponse] = []
    errors: list[BaseException] = []

    def call() -> None:
        try:
            responses.append(run_recognition(ctx, _request()))
        except BaseException as exc:  # noqa: BLE001 - 交回主线程断言
            errors.append(exc)

    thread = threading.Thread(target=call)
    thread.start()
    try:
        assert _wait_for(lambda: bool(models) and models[0].entered.is_set())
        registry.replace_specs(new_specs)
    finally:
        release.set()
        thread.join(20)
        ctx.close()
    assert errors == [], f"换配置不该让已经在处理的请求失败:{errors}"
    return responses[0]


def _wait_for(condition, timeout_s: float = 10.0) -> bool:
    done = threading.Event()
    deadline = threading.Timer(timeout_s, done.set)
    deadline.start()
    try:
        while not done.is_set():
            if condition():
                return True
            done.wait(0.01)
        return False
    finally:
        deadline.cancel()


def test_request_in_flight_reports_the_version_it_actually_used():
    response = _run_while_config_changes({"game": V2})

    result = response.method_results["yolo"]
    assert result.model_version == "v1", "这个请求用的是 v1 的权重,不能报成 v2"
    assert [d.label for d in result.detections] == ["boss"]


def test_request_in_flight_still_completes_when_its_model_is_removed():
    response = _run_while_config_changes({})

    result = response.method_results["yolo"]
    assert result.model_version == "v1"
    assert [d.label for d in result.detections] == ["boss"]


class _ChangesJustBeforeTheModelIsTaken(ModelRegistry):
    """请求取模型的前一刻,配置被换掉(只换一次)。真实服务里这是另一个线程在这一瞬间
    重新读取了配置;这里把它固定在这个时刻,好让这段只有几行代码宽的时序每次都出现。"""

    def __init__(self, *args: Any, new_specs: dict[str, ModelSpec], **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._new_specs: dict[str, ModelSpec] | None = new_specs

    def resolve(self, name: str) -> tuple[Any, ModelSpec]:
        if self._new_specs is not None:
            new_specs, self._new_specs = self._new_specs, None
            self.replace_specs(new_specs)
        return super().resolve(name)


def test_version_and_labels_agree_when_config_changes_just_before_the_model_is_taken():
    """请求已经开始处理、还没取到模型时配置换成了新版本:这个请求整个按新版本算——
    类别名出自新的类别表,报告的版本号也必须是新的,不能一半旧一半新。"""
    registry = _ChangesJustBeforeTheModelIsTaken(
        {"game": V1}, loader_fn=_Model, cache_size=1, new_specs={"game": V2}
    )
    ctx = _context(registry)
    try:
        response = run_recognition(ctx, _request())
    finally:
        ctx.close()

    result = response.method_results["yolo"]
    assert [d.label for d in result.detections] == ["coin"]  # 类别 0 在 v2 里叫 coin
    assert result.model_version == "v2", "类别名出自 v2 的类别表,版本号却报成了 v1"


WORLD_V1 = ModelSpec(
    name="world", path="world-v1.pt", version="v1", kind="yolo_world", default_classes=["boss"]
)
WORLD_V2 = ModelSpec(
    name="world", path="world-v2.pt", version="v2", kind="yolo_world", default_classes=["coin"]
)


class _WorldModel(_Model):
    """顶替 ultralytics 的开放词汇模型对象:多一个 set_classes,记下最后一次设的提示词。"""

    def set_classes(self, prompts: list[str]) -> None:
        self.prompts = list(prompts)


def test_open_vocabulary_request_uses_prompts_and_version_from_the_same_config():
    """开放词汇模型的默认提示词也在配置里:取模型的前一刻配置换了,提示词与版本号同样要配套。"""
    registry = _ChangesJustBeforeTheModelIsTaken(
        {"world": WORLD_V1}, loader_fn=_WorldModel, cache_size=1, new_specs={"world": WORLD_V2}
    )
    ctx = _context(registry)
    ctx.recognizers["yolo_world"] = YoloWorldRecognizer(registry=registry)
    scene = make_scene_with_patch(200, 150, (30, 40, 12, 12))
    request = RecognizeRequest(
        image=ImageInput(base64=scene_b64(scene)), methods=["yolo_world"], model="world"
    )
    try:
        response = run_recognition(ctx, request)
    finally:
        ctx.close()

    result = response.method_results["yolo_world"]
    assert [d.label for d in result.detections] == ["coin"]  # v2 的默认提示词
    assert result.model_version == "v2"
