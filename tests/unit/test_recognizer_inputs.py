"""OCR / YOLO 识别器与第三方库之间的「输入通道 + 输出取数」边界测试。

管线内部以 RGB 流转,而 ultralytics 与 PaddleOCR 对 ndarray 输入都按 OpenCV 的 BGR 口径
处理(它们自己读文件时得到的就是 BGR)。识别器必须在边界上转回 BGR,否则模型看到的是
红蓝对调的图。

替身说明:默认测试环境不装 torch / ultralytics / paddleocr,这里用最小替身顶替**第三方模型
对象**,只为观察「识别器递给模型的数组」与「识别器如何从结果里取数」;被测的识别器代码是
真实的,输入是真实游戏截图。真实模型的端到端兜底见 tests/smoke/ 的
test_yolo_pipeline_matches_native_file_prediction 与
test_ocr_pipeline_matches_native_file_prediction。
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ocr_yolo_engine.models.registry import ModelSpec
from ocr_yolo_engine.recognizers.base import InferContext
from ocr_yolo_engine.recognizers.ocr import OcrRecognizer
from ocr_yolo_engine.recognizers.yolo import YoloRecognizer
from ocr_yolo_engine.recognizers.yolo_world import YoloWorldRecognizer

_FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


def _real_scene() -> tuple[np.ndarray, np.ndarray]:
    """真实游戏截图的 (BGR, RGB);该图红蓝通道差异明显,通道喂反一定看得出来。"""
    bgr = cv2.imread(str(_FIXTURES / "game_race.jpg"), cv2.IMREAD_COLOR)
    assert bgr is not None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    assert not np.array_equal(bgr, rgb)
    return bgr, rgb


class _DeviceTensor:
    """模拟「还在显存里的张量」:直接转 numpy 会报错(torch 对 CUDA 张量即如此),
    必须先 .cpu() 搬回主机内存。"""

    def __init__(self, values: list, on_host: bool = False) -> None:
        self._values = values
        self._on_host = on_host

    def __array__(self, dtype=None, copy=None):
        if not self._on_host:
            raise TypeError("can't convert cuda:0 device type tensor to numpy")
        return np.asarray(self._values, dtype=dtype)

    def __len__(self) -> int:
        return len(self._values)


class _Boxes:
    def __init__(self, xyxy: list, conf: list, cls: list, on_host: bool = False) -> None:
        self._raw = (xyxy, conf, cls)
        self.xyxy = _DeviceTensor(xyxy, on_host)
        self.conf = _DeviceTensor(conf, on_host)
        self.cls = _DeviceTensor(cls, on_host)

    def cpu(self) -> _Boxes:
        return _Boxes(*self._raw, on_host=True)

    def numpy(self) -> _Boxes:
        return self


class _Result:
    def __init__(self, boxes: _Boxes) -> None:
        self.boxes = boxes


class _CapturingModel:
    """记录 predict 收到的图,返回一条固定检出(框数据放在「显存」里)。"""

    def __init__(self) -> None:
        self.seen: list[np.ndarray] = []
        self.prompts: list[list[str]] = []

    def set_classes(self, prompts: list[str]) -> None:
        self.prompts.append(list(prompts))

    def predict(self, image, conf, verbose):
        self.seen.append(image)
        return [_Result(_Boxes([[10.0, 20.0, 110.0, 220.0]], [0.75], [1.0]))]


class _Registry:
    def __init__(self, model: _CapturingModel, spec: ModelSpec) -> None:
        self._model = model
        self._spec = spec

    def get(self, name: str) -> _CapturingModel:
        return self._model

    def spec(self, name: str) -> ModelSpec:
        return self._spec


def test_yolo_feeds_bgr_and_reads_boxes_from_device():
    bgr, rgb = _real_scene()
    model = _CapturingModel()
    spec = ModelSpec(name="m", path="m.pt", version="v1", classes={1: "kart"})
    out = YoloRecognizer(registry=_Registry(model, spec)).infer(
        rgb, InferContext(conf_threshold=0.25, model="m")
    )
    assert len(model.seen) == 1
    assert np.array_equal(model.seen[0], bgr), "递给 ultralytics 的必须是 BGR(与它自己读文件一致)"
    assert model.seen[0].flags.c_contiguous
    assert [(d.source, d.label, d.confidence, d.bbox) for d in out] == [
        ("yolo", "kart", 0.75, [10.0, 20.0, 110.0, 220.0])
    ]


def test_yolo_world_feeds_bgr_and_reads_boxes_from_device():
    bgr, rgb = _real_scene()
    model = _CapturingModel()
    spec = ModelSpec(name="w", path="w.pt", version="v2", kind="yolo_world")
    out = YoloWorldRecognizer(registry=_Registry(model, spec)).infer(
        rgb, InferContext(conf_threshold=0.25, model="w", classes=["coin", "kart"])
    )
    assert model.prompts == [["coin", "kart"]]
    assert np.array_equal(model.seen[0], bgr)
    assert [(d.source, d.label, d.confidence, d.bbox) for d in out] == [
        ("yolo_world", "kart", 0.75, [10.0, 20.0, 110.0, 220.0])
    ]


def test_yolo_accepts_non_contiguous_roi_view():
    """ROI 之类的非连续视图也要能正确转成连续的 BGR 数组。"""
    bgr, rgb = _real_scene()
    model = _CapturingModel()
    spec = ModelSpec(name="m", path="m.pt", version="v1", classes={})
    view = rgb[100:300, 200:500]
    assert not view.flags.c_contiguous
    YoloRecognizer(registry=_Registry(model, spec)).infer(
        view, InferContext(conf_threshold=0.25, model="m")
    )
    assert np.array_equal(model.seen[0], bgr[100:300, 200:500])
    assert model.seen[0].flags.c_contiguous


class _CapturingOcrEngine:
    def __init__(self) -> None:
        self.seen: list[np.ndarray] = []

    def ocr(self, image, cls):
        self.seen.append(image)
        box = [[5.0, 6.0], [105.0, 6.0], [105.0, 36.0], [5.0, 36.0]]
        return [[[box, ("00:01.53", 0.99)], [box, ("低分", 0.10)]]]


def test_ocr_feeds_bgr():
    bgr, rgb = _real_scene()
    engine = _CapturingOcrEngine()
    out = OcrRecognizer(engine=engine).infer(rgb, InferContext(conf_threshold=0.5))
    assert len(engine.seen) == 1
    assert np.array_equal(engine.seen[0], bgr), "递给 PaddleOCR 的必须是 BGR(与它自己读文件一致)"
    assert [(d.source, d.text, d.confidence, d.bbox) for d in out] == [
        ("ocr", "00:01.53", 0.99, [5.0, 6.0, 105.0, 36.0])
    ]
