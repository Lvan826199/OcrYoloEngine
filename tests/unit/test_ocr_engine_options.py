"""OcrRecognizer 如何构造 PaddleOCR 引擎:默认参数;配置推理线程数时的生效与回退;关掉它的调试输出。

替身说明:默认测试环境不装 paddleocr,这里用一个最小替身顶替**第三方的 PaddleOCR 类**,只为
观察「识别器用什么参数构造它、失败时怎么回退」;被测的识别器代码是真实的,自检用的图是真实
生成的。两种失败方式都是真实 paddle 上出现过的:macOS 的 paddlepaddle 2.6.2 构造时就报
AttributeError;Windows 的 paddlepaddle 3.3.1 到推理时才报 OneDNN 错误。真实 PaddleOCR 上的
端到端兜底见 tests/smoke/ 的 test_ocr_worker_threads_real。
"""

from __future__ import annotations

import logging
import sys
import types
from typing import Any

import numpy as np
import pytest

from ocr_yolo_engine.recognizers.ocr import OcrRecognizer
from ocr_yolo_engine.settings import Settings


class _PaddleOcrStandIn:
    """记录每次构造的参数与每次推理收到的图;可模拟线程数配置在构造时或推理时不可用。"""

    built: list[dict[str, Any]] = []
    seen: list[np.ndarray] = []
    fail_at: str | None = None

    def __init__(self, **kwargs: Any) -> None:
        type(self).built.append(kwargs)
        self._tuned = bool(kwargs.get("enable_mkldnn"))
        if self._tuned and type(self).fail_at == "build":
            raise AttributeError("'AnalysisConfig' object has no attribute 'set_mkldnn'")

    def ocr(self, image: np.ndarray, cls: bool = True) -> list[list[Any]]:
        type(self).seen.append(image)
        if self._tuned and type(self).fail_at == "infer":
            raise RuntimeError("OneDNN: Filter must be defined")
        return [[]]


@pytest.fixture
def paddleocr_stand_in(monkeypatch: pytest.MonkeyPatch) -> type[_PaddleOcrStandIn]:
    _PaddleOcrStandIn.built = []
    _PaddleOcrStandIn.seen = []
    _PaddleOcrStandIn.fail_at = None
    module = types.ModuleType("paddleocr")
    module.PaddleOCR = _PaddleOcrStandIn  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "paddleocr", module)
    return _PaddleOcrStandIn


_DEFAULT_OPTIONS = {"use_angle_cls": True, "lang": "ch", "use_gpu": False, "show_log": False}
_TUNED_OPTIONS = {**_DEFAULT_OPTIONS, "enable_mkldnn": True, "cpu_threads": 2}


def test_default_engine_options(paddleocr_stand_in):
    """不配线程数:中文模型 + 方向分类,不带线程数那组参数,也不做额外的自检推理。"""
    recognizer = OcrRecognizer(settings=Settings(device="cpu"))

    recognizer.warm_up()

    assert paddleocr_stand_in.built == [_DEFAULT_OPTIONS]
    assert paddleocr_stand_in.seen == []
    assert recognizer.cpu_threads_applied == 0


def test_cpu_threads_applied_after_self_check(paddleocr_stand_in):
    """配了线程数:带着线程数构造引擎,并用一张带文字的小图先推理一次,确认这套配置真的能用。"""
    recognizer = OcrRecognizer(settings=Settings(device="cpu"), cpu_threads=2)

    recognizer.warm_up()
    recognizer.warm_up()  # 重复预热不会再建引擎

    assert paddleocr_stand_in.built == [_TUNED_OPTIONS]
    assert recognizer.cpu_threads_applied == 2
    assert len(paddleocr_stand_in.seen) == 1
    probe = paddleocr_stand_in.seen[0]
    assert probe.dtype == np.uint8 and probe.ndim == 3 and probe.shape[2] == 3
    dark_pixels = int((probe < 128).sum())
    assert dark_pixels > 500, "自检图上应有文字笔画,否则识别模型不会被跑到"


@pytest.mark.parametrize("fail_at", ["build", "infer"])
def test_cpu_threads_fall_back_when_unsupported(paddleocr_stand_in, caplog, fail_at):
    """当前 paddle 构建不支持这套配置(构造时报错,或到推理时才报错):回退到默认参数并告警,
    而不是让 OCR 整个不可用。"""
    paddleocr_stand_in.fail_at = fail_at
    recognizer = OcrRecognizer(settings=Settings(device="cpu"), cpu_threads=2)

    with caplog.at_level(logging.WARNING, logger="ocr_yolo_engine.recognizers.ocr"):
        recognizer.warm_up()

    assert paddleocr_stand_in.built == [_TUNED_OPTIONS, _DEFAULT_OPTIONS]
    assert recognizer.cpu_threads_applied == 0
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "线程数" in warnings[0] and "默认" in warnings[0]


def test_cpu_threads_ignored_on_gpu(paddleocr_stand_in):
    """GPU 推理不用 CPU 线程数:配置被忽略,构造参数与不配时相同。"""
    recognizer = OcrRecognizer(settings=Settings(device="cuda"), cpu_threads=2)

    recognizer.warm_up()

    assert paddleocr_stand_in.built == [{**_DEFAULT_OPTIONS, "use_gpu": True}]
    assert paddleocr_stand_in.seen == []
    assert recognizer.cpu_threads_applied == 0


@pytest.mark.parametrize("cpu_threads, fail_at", [(0, None), (2, None), (2, "build"), (2, "infer")])
def test_paddleocr_debug_output_is_always_off(paddleocr_stand_in, cpu_threads, fail_at):
    """PaddleOCR 默认把调试信息打到标准输出(加载时一行参数、每次识别三行耗时):服务每处理一个
    文字识别请求,日志里就多三行不是 JSON 的内容。不管走哪条构造路径(默认、带线程数、回退),
    都把它关掉。真实 PaddleOCR 上的兜底见 tests/smoke/ 的
    test_service_logs_survive_real_ocr_load。"""
    paddleocr_stand_in.fail_at = fail_at
    recognizer = OcrRecognizer(settings=Settings(device="cpu"), cpu_threads=cpu_threads)

    recognizer.warm_up()

    assert paddleocr_stand_in.built, "应当构造过引擎"
    assert [options.get("show_log") for options in paddleocr_stand_in.built] == [False] * len(
        paddleocr_stand_in.built
    )
