"""服务依赖装配测试。"""

from __future__ import annotations

import numpy as np
import pytest

from ocr_yolo_engine.errors import EngineError, ErrorCode
from ocr_yolo_engine.recognizers.base import InferContext
from ocr_yolo_engine.recognizers.isolated import ProcessIsolatedRecognizer
from ocr_yolo_engine.recognizers.ocr import OcrRecognizer
from ocr_yolo_engine.recognizers.template import TemplateRecognizer, default_parallelism
from ocr_yolo_engine.service import deps
from ocr_yolo_engine.settings import Settings


def test_build_context_preloads_torch_runtime(monkeypatch):
    calls: list[str] = []

    def fake_preload(package: str, subdir: str = "lib") -> bool:
        calls.append(f"{package}:{subdir}")
        return True

    monkeypatch.setattr(deps, "preload_package_if_available", fake_preload)

    ctx = deps.build_context(Settings())
    ctx.executor.shutdown()

    assert calls == ["torch:lib"]


def test_build_context_wires_template_workers():
    """OYE_TEMPLATE_WORKERS 接到模板识别器:0 = 自动(按核数),正数 = 显式并行度。"""
    for configured, expected in ((0, default_parallelism()), (1, 1), (3, 3)):
        ctx = deps.build_context(Settings(template_workers=configured))
        ctx.executor.shutdown()
        recognizer = ctx.recognizers["template"]
        assert isinstance(recognizer, TemplateRecognizer)
        assert recognizer.max_parallel == expected


def test_build_context_wires_ocr_workers():
    """OYE_OCR_WORKERS:0(默认)= OCR 在服务进程内推理;N = 放进 N 个独立工作进程。"""
    assert Settings().ocr_workers == 0

    in_process = deps.build_context(Settings())
    in_process.close()
    assert isinstance(in_process.recognizers["ocr"], OcrRecognizer)
    assert in_process.recognizers["ocr"].max_concurrency is None

    isolated = deps.build_context(Settings(ocr_workers=3, request_timeout_s=12))
    recognizer = isolated.recognizers["ocr"]
    try:
        assert isinstance(recognizer, ProcessIsolatedRecognizer)
        # 执行器按工作进程数发放并发名额,而不是把 OCR 串行成一个。
        assert recognizer.max_concurrency == 3
        assert recognizer.requires_serial_inference is False
        # 不推理就不起进程。
        assert recognizer.stats() == {
            "capacity": 3,
            "alive": 0,
            "idle": 0,
            "pids": [],
            "spawned": 0,
        }
    finally:
        isolated.close()


def test_build_context_passes_ocr_worker_threads_to_workers():
    """OYE_OCR_WORKER_THREADS 原样交给 OCR 工作进程里的识别器工厂;不配时是 0(不配置线程数)。"""
    default = deps.build_context(Settings(ocr_workers=1))
    tuned = deps.build_context(Settings(ocr_workers=2, ocr_worker_threads=2, device="cpu"))
    try:
        # 工厂参数是宿主的内部状态:默认环境没装 paddleocr,起不了真实的 OCR 工作进程,
        # 只能在这里核对接线;真实效果见冒烟用例 test_ocr_worker_threads_real。
        assert default.recognizers["ocr"]._factory_kwargs == {"device": "auto", "cpu_threads": 0}
        assert tuned.recognizers["ocr"]._factory_kwargs == {"device": "cpu", "cpu_threads": 2}
    finally:
        default.close()
        tuned.close()


def test_context_close_releases_recognizers():
    """AppContext.close() 关停线程池并关闭各识别器(可重复调用);关闭后的隔离识别器拒绝新请求。"""
    ctx = deps.build_context(Settings(ocr_workers=1))

    ctx.close()
    ctx.close()

    with pytest.raises(EngineError) as ei:
        ctx.recognizers["ocr"].infer(np.zeros((8, 8, 3), np.uint8), InferContext(0.5))
    assert ei.value.code is ErrorCode.OVERLOADED
    with pytest.raises(EngineError) as ei:
        ctx.executor.submit("ocr", lambda: 1)
    assert ei.value.code is ErrorCode.OVERLOADED
