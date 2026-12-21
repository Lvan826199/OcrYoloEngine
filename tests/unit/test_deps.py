"""服务依赖装配测试。"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from ocr_yolo_engine.errors import EngineError, ErrorCode
from ocr_yolo_engine.recognizers.base import InferContext
from ocr_yolo_engine.recognizers.isolated import ProcessIsolatedRecognizer
from ocr_yolo_engine.recognizers.ocr import OcrRecognizer
from ocr_yolo_engine.recognizers.template import TemplateRecognizer, default_parallelism
from ocr_yolo_engine.service import deps
from ocr_yolo_engine.settings import Settings
from tests.fixtures.big_images import solid_png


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


def test_build_context_limits_uploaded_template_resolution(tmp_path):
    """真实装配出来的托管模板注册表带着分辨率上限(与请求图片用同一个配置)。"""
    ctx = deps.build_context(
        Settings(managed_templates_dir=str(tmp_path / "managed"), max_image_pixels=100 * 100)
    )
    try:
        manager = ctx.template_manager
        assert manager is not None
        with pytest.raises(EngineError) as caught:
            manager.save_template("big", "v1", {}, solid_png(101, 100))
        assert caught.value.code is ErrorCode.IMAGE_TOO_LARGE
        assert caught.value.details == {"pixels": 10_100, "max_pixels": 10_000}
        manager.save_template("ok", "v1", {}, solid_png(100, 100))
    finally:
        ctx.close()


def _tiff_bytes() -> bytes:
    ok, buf = cv2.imencode(".tiff", np.zeros((16, 16, 3), dtype=np.uint8))
    assert ok
    return bytes(buf.tobytes())


def test_build_context_passes_the_format_policy_to_template_uploads(tmp_path):
    """OYE_ALLOW_UNCHECKED_IMAGE_FORMATS 对上传的模板图同样生效:默认拒绝 TIFF,放开后接受。"""
    refusing = deps.build_context(Settings(managed_templates_dir=str(tmp_path / "default")))
    try:
        assert refusing.template_manager is not None
        with pytest.raises(EngineError) as caught:
            refusing.template_manager.save_template("t", "v1", {}, _tiff_bytes())
        assert caught.value.code is ErrorCode.INVALID_IMAGE
        assert caught.value.details["reason"].startswith("不支持的图片格式")
    finally:
        refusing.close()

    allowing = deps.build_context(
        Settings(
            managed_templates_dir=str(tmp_path / "allowing"), allow_unchecked_image_formats=True
        )
    )
    try:
        assert allowing.template_manager is not None
        spec = allowing.template_manager.save_template("t", "v1", {}, _tiff_bytes())
        # 落盘的是重新编码过的 PNG,不是调用方发来的原始字节
        stored = open(spec.path, "rb").read()
        assert stored.startswith(b"\x89PNG") and cv2.imread(spec.path).shape == (16, 16, 3)
    finally:
        allowing.close()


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
