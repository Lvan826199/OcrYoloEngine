"""OcrRecognizer 如何构造 PaddleOCR 引擎:默认参数;配置推理线程数时的生效与回退;关掉它的调试输出。

替身说明:默认测试环境不装 paddleocr,这里用一个最小替身顶替**第三方的 PaddleOCR 类**,只为
观察「识别器用什么参数构造它、失败时怎么回退」;被测的识别器代码是真实的,自检用的图是真实
生成的。两种失败方式都是真实 paddle 上出现过的:macOS 的 paddlepaddle 2.6.2 构造时就报
AttributeError;Windows 的 paddlepaddle 3.3.1 到推理时才报 OneDNN 错误。真实 PaddleOCR 上的
端到端兜底见 tests/smoke/ 的 test_ocr_worker_threads_real。
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

from ocr_yolo_engine.errors import EngineError, ErrorCode
from ocr_yolo_engine.recognizers.ocr import OcrRecognizer
from ocr_yolo_engine.settings import Settings
from tests.fixtures import standin_paddleocr
from tests.fixtures.standin_paddleocr import DOWNLOAD_FAILURE, PaddleOcrStandIn


@pytest.fixture
def paddleocr_stand_in(monkeypatch: pytest.MonkeyPatch) -> type[PaddleOcrStandIn]:
    return standin_paddleocr.install(monkeypatch)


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


# ---------------------------------------------------------------------------
# 引擎建不起来(模型下载不下来等):明确答复,而不是含糊的「服务内部错误」
# ---------------------------------------------------------------------------


def test_an_engine_that_cannot_be_loaded_is_reported_with_the_reason(paddleocr_stand_in):
    """第一次用文字识别要联网下载模型;离线、网络不通时引擎建不起来。以前这种情况落到统一的
    500「服务内部错误,请凭 request_id 查服务日志」,调用方看不出是模型没下载下来。
    真实 PaddleOCR 上的兜底见 tests/smoke/ 的 test_ocr_models_that_cannot_be_loaded_real。"""
    paddleocr_stand_in.fail_at = "load"
    recognizer = OcrRecognizer(settings=Settings(device="cpu"))

    with pytest.raises(EngineError) as caught:
        recognizer.warm_up()

    error = caught.value
    assert error.code is ErrorCode.MODEL_LOAD_FAILED
    assert "文字识别" in error.message and ".paddleocr" in error.message
    assert error.details == {"method": "ocr", "reason": f"RuntimeError: {DOWNLOAD_FAILURE}"}
    assert isinstance(error.__cause__, RuntimeError)  # 原始异常留着,服务据此把调用栈记进日志


def test_loading_is_tried_again_once_the_cause_is_gone(paddleocr_stand_in):
    """加载失败不会被记住:网络通了、文件放好了,下一次请求照常加载,不用重启。"""
    paddleocr_stand_in.fail_at = "load"
    recognizer = OcrRecognizer(settings=Settings(device="cpu"))
    with pytest.raises(EngineError):
        recognizer.warm_up()

    paddleocr_stand_in.fail_at = None
    recognizer.warm_up()

    assert paddleocr_stand_in.built == [_DEFAULT_OPTIONS, _DEFAULT_OPTIONS]


def test_ocr_request_answers_model_load_failed_and_logs_the_traceback_once(
    client, paddleocr_stand_in, scene_with_target_b64, caplog
):
    """经 HTTP:答复里是错误码和一句原因;完整的调用栈(连同原始异常)在服务日志里记一次。"""
    paddleocr_stand_in.fail_at = "load"

    with caplog.at_level(logging.ERROR, logger="ocr_yolo_engine"):
        response = client.post("/v1/ocr", json={"base64": scene_with_target_b64})

    body = response.json()
    assert response.status_code == 500, body
    assert body["error_code"] == "MODEL_LOAD_FAILED"
    assert body["details"] == {"method": "ocr", "reason": f"RuntimeError: {DOWNLOAD_FAILURE}"}
    logged = [record for record in caplog.records if record.levelno >= logging.ERROR]
    assert len(logged) == 1 and logged[0].exc_info is not None
    assert DOWNLOAD_FAILURE in str(logged[0].exc_info[1].__cause__)
