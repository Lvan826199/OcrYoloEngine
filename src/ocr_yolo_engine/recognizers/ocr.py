"""PaddleOCR 识别器:仅文字识别;重依赖懒加载。"""

from __future__ import annotations

import importlib.util
import os
import threading
from typing import Any, cast

import numpy as np

from ocr_yolo_engine.errors import EngineError, ErrorCode
from ocr_yolo_engine.recognizers.base import InferContext, RawDetection, Recognizer, rgb_to_bgr
from ocr_yolo_engine.runtime import preload_package_if_available, prepare_package_dll_directory
from ocr_yolo_engine.settings import Device, Settings, get_settings


def _dependency_error() -> EngineError:
    return EngineError(
        ErrorCode.DEPENDENCY_NOT_INSTALLED,
        "OCR 依赖未安装,请先运行 uv sync --extra ocr",
        details={"method": "ocr", "package": "paddleocr", "install": "uv sync --extra ocr"},
    )


def ensure_ocr_installed() -> None:
    """只确认 paddleocr 装了(不导入它);没装时抛与进程内推理相同的 DEPENDENCY_NOT_INSTALLED。

    进程隔离模式下由服务进程在拉起 OCR 工作进程之前调用:依赖没装时不白起一个进程。
    """
    if importlib.util.find_spec("paddleocr") is None:
        raise _dependency_error()


def build_ocr_recognizer(device: str = "auto") -> OcrRecognizer:
    """OCR 工作进程里的识别器工厂:建识别器并立即加载引擎。

    加载放在这里而不是首次推理:依赖缺失、模型加载失败在工作进程握手阶段就报给服务进程。
    """
    if os.name == "nt":
        # Windows 上保持与服务进程内相同的加载顺序:先让 torch 占好底层 DLL
        # (见 service/deps.build_context;先 OCR 后 torch 会触发 shm.dll 失败)。
        preload_package_if_available("torch")
    recognizer = OcrRecognizer(settings=Settings(device=cast(Device, device)))
    recognizer.warm_up()
    return recognizer


class OcrRecognizer(Recognizer):
    def __init__(self, engine: Any | None = None, settings: Settings | None = None) -> None:
        self._engine = engine
        self._settings = settings or get_settings()
        self._init_lock = threading.Lock()

    def _resolve_use_gpu(self) -> bool:
        if self._settings.device == "cuda":
            return True
        if self._settings.device == "cpu":
            return False
        try:
            import paddle

            return bool(
                paddle.device.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0
            )
        except Exception:
            return False

    def _ensure_engine(self) -> Any:
        if self._engine is not None:
            return self._engine
        with self._init_lock:
            if self._engine is None:
                try:
                    prepare_package_dll_directory("torch")
                    from paddleocr import PaddleOCR  # 懒加载,避免顶层导入 paddle
                except ModuleNotFoundError as exc:
                    raise _dependency_error() from exc

                self._engine = PaddleOCR(
                    use_angle_cls=True, lang="ch", use_gpu=self._resolve_use_gpu()
                )
        return self._engine

    def warm_up(self) -> None:
        """提前加载 OCR 引擎(默认是首次推理时才加载)。"""
        self._ensure_engine()

    def infer(self, image: np.ndarray, ctx: InferContext) -> list[RawDetection]:
        engine = self._ensure_engine()
        pages = engine.ocr(rgb_to_bgr(image), cls=True)
        out: list[RawDetection] = []
        for page in pages:
            if not page:
                continue
            for box, (text, conf) in page:
                if conf < ctx.conf_threshold:
                    continue
                xs = [p[0] for p in box]
                ys = [p[1] for p in box]
                out.append(
                    RawDetection(
                        source="ocr",
                        label=None,
                        text=text,
                        confidence=float(conf),
                        bbox=[float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))],
                    )
                )
        return out
