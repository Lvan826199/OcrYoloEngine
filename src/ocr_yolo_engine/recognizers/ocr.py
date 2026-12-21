"""PaddleOCR 识别器:仅文字识别;重依赖懒加载。"""

from __future__ import annotations

import threading
from typing import Any

import numpy as np

from ocr_yolo_engine.errors import EngineError, ErrorCode
from ocr_yolo_engine.recognizers.base import InferContext, RawDetection, Recognizer, rgb_to_bgr
from ocr_yolo_engine.runtime import prepare_package_dll_directory
from ocr_yolo_engine.settings import Settings, get_settings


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
                    raise EngineError(
                        ErrorCode.DEPENDENCY_NOT_INSTALLED,
                        "OCR 依赖未安装,请先运行 uv sync --extra ocr",
                        details={
                            "method": "ocr",
                            "package": "paddleocr",
                            "install": "uv sync --extra ocr",
                        },
                    ) from exc

                self._engine = PaddleOCR(
                    use_angle_cls=True, lang="ch", use_gpu=self._resolve_use_gpu()
                )
        return self._engine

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
