"""可选 OCR/YOLO 依赖缺失时的错误契约测试。"""

from __future__ import annotations

import builtins
from typing import Any

import numpy as np
import pytest

from ocr_yolo_engine.errors import EngineError, ErrorCode
from ocr_yolo_engine.models.registry import ModelSpec
from ocr_yolo_engine.recognizers.base import InferContext
from ocr_yolo_engine.recognizers.ocr import OcrRecognizer
from ocr_yolo_engine.recognizers.yolo import load_yolo_model
from ocr_yolo_engine.settings import Settings


def _block_import(monkeypatch: pytest.MonkeyPatch, module_name: str) -> None:
    """只拦截指定顶层模块 import,其余导入保持真实行为。"""
    real_import = builtins.__import__

    def guarded_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == module_name or name.startswith(f"{module_name}."):
            raise ModuleNotFoundError(f"No module named '{module_name}'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)


def test_ocr_missing_optional_dependency_returns_engine_error(monkeypatch: pytest.MonkeyPatch):
    _block_import(monkeypatch, "paddleocr")
    recognizer = OcrRecognizer(settings=Settings(device="cpu"))
    image = np.zeros((12, 12, 3), dtype=np.uint8)

    with pytest.raises(EngineError) as exc:
        recognizer.infer(image, InferContext(conf_threshold=0.25))

    assert exc.value.code is ErrorCode.DEPENDENCY_NOT_INSTALLED
    assert exc.value.details == {
        "method": "ocr",
        "package": "paddleocr",
        "install": "uv sync --extra ocr",
    }


def test_yolo_missing_optional_dependency_returns_engine_error(monkeypatch: pytest.MonkeyPatch):
    _block_import(monkeypatch, "ultralytics")
    spec = ModelSpec(name="demo", path="models_store/demo.pt", version="v1")

    with pytest.raises(EngineError) as exc:
        load_yolo_model(spec)

    assert exc.value.code is ErrorCode.DEPENDENCY_NOT_INSTALLED
    assert exc.value.details == {
        "method": "yolo",
        "package": "ultralytics",
        "install": "uv sync --extra yolo",
    }
