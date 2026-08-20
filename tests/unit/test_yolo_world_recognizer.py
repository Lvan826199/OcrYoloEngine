"""YOLO-World 识别器纯逻辑测试(真实推理见 tests/smoke/)。"""

from __future__ import annotations

import pytest

from ocr_yolo_engine.errors import EngineError, ErrorCode
from ocr_yolo_engine.models.registry import ModelSpec
from ocr_yolo_engine.recognizers.yolo_world import YoloWorldRecognizer, resolve_class_prompts


def _world_spec(default_classes: list[str] | None = None) -> ModelSpec:
    return ModelSpec(
        name="world",
        path="yolov8s-worldv2.pt",
        version="v2",
        kind="yolo_world",
        default_classes=default_classes or [],
    )


def test_resolve_class_prompts_prefers_request_classes():
    spec = _world_spec(default_classes=["person", "car"])
    assert resolve_class_prompts(["kart", "coin"], spec) == ["kart", "coin"]


def test_resolve_class_prompts_falls_back_to_spec_defaults():
    spec = _world_spec(default_classes=["person", "car"])
    assert resolve_class_prompts([], spec) == ["person", "car"]


def test_resolve_class_prompts_raises_when_both_empty():
    with pytest.raises(EngineError) as exc:
        resolve_class_prompts([], _world_spec())
    assert exc.value.code is ErrorCode.VALIDATION_ERROR


def test_yolo_world_recognizer_capabilities():
    class _FakeRegistry:
        def get(self, name):  # pragma: no cover - 能力测试不触发
            raise AssertionError

        def spec(self, name):  # pragma: no cover
            raise AssertionError

    rec = YoloWorldRecognizer(registry=_FakeRegistry())
    assert rec.uses_model_registry is True
    assert rec.requires_serial_inference is True
