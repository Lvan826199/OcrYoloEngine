"""服务依赖装配测试。"""

from __future__ import annotations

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
