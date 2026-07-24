"""服务依赖装配测试。"""

from __future__ import annotations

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
