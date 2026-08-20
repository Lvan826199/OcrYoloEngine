"""包可导入且版本号与 pyproject 单点一致(防多处硬编码漂移)。"""

import tomllib
from pathlib import Path


def _pyproject_version() -> str:
    data = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text("utf-8"))
    return str(data["project"]["version"])


def test_package_imports_and_exposes_version():
    import ocr_yolo_engine

    assert ocr_yolo_engine.__version__ == _pyproject_version()


def test_app_reports_pyproject_version():
    from ocr_yolo_engine.service.app import create_app
    from tests.conftest import build_context

    ctx = build_context()
    try:
        assert create_app(ctx=ctx).version == _pyproject_version()
    finally:
        ctx.executor.shutdown()
