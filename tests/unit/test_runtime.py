"""运行时依赖加载辅助测试。"""

from __future__ import annotations

import os
import subprocess
import sys
from importlib.machinery import ModuleSpec
from pathlib import Path

from ocr_yolo_engine import runtime

_ROOT = Path(__file__).resolve().parents[2]


def test_prepare_package_dll_directory_prepends_path_once(tmp_path, monkeypatch):
    package_dir = tmp_path / "fakepkg"
    dll_dir = package_dir / "lib"
    dll_dir.mkdir(parents=True)

    spec = ModuleSpec("fakepkg", loader=None, is_package=True)
    spec.submodule_search_locations = [str(package_dir)]

    handles: list[str] = []

    def fake_find_spec(name: str) -> ModuleSpec | None:
        return spec if name == "fakepkg" else None

    def fake_add_dll_directory(path: str) -> object:
        handles.append(path)
        return object()

    monkeypatch.setattr(runtime.os, "name", "nt")
    monkeypatch.setattr(runtime.importlib.util, "find_spec", fake_find_spec)
    monkeypatch.setattr(runtime.os, "add_dll_directory", fake_add_dll_directory, raising=False)
    monkeypatch.setenv("PATH", "old-path")
    runtime._PREPARED_DLL_PATHS.clear()
    runtime._DLL_DIRECTORY_HANDLES.clear()
    runtime._PRELOADED_PACKAGES.clear()

    runtime.prepare_package_dll_directory("fakepkg")
    runtime.prepare_package_dll_directory("fakepkg")

    assert runtime.os.environ["PATH"].split(runtime.os.pathsep)[0] == str(dll_dir)
    assert runtime.os.environ["PATH"].count(str(dll_dir)) == 1
    assert handles == [str(dll_dir)]
    assert len(runtime._DLL_DIRECTORY_HANDLES) == 1


def test_prepare_package_dll_directory_ignores_missing_package(monkeypatch):
    monkeypatch.setattr(runtime.os, "name", "nt")
    monkeypatch.setattr(runtime.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setenv("PATH", "old-path")
    runtime._PREPARED_DLL_PATHS.clear()
    runtime._DLL_DIRECTORY_HANDLES.clear()
    runtime._PRELOADED_PACKAGES.clear()

    runtime.prepare_package_dll_directory("missing")

    assert runtime.os.environ["PATH"] == "old-path"


def test_preload_package_imports_existing_package_once(monkeypatch):
    spec = ModuleSpec("fakepkg", loader=None, is_package=True)
    calls: list[str] = []

    def fake_find_spec(name: str) -> ModuleSpec | None:
        return spec if name == "fakepkg" else None

    def fake_import_module(name: str) -> object:
        calls.append(name)
        return object()

    monkeypatch.setattr(runtime.importlib.util, "find_spec", fake_find_spec)
    monkeypatch.setattr(runtime.importlib, "import_module", fake_import_module)
    monkeypatch.setattr(
        runtime, "prepare_package_dll_directory", lambda package, subdir="lib": None
    )
    runtime._PRELOADED_PACKAGES.clear()

    assert runtime.preload_package_if_available("fakepkg") is True
    assert runtime.preload_package_if_available("fakepkg") is True
    assert calls == ["fakepkg"]


def test_preload_package_skips_missing_package(monkeypatch):
    monkeypatch.setattr(runtime.importlib.util, "find_spec", lambda name: None)
    runtime._PRELOADED_PACKAGES.clear()

    assert runtime.preload_package_if_available("missing") is False


def _fresh_interpreter(code: str, extra_env: dict[str, str]) -> str:
    """在一个全新的解释器里跑一段代码(只有那里才能保证 OpenCV 还没被加载)。

    那段代码只打印 ASCII:子进程的标准输出按系统默认编码写,Windows 上(cp1252)写不出中文。"""
    env = {k: v for k, v in os.environ.items() if k != runtime.OPENCV_PIXEL_LIMIT_ENV}
    env["PYTHONPATH"] = os.pathsep.join([str(_ROOT / "src"), env.get("PYTHONPATH", "")])
    done = subprocess.run(
        [sys.executable, "-c", code],
        env={**env, **extra_env},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-800:]
    return done.stdout.strip()


_CAP_THEN_DECODE = """
import os, sys
from ocr_yolo_engine.runtime import OPENCV_PIXEL_LIMIT_ENV, cap_opencv_decode_pixels
assert "cv2" not in sys.modules
applied = cap_opencv_decode_pixels(10_000)
import cv2, numpy as np
ok, buf = cv2.imencode(".png", np.zeros((101, 100, 3), dtype=np.uint8))
try:
    cv2.imdecode(buf, cv2.IMREAD_COLOR)
    outcome = "decoded"
except cv2.error as exc:
    outcome = "refused" if "CV_IO_MAX_IMAGE_PIXELS" in str(exc) else "other-error"
print(applied, os.environ.get(OPENCV_PIXEL_LIMIT_ENV), outcome, cap_opencv_decode_pixels(5))
"""


def test_cap_opencv_decode_pixels_takes_effect_when_set_before_opencv_loads():
    """在加载 OpenCV 之前设上限:10100 像素的图被解码器自己拒绝。
    OpenCV 加载之后再调用不再生效,所以返回 False(最后一列)。"""
    assert _fresh_interpreter(_CAP_THEN_DECODE, {}) == "True 10000 refused False"


def test_cap_opencv_decode_pixels_keeps_the_operators_own_setting():
    """运维已经显式设置了 OpenCV 的上限:不覆盖。"""
    out = _fresh_interpreter(_CAP_THEN_DECODE, {runtime.OPENCV_PIXEL_LIMIT_ENV: "1000000"})
    assert out == "False 1000000 decoded False"


def test_cap_opencv_decode_pixels_does_nothing_once_opencv_is_loaded(monkeypatch):
    """OpenCV 只在加载时读一次这个环境变量:已经加载了再设没有意义,不设、如实返回 False。"""
    import cv2  # noqa: F401 - 确保已加载

    monkeypatch.delenv(runtime.OPENCV_PIXEL_LIMIT_ENV, raising=False)

    assert runtime.cap_opencv_decode_pixels(10_000) is False
    assert runtime.OPENCV_PIXEL_LIMIT_ENV not in os.environ
