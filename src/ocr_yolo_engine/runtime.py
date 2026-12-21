"""运行时依赖加载辅助。"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from collections.abc import Callable
from typing import cast

_DLL_DIRECTORY_HANDLES: list[object] = []
_PREPARED_DLL_PATHS: set[str] = set()
_PRELOADED_PACKAGES: set[str] = set()


def prepare_package_dll_directory(package: str, subdir: str = "lib") -> None:
    """Windows 下把包内 DLL 目录放进搜索路径,避免重依赖在工作线程里加载失败。"""
    if os.name != "nt":
        return

    spec = importlib.util.find_spec(package)
    if spec is None or not spec.submodule_search_locations:
        return

    # 用 os.path 而非 pathlib:pathlib.Path 实例化时按 os.name 选平台类,
    # 跨平台测试(monkeypatch os.name="nt")在 Linux 会因 WindowsPath 不可实例化而崩。
    package_dir = next(iter(spec.submodule_search_locations))
    dll_dir = os.path.join(package_dir, subdir)
    if not os.path.isdir(dll_dir):
        return

    raw_dll_path = dll_dir
    normalized = os.path.normcase(os.path.realpath(raw_dll_path))
    if normalized in _PREPARED_DLL_PATHS:
        return

    path_value = os.environ.get("PATH", "")
    existing_paths = [p for p in path_value.split(os.pathsep) if p]
    if not any(os.path.normcase(os.path.realpath(p)) == normalized for p in existing_paths):
        os.environ["PATH"] = raw_dll_path + (os.pathsep + path_value if path_value else "")

    add_dll_directory = getattr(os, "add_dll_directory", None)
    if add_dll_directory is not None:
        try:
            handle = cast(Callable[[str], object], add_dll_directory)(raw_dll_path)
        except OSError:
            handle = None
        if handle is not None:
            _DLL_DIRECTORY_HANDLES.append(handle)

    _PREPARED_DLL_PATHS.add(normalized)


def preload_package_if_available(package: str, subdir: str = "lib") -> bool:
    """包存在时先准备 DLL 路径并导入一次;包不存在则静默跳过。"""
    if package in _PRELOADED_PACKAGES:
        return True

    if importlib.util.find_spec(package) is None:
        return False

    prepare_package_dll_directory(package, subdir=subdir)
    importlib.import_module(package)
    _PRELOADED_PACKAGES.add(package)
    return True


OPENCV_PIXEL_LIMIT_ENV = "OPENCV_IO_MAX_IMAGE_PIXELS"


def cap_opencv_decode_pixels(max_pixels: int) -> bool:
    """让 OpenCV 自己在解码前拒绝像素数超限的图片(对它支持的所有格式都有效)。

    OpenCV 只在加载时读一次这个环境变量,所以必须在第一次 `import cv2` 之前调用;
    由长期运行、接收外部图片的入口(`ocr-yolo serve` / `ocr-yolo mcp`)在启动时调用。
    运维已经显式设置了这个环境变量的,以运维的为准。返回是否由本函数设置。

    用途:默认只解码能在解码前核对的五种格式(`image.probe`),用不到这一层;部署者放开其他格式
    (`OYE_ALLOW_UNCHECKED_IMAGE_FORMATS`)之后,JPEG 2000、AVIF、TIFF 等靠它拦住声明的像素数超限
    的图——实测一张 6000x6000 的单色图,JPEG 2000 只有 0.6 KB,解码却要占 500 多 MB。
    它管不到解码器内部的其他缓冲区(TIFF 的瓦片等),所以放开其他格式仍然只适合调用方可信的部署。
    """
    if OPENCV_PIXEL_LIMIT_ENV in os.environ or "cv2" in sys.modules:
        return False
    os.environ[OPENCV_PIXEL_LIMIT_ENV] = str(max_pixels)
    return True
