"""运行时依赖加载辅助。"""

from __future__ import annotations

import importlib
import importlib.util
import os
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
