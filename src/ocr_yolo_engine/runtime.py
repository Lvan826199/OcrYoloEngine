"""运行时依赖加载辅助。"""

from __future__ import annotations

import importlib.util
import os
from collections.abc import Callable
from pathlib import Path
from typing import cast

_DLL_DIRECTORY_HANDLES: list[object] = []
_PREPARED_DLL_PATHS: set[str] = set()


def prepare_package_dll_directory(package: str, subdir: str = "lib") -> None:
    """Windows 下把包内 DLL 目录放进搜索路径,避免重依赖在工作线程里加载失败。"""
    if os.name != "nt":
        return

    spec = importlib.util.find_spec(package)
    if spec is None or not spec.submodule_search_locations:
        return

    package_dir = Path(next(iter(spec.submodule_search_locations)))
    dll_dir = package_dir / subdir
    if not dll_dir.is_dir():
        return

    raw_dll_path = str(dll_dir)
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
