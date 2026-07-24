"""运行时依赖加载辅助测试。"""

from __future__ import annotations

from importlib.machinery import ModuleSpec

from ocr_yolo_engine import runtime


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

    runtime.prepare_package_dll_directory("missing")

    assert runtime.os.environ["PATH"] == "old-path"
