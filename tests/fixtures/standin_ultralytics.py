"""ultralytics 的替身包:只模拟它在 Windows 上「一被用到就把标准输出改成 UTF-8」这一件事。

真实的 ultralytics 只在 Windows 上这样做(`ultralytics/utils/__init__.py::set_logging`,
为了它日志里的表情符号),默认测试环境也不装它;用这个替身,任何平台上都能走到同一条路。
真实的 ultralytics 由 Windows 流水线上的真实模型冒烟核对(tests/smoke)。

结构照着真实的包(8.4.x)来,这一点很要紧:包本身是懒加载的——`import ultralytics` 什么都不做,
第一次取 `ultralytics.YOLO` 才加载 `ultralytics.utils`,改编码的那句就在 utils 被加载的时候执行。
"""

from __future__ import annotations

from pathlib import Path

_PACKAGE = """
import importlib


def __getattr__(name):
    if name in ("YOLO", "YOLOWorld"):
        return getattr(importlib.import_module("ultralytics.models"), name)
    raise AttributeError(name)
"""

_UTILS = """
import sys

sys.stdout.reconfigure(encoding="utf-8")
"""

_MODELS = '''
import ultralytics.utils  # noqa: F401


def YOLO(path):
    """和真的一样:权重文件不存在时抛 FileNotFoundError。"""
    raise FileNotFoundError(path)


YOLOWorld = YOLO
'''


def write_stand_in_ultralytics(directory: Path) -> Path:
    """在 directory 下写出替身包,返回 directory(把它放进 PYTHONPATH 的最前面)。"""
    package = directory / "ultralytics"
    (package / "utils").mkdir(parents=True)
    (package / "__init__.py").write_text(_PACKAGE, encoding="utf-8")
    (package / "utils" / "__init__.py").write_text(_UTILS, encoding="utf-8")
    (package / "models.py").write_text(_MODELS, encoding="utf-8")
    return directory
