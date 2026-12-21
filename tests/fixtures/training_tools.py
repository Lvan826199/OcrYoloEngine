"""测试 training/ 下的脚本用的小工具。

training/ 不是包:里面的脚本靠「脚本所在目录在导入路径里」互相导入(与用户直接运行它们时一样)。
测试里有两种用法:`run_tool` 像用户一样把脚本当命令运行;`load_tool` 把脚本当模块导入,
直接调里面的函数。
"""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TRAINING = ROOT / "training"


def load_tool(name: str) -> ModuleType:
    if str(TRAINING) not in sys.path:
        sys.path.insert(0, str(TRAINING))
    return importlib.import_module(name)


def run_tool(
    script: str, *args: str | Path, cwd: Path | None = None
) -> subprocess.CompletedProcess[str]:
    """运行 training/<script>,返回结果(不因退出码非 0 而抛异常)。

    输出按 UTF-8 读,所以也要让脚本按 UTF-8 写:输出接到管道上时 Python 用的是系统编码,
    英文 Windows 上是 cp1252——中文会被写成 \\uXXXX 转义(脚本不会崩,但这里就对不上了),
    省略号之类 cp1252 里有的字符则写成 UTF-8 读不了的字节。
    """
    return subprocess.run(
        [sys.executable, str(TRAINING / script), *(str(arg) for arg in args)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        cwd=str(cwd) if cwd else None,
        check=False,
    )


def write_image(path: Path, *, width: int = 64, height: int = 48, seed: int = 0) -> None:
    """写一张真实的图片(内容由 seed 决定,不同 seed 的图内容不同)。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.random.default_rng(seed).integers(0, 255, (height, width, 3), dtype=np.uint8)
    assert cv2.imwrite(str(path), image)


def write_label(path: Path, rows: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{row}\n" for row in rows), encoding="utf-8")


def make_dataset(
    root: Path,
    *,
    train: dict[str, list[str]],
    val: dict[str, list[str]],
    names: list[str] | None = None,
) -> Path:
    """按「图片名 → 标签行」造一个最小的数据集,返回 data.yaml 的路径。

    每张图的内容互不相同(用图片名在全部图片里的序号当种子)。
    """
    seed = 0
    for split, items in (("train", train), ("val", val)):
        for stem, rows in items.items():
            seed += 1
            write_image(root / "images" / split / f"{stem}.png", seed=seed)
            write_label(root / "labels" / split / f"{stem}.txt", rows)
    lines = ["train: images/train", "val: images/val", "names:"]
    lines += [f"  {index}: {name}" for index, name in enumerate(names or ["enemy", "coin"])]
    data_yaml = root / "data.yaml"
    data_yaml.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return data_yaml


BOX = "0 0.5 0.5 0.2 0.2"
COIN = "1 0.3 0.3 0.1 0.1"
