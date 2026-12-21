"""训练脚本共用的小工具。

training/ 与服务代码隔离(不打包、不被 src 引用,也不引用 src),这个目录可以整个拷走单独使用,
所以公共代码放在这里,而不是从 ocr_yolo_engine 导入。

这里只依赖标准库与 PyYAML;numpy / OpenCV / ultralytics 由用到它们的脚本自己导入。
"""

from __future__ import annotations

import hashlib
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# 当作图片的扩展名:与服务默认接受的图片格式一致
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def make_stdout_safe() -> None:
    """标准输出遇到当前编码写不出的字符时,改为输出 \\uXXXX 转义,而不是抛异常。

    Windows 上输出被重定向时用系统 ANSI 代码页编码,英文系统(cp1252)一打印中文就会崩。
    """
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is None:
        return
    try:
        reconfigure(errors="backslashreplace")
    except (OSError, ValueError):
        pass


@contextmanager
def keep_output_encoding() -> Iterator[None]:
    """这段时间里标准输出的编码被改掉的话,结束时改回去。给「导入训练框架」用。

    Windows 上输出接到管道或文件时,训练框架一被导入就把标准输出改成 UTF-8(为了它日志里的
    表情符号)。这里的脚本在导入它之前(体检报告)、之后(指标表)都打印中文:不改回去的话,
    同一次运行的输出前一半是系统编码、后一半是 UTF-8,按系统编码读输出的一方(PowerShell 的
    管道与重定向、用 subprocess 调脚本的程序)读到的后一半是乱码。改回去之后框架自己的日志
    也按原来的编码写,写不出的字符照 make_stdout_safe 的做法转义。
    """
    stream = sys.stdout
    before = _encoding_of(stream)
    try:
        yield
    finally:
        if before is not None and _encoding_of(stream) != before:
            try:
                stream.reconfigure(encoding=before[0], errors=before[1])
            except (OSError, ValueError, LookupError):
                pass


def _encoding_of(stream: object) -> tuple[str, str] | None:
    """这个流现在的(编码, 写不出时的处理方式);不是能改编码的文本流就返回 None。"""
    encoding, errors = getattr(stream, "encoding", None), getattr(stream, "errors", None)
    if not isinstance(encoding, str) or not isinstance(errors, str):
        return None
    return (encoding, errors) if hasattr(stream, "reconfigure") else None


class DatasetError(Exception):
    """数据集配置本身有问题(读不了、缺字段),没法继续往下检查。"""


@dataclass
class DatasetConfig:
    """一份 data.yaml 解析之后的样子(路径都已解析成绝对路径)。"""

    yaml_path: Path
    root: Path
    splits: dict[str, list[Path]]  # "train" / "val" / "test" -> 图片目录(可以有多个)
    names: dict[int, str]
    notes: list[str]  # 能用但值得提醒的地方(比如 path 写的是相对路径)


def load_data_yaml(path: str | os.PathLike[str]) -> DatasetConfig:
    """读 ultralytics 格式的 data.yaml。路径的解析规则与 ultralytics 保持一致:

    - 没写 `path`:数据根目录就是 data.yaml 所在的目录(整个数据集挪到别处也能用);
    - `path` 是绝对路径:照用;
    - `path` 是相对路径:相对「运行命令时的当前目录」解析(ultralytics 就是这样做的,
      换个目录运行就找不到了,所以会给出提醒)。
    """
    yaml_path = Path(path).expanduser().resolve()
    if not yaml_path.is_file():
        raise DatasetError(f"找不到数据集配置文件:{yaml_path}")
    try:
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    except (yaml.YAMLError, UnicodeDecodeError) as exc:
        raise DatasetError(f"数据集配置文件不是合法的 YAML:{exc}") from exc
    if not isinstance(raw, dict):
        raise DatasetError("数据集配置文件的内容应该是「键: 值」的形式(path / train / val / names)")

    notes: list[str] = []
    declared_root = raw.get("path")
    if declared_root is None or str(declared_root).strip() == "":
        root = yaml_path.parent
    else:
        root = Path(str(declared_root)).expanduser()
        if not root.is_absolute():
            notes.append(
                f"path 写的是相对路径({declared_root}):它相对「运行命令时所在的目录」解析,"
                "换个目录运行就找不到数据。建议删掉 path 这一行(默认就是 data.yaml 所在目录)"
                "或者写绝对路径"
            )
            root = (Path.cwd() / root).resolve()
    if not root.is_dir():
        raise DatasetError(f"数据根目录不存在:{root}(来自 data.yaml 的 path)")

    names = _parse_names(raw.get("names"))

    splits: dict[str, list[Path]] = {}
    for split in ("train", "val", "test"):
        value = raw.get(split)
        if value is None or value == "":
            continue
        entries = value if isinstance(value, list) else [value]
        directories = []
        for entry in entries:
            if str(entry).lower().endswith(".txt"):
                raise DatasetError(
                    f"{split} 指向的是图片清单文件({entry});这里的工具只支持直接写图片目录"
                )
            directories.append((root / str(entry)).resolve())
        splits[split] = directories
    for required in ("train", "val"):
        if required not in splits:
            raise DatasetError(f"data.yaml 里缺少 {required}(图片目录,相对数据根目录)")
    return DatasetConfig(yaml_path=yaml_path, root=root, splits=splits, names=names, notes=notes)


def _parse_names(raw: Any) -> dict[int, str]:
    if raw is None:
        raise DatasetError("data.yaml 里缺少 names(类别索引 → 类别名)")
    if isinstance(raw, list):
        items: dict[Any, Any] = dict(enumerate(raw))
    elif isinstance(raw, dict):
        items = raw
    else:
        raise DatasetError("data.yaml 的 names 应该是列表,或者「索引: 名字」的映射")
    names: dict[int, str] = {}
    for key, value in items.items():
        if isinstance(key, bool) or not isinstance(key, int):
            raise DatasetError(f"names 的键应该是整数索引,现在有一个是 {key!r}")
        names[key] = str(value)
    if not names:
        raise DatasetError("data.yaml 的 names 是空的,至少要有一个类别")
    if sorted(names) != list(range(len(names))):
        raise DatasetError(
            f"names 的索引必须从 0 开始连续编号,现在是 {sorted(names)}"
            "(训练时类别数按 names 的个数算,索引跳号会让标签对不上)"
        )
    return dict(sorted(names.items()))


def list_images(directory: Path) -> list[Path]:
    """目录(含子目录)下的全部图片,按路径排序。"""
    if not directory.is_dir():
        return []
    found = [
        item
        for item in directory.rglob("*")
        if item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES
    ]
    return sorted(found)


def content_digest(raw: bytes) -> str:
    """文件内容的指纹:两个文件指纹相同,就当作同一张图(用来发现重复的图、训练集与验证集混图)。"""
    return hashlib.sha1(raw, usedforsecurity=False).hexdigest()


def label_path_for(image_path: Path) -> Path:
    """一张图对应的标签文件。规则与 ultralytics 相同:把路径里最后一个 images 目录换成 labels,
    扩展名换成 .txt;路径里没有 images 目录的,标签就在图片旁边。"""
    parts = list(image_path.parts)
    for index in range(len(parts) - 2, -1, -1):
        if parts[index] == "images":
            parts[index] = "labels"
            break
    return Path(*parts).with_suffix(".txt")


def write_data_yaml(
    path: Path,
    names: dict[int, str],
    *,
    train: str | list[str] = "images/train",
    val: str | list[str] = "images/val",
) -> None:
    """写一份 data.yaml。不写 path:数据根目录默认就是这个文件所在的目录,数据集挪到别处也能用。

    train / val 可以是相对数据根目录的路径、绝对路径,或者几个目录组成的列表。
    """

    def entry(key: str, value: str | list[str]) -> list[str]:
        if isinstance(value, str):
            return [f"{key}: {yaml_scalar(value)}"]
        return [f"{key}:", *(f"  - {yaml_scalar(item)}" for item in value)]

    lines = [
        "# 数据根目录就是本文件所在的目录(没有写 path),整个目录可以挪到别处使用",
        *entry("train", train),
        *entry("val", val),
        "names:",
    ]
    lines += [f"  {index}: {yaml_scalar(name)}" for index, name in sorted(names.items())]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def yaml_scalar(text: str) -> str:
    """把一个字符串写成 YAML 里的一个值:会被 YAML 当成别的类型或带特殊字符的,加上引号。"""
    dumped = yaml.safe_dump(text, allow_unicode=True, default_flow_style=True, width=10**6)
    return dumped.strip().removesuffix("...").strip()
