"""数据集体检:训练之前先确认数据没问题。

训练框架遇到有问题的图片或标签,多数时候只是打一行警告、把这张图丢掉,然后继续训练——
练出来的模型效果差,却看不出是数据的问题。这个脚本把这些情况在训练之前全部列出来。

检查的内容:

- data.yaml 能不能读、类别索引是否从 0 连续编号、train / val 的图片目录在不在;
- 每张图片能否读取、是不是太小;
- 每个标签文件的每一行:列数、类别索引、坐标是否在 0~1 之间;
- 图片与标签有没有配上(标签放错目录是最常见的问题);
- 训练集与验证集有没有混进同一张图;
- 每个类别在训练集、验证集里各有多少个目标。

用法:
  uv run python training/check_dataset.py --data /path/to/data.yaml
  uv run python training/check_dataset.py --data data.yaml --json report.json

退出码:0 = 没有错误(可能有警告);1 = 有错误,训练前需要修正;加 --strict 时警告也算错误。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

from _common import (
    DatasetConfig,
    DatasetError,
    content_digest,
    label_path_for,
    list_images,
    load_data_yaml,
    make_stdout_safe,
)

# 与训练框架(ultralytics)的容差一致:坐标允许超出 0~1 百分之一
_TOLERANCE = 0.01
# 小于这个边长的图片会被训练框架拒绝
_MIN_IMAGE_SIDE = 10
# 训练集里一个类别少于这么多个目标时给出提醒
_FEW_INSTANCES = 10


@dataclass
class Problem:
    level: str  # "error" / "warning"
    kind: str  # 问题的种类,同一种问题在报告里归到一起
    where: str  # 哪个文件(相对数据根目录),或者 "data.yaml"
    message: str


@dataclass
class SplitStats:
    images: int = 0
    labeled: int = 0  # 有标签文件且至少有一个目标
    background: int = 0  # 没有标签文件,或标签文件是空的(当作不含目标的背景图)
    instances: dict[int, int] = field(default_factory=dict)


@dataclass
class Report:
    data: str
    root: str
    names: dict[int, str]
    splits: dict[str, SplitStats]
    problems: list[Problem]

    @property
    def errors(self) -> list[Problem]:
        return [p for p in self.problems if p.level == "error"]

    @property
    def warnings(self) -> list[Problem]:
        return [p for p in self.problems if p.level == "warning"]


LabelRow = tuple[int, float, float, float, float]  # 类别索引 中心x 中心y 宽 高


def parse_label_text(text: str, class_count: int) -> tuple[list[int], list[str], list[str]]:
    """解析一个标签文件的内容。返回(每个目标的类别索引, 错误, 警告)。"""
    rows, errors, warnings = parse_label_rows(text, class_count)
    return [row[0] for row in rows], errors, warnings


def parse_label_rows(text: str, class_count: int) -> tuple[list[LabelRow], list[str], list[str]]:
    """解析一个标签文件的内容。返回(每个目标的「类别索引 中心x 中心y 宽 高」, 错误, 警告)。

    一行一个目标:`类别索引 中心x 中心y 宽 高`,后四个数都是相对图片宽高的比例(0~1)。
    多边形标注(类别索引后面跟一串 x y 坐标)训练框架也认,这里按它的外接框算。
    """
    rows: list[LabelRow] = []
    errors: list[str] = []
    warnings: list[str] = []
    seen: set[tuple[float, ...]] = set()
    shapes: set[str] = set()
    for number, line in enumerate(text.splitlines(), start=1):
        parts = line.split()
        if not parts:
            continue
        try:
            values = [float(part) for part in parts]
        except ValueError:
            errors.append(f"第 {number} 行:有不是数字的内容({line.strip()[:40]!r})")
            continue
        if not all(math.isfinite(value) for value in values):
            # float() 认 nan / inf(1e400 这样大得装不下的数也成了 inf)。放过去的话:坐标是 nan 时
            # 下面的大小比较全都不成立,这一行会被当成正常的目标;类别索引是 nan / inf 时,
            # 转整数会抛异常
            errors.append(f"第 {number} 行:nan、inf 不能当数字用({line.strip()[:40]!r})")
            continue
        if len(values) == 5:
            shapes.add("box")
        elif len(values) > 6 and len(values) % 2 == 1:
            shapes.add("polygon")
        else:
            errors.append(
                f"第 {number} 行:应该是 5 列(类别 中心x 中心y 宽 高),现在是 {len(values)} 列"
            )
            continue
        cls = values[0]
        if cls != int(cls) or cls < 0:
            errors.append(f"第 {number} 行:类别索引应该是不小于 0 的整数,现在是 {parts[0]}")
            continue
        if int(cls) >= class_count:
            errors.append(
                f"第 {number} 行:类别索引 {int(cls)} 不在 data.yaml 的 names 里"
                f"(可用的是 0~{class_count - 1})"
            )
            continue
        coords = values[1:]
        if max(coords) > 1 + _TOLERANCE or min(coords) < -_TOLERANCE:
            hint = ",看起来是像素坐标,需要换算成相对图片宽高的比例" if max(coords) > 2 else ""
            errors.append(f"第 {number} 行:坐标应该在 0~1 之间{hint}({line.strip()[:50]})")
            continue
        if len(values) == 5 and (values[3] < 0 or values[4] < 0):
            # 中心点略微越界在容差之内;宽高是负数则不行(新版训练框架会把整张图丢掉)
            errors.append(f"第 {number} 行:框的宽或高是负数({line.strip()[:50]})")
            continue
        if len(values) == 5 and (values[3] == 0 or values[4] == 0):
            warnings.append(f"第 {number} 行:框的宽或高是 0,这个目标不会参与训练")
        key = tuple(values)
        if key in seen:
            warnings.append(f"第 {number} 行:与前面某一行完全相同(重复的标注,训练时会被去掉)")
            continue
        seen.add(key)
        if len(values) == 5:
            center_x, center_y, width, height = coords
        else:
            xs, ys = coords[0::2], coords[1::2]
            width, height = max(xs) - min(xs), max(ys) - min(ys)
            center_x, center_y = min(xs) + width / 2, min(ys) + height / 2
        rows.append((int(cls), center_x, center_y, width, height))
    if len(shapes) > 1:
        errors.append("同一个文件里混用了矩形框(5 列)和多边形标注,训练框架不接受")
    return rows, errors, warnings


def _inspect_image(path: Path) -> tuple[str | None, str]:
    """读一张图:返回(问题说明或 None, 内容的指纹)。"""
    import cv2  # 懒加载:只看帮助信息时不必加载
    import numpy as np

    try:
        raw = path.read_bytes()
    except OSError as exc:
        return f"图片读不出来({exc.strerror or exc})", ""
    digest = content_digest(raw)
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED) if raw else None
    if image is None:
        return "图片无法解码(文件损坏,或者扩展名与实际格式不符)", digest
    height, width = image.shape[:2]
    if min(height, width) < _MIN_IMAGE_SIDE:
        return (
            f"图片太小({width}x{height}),边长小于 {_MIN_IMAGE_SIDE} 像素的图会被训练框架丢弃",
            digest,
        )
    return None, digest


def check_dataset(data_yaml: str | Path, *, workers: int = 8) -> Report:
    """体检一个数据集,返回报告。data.yaml 本身读不了时抛 DatasetError。"""
    config = load_data_yaml(data_yaml)
    problems = [Problem("warning", "path", "data.yaml", note) for note in config.notes]
    splits: dict[str, SplitStats] = {}
    fingerprints: dict[str, dict[str, Path]] = {}
    for split, directories in config.splits.items():
        splits[split], fingerprints[split] = _check_split(
            config, split, directories, problems, workers
        )
    _check_leak(config, fingerprints, problems)
    _check_class_coverage(config, splits, problems)
    return Report(
        data=str(config.yaml_path),
        root=str(config.root),
        names=config.names,
        splits=splits,
        problems=problems,
    )


def _relative(config: DatasetConfig, path: Path) -> str:
    try:
        return path.relative_to(config.root).as_posix()
    except ValueError:
        return str(path)


def _check_split(
    config: DatasetConfig,
    split: str,
    directories: list[Path],
    problems: list[Problem],
    workers: int,
) -> tuple[SplitStats, dict[str, Path]]:
    stats = SplitStats(instances={index: 0 for index in config.names})
    images: list[Path] = []
    for directory in directories:
        if not directory.is_dir():
            problems.append(
                Problem("error", "split_dir", "data.yaml", f"{split} 的图片目录不存在:{directory}")
            )
            continue
        found = list_images(directory)
        if not found:
            problems.append(
                Problem(
                    "error", "split_empty", "data.yaml", f"{split} 的图片目录里没有图片:{directory}"
                )
            )
        if "images" not in directory.parts:
            problems.append(
                Problem(
                    "warning",
                    "layout",
                    "data.yaml",
                    f"{split} 的图片目录({directory})路径里没有名为 images 的一级,"
                    "标签文件会被当作与图片放在同一个目录里。"
                    "常见的摆法是 images/train 配 labels/train",
                )
            )
        images.extend(found)
    stats.images = len(images)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        inspected = list(pool.map(_inspect_image, images))

    fingerprints: dict[str, Path] = {}
    label_files_found = 0
    for image, (image_problem, digest) in zip(images, inspected, strict=True):
        where = _relative(config, image)
        if image_problem is not None:
            problems.append(Problem("error", "image", where, image_problem))
            continue
        fingerprints.setdefault(digest, image)
        label = label_path_for(image)
        if not label.is_file():
            stats.background += 1
            continue
        label_files_found += 1
        label_where = _relative(config, label)
        try:
            text = label.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            problems.append(Problem("error", "label_file", label_where, f"标签文件读不出来({exc})"))
            continue
        classes, errors, warnings = parse_label_text(text, len(config.names))
        problems.extend(Problem("error", "label", label_where, message) for message in errors)
        problems.extend(Problem("warning", "label", label_where, message) for message in warnings)
        if errors:
            continue  # 训练框架会把有错的这张图整张丢掉,不计入统计
        if classes:
            stats.labeled += 1
            for index, count in Counter(classes).items():
                stats.instances[index] += count
        else:
            stats.background += 1

    if images and label_files_found == 0:
        expected = _relative(config, label_path_for(images[0]))
        problems.append(
            Problem(
                "error",
                "no_labels",
                "data.yaml",
                f"{split} 的 {len(images)} 张图一个标签文件都没找到。标签要放在与图片对应的位置,"
                f"例如第一张图的标签应该是 {expected}",
            )
        )
    elif images and stats.background > stats.images / 2 and split == "train":
        problems.append(
            Problem(
                "warning",
                "mostly_background",
                "data.yaml",
                f"{split} 里 {stats.background} / {stats.images} 张图没有任何目标"
                "(没有标签文件或标签为空),会被当作背景图。确认一下是不是有标签没放对位置",
            )
        )

    _check_orphan_labels(config, split, directories, images, problems)
    return stats, fingerprints


def _check_orphan_labels(
    config: DatasetConfig,
    split: str,
    directories: list[Path],
    images: list[Path],
    problems: list[Problem],
) -> None:
    """有标签、没有对应图片的:多半是图片被删了或者扩展名不在支持范围内。"""
    expected = {label_path_for(image) for image in images}
    label_dirs = {label_path_for(directory / "x.png").parent for directory in directories}
    for label_dir in sorted(label_dirs):
        if not label_dir.is_dir():
            continue
        for label in sorted(label_dir.rglob("*.txt")):
            if label not in expected and label.name != "classes.txt":
                problems.append(
                    Problem(
                        "warning",
                        "orphan_label",
                        _relative(config, label),
                        f"{split} 里这个标签文件没有对应的图片",
                    )
                )


def _check_leak(
    config: DatasetConfig, fingerprints: dict[str, dict[str, Path]], problems: list[Problem]
) -> None:
    train, val = fingerprints.get("train", {}), fingerprints.get("val", {})
    for digest in sorted(set(train) & set(val), key=lambda item: str(val[item])):
        problems.append(
            Problem(
                "warning",
                "leak",
                _relative(config, val[digest]),
                f"这张验证图与训练集里的 {_relative(config, train[digest])} 是同一张图,"
                "验证指标会因此虚高",
            )
        )


def _check_class_coverage(
    config: DatasetConfig, splits: dict[str, SplitStats], problems: list[Problem]
) -> None:
    train, val = splits.get("train"), splits.get("val")
    for index, name in config.names.items():
        in_train = train.instances.get(index, 0) if train else 0
        in_val = val.instances.get(index, 0) if val else 0
        if train and train.images and in_train == 0:
            problems.append(
                Problem(
                    "warning",
                    "class_coverage",
                    "data.yaml",
                    f"类别 {index}({name})在训练集里一个目标都没有,模型学不到它",
                )
            )
        elif train and 0 < in_train < _FEW_INSTANCES:
            problems.append(
                Problem(
                    "warning",
                    "class_coverage",
                    "data.yaml",
                    f"类别 {index}({name})在训练集里只有 {in_train} 个目标,太少,效果多半不好",
                )
            )
        if val and val.images and in_val == 0:
            problems.append(
                Problem(
                    "warning",
                    "class_coverage",
                    "data.yaml",
                    f"类别 {index}({name})在验证集里一个目标都没有,它的指标算不出来",
                )
            )


def format_report(report: Report, *, limit: int = 15) -> str:
    """把报告排成给人看的文字。同一种问题最多列 limit 条。"""
    lines = [f"数据集体检:{report.data}", f"  数据根目录:{report.root}"]
    names = ", ".join(f"{index}={name}" for index, name in report.names.items())
    lines.append(f"  类别({len(report.names)} 个):{names}")
    lines.append("")
    lines.append(f"  {'划分':<8}{'图片':>8}{'有目标':>8}{'背景图':>8}{'目标数':>8}")
    for split, stats in report.splits.items():
        total = sum(stats.instances.values())
        lines.append(
            f"  {split:<10}{stats.images:>8}{stats.labeled:>10}{stats.background:>10}{total:>10}"
        )
    lines.append("")
    header = "  各类别的目标数".ljust(24) + "".join(f"{split:>10}" for split in report.splits)
    lines.append(header)
    for index, name in report.names.items():
        row = f"  {index} {name}".ljust(30)
        row += "".join(f"{stats.instances.get(index, 0):>10}" for stats in report.splits.values())
        lines.append(row)

    for title, items in (("错误", report.errors), ("警告", report.warnings)):
        if not items:
            continue
        lines.append("")
        lines.append(f"{title}({len(items)} 处):")
        shown: Counter[str] = Counter()
        for problem in items:
            shown[problem.kind] += 1
            if shown[problem.kind] <= limit:
                lines.append(f"  - {problem.where}:{problem.message}")
        hidden = sum(max(0, count - limit) for count in shown.values())
        if hidden:
            lines.append(f"  …… 还有 {hidden} 处同类的问题没有列出(加 --json 可以拿到全部)")
    lines.append("")
    if report.errors:
        lines.append(f"结论:有 {len(report.errors)} 处错误,训练前需要修正。")
    elif report.warnings:
        lines.append(f"结论:没有错误,有 {len(report.warnings)} 处警告,看一眼再训练。")
    else:
        lines.append("结论:没有发现问题,可以训练。")
    return "\n".join(lines)


def report_as_dict(report: Report) -> dict[str, object]:
    return {
        "data": report.data,
        "root": report.root,
        "names": {str(index): name for index, name in report.names.items()},
        "splits": {
            split: {
                "images": stats.images,
                "labeled": stats.labeled,
                "background": stats.background,
                "instances": {str(index): count for index, count in stats.instances.items()},
            }
            for split, stats in report.splits.items()
        },
        "errors": [asdict(problem) for problem in report.errors],
        "warnings": [asdict(problem) for problem in report.warnings],
    }


def main(argv: list[str] | None = None) -> int:
    make_stdout_safe()
    parser = argparse.ArgumentParser(description="数据集体检:训练之前先确认数据没问题")
    parser.add_argument("--data", required=True, help="数据集的 data.yaml")
    parser.add_argument("--json", help="把完整报告另存为 JSON 文件")
    parser.add_argument("--strict", action="store_true", help="警告也算错误(退出码非 0)")
    parser.add_argument("--limit", type=int, default=15, help="同一种问题最多列出几条(默认 15)")
    args = parser.parse_args(argv)

    try:
        report = check_dataset(args.data)
    except DatasetError as exc:
        print(f"数据集体检:{args.data}\n\n错误:{exc}\n\n结论:数据集配置有问题,训练前需要修正。")
        return 1
    print(format_report(report, limit=args.limit))
    if args.json:
        Path(args.json).write_text(
            json.dumps(report_as_dict(report), ensure_ascii=False, indent=2), encoding="utf-8"
        )
    failed = bool(report.errors) or (args.strict and bool(report.warnings))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
