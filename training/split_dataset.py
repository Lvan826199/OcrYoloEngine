"""把「一堆截图 + 标注工具导出的标签」整理成可以直接训练的数据集。

标注工具(labelImg、X-AnyLabeling 等)导出的是:一个图片目录,加上一批与图片同名的 .txt 标签。
训练需要的是下面这个结构,外加一份 data.yaml:

    dataset/
    ├── images/train  images/val
    ├── labels/train  labels/val
    └── data.yaml

这个脚本做的就是这一步:按固定的随机种子划分训练集与验证集(同样的输入永远得到同样的划分),
拷贝文件,写好 data.yaml,最后自动做一遍数据集体检。原始目录不会被改动。

用法:
  uv run python training/split_dataset.py --images 截图目录 --labels 标签目录 \\
      --out dataset --names enemy,coin

  类别名也可以来自标注工具生成的 classes.txt(一行一个类别,顺序就是类别索引):
      --classes-file 标签目录/classes.txt
  两个都不给时,自动找标签目录里的 classes.txt。
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

from _common import list_images, make_stdout_safe, write_data_yaml
from check_dataset import check_dataset, format_report


class SplitError(Exception):
    """输入有问题,没法划分。"""


def read_class_names(names: str | None, classes_file: str | None, labels_dir: Path) -> list[str]:
    if names:
        result = [item.strip() for item in names.split(",")]
    else:
        source = Path(classes_file) if classes_file else labels_dir / "classes.txt"
        if not source.is_file():
            raise SplitError(
                "不知道类别名:请用 --names 类别1,类别2 给出(顺序就是标签里的类别索引),"
                f"或者用 --classes-file 指向标注工具生成的 classes.txt(没有找到 {source})"
            )
        result = [line.strip() for line in source.read_text(encoding="utf-8").splitlines()]
        result = [line for line in result if line]
    if not result or any(not name for name in result):
        raise SplitError("类别名不能为空")
    if len(set(result)) != len(result):
        raise SplitError(f"类别名有重复:{result}")
    return result


def _classes_in(label: Path) -> set[int]:
    """标签文件里出现过的类别索引(格式不对的行在这里忽略,留给体检去报)。"""
    found: set[int] = set()
    for line in label.read_text(encoding="utf-8", errors="replace").splitlines():
        head = line.split(maxsplit=1)
        if head and head[0].isdigit():
            found.add(int(head[0]))
    return found


def plan_split(
    items: list[tuple[str, set[int]]], val_ratio: float, seed: int
) -> tuple[list[str], list[str]]:
    """决定哪些图进训练集、哪些进验证集。items 是(图片名, 这张图里出现的类别)。

    先按种子打乱、按比例切开——每个类别两边本来就都有的话,到这里就结束了。否则再调整:

    1. 训练集里不能缺类别(缺了就学不到):某个类别的图全落在验证集时,挪一张回训练集。
       所以只出现在一张图里的类别,那张图一定在训练集;
    2. 验证集里尽量每个类别都有(没有就评估不了它):缺的从训练集挪一张过去,但只挪
       「挪走之后训练集一个类别都不少」的图;没有这样的图,就和验证集里的某一张对换;
    3. 张数往比例上找补,同样只挪「挪走之后那一边一个类别都不少」的图。

    同样的输入和种子,结果永远相同。
    """
    ordered = sorted(items, key=lambda item: item[0])
    random.Random(seed).shuffle(ordered)
    total = len(ordered)
    val_count = round(total * val_ratio)
    if total >= 2:
        val_count = min(max(val_count, 1), total - 1)
    val = ordered[:val_count]
    train = ordered[val_count:]
    Item = tuple[str, set[int]]
    in_train = Counter(cls for _, classes in train for cls in classes)
    in_val = Counter(cls for _, classes in val for cls in classes)

    def to_train(item: Item) -> None:
        val.remove(item)
        train.append(item)
        in_val.subtract(item[1])
        in_train.update(item[1])

    def to_val(item: Item) -> None:
        train.remove(item)
        val.append(item)
        in_train.subtract(item[1])
        in_val.update(item[1])

    def spare(item: Item, here: Counter[int]) -> bool:
        """这张图挪走之后,它所在的那一边一个类别都不少。"""
        return all(here[cls] >= 2 for cls in item[1])

    def cost(item: Item, here: Counter[int]) -> int:
        """这张图挪走之后,它所在的那一边少几个类别。"""
        return sum(1 for cls in item[1] if here[cls] == 1)

    every_class = sorted(in_train.keys() | in_val.keys())
    for cls in every_class:
        if in_train[cls] == 0:
            to_train(min((item for item in val if cls in item[1]), key=lambda i: cost(i, in_val)))

    def gain(item: Item, leaving: Item | None = None) -> int:
        """item 进验证集(同时 leaving 离开验证集)之后,验证集里多出几个类别。"""
        gone = leaving[1] if leaving else set()
        added = sum(1 for cls in item[1] if in_val[cls] == 0)
        lost = sum(1 for cls in gone if in_val[cls] == 1 and cls not in item[1])
        return added - lost

    def exchange(cls: int) -> tuple[Item, Item] | None:
        """没有能直接挪的图时,和验证集换一张:训练集一个类别都不少,验证集的类别变多。"""
        best: tuple[int, Item, Item] | None = None
        for item in train:
            if cls not in item[1]:
                continue
            for other in val:
                kept = all(in_train[c] >= 2 or c in other[1] for c in item[1])
                if kept and gain(item, other) > (best[0] if best else 0):
                    best = (gain(item, other), item, other)
        return (best[1], best[2]) if best else None

    changed = True
    while changed:  # 每调整一次,验证集里的类别至少多一个,所以最多调整「类别数」次
        changed = False
        for cls in every_class:
            if in_val[cls] > 0:
                continue
            movable = [item for item in train if cls in item[1] and spare(item, in_train)]
            if movable:  # 一张图能补上的类别越多越好,验证集就不用挪进来太多张
                to_val(max(movable, key=gain))
                changed = True
            elif (pair := exchange(cls)) is not None:
                to_train(pair[1])
                to_val(pair[0])
                changed = True
    while len(val) > val_count:
        extra = next((item for item in reversed(val) if spare(item, in_val)), None)
        if extra is None:
            break
        to_train(extra)
    while len(val) < val_count:
        extra = next((item for item in train if spare(item, in_train)), None)
        if extra is None:
            break
        to_val(extra)
    if not val and len(train) >= 2:
        # 每张图都是某个类别唯一的一张:验证集又不能空着,挑训练集损失最小的那张
        to_val(min(train, key=lambda i: cost(i, in_train)))
    return sorted(name for name, _ in train), sorted(name for name, _ in val)


def _overlap(first: Path, second: Path) -> bool:
    """两个目录是同一个,或者一个在另一个里面。"""
    a, b = first.resolve(), second.resolve()
    return a == b or a in b.parents or b in a.parents


def _refuse_overlap(images_dir: Path, labels_dir: Path, out_dir: Path) -> None:
    """划分结果写进 <输出目录>/images 和 <输出目录>/labels;它们不能和原始目录重叠。

    重叠有两种害处:原始目录就是(或者在)输出的 images / labels 里面时,--force 清旧结果会把
    原始图片和标签一起删掉;输出在原始目录里面时,下次划分会把这次生成的图当成原始截图。
    """
    for source, what in ((images_dir, "图片"), (labels_dir, "标签")):
        for target in (out_dir / "images", out_dir / "labels"):
            if not _overlap(source, target):
                continue
            beside = images_dir.resolve().parent / "dataset"
            safe = not any(
                _overlap(origin, beside / part)
                for origin in (images_dir, labels_dir)
                for part in ("images", "labels")
            )
            raise SplitError(
                f"输出目录和原始的{what}目录重叠了:划分结果要写进 {target},"
                f"而原始的{what}在 {source}。请把 --out 换到别处"
                + (f"(例如 {beside})" if safe else "")
                + ",原始目录不会被改动。"
            )


def split_dataset(
    images_dir: Path,
    labels_dir: Path,
    out_dir: Path,
    names: list[str],
    *,
    val_ratio: float = 0.2,
    seed: int = 42,
    include_unlabeled: bool = False,
    force: bool = False,
) -> dict[str, int]:
    """划分并拷贝。返回各部分的数量。"""
    if not images_dir.is_dir():
        raise SplitError(f"图片目录不存在:{images_dir}")
    if not labels_dir.is_dir():
        raise SplitError(f"标签目录不存在:{labels_dir}")
    if not 0 < val_ratio < 1:
        raise SplitError("--val-ratio 应该在 0 和 1 之间(不含),例如 0.2")
    _refuse_overlap(images_dir, labels_dir, out_dir)  # 在动任何文件之前
    images = list_images(images_dir)
    if not images:
        raise SplitError(f"图片目录里没有图片:{images_dir}")

    by_stem: dict[str, Path] = {}
    for image in images:
        if image.stem in by_stem:
            raise SplitError(
                f"有两张图片主文件名相同,标签没法区分:{by_stem[image.stem]} 与 {image}"
            )
        by_stem[image.stem] = image

    items: list[tuple[str, set[int]]] = []
    unlabeled = 0
    for stem, _image in sorted(by_stem.items()):
        label = labels_dir / f"{stem}.txt"
        if label.is_file():
            items.append((stem, _classes_in(label)))
        else:
            unlabeled += 1
            if include_unlabeled:
                items.append((stem, set()))
    if len(items) < 2:
        raise SplitError(
            f"能用的图片不足 2 张({len(images)} 张图里只有 {len(items)} 张找到了同名的 .txt 标签)。"
            f"标签应该在 {labels_dir} 下,文件名与图片相同、扩展名为 .txt"
        )

    targets = [out_dir / "images", out_dir / "labels", out_dir / "data.yaml"]
    existing = [target for target in targets if target.exists()]
    if existing and not force:
        raise SplitError(
            f"输出目录里已经有数据了({existing[0]})。换一个目录,或者加 --force 覆盖"
            "(会删掉输出目录里的 images、labels 和 data.yaml)"
        )
    for target in existing:
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()

    train, val = plan_split(items, val_ratio, seed)
    for split, stems in (("train", train), ("val", val)):
        image_out = out_dir / "images" / split
        label_out = out_dir / "labels" / split
        image_out.mkdir(parents=True, exist_ok=True)
        label_out.mkdir(parents=True, exist_ok=True)
        for stem in stems:
            source = by_stem[stem]
            shutil.copy2(source, image_out / source.name)
            label = labels_dir / f"{stem}.txt"
            if label.is_file():
                shutil.copy2(label, label_out / f"{stem}.txt")
            else:  # 没有标签的图按「不含目标的背景图」纳入:写一个空标签,意思明确
                (label_out / f"{stem}.txt").write_text("", encoding="utf-8")
    write_data_yaml(out_dir / "data.yaml", dict(enumerate(names)))
    return {
        "train": len(train),
        "val": len(val),
        "unlabeled": unlabeled,
        "unlabeled_included": unlabeled if include_unlabeled else 0,
    }


def main(argv: list[str] | None = None) -> int:
    make_stdout_safe()
    parser = argparse.ArgumentParser(description="把截图和标签整理成可以直接训练的数据集")
    parser.add_argument("--images", required=True, help="截图所在的目录")
    parser.add_argument("--labels", help="标签(.txt)所在的目录;不给时认为与截图在同一个目录")
    parser.add_argument("--out", required=True, help="输出的数据集目录")
    parser.add_argument("--names", help="类别名,逗号分隔,顺序就是标签里的类别索引")
    parser.add_argument("--classes-file", help="标注工具生成的 classes.txt(一行一个类别)")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="验证集占比(默认 0.2)")
    parser.add_argument("--seed", type=int, default=42, help="随机种子(默认 42,结果可复现)")
    parser.add_argument(
        "--include-unlabeled",
        action="store_true",
        help="没有标签文件的图也纳入,当作不含目标的背景图(默认不纳入:它们可能只是还没标)",
    )
    parser.add_argument("--force", action="store_true", help="输出目录里已有数据时覆盖")
    args = parser.parse_args(argv)

    images_dir = Path(args.images)
    labels_dir = Path(args.labels) if args.labels else images_dir
    out_dir = Path(args.out)
    try:
        names = read_class_names(args.names, args.classes_file, labels_dir)
        counts = split_dataset(
            images_dir,
            labels_dir,
            out_dir,
            names,
            val_ratio=args.val_ratio,
            seed=args.seed,
            include_unlabeled=args.include_unlabeled,
            force=args.force,
        )
    except SplitError as exc:
        print(f"错误:{exc}")
        return 1

    print(f"数据集已生成:{out_dir.resolve()}")
    print(f"  训练集 {counts['train']} 张,验证集 {counts['val']} 张(随机种子 {args.seed})")
    if counts["unlabeled"] and not args.include_unlabeled:
        print(
            f"  有 {counts['unlabeled']} 张图没有同名的标签文件,没有纳入。"
            "确认它们是不含目标的背景图的话,加 --include-unlabeled 重新生成"
        )
    elif counts["unlabeled_included"]:
        print(f"  其中 {counts['unlabeled_included']} 张没有标签的图按背景图纳入")
    print()
    report = check_dataset(out_dir / "data.yaml")
    print(format_report(report))
    if not report.errors:
        print(f"\n下一步训练:uv run python training/train.py --data {out_dir / 'data.yaml'}")
    return 1 if report.errors else 0


if __name__ == "__main__":
    sys.exit(main())
