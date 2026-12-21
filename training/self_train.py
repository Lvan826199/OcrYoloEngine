"""伪标签自训练:用现有模型给没有标注的图打标签,只挑它「有把握」的拿来扩充训练集,再训练;
新模型在人工标注的验证集上确实更好才留下,否则停下来、保留原来的模型。

适合的场景:已经有一个效果不错的模型,手里还有大量同一来源、没有标注的图。
起点模型不够好时(它自己的检出就有不少是错的)自训练帮不上忙——脚本会一张图都不挑、直接停下;
这时该做的是多标一些图(auto_label.py 预标注 + 人工修正)。

用法:
  uv run python training/self_train.py --data dataset/data.yaml \\
      --unlabeled raw_unlabeled/ --weights runs/detect/train/weights/best.pt --out selftrain

每一轮做的事:
  1. 用当前最好的模型预测所有还没用上的无标注图;
  2. 只收「有把握」的图:至少有一个检出的置信度不低于 --accept(默认 0.8),并且没有任何检出
     落在「拿不准」的区间(--ambiguous 到 --accept 之间)。拿不准的检出,不管是当成目标还是
     当成背景,都可能是错的,整张图先不用;
  3. 原来的训练集 + 这些图(连同模型给的标签)组成新的训练集,验证集原样不动(只用人工标注的)。
     挑中的图会复制一份到输出目录里(原图不动,旁边也不会多出文件),只保留最新一轮的副本;
  4. 从当前最好的模型接着训练;
  5. 新旧两个模型在验证集上比 mAP50-95:新模型高出 --min-gain(默认 0.005),并且没有明显变差的
     地方——哪个类别的 mAP50-95、或者照服务的方式(默认门槛)实际预测时的召回率 / 精确率,比原来
     低出 --max-class-drop(默认 0.05)都算——才换上新模型进入下一轮;否则停下来。

要知道的局限:
  - 模型会把自己的错误当成标签学回去。验证集把关拦的是「变差」,所以验证集要能代表真实画面;
  - 验证集既用来挑每一轮的最优权重,又用来把关,它上面的指标会略偏乐观。data.yaml 里有 test
    划分时,脚本最后会在测试集上再比一次起点与最终模型——那份数据全程没参与挑选,数字不偏;
  - 验证集太小时,指标的波动本身就可能超过 --min-gain,结论不可靠(脚本会提醒);
  - 没有标注的图要和实际要识别的画面是同一类,否则越学越偏;
  - 与数据集里某张图内容完全相同的无标注图会被排除(否则验证集的图会混进训练集)。只是「很像」
    的图(比如同一段录屏的相邻帧)排除不了,这种情况下验证指标会偏乐观。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

from _common import (
    DatasetConfig,
    DatasetError,
    content_digest,
    list_images,
    load_data_yaml,
    make_stdout_safe,
    write_data_yaml,
)
from _yolo import (
    SERVICE_CONF,
    Box,
    Metrics,
    ToolError,
    clearly_worse,
    evaluate_weights,
    format_metrics,
    images_in,
    load_detector,
    predict_boxes,
    train_model,
)
from check_dataset import check_dataset

_SMALL_VAL = 50  # 验证集的目标数少于这个数时,提醒指标波动大


@dataclass
class Round:
    index: int
    pool: int  # 这一轮开始时还没有用上的无标注图片数
    selected: int = 0  # 这一轮挑中的图片数
    pseudo_boxes: int = 0  # 挑中的图上一共多少个伪标签框
    skipped_ambiguous: int = 0  # 因为有「拿不准」的检出而没用的图片数
    skipped_empty: int = 0  # 没有任何有把握的检出而没用的图片数
    unreadable: int = 0  # 读不出来的图片数
    train_images: int = 0  # 这一轮训练用了多少张图(人工标注的 + 伪标签的)
    before: float | None = None  # 换代之前的 mAP50-95
    after: float | None = None
    accepted: bool = False
    weights: str | None = None
    note: str = ""


@dataclass
class Summary:
    data: str
    start_weights: str
    final_weights: str
    start_map: float
    final_map: float
    excluded_known: int = 0  # 因为已经在数据集里(内容相同)而排除的无标注图
    test_start_map: float | None = None  # data.yaml 有 test 划分时:起点模型在测试集上的 mAP50-95
    test_final_map: float | None = None
    rounds: list[Round] = field(default_factory=list)


def select_confident(
    found: dict[Path, list[Box]], accept: float, ambiguous: float
) -> tuple[dict[Path, list[Box]], int, int]:
    """从预测结果里挑出「有把握」的图。

    返回 (挑中的图 → 框, 因为有拿不准的检出而跳过的张数, 没有可用检出的张数)。
    """
    chosen: dict[Path, list[Box]] = {}
    skipped_ambiguous = skipped_empty = 0
    for path, boxes in found.items():
        confident = [box for box in boxes if box.conf >= accept]
        unsure = [box for box in boxes if ambiguous <= box.conf < accept]
        if unsure:
            skipped_ambiguous += 1
        elif not confident:
            skipped_empty += 1
        else:
            chosen[path] = confident
    return chosen, skipped_ambiguous, skipped_empty


def judge(
    candidate: Metrics, best: Metrics, min_gain: float, max_class_drop: float
) -> tuple[bool, str]:
    """新模型要不要换上去。返回 (换不换, 一句理由)。

    两个条件都满足才换:整体的 mAP50-95 至少高出 min_gain;没有明显变差的地方(哪个类别的
    mAP50-95、或者照服务的方式实际预测时的召回率 / 精确率,比原来低出 max_class_drop 以上,
    见 clearly_worse)。
    """
    change = f"mAP50-95 {best.map50_95:.3f} → {candidate.map50_95:.3f}"
    if candidate.map50_95 < best.map50_95 + min_gain:
        return False, f"{change},没有高出 {min_gain},保留原来的模型"
    worse = clearly_worse(candidate, best, max_class_drop)
    if worse:
        return False, f"{change},但{worse[0]};保留原来的模型"
    return True, f"{change},换上新模型"


def exclude_known_images(pool: list[Path], config: DatasetConfig) -> tuple[list[Path], int]:
    """去掉内容与数据集里某张图完全相同的无标注图。返回 (剩下的图, 去掉了多少张)。

    最常见的情形:「没有标注的图」目录就是当初挑图去标注的那个原始目录,里面包含验证集的图。
    这些图要是带着伪标签进了训练集,验证指标就不可信了。
    """
    known: set[str] = set()
    for directories in config.splits.values():
        for directory in directories:
            for image in list_images(directory):
                known.add(_digest(image))
    kept = [image for image in pool if _digest(image) not in known]
    return kept, len(pool) - len(kept)


def _digest(path: Path) -> str:
    try:
        return content_digest(path.read_bytes())
    except OSError:
        return f"读不出来:{path}"  # 读不出来的文件各算各的,不会被当成同一张图


def build_round_dataset(
    out: Path, data_yaml: Path, pseudo: dict[Path, list[Box]]
) -> tuple[Path, int]:
    """组出这一轮的数据集,返回 (data.yaml, 训练图片数)。

    - 人工标注的训练集、验证集:直接引用原来的目录,不复制;
    - 挑中的无标注图:连同模型给的标签复制到 out 下面,按序号重新命名(不同目录里的同名文件、
      只是扩展名不同的文件,都不会互相覆盖)。

    用复制而不是链接:训练框架会就地改写某些图片(比如把结尾不完整的 JPEG「修好」再存回去),
    用链接的话被改写的就是原图。没有标注的原图不会被改动,旁边也不会多出任何文件。
    """
    config = load_data_yaml(data_yaml)
    images_dir = out / "images" / "train"
    labels_dir = out / "labels" / "train"
    for directory in (images_dir, labels_dir):
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True)
    for number, (image, boxes) in enumerate(sorted(pseudo.items())):
        stem = f"pseudo{number:05d}_{image.stem}"
        shutil.copyfile(image, images_dir / f"{stem}{image.suffix}")
        text = "".join(box.label_row() + "\n" for box in boxes)
        (labels_dir / f"{stem}.txt").write_text(text, encoding="utf-8")

    human_dirs = [directory.resolve() for directory in config.splits["train"]]
    human = sum(len(list_images(directory)) for directory in human_dirs)
    # 验证集只用人工标注的图把关,一张伪标签都不掺
    val_dirs = [str(directory.resolve()) for directory in config.splits["val"]]
    yaml_path = out / "data.yaml"
    write_data_yaml(
        yaml_path,
        config.names,
        train=[*(str(directory) for directory in human_dirs), "images/train"],
        val=val_dirs[0] if len(val_dirs) == 1 else val_dirs,
    )
    return yaml_path, human + len(pseudo)


def _nothing_selected(record: Round, start: Metrics, accept: float, ambiguous: float) -> str:
    """一张图都没挑中时,说清楚原因和该怎么办。"""
    looked = record.pool - record.unreadable
    lines = [f"没有一张图是模型有把握的,这一轮不训练({looked} 张里:"]
    lines[0] += (
        f"{record.skipped_ambiguous} 张有置信度在 {ambiguous}~{accept} 之间、拿不准的检出,"
        f"{record.skipped_empty} 张没有置信度达到 {accept} 的检出)。"
    )
    if record.skipped_ambiguous >= record.skipped_empty:
        if start.precision_at_conf is not None and start.recall_at_conf is not None:
            how_good = (
                f"按服务默认门槛 {SERVICE_CONF} 调用,它在验证集上报出来的框只有 "
                f"{start.precision_at_conf:.0%} 是对的、找到了 {start.recall_at_conf:.0%} 的目标"
            )
        else:
            how_good = f"它在验证集上的精确率是 {start.precision:.2f}、召回率是 {start.recall:.2f}"
        lines.append(
            f"多数图上模型都拿不准,通常是起点模型还不够好({how_good}),"
            "或者这些图和训练用的图差别比较大。"
        )
        lines.append(
            "建议先把模型练好:轮数不够就多练一些轮数(图片少的时候尤其需要);"
            "还不行再多标一些图——auto_label.py 预标注、人工修正,比从零开始标快得多。"
        )
    else:
        lines.append(
            "多数图上模型什么都没检出:这些图里可能本来就没有要找的目标,"
            "或者它们和训练用的图不是同一类画面。"
        )
    return "\n".join(lines)


def self_train(
    data: Path,
    unlabeled: Path,
    weights: Path,
    out: Path,
    *,
    rounds: int = 3,
    accept: float = 0.8,
    ambiguous: float = 0.25,
    min_gain: float = 0.005,
    max_class_drop: float = 0.05,
    epochs: int = 50,
    imgsz: int | None = None,
    device: str | None = None,
    batch: int | None = None,
    workers: int | None = None,
    seed: int = 0,
) -> Summary:
    config = load_data_yaml(data)
    report = check_dataset(data)
    if report.errors:
        raise ToolError(
            f"数据集有 {len(report.errors)} 处错误,没有开始。"
            f"先看看哪里错了:uv run python training/check_dataset.py --data {data}"
        )
    pool, known = exclude_known_images(images_in(unlabeled), config)
    if known:
        print(f"没有标注的图里有 {known} 张已经在数据集里(内容完全相同),不再使用。")
    if not pool:
        raise ToolError("没有标注的图全都已经在数据集里了,没有可以用来扩充训练集的图")
    out.mkdir(parents=True, exist_ok=True)

    def evaluate(target: Path, split: str = "val") -> Metrics:
        return evaluate_weights(
            target, data, imgsz=imgsz, device=device, workers=workers, split=split
        )

    best = weights
    start_metrics = best_metrics = evaluate(best)
    print(f"起点:{best}")
    print(format_metrics(best_metrics))
    instances = sum(row.instances for row in best_metrics.classes)
    if instances < _SMALL_VAL:
        print(
            f"\n提醒:验证集一共只有 {instances} 个目标,指标的波动可能比 --min-gain 还大,"
            "「更好 / 更差」的结论不太可靠;多标一些验证图会更稳。"
        )
    summary = Summary(
        data=str(config.yaml_path),
        start_weights=str(best),
        final_weights=str(best),
        start_map=best_metrics.map50_95,
        final_map=best_metrics.map50_95,
        excluded_known=known,
    )

    def save() -> None:  # 每一轮都存一次:中途断了,前面几轮的结果还在
        summary.final_weights = str(best)
        summary.final_map = best_metrics.map50_95
        (out / "summary.json").write_text(
            json.dumps(asdict(summary), ensure_ascii=False, indent=2), encoding="utf-8"
        )

    used: dict[Path, list[Box]] = {}
    unreadable: set[Path] = set()
    for index in range(1, rounds + 1):
        remaining = [path for path in pool if path not in used and path not in unreadable]
        print(f"\n===== 第 {index} 轮:还有 {len(remaining)} 张没有标注的图 =====")
        record = Round(index=index, pool=len(remaining), before=best_metrics.map50_95)
        summary.rounds.append(record)
        if not remaining:
            record.note = "没有标注的图已经用完"
            print(record.note)
            break
        model, _names = load_detector(best)
        found = predict_boxes(
            model, remaining, conf=ambiguous, imgsz=imgsz, device=device, batch=batch or 16
        )
        failed = [path for path in remaining if path not in found]
        unreadable.update(failed)
        chosen, record.skipped_ambiguous, record.skipped_empty = select_confident(
            found, accept, ambiguous
        )
        record.unreadable = len(failed)
        record.selected = len(chosen)
        record.pseudo_boxes = sum(len(boxes) for boxes in chosen.values())
        print(
            f"挑中 {record.selected} 张(共 {record.pseudo_boxes} 个框);"
            f"有拿不准的检出而没用的 {record.skipped_ambiguous} 张,"
            f"没有可用检出的 {record.skipped_empty} 张"
            + (f",读不出来的 {record.unreadable} 张" if failed else "")
        )
        if not chosen:
            record.note = "没有挑出新的图,停止"
            print(_nothing_selected(record, start_metrics, accept, ambiguous))
            break

        round_dir = out / f"round{index}"
        round_yaml, record.train_images = build_round_dataset(
            round_dir / "dataset", data, {**used, **chosen}
        )
        previous = out / f"round{index - 1}" / "dataset"
        if previous.is_dir():
            shutil.rmtree(previous)  # 上一轮挑中的图都在这一轮里,不留两份
        save()
        result = train_model(
            round_yaml,
            weights=str(best),
            epochs=epochs,
            imgsz=imgsz,
            device=device,
            batch=batch,
            workers=workers,
            seed=seed,
            project=round_dir,
            name="train",
            exist_ok=True,
            quiet=True,
        )
        # 新旧两个模型都按原始的 data.yaml 评估,口径完全相同
        candidate = evaluate(result.best)
        record.after = candidate.map50_95
        record.weights = str(result.best)
        print("\n这一轮训练出的模型(括号里是相对当前最好模型的变化):")
        print(format_metrics(candidate, best_metrics))
        record.accepted, record.note = judge(candidate, best_metrics, min_gain, max_class_drop)
        print(f"\n{record.note}")
        if not record.accepted:
            break
        used.update(chosen)
        best, best_metrics = result.best, candidate
        save()

    if "test" in config.splits and str(best) != str(weights):
        summary.test_start_map = evaluate(weights, "test").map50_95
        summary.test_final_map = evaluate(best, "test").map50_95
    save()
    return summary


def main(argv: list[str] | None = None) -> int:
    make_stdout_safe()
    parser = argparse.ArgumentParser(description="伪标签自训练:用没有标注的图扩充训练集")
    parser.add_argument("--data", required=True, help="人工标注的数据集的 data.yaml")
    parser.add_argument("--unlabeled", required=True, help="没有标注的图片目录")
    parser.add_argument("--weights", required=True, help="起点:在这个数据集上训练过的权重")
    parser.add_argument("--out", required=True, help="输出目录(每一轮的数据集、训练产物、总结)")
    parser.add_argument("--rounds", type=int, default=3, help="最多几轮(默认 3)")
    parser.add_argument(
        "--accept", type=float, default=0.8, help="置信度不低于它的检出才当作伪标签(默认 0.8)"
    )
    parser.add_argument(
        "--ambiguous",
        type=float,
        default=0.25,
        help="置信度在它和 --accept 之间的检出算「拿不准」,有这种检出的图整张不用(默认 0.25)",
    )
    parser.add_argument(
        "--min-gain",
        type=float,
        default=0.005,
        help="mAP50-95 至少高出多少才换上新模型(默认 0.005)",
    )
    parser.add_argument(
        "--max-class-drop",
        type=float,
        default=0.05,
        help="任何一个类别的 mAP50-95、或照服务的方式(默认门槛)预测时的召回率 / 精确率,"
        "比原来低出这么多就不换上新模型(默认 0.05)",
    )
    parser.add_argument("--epochs", type=int, default=50, help="每一轮训练多少轮(默认 50)")
    parser.add_argument(
        "--imgsz", type=int, default=None, help="分辨率(默认用起点权重训练时的分辨率)"
    )
    parser.add_argument("--device", default=None, help="计算设备:GPU 编号或 cpu;默认自动选择")
    parser.add_argument("--batch", type=int, default=None, help="每批多少张图")
    parser.add_argument("--workers", type=int, default=None, help="读数据的进程数")
    parser.add_argument("--seed", type=int, default=0, help="随机种子(默认 0)")
    args = parser.parse_args(argv)
    if not 0 < args.ambiguous < args.accept <= 1:
        parser.error("要求 0 < --ambiguous < --accept <= 1")
    if args.rounds < 1:
        parser.error("--rounds 至少是 1")
    if args.max_class_drop < 0:
        parser.error("--max-class-drop 不能是负数")

    try:
        summary = self_train(
            Path(args.data),
            Path(args.unlabeled),
            Path(args.weights),
            Path(args.out),
            rounds=args.rounds,
            accept=args.accept,
            ambiguous=args.ambiguous,
            min_gain=args.min_gain,
            max_class_drop=args.max_class_drop,
            epochs=args.epochs,
            imgsz=args.imgsz,
            device=args.device,
            batch=args.batch,
            workers=args.workers,
            seed=args.seed,
        )
    except (ToolError, DatasetError) as exc:
        print(f"错误:{exc}")
        return 1

    print("\n================ 自训练结束 ================")
    for record in summary.rounds:
        outcome = f"挑中 {record.selected} 张,{record.note}" if record.selected else record.note
        print(f"第 {record.index} 轮:{outcome}")
    print(f"最终模型:{summary.final_weights}")
    print(f"验证集 mAP50-95:{summary.start_map:.3f} → {summary.final_map:.3f}")
    if summary.test_start_map is not None and summary.test_final_map is not None:
        print(
            f"测试集 mAP50-95:{summary.test_start_map:.3f} → {summary.test_final_map:.3f}"
            "(这份数据全程没有参与挑选)"
        )
    print(f"每一轮的记录:{Path(args.out) / 'summary.json'}")
    if summary.final_weights == summary.start_weights:
        print("自训练没有带来提升,模型没有变。")
    else:
        print("\n下一步,登记到服务:")
        print(
            f"  uv run python training/register_model.py --weights {summary.final_weights} "
            f"--name 模型名 --data {args.data}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
