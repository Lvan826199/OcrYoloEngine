"""预标注:让模型先把框画出来,人只做检查和修正,不用从零开始一张张标。

两种用法:
  # 1. 还没有自己的模型:用开放词汇模型,拿文字描述当类别(不用训练)
  uv run python training/auto_label.py --images raw/ --out labeled/ \\
      --weights yolov8s-worldv2.pt --prompts "red button,gold coin"

  # 2. 已经有一个训练过的模型:拿它给新收集的图预标注
  uv run python training/auto_label.py --images raw/ --out labeled/ \\
      --weights models_store/game_a-v1.pt

产出(都在 --out 目录下):
  labels/<图片名>.txt   YOLO 格式的标签,每张图一个(没有检出的是空文件)
  classes.txt           类别名,每行一个,行号就是类别索引(标注工具直接认这个文件)
  review.txt            建议重点检查的图:没有检出的、有低置信度检出的、读不出来的
  report.json           每张图的检出数与置信度

预标注一定要人工复核:模型会漏标、错标、框不准;带着这些错误训练,新模型会把错误学进去。
复核完之后用 split_dataset.py 划分成训练集和验证集。

开放词汇模型对提示词的措辞很敏感:同一个目标,换个说法可能从「一个都检不出」变成「全都检出」。
跑完先看每个类别检出了多少个;某个类别是 0,就换几种说法、或者把 --conf 调低再试。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from _common import DatasetError, load_data_yaml, make_stdout_safe
from _yolo import ToolError, images_in, load_detector, predict_boxes, require_same_classes


def main(argv: list[str] | None = None) -> int:
    make_stdout_safe()
    parser = argparse.ArgumentParser(description="预标注:模型先画框,人工只做复核")
    parser.add_argument("--images", required=True, help="待标注的图片目录")
    parser.add_argument("--out", required=True, help="输出目录")
    parser.add_argument("--weights", required=True, help="用来预标注的权重")
    parser.add_argument(
        "--prompts", help="文字提示词,逗号分隔(用开放词汇模型时给出;顺序就是类别索引)"
    )
    parser.add_argument(
        "--data", help="训练那个模型用的 data.yaml:类别名从这里取(不给就用权重里自带的类别名)"
    )
    parser.add_argument(
        "--conf", type=float, default=0.25, help="低于这个置信度的检出不要(默认 0.25)"
    )
    parser.add_argument(
        "--review-below",
        type=float,
        default=0.5,
        help="图里有置信度低于这个值的检出,就列入重点检查清单(默认 0.5)",
    )
    parser.add_argument(
        "--imgsz", type=int, default=None, help="推理分辨率(默认用权重训练时的分辨率)"
    )
    parser.add_argument("--device", default=None, help="计算设备:GPU 编号或 cpu;默认自动选择")
    parser.add_argument("--overwrite", action="store_true", help="输出目录里已有标签时覆盖")
    args = parser.parse_args(argv)
    if not 0 < args.conf < 1 or not 0 < args.review_below <= 1:
        parser.error("--conf 与 --review-below 应该在 0 到 1 之间")
    if args.prompts and args.data:
        parser.error("--prompts 与 --data 不能同时用:用提示词时,类别就是提示词本身")

    out = Path(args.out)
    labels_dir = out / "labels"
    if labels_dir.is_dir() and any(labels_dir.iterdir()) and not args.overwrite:
        print(
            f"错误:{labels_dir} 里已经有标签了。人工改过的标签不该被覆盖;"
            "确实要重来的话加 --overwrite。"
        )
        return 1
    prompts = [item.strip() for item in args.prompts.split(",")] if args.prompts else None
    if prompts is not None and (not prompts or any(not item for item in prompts)):
        print("错误:--prompts 里有空的提示词")
        return 1

    try:
        images = images_in(args.images)
        stems = [path.stem for path in images]
        duplicated = sorted({stem for stem in stems if stems.count(stem) > 1})
        if duplicated:
            raise ToolError(
                f"有图片只是扩展名不同、名字相同(如 {duplicated[0]}),"
                "它们会争用同一个标签文件;请先改名"
            )
        model, names = load_detector(args.weights, prompts)
        if args.data:
            data_names = load_data_yaml(args.data).names
            require_same_classes(names, data_names, args.weights)
            names = data_names
        found = predict_boxes(model, images, conf=args.conf, imgsz=args.imgsz, device=args.device)
    except (ToolError, DatasetError) as exc:
        print(f"错误:{exc}")
        return 1

    labels_dir.mkdir(parents=True, exist_ok=True)
    review: list[str] = []
    report: list[dict[str, object]] = []
    per_class = dict.fromkeys(names, 0)
    unreadable = 0
    total = 0
    for path in images:
        if path not in found:  # 框架读不出这张图:不写标签(空标签的意思是「图里没有目标」)
            unreadable += 1
            review.append(f"{path.name}\t读不出来(文件损坏或不是图片)")
            report.append({"image": path.name, "readable": False})
            continue
        boxes = found[path]
        text = "".join(box.label_row() + "\n" for box in boxes)
        (labels_dir / f"{path.stem}.txt").write_text(text, encoding="utf-8")
        total += len(boxes)
        for box in boxes:
            per_class[box.cls] = per_class.get(box.cls, 0) + 1
        lowest = min((box.conf for box in boxes), default=None)
        if lowest is None:
            review.append(f"{path.name}\t没有检出")
        elif lowest < args.review_below:
            review.append(f"{path.name}\t最低置信度 {lowest:.2f}")
        report.append(
            {
                "image": path.name,
                "readable": True,
                "boxes": len(boxes),
                "confidences": [round(box.conf, 4) for box in boxes],
            }
        )
    (out / "classes.txt").write_text(
        "".join(f"{names[index]}\n" for index in sorted(names)), encoding="utf-8"
    )
    (out / "review.txt").write_text("".join(line + "\n" for line in review), encoding="utf-8")
    (out / "report.json").write_text(
        json.dumps(
            {"weights": str(args.weights), "conf": args.conf, "images": report},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    labeled = len(images) - unreadable
    print(f"预标注完成:{labeled} 张图,共 {total} 个框,标签在 {labels_dir}")
    for index in sorted(names):
        print(f"  {index} {names[index]}: {per_class.get(index, 0)} 个")
    if unreadable:
        print(f"有 {unreadable} 张图读不出来(文件损坏或不是图片),没有给它们写标签")
    print(f"建议重点检查 {len(review)} 张(清单与原因在 {out / 'review.txt'})")
    missing = [names[index] for index in sorted(names) if not per_class.get(index)]
    if missing and labeled:
        print(f"\n注意:这些类别一个都没检出:{', '.join(missing)}")
        if prompts:
            print("  开放词汇模型对措辞很敏感:换几种说法(颜色 + 形状、更常见的名词),")
            print("  或者把 --conf 调低再试;还是不行,就先手工标几十张、训练一个模型,")
            print("  再用训练出来的模型预标注。")
        else:
            print("  这批图里可能确实没有这些目标;如果有,说明模型还认不出它们,这些要人工标。")
    print("\n下一步:")
    print("  1. 用标注工具打开图片目录和上面的标签目录,逐张检查、修正(类别文件是 classes.txt)")
    print("  2. 复核完之后划分数据集:")
    print(
        f"     uv run python training/split_dataset.py --images {args.images} "
        f"--labels {labels_dir} --classes-file {out / 'classes.txt'} --out dataset"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
