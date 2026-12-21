"""评估一份权重,或者比较新旧两份权重:上线之前看清楚新模型是不是真的更好。

评估用的是数据集里人工标注的验证集(训练时没见过的图),逐个类别给出精确率、召回率、
mAP50 和 mAP50-95,以及照服务的方式(默认置信度门槛)实际预测时的精确率与召回率。

比较两个模型时:mAP50-95 更高(它对框的位置准不准更敏感),并且没有明显变差的地方
(某个类别的 mAP50-95,或者照服务的方式预测时的精确率 / 召回率,低出 0.05 以上),才算更好。

用法:
  uv run python training/evaluate.py --weights best.pt --data dataset/data.yaml
  uv run python training/evaluate.py --weights 新.pt --compare 旧.pt --data dataset/data.yaml

  加 --require-better 时,新模型没有更好就以退出码 1 结束(方便写进脚本里把关)。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from _common import DatasetError, make_stdout_safe
from _yolo import Metrics, ToolError, clearly_worse, evaluate_weights, format_metrics


def verdict(current: Metrics, baseline: Metrics) -> tuple[bool, str]:
    """新权重算不算更好。返回 (算不算, 结论)。标准与自训练决定换不换模型时相同。"""
    change = f"{baseline.map50_95:.3f} → {current.map50_95:.3f}"
    if current.map50_95 < baseline.map50_95:
        return False, f"新权重更差(mAP50-95 {change})"
    if current.map50_95 == baseline.map50_95:
        return False, f"两份权重的 mAP50-95 相同({current.map50_95:.3f})"
    worse = clearly_worse(current, baseline)
    if worse:
        return False, f"新权重的 mAP50-95 更高({change}),但{';'.join(worse)};不建议换上去"
    return True, f"新权重更好(mAP50-95 {change})"


def main(argv: list[str] | None = None) -> int:
    make_stdout_safe()
    parser = argparse.ArgumentParser(description="评估权重,或比较新旧两份权重")
    parser.add_argument("--weights", required=True, help="要评估的权重(比较时是新的那份)")
    parser.add_argument("--compare", help="拿来比较的另一份权重(旧的那份)")
    parser.add_argument("--data", required=True, help="数据集的 data.yaml")
    parser.add_argument("--split", default="val", help="用哪个划分评估(默认 val)")
    parser.add_argument(
        "--imgsz",
        type=int,
        default=None,
        help="评估分辨率(默认用这份权重训练时的分辨率,服务推理时用的也是它)",
    )
    parser.add_argument("--device", default=None, help="计算设备:GPU 编号或 cpu;默认自动选择")
    parser.add_argument("--workers", type=int, default=None, help="读数据的进程数(默认 8)")
    parser.add_argument("--json", help="把指标另存为 JSON 文件")
    parser.add_argument(
        "--require-better",
        action="store_true",
        help="与 --compare 一起用:新权重没有更好时退出码为 1"
        "(mAP50-95 没有更高,或者有明显变差的地方)",
    )
    args = parser.parse_args(argv)
    if args.require_better and not args.compare:
        parser.error("--require-better 要和 --compare 一起用")

    options = {
        "imgsz": args.imgsz,
        "device": args.device,
        "split": args.split,
        "workers": args.workers,
    }
    try:
        current = evaluate_weights(args.weights, args.data, **options)
        baseline = evaluate_weights(args.compare, args.data, **options) if args.compare else None
    except (ToolError, DatasetError) as exc:
        print(f"错误:{exc}")
        return 1

    better = False
    print(f"数据集:{current.data}({args.split},{current.images} 张图)")
    if baseline is None:
        print(f"权重:{current.weights}\n")
        print(format_metrics(current))
    else:
        print(f"新:{current.weights}\n旧:{baseline.weights}\n")
        print("新权重的指标(括号里是相对旧权重的变化):")
        print(format_metrics(current, baseline))
        better, conclusion = verdict(current, baseline)
        print(f"\n结论:{conclusion}")

    if current.dataset_errors:
        print(
            f"\n提醒:数据集体检发现 {current.dataset_errors} 处错误。有问题的图会被训练框架丢掉,"
            "上面的指标只算了剩下的图。"
            f"\n      看看哪里错了:uv run python training/check_dataset.py --data {args.data}"
        )

    if args.json:
        payload = {"current": current.to_dict()}
        if baseline is not None:
            payload["baseline"] = baseline.to_dict()
        Path(args.json).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    if args.require_better and not better:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
