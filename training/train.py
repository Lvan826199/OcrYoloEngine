"""训练 YOLO 检测模型(基于 ultralytics)。与服务隔离,服务运行时不导入本文件。

比直接调 ultralytics 多做三件事:

1. 训练之前先做数据集体检(training/check_dataset.py):数据有错就不开练,免得白等;
2. 训练完用最优权重在验证集上评估一遍,逐个类别打印指标,并写进产物目录的 metrics.json;
3. 加 --register 名字 时一步登记到服务(拷权重 + 改 configs/models.yaml,类别不用手抄)。

用法:
  uv run python training/train.py --data dataset/data.yaml --epochs 100
  uv run python training/train.py --data dataset/data.yaml --register game_a
  uv run python training/train.py --resume runs/detect/train/weights/last.pt   # 接着上次的练
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from _common import DatasetError, load_data_yaml, make_stdout_safe
from _yolo import ToolError, format_metrics, train_model
from check_dataset import check_dataset, format_report
from register_model import RegisterError, announce, register_model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="训练 YOLO 检测模型")
    parser.add_argument("--data", help="数据集的 data.yaml")
    parser.add_argument("--weights", default="yolov8n.pt", help="预训练权重(训练的起点)")
    parser.add_argument("--epochs", type=int, default=100, help="训练轮数(默认 100)")
    parser.add_argument(
        "--imgsz",
        type=int,
        default=None,
        help="训练分辨率(默认沿用起点权重训练时的分辨率;官方预训练权重是 640)",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="计算设备:GPU 编号(如 0)或 cpu;默认自动选择(有 GPU 用 GPU,否则 CPU)",
    )
    parser.add_argument(
        "--batch", type=int, default=None, help="每批多少张图(默认 16;显存不够就调小)"
    )
    parser.add_argument(
        "--patience", type=int, default=None, help="验证指标连续这么多轮不涨就提前停(默认 100)"
    )
    parser.add_argument("--workers", type=int, default=None, help="读数据的进程数(默认 8)")
    parser.add_argument("--seed", type=int, default=0, help="随机种子(默认 0)")
    parser.add_argument(
        "--project", default="runs/detect", help="产物放在哪个目录下(默认 runs/detect)"
    )
    parser.add_argument(
        "--name", default="train", help="这次训练的名字(产物子目录,重名时自动加序号)"
    )
    parser.add_argument(
        "--resume", help="上次训练留下的 last.pt:从中断的地方接着练(其他训练参数沿用上次的)"
    )
    parser.add_argument("--skip-check", action="store_true", help="跳过训练前的数据集体检")
    group = parser.add_argument_group("训练完登记到服务(可选)")
    group.add_argument("--register", metavar="模型名", help="训练完把最优权重登记到服务,用这个名字")
    group.add_argument("--version", help="登记的版本号;默认 v1,已登记过的自动加一")
    group.add_argument("--models-config", default="configs/models.yaml", help="模型配置文件")
    group.add_argument("--store", default="models_store", help="权重存放目录")
    group.add_argument(
        "--notify", help="运行中的服务地址(如 http://127.0.0.1:8000),登记后让它重新读取配置"
    )
    group.add_argument(
        "--api-key", default=os.environ.get("OYE_API_KEY"), help="服务开了密钥验证时用"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    make_stdout_safe()
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.resume and not args.data:
        parser.error("请用 --data 指定数据集的 data.yaml(或者用 --resume 接着上次的训练)")
    if args.register and not args.data:
        parser.error("--register 需要同时给出 --data(类别列表从 data.yaml 里取)")

    if args.data and not args.skip_check:
        try:
            report = check_dataset(args.data)
        except DatasetError as exc:
            print(f"错误:{exc}")
            return 1
        print(format_report(report))
        print()
        if report.errors:
            print("数据集有错误,没有开始训练。修正之后再来;确实要照练的话加 --skip-check。")
            return 1

    try:
        if args.resume:
            result = train_model(args.data or "", weights=args.resume, resume=True)
        else:
            result = train_model(
                args.data,
                weights=args.weights,
                epochs=args.epochs,
                imgsz=args.imgsz,
                device=args.device,
                batch=args.batch,
                patience=args.patience,
                workers=args.workers,
                seed=args.seed,
                project=args.project,
                name=args.name,
            )
    except (ToolError, DatasetError) as exc:
        print(f"错误:{exc}")
        return 1

    print("\n================ 训练完成 ================")
    print(f"最优权重:{result.best}")
    print(f"训练产物:{result.run_dir}(指标另存在 metrics.json)")
    print(f"\n验证集({result.metrics.images} 张图)上的指标:")
    print(format_metrics(result.metrics))

    if args.register:
        classes = load_data_yaml(args.data).names
        try:
            done = register_model(
                result.best,
                args.register,
                classes,
                version=args.version,
                config_path=Path(args.models_config),
                store=Path(args.store),
            )
        except RegisterError as exc:
            print(f"\n训练已完成,但登记失败:{exc}")
            return 1
        print()
        return announce(done, classes, args.notify, args.api_key)

    print("\n下一步,登记到服务:")
    print(
        f"  uv run python training/register_model.py --weights {result.best} "
        f"--name 模型名 --data {args.data or 'data.yaml'}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
