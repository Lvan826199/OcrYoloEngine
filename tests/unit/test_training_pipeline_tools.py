"""训练、评估、预标注、自训练这几个脚本里不需要训练框架的部分:真实文件 + 像用户一样运行脚本。

真正训练模型的整条链路(训练 → 评估 → 登记 → 服务检出、预标注、自训练一轮)需要 torch 与
ultralytics,默认测试环境不装;它们在 tests/smoke/test_real_training.py 里用真实训练验证。
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from tests.fixtures.training_tools import (
    BOX,
    COIN,
    TRAINING,
    load_tool,
    make_dataset,
    run_tool,
    write_image,
)

HAS_ULTRALYTICS = importlib.util.find_spec("ultralytics") is not None
needs_missing_framework = pytest.mark.skipif(
    HAS_ULTRALYTICS, reason="这条用例验证的是「没装训练框架时怎么报错」;当前环境装了"
)


def _dataset(root: Path) -> Path:
    train = {f"t{i}": [BOX, COIN] for i in range(4)}
    val = {f"v{i}": [BOX, COIN] for i in range(2)}
    return make_dataset(root, train=train, val=val)


# ---------------------------------------------------------------------------
# 训练脚本:开练之前的把关
# ---------------------------------------------------------------------------


def test_train_refuses_a_broken_dataset_before_touching_the_framework(tmp_path):
    """数据有错就不开练:训练要等很久,错的数据练出来也没用。"""
    data = _dataset(tmp_path / "ds")
    (tmp_path / "ds" / "labels" / "train" / "t0.txt").write_text(
        "7 0.5 0.5 0.2 0.2\n"
    )  # 没有类别 7

    done = run_tool("train.py", "--data", data, "--epochs", "1")

    assert done.returncode == 1
    assert "类别" in done.stdout and "t0.txt" in done.stdout
    assert "数据集有错误,没有开始训练" in done.stdout
    assert "--skip-check" in done.stdout
    assert done.stderr == ""


def test_train_reports_a_missing_data_yaml(tmp_path):
    done = run_tool("train.py", "--data", tmp_path / "nope.yaml")

    assert done.returncode == 1
    assert "找不到数据集配置文件" in done.stdout


@needs_missing_framework
def test_train_says_how_to_install_the_framework_when_it_is_missing(tmp_path):
    data = _dataset(tmp_path / "ds")

    done = run_tool("train.py", "--data", data, "--epochs", "1")

    assert done.returncode == 1
    assert "数据集体检" in done.stdout  # 体检照常做完
    assert "没有安装 ultralytics" in done.stdout
    assert "uv sync --extra dev --extra yolo" in done.stdout
    assert "Traceback" not in done.stdout + done.stderr


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ([], "请用 --data 指定数据集的 data.yaml"),
        (["--resume", "last.pt", "--register", "m"], "--register 需要同时给出 --data"),
    ],
)
def test_train_argument_mistakes_are_explained(args, expected):
    done = run_tool("train.py", *args)

    assert done.returncode == 2
    assert expected in done.stderr


# ---------------------------------------------------------------------------
# 评估、预标注、自训练:参数与前置条件
# ---------------------------------------------------------------------------


def test_evaluate_require_better_needs_something_to_compare_with(tmp_path):
    done = run_tool("evaluate.py", "--weights", "a.pt", "--data", "d.yaml", "--require-better")

    assert done.returncode == 2
    assert "--require-better 要和 --compare 一起用" in done.stderr


@needs_missing_framework
def test_evaluate_says_how_to_install_the_framework_when_it_is_missing(tmp_path):
    data = _dataset(tmp_path / "ds")
    (tmp_path / "w.pt").write_bytes(b"x")

    done = run_tool("evaluate.py", "--weights", tmp_path / "w.pt", "--data", data)

    assert done.returncode == 1
    assert "没有安装 ultralytics" in done.stdout


def test_auto_label_never_overwrites_labels_that_may_have_been_corrected_by_hand(tmp_path):
    write_image(tmp_path / "raw" / "a.png")
    existing = tmp_path / "labeled" / "labels" / "a.txt"
    existing.parent.mkdir(parents=True)
    existing.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    done = run_tool(
        "auto_label.py", "--images", tmp_path / "raw", "--out", tmp_path / "labeled"
    , "--weights", "any.pt")  # fmt: skip

    assert done.returncode == 1
    assert "已经有标签了" in done.stdout and "--overwrite" in done.stdout
    assert existing.read_text(encoding="utf-8") == "0 0.5 0.5 0.2 0.2\n"


@pytest.mark.parametrize(
    ("setup", "extra", "expected"),
    [
        ("none", [], "图片目录不存在"),
        ("empty", [], "图片目录里没有图片"),
        ("same-stem", [], "名字相同"),
        ("one", ["--prompts", "coin,,boss"], "有空的提示词"),
    ],
)
def test_auto_label_problems_are_reported_before_loading_any_model(
    tmp_path, setup, extra, expected
):
    raw = tmp_path / "raw"
    if setup != "none":
        raw.mkdir()
    if setup in ("one", "same-stem"):
        write_image(raw / "a.png")
    if setup == "same-stem":
        write_image(raw / "a.jpg", seed=2)

    done = run_tool(
        "auto_label.py", "--images", raw, "--out", tmp_path / "out", "--weights", "any.pt", *extra
    )

    assert done.returncode == 1
    assert expected in done.stdout
    assert not (tmp_path / "out" / "labels").exists()


@pytest.mark.parametrize(
    "args",
    [["--accept", "0.3", "--ambiguous", "0.5"], ["--accept", "1.5"], ["--rounds", "0"]],
)
def test_self_train_rejects_thresholds_that_make_no_sense(args):
    done = run_tool(
        "self_train.py", "--data", "d.yaml", "--unlabeled", "u", "--weights", "w.pt", "--out", "o"
    , *args)  # fmt: skip

    assert done.returncode == 2
    assert "--ambiguous < --accept" in done.stderr or "--rounds 至少是 1" in done.stderr


# ---------------------------------------------------------------------------
# 自训练:哪些图算「有把握」
# ---------------------------------------------------------------------------


def _box(conf: float, cls: int = 0):
    return load_tool("_yolo").Box(cls, 0.5, 0.5, 0.2, 0.2, conf)


def test_only_images_whose_every_detection_is_confident_are_selected():
    select = load_tool("self_train").select_confident
    found = {
        Path("sure.png"): [_box(0.95), _box(0.81, cls=1)],
        Path("one-unsure.png"): [_box(0.95), _box(0.5)],  # 有一个拿不准的:整张不用
        Path("only-unsure.png"): [_box(0.4)],
        Path("nothing.png"): [],
        Path("noise-only.png"): [_box(0.1)],  # 低于「拿不准」的下限:当作没有检出
        Path("sure-plus-noise.png"): [_box(0.9), _box(0.1)],  # 噪声不算拿不准,但也不当标签
        Path("exactly-at-accept.png"): [_box(0.8)],
        Path("exactly-at-ambiguous.png"): [_box(0.9), _box(0.25)],  # 下限本身算拿不准
    }

    chosen, skipped_ambiguous, skipped_empty = select(found, accept=0.8, ambiguous=0.25)

    assert {path.name: [box.conf for box in boxes] for path, boxes in chosen.items()} == {
        "sure.png": [0.95, 0.81],
        "sure-plus-noise.png": [0.9],
        "exactly-at-accept.png": [0.8],
    }
    assert skipped_ambiguous == 3  # one-unsure、only-unsure、exactly-at-ambiguous
    assert skipped_empty == 2  # nothing、noise-only


def test_round_dataset_adds_pseudo_labels_to_training_and_keeps_validation_human_only(tmp_path):
    data = _dataset(tmp_path / "ds")
    pool = tmp_path / "pool"
    write_image(pool / "u1.png", seed=101)
    write_image(pool / "u2.jpg", seed=102)
    tool = load_tool("self_train")
    pseudo = {
        pool / "u1.png": [_box(0.9), _box(0.85, cls=1)],
        pool / "u2.jpg": [_box(0.99)],
    }
    before = {path: path.read_bytes() for path in sorted((tmp_path / "ds").rglob("*"))
              if path.is_file()}  # fmt: skip

    round_yaml, train_images = tool.build_round_dataset(tmp_path / "round1", data, pseudo)

    assert train_images == 4 + 2
    # 挑中的图复制到这一轮的目录里,带着模型给的标签
    copies = tmp_path / "round1" / "images" / "train"
    assert sorted(p.name for p in copies.iterdir()) == ["pseudo00000_u1.png", "pseudo00001_u2.jpg"]
    labels = tmp_path / "round1" / "labels" / "train"
    assert (labels / "pseudo00000_u1.txt").read_text() == (
        "0 0.500000 0.500000 0.200000 0.200000\n1 0.500000 0.500000 0.200000 0.200000\n"
    )
    assert (labels / "pseudo00001_u2.txt").read_text().count("\n") == 1
    assert (copies / "pseudo00000_u1.png").read_bytes() == (pool / "u1.png").read_bytes()
    # 是复制不是链接:训练框架就地改写副本时,动不到原图
    assert not (copies / "pseudo00000_u1.png").samefile(pool / "u1.png")
    # 原来的数据集、没有标注的图所在的目录:都没有被改动,也没有多出文件
    after = {path: path.read_bytes() for path in sorted((tmp_path / "ds").rglob("*"))
             if path.is_file()}  # fmt: skip
    assert after == before
    assert sorted(p.name for p in pool.iterdir()) == ["u1.png", "u2.jpg"]

    written = yaml.safe_load(round_yaml.read_text(encoding="utf-8"))
    # 人工标注的训练集原地引用;验证集只有人工标注的图
    assert [Path(entry) for entry in written["train"]] == [
        (tmp_path / "ds" / "images" / "train").resolve(),
        Path("images/train"),
    ]
    assert Path(written["val"]) == (tmp_path / "ds" / "images" / "val").resolve()
    assert written["names"] == {0: "enemy", 1: "coin"}
    # 组出来的数据集过得了体检:训练集 4 张人工标注 + 2 张伪标签,验证集是原来那 2 张
    report_file = tmp_path / "report.json"
    checked = run_tool("check_dataset.py", "--data", round_yaml, "--json", report_file)
    assert checked.returncode == 0, checked.stdout
    report = json.loads(report_file.read_text(encoding="utf-8"))
    assert {k: v["images"] for k, v in report["splits"].items()} == {"train": 6, "val": 2}
    assert report["splits"]["train"]["labeled"] == 6
    assert report["errors"] == []


def test_round_dataset_is_rebuilt_from_scratch_each_time(tmp_path):
    """同一个目录重复组装:上一次的伪标签不会留下来。"""
    data = _dataset(tmp_path / "ds")
    pool = tmp_path / "pool"
    write_image(pool / "u1.png", seed=101)
    write_image(pool / "u2.png", seed=102)
    tool = load_tool("self_train")

    tool.build_round_dataset(tmp_path / "round", data, {pool / "u1.png": [_box(0.9)]})
    _, count = tool.build_round_dataset(tmp_path / "round", data, {pool / "u2.png": [_box(0.9)]})

    assert count == 5
    for kind in ("images", "labels"):
        names = [p.stem for p in (tmp_path / "round" / kind / "train").iterdir()]
        assert names == ["pseudo00000_u2"], kind


def test_round_dataset_keeps_every_image_even_when_names_collide(tmp_path):
    """不同目录里的同名文件、只是扩展名不同的文件:各自留下,各自配着自己的标签。"""
    data = _dataset(tmp_path / "ds")
    pool = tmp_path / "pool"
    sources = {
        pool / "a" / "shot.png": 0.91,
        pool / "b" / "shot.png": 0.92,
        pool / "shot.jpg": 0.93,
    }
    for number, path in enumerate(sources):
        write_image(path, seed=200 + number)
    tool = load_tool("self_train")
    pseudo = {
        path: [tool.Box(0, conf - 0.5, 0.5, 0.2, 0.2, conf)] for path, conf in sources.items()
    }

    _, count = tool.build_round_dataset(tmp_path / "round", data, pseudo)

    assert count == 4 + 3
    images = sorted((tmp_path / "round" / "images" / "train").iterdir())
    label_of = {
        image.read_bytes(): (
            tmp_path / "round" / "labels" / "train" / f"{image.stem}.txt"
        ).read_text()
        for image in images
    }
    assert len(images) == len(label_of) == 3  # 三张图的内容各不相同,一张都没被覆盖
    for path, conf in sources.items():
        assert label_of[path.read_bytes()] == f"0 {conf - 0.5:.6f} 0.500000 0.200000 0.200000\n"


def test_unlabeled_images_already_in_the_dataset_are_left_out(tmp_path):
    """「没有标注的图」目录里混着已经标注过的图(最常见:它就是当初挑图去标的那个原始目录)。
    验证集的图要是带着伪标签进了训练集,把关用的指标就不可信了。"""
    data = _dataset(tmp_path / "ds")
    pool = tmp_path / "raw"
    write_image(pool / "new1.png", seed=301)
    write_image(pool / "new2.png", seed=302)
    for name, source in (("was_val.png", "val/v0.png"), ("was_train.png", "train/t1.png")):
        (pool / name).write_bytes((tmp_path / "ds" / "images" / source).read_bytes())
    tool = load_tool("self_train")
    config = load_tool("_common").load_data_yaml(data)

    kept, excluded = tool.exclude_known_images(sorted(pool.iterdir()), config)

    assert [path.name for path in kept] == ["new1.png", "new2.png"]
    assert excluded == 2


def test_self_train_stops_when_every_unlabeled_image_is_already_in_the_dataset(tmp_path):
    data = _dataset(tmp_path / "ds")

    done = run_tool(
        "self_train.py",
        *("--data", data, "--unlabeled", tmp_path / "ds" / "images" / "val"),
        *("--weights", "w.pt", "--out", tmp_path / "out"),
    )

    assert done.returncode == 1
    assert "有 2 张已经在数据集里" in done.stdout
    assert "没有可以用来扩充训练集的图" in done.stdout


def test_self_train_refuses_a_dataset_with_errors(tmp_path):
    data = _dataset(tmp_path / "ds")
    (tmp_path / "ds" / "labels" / "train" / "t0.txt").write_text("7 0.5 0.5 0.2 0.2\n")
    write_image(tmp_path / "pool" / "u.png", seed=9)

    done = run_tool(
        "self_train.py",
        *("--data", data, "--unlabeled", tmp_path / "pool"),
        *("--weights", "w.pt", "--out", tmp_path / "out"),
    )

    assert done.returncode == 1
    assert "数据集有 1 处错误,没有开始" in done.stdout
    assert "check_dataset.py" in done.stdout
    assert not (tmp_path / "out").exists()


# ---------------------------------------------------------------------------
# 自训练:新模型要不要换上去
# ---------------------------------------------------------------------------


def _two_class_metrics(tool, enemy: float | None, coin: float | None, overall: float):
    rows = [
        tool.ClassMetrics(0, "enemy", 10, 0.9, 0.9, 0.9, enemy),
        tool.ClassMetrics(1, "coin", 10, 0.9, 0.9, 0.9, coin),
    ]
    return tool.Metrics("w.pt", "d.yaml", "val", 640, 5, 0.9, 0.9, 0.9, overall, rows)


@pytest.mark.parametrize(
    ("before", "after", "accepted", "reason"),
    [
        ((0.60, 0.60, 0.60), (0.65, 0.63, 0.64), True, "0.600 → 0.640,换上新模型"),
        ((0.60, 0.60, 0.60), (0.601, 0.603, 0.602), False, "没有高出 0.005"),
        ((0.60, 0.60, 0.60), (0.55, 0.55, 0.55), False, "没有高出 0.005"),
        # 整体变好,但 coin 掉了 0.10:自训练把一个类别带偏了
        ((0.60, 0.60, 0.60), (0.80, 0.50, 0.65), False, "明显变差:coin(0.600 → 0.500)"),
        # 掉得不超过容许的幅度(默认 0.05):指标本身的波动,不拦
        ((0.60, 0.60, 0.60), (0.70, 0.56, 0.63), True, "换上新模型"),
        # 验证集里没有 coin(指标算不出来):只看算得出来的
        ((0.60, None, 0.60), (0.70, None, 0.70), True, "换上新模型"),
    ],
)
def test_new_model_replaces_the_old_one_only_when_it_is_really_better(
    before, after, accepted, reason
):
    yolo = load_tool("_yolo")
    judge = load_tool("self_train").judge

    verdict, why = judge(
        _two_class_metrics(yolo, *after),
        _two_class_metrics(yolo, *before),
        min_gain=0.005,
        max_class_drop=0.05,
    )

    assert verdict is accepted
    assert reason in why


def test_new_model_is_rejected_when_the_service_would_find_fewer_targets_with_it():
    """mAP 涨了,按服务默认门槛调用时能找到的目标却明显变少(模型的置信度整体变低了):
    换上去之后服务检出的反而更少,所以不换。"""
    yolo = load_tool("_yolo")
    judge = load_tool("self_train").judge
    before = _two_class_metrics(yolo, 0.60, 0.60, 0.60)
    after = _two_class_metrics(yolo, 0.70, 0.70, 0.70)
    before.recall_at_conf, after.recall_at_conf = 0.95, 0.60

    verdict, why = judge(after, before, min_gain=0.005, max_class_drop=0.05)

    assert verdict is False
    assert "按服务默认门槛 0.25 调用时的召回率 0.950 → 0.600" in why
    assert "保留原来的模型" in why
    after.recall_at_conf = 0.92  # 掉得不超过容许的幅度:指标本身的波动,不拦
    assert judge(after, before, min_gain=0.005, max_class_drop=0.05)[0] is True
    after.recall_at_conf = None  # 算不出来:只看算得出来的
    assert judge(after, before, min_gain=0.005, max_class_drop=0.05)[0] is True


def test_new_model_is_rejected_when_the_service_would_report_more_wrong_boxes_with_it():
    """mAP 涨了,按服务默认门槛调用时报出来的框里错的却明显变多:换上去之后调用方拿到的
    多余的框更多,所以不换。"""
    yolo = load_tool("_yolo")
    judge = load_tool("self_train").judge
    before = _two_class_metrics(yolo, 0.60, 0.60, 0.60)
    after = _two_class_metrics(yolo, 0.70, 0.70, 0.70)
    before.precision_at_conf, after.precision_at_conf = 0.97, 0.70

    verdict, why = judge(after, before, min_gain=0.005, max_class_drop=0.05)

    assert verdict is False
    assert "按服务默认门槛 0.25 调用时的精确率 0.970 → 0.700" in why
    assert "保留原来的模型" in why
    after.precision_at_conf = 0.93  # 掉得不超过容许的幅度:不拦
    assert judge(after, before, min_gain=0.005, max_class_drop=0.05)[0] is True
    after.precision_at_conf = None  # 新模型在默认门槛下一个框都不报时算不出来:由召回率那一条管
    assert judge(after, before, min_gain=0.005, max_class_drop=0.05)[0] is True


def test_evaluate_calls_new_weights_better_only_when_nothing_got_clearly_worse():
    """比较两份权重时的结论(以及 --require-better 的退出码)和自训练把关用的是同一套标准:
    mAP50-95 更高,并且没有哪个类别、按服务默认门槛调用时的精确率 / 召回率明显变差。"""
    yolo = load_tool("_yolo")
    verdict = load_tool("evaluate").verdict
    old = _two_class_metrics(yolo, 0.60, 0.60, 0.60)
    new = _two_class_metrics(yolo, 0.70, 0.70, 0.70)

    assert verdict(new, old) == (True, "新权重更好(mAP50-95 0.600 → 0.700)")
    assert verdict(old, new) == (False, "新权重更差(mAP50-95 0.700 → 0.600)")
    assert verdict(old, old) == (False, "两份权重的 mAP50-95 相同(0.600)")

    old.precision_at_conf, new.precision_at_conf = 0.97, 0.70
    better, text = verdict(new, old)
    assert better is False
    assert text == (
        "新权重的 mAP50-95 更高(0.600 → 0.700),"
        "但按服务默认门槛 0.25 调用时的精确率 0.970 → 0.700,明显变差;不建议换上去"
    )

    old.precision_at_conf = new.precision_at_conf = None
    lopsided = _two_class_metrics(yolo, 0.80, 0.50, 0.65)  # 整体更高,coin 掉了 0.10
    better, text = verdict(lopsided, old)
    assert better is False
    assert "这些类别明显变差:coin(0.600 → 0.500)" in text


def test_explanation_when_the_model_is_not_sure_about_any_image():
    """实测:练得不够的模型(mAP50-95 0.890,但按默认门槛报出来的框只有 17% 是对的)当起点,
    120 张图一张都挑不中。这时要说的是服务口径下的情况,先劝多练、再劝多标。"""
    tool = load_tool("self_train")
    start = _two_class_metrics(load_tool("_yolo"), 0.4, 0.4, 0.4)
    start.precision, start.recall = 0.43, 0.9
    start.precision_at_conf, start.recall_at_conf = 0.172, 1.0
    most_unsure = tool.Round(index=1, pool=120, skipped_ambiguous=118, skipped_empty=2)

    unsure = tool._nothing_selected(most_unsure, start, 0.8, 0.25)
    empty = tool._nothing_selected(
        tool.Round(index=1, pool=50, skipped_ambiguous=3, skipped_empty=46, unreadable=1),
        start,
        0.8,
        0.25,
    )

    assert "120 张里:118 张有置信度在 0.25~0.8 之间、拿不准的检出" in unsure
    assert (
        "起点模型还不够好(按服务默认门槛 0.25 调用,它在验证集上报出来的框只有 17% 是对的、"
        "找到了 100% 的目标)" in unsure
    )
    assert unsure.index("多练一些轮数") < unsure.index("auto_label.py")
    assert "49 张里:3 张" in empty  # 读不出来的那 1 张不算在内
    assert "什么都没检出" in empty and "auto_label.py" not in empty

    start.precision_at_conf = start.recall_at_conf = None  # 验证集上没有可核对的目标时
    fallback = tool._nothing_selected(most_unsure, start, 0.8, 0.25)
    assert "起点模型还不够好(它在验证集上的精确率是 0.43、召回率是 0.90)" in fallback


# ---------------------------------------------------------------------------
# 权重认识的类别要和数据集对得上
# ---------------------------------------------------------------------------


def test_weights_and_dataset_must_agree_on_the_classes():
    tool = load_tool("_yolo")
    check = tool.require_same_classes
    data = {0: "enemy", 1: "coin"}

    check({0: "enemy", 1: "coin"}, data, "w.pt")  # 一样:没问题
    check({0: "怪物", 1: "金币"}, data, "w.pt")  # 只是改了名字:索引对得上,不算错
    with pytest.raises(tool.ToolError, match="认识 80 个类别,data.yaml 里是 2 个"):
        check({index: f"c{index}" for index in range(80)}, data, "yolov8n.pt")
    with pytest.raises(tool.ToolError, match="类别顺序和 data.yaml 不一样") as caught:
        check({0: "coin", 1: "enemy"}, data, "w.pt")
    assert "权重:0=coin, 1=enemy;data.yaml:0=enemy, 1=coin" in str(caught.value)


def test_auto_label_prompts_and_data_cannot_be_combined():
    done = run_tool(
        "auto_label.py",
        *("--images", "raw", "--out", "out", "--weights", "w.pt"),
        *("--prompts", "coin", "--data", "d.yaml"),
    )

    assert done.returncode == 2
    assert "--prompts 与 --data 不能同时用" in done.stderr


# ---------------------------------------------------------------------------
# 指标表
# ---------------------------------------------------------------------------


def _metrics(
    tool, map50_95: float, coin_recall: float | None, at_conf: float = 0.9, precise: float = 0.95
):
    """at_conf / precise:照服务的方式(默认门槛)预测时的召回率 / 精确率。
    把门槛调到 0.4 的话是 0.93 / 0.97(best_*)。"""
    rows = [
        tool.ClassMetrics(0, "enemy", 12, 0.91, 0.83, 0.9, map50_95 + 0.1, at_conf, precise),
        tool.ClassMetrics(1, "金币", 0 if coin_recall is None else 7, None, None, None, None)
        if coin_recall is None
        else tool.ClassMetrics(
            1, "金币", 7, 0.5, coin_recall, 0.6, map50_95 - 0.1, at_conf, precise
        ),
    ]
    return tool.Metrics(
        "w.pt", "d.yaml", "val", 640, 9, 0.7, 0.6, 0.75, map50_95, rows,
        recall_at_conf=at_conf, precision_at_conf=precise,
        best_conf=0.4, best_precision=0.97, best_recall=0.93,
    )  # fmt: skip


def test_metrics_table_lists_every_class_and_the_total():
    tool = load_tool("_yolo")

    text = tool.format_metrics(_metrics(tool, 0.5, 0.4))

    lines = text.splitlines()
    assert len(lines) == 7  # 表头 + 两个类别 + 合计 + 三行对最后两列的说明
    assert lines[0].split() == [
        "类别",
        "目标数",
        "精确率",
        "召回率",
        "mAP50",
        "mAP50-95",
        "精确率@0.25",
        "召回率@0.25",
    ]
    assert lines[1].split() == ["enemy", "12", "0.910", "0.830", "0.900", "0.600", "0.950", "0.900"]
    assert lines[2].split() == ["金币", "7", "0.500", "0.400", "0.600", "0.400", "0.950", "0.900"]
    assert lines[3].split() == ["全部", "19", "0.700", "0.600", "0.750", "0.500", "0.950", "0.900"]
    explained = "".join(line.strip() for line in lines[4:])
    assert "照服务的方式(默认置信度门槛 0.25)把这些图实际预测一遍" in explained
    assert "报出来的框里对的比例" in explained and "人工标的目标里找到的比例" in explained
    assert "提醒" not in text


def test_metrics_table_marks_classes_absent_from_validation():
    tool = load_tool("_yolo")

    text = tool.format_metrics(_metrics(tool, 0.5, None))

    assert "金币" in text and "—" in text
    assert "验证集里没有这些类别的目标,指标算不出来:金币" in text


def test_metrics_table_warns_when_the_model_is_good_but_not_confident():
    """mAP 很高、置信度却普遍偏低的模型:接到服务上按默认门槛调用,什么都检不出来。
    只看 mAP 看不出这个问题,所以表里单列一项,并且直接说出来。"""
    tool = load_tool("_yolo")

    text = tool.format_metrics(_metrics(tool, 0.9, 0.4, at_conf=0.0))

    assert text.splitlines()[3].split()[-1] == "0.000"
    assert "提醒:模型给出的置信度普遍偏低,按默认门槛 0.25 调用会漏掉不少目标(只找到 0%)" in text
    assert "多练一些轮数" in text
    assert "把 conf_threshold 调到 0.40 左右" in text
    assert "能找到 93% 的目标,报出来的框 97% 是对的" in text  # 调了之后会怎样,也照服务的方式算


def test_metrics_table_warns_when_the_default_threshold_lets_wrong_boxes_through():
    """反过来的情形:实测 40 张图练 20 轮的模型,mAP50-95 有 0.930,按默认门槛调用却报出 40 个框,
    而人工标的目标只有 18 个——多出来的全是错的。只看 mAP、只看召回率都看不出来。"""
    tool = load_tool("_yolo")

    text = tool.format_metrics(_metrics(tool, 0.9, 0.4, precise=0.45))

    assert text.splitlines()[3].split()[-2:] == ["0.450", "0.900"]
    assert "提醒:按默认门槛 0.25 调用,报出来的框只有 45% 是对的" in text
    assert "多练一些轮数" in text
    assert "把 conf_threshold 调到 0.40 左右" in text
    assert "报出来的框 97% 是对的,能找到 93% 的目标" in text
    assert "置信度普遍偏低" not in text  # 召回率没问题,不提那一条


def test_advice_says_so_when_the_suggested_threshold_leaves_no_margin():
    """实测 40 张图练 20 轮的模型:最均衡的门槛是 0.97——多报的框置信度最高到 0.95 以上。
    这样的门槛留不出余量,换一批图就可能不对,只适合临时用;要直接说出来。"""
    tool = load_tool("_yolo")
    high = _metrics(tool, 0.9, 0.4, precise=0.45)
    high.best_conf = 0.97
    low = _metrics(tool, 0.9, 0.4, at_conf=0.0)
    low.best_conf = 0.06

    assert "这个门槛已经很高,说明多报的框置信度也不低,只适合临时用" in tool.format_metrics(high)
    assert "这个门槛已经很低,说明模型整体不自信,只适合临时用" in tool.format_metrics(low)
    assert "只适合临时用" not in tool.format_metrics(_metrics(tool, 0.9, 0.4, precise=0.45))


def test_metrics_table_gives_no_advice_when_no_threshold_would_do_better():
    """默认门槛下不理想、但换哪个门槛都好不了多少(模型本身还不行):不给「调门槛」的建议。"""
    tool = load_tool("_yolo")
    weak = _metrics(tool, 0.3, 0.4, at_conf=0.5, precise=0.5)
    weak.best_conf, weak.best_precision, weak.best_recall = 0.3, 0.52, 0.5

    assert "提醒" not in tool.format_metrics(weak)
    weak.best_conf = weak.best_precision = weak.best_recall = None  # 验证集里没有目标,算不出来
    assert "提醒" not in tool.format_metrics(weak)


def test_the_threshold_the_tools_report_against_is_the_service_default():
    from ocr_yolo_engine.settings import Settings

    assert (
        load_tool("_yolo").SERVICE_CONF == Settings.model_fields["default_conf_threshold"].default
    )


def test_metrics_table_shows_the_change_against_a_baseline():
    tool = load_tool("_yolo")

    text = tool.format_metrics(_metrics(tool, 0.5, 0.4), _metrics(tool, 0.45, 0.5, at_conf=0.7))

    total = text.splitlines()[3]
    assert "0.500 (+0.050)" in total
    assert total.rstrip().endswith("0.900 (+0.200)")  # 默认门槛下的召回率 0.7 → 0.9
    assert "0.950 (+0.000)" in total  # 默认门槛下的精确率没变
    coin = text.splitlines()[2]
    assert "0.400 (-0.100)" in coin  # 金币的召回率 0.5 → 0.4


# ---------------------------------------------------------------------------
# 照服务的方式对一遍:检出的框和人工标的框逐个对
#
# 「精确率@0.25 / 召回率@0.25」不从训练框架的验证曲线里读:框架验证时一个框可以同时报多个类别,
# 服务预测时一个框只报一个类别,两边数出来的不一样(实测同一个模型同一批图,框架的曲线在 0.25 处
# 给出的精确率是 0.226,照服务的方式数是 0.450)。真实模型上「和服务返回的完全一致」这一点,
# 由 tests/smoke/test_real_training.py 对着真实服务验证。
# ---------------------------------------------------------------------------


def _square(tool, cls: int, cx: float, cy: float, conf: float = 1.0):
    """一个 0.2 × 0.2 的框(相对图片宽高),中心在 (cx, cy)。"""
    return tool.Box(cls, cx, cy, 0.2, 0.2, conf)


def _scored(tool, *rows: tuple[int, float, bool]):
    return [tool.Scored(cls, conf, matched) for cls, conf, matched in rows]


def test_a_detection_counts_only_when_class_and_position_both_agree():
    tool = load_tool("_yolo")
    truth = [_square(tool, 0, 0.3, 0.3), _square(tool, 1, 0.7, 0.7)]
    found = [
        _square(tool, 1, 0.45, 0.70, conf=0.7),  # 类别对,位置偏得太远(与目标没有重合)
        _square(tool, 0, 0.31, 0.30, conf=0.9),  # 对上第一个目标
        _square(tool, 0, 0.70, 0.70, conf=0.8),  # 位置对,类别错
    ]

    scored = tool.match_detections(truth, found)

    # 按置信度从高到低排
    assert [(item.cls, item.conf, item.matched) for item in scored] == [
        (0, 0.9, True),
        (0, 0.8, False),
        (1, 0.7, False),
    ]


def test_one_target_is_matched_by_one_detection_and_the_more_confident_one_wins():
    """同一个目标被报了两次:只有一个算对,另一个是多报的。"""
    tool = load_tool("_yolo")
    truth = [_square(tool, 0, 0.5, 0.5)]
    found = [_square(tool, 0, 0.52, 0.5, conf=0.4), _square(tool, 0, 0.5, 0.5, conf=0.95)]

    scored = tool.match_detections(truth, found)

    assert [(item.conf, item.matched) for item in scored] == [(0.95, True), (0.4, False)]


def test_a_detection_goes_to_the_target_it_overlaps_most():
    """两个挨着的同类目标:每个检出配给重合最多的那个,而不是排在前面的那个
    (配错的话,第二个检出就只剩一个重合不够的目标,被算成多报)。"""
    tool = load_tool("_yolo")
    truth = [_square(tool, 0, 0.45, 0.5), _square(tool, 0, 0.50, 0.5)]
    found = [_square(tool, 0, 0.50, 0.5, conf=0.9), _square(tool, 0, 0.40, 0.5, conf=0.8)]

    assert [item.matched for item in tool.match_detections(truth, found)] == [True, True]


def test_overlap_below_one_half_does_not_count():
    tool = load_tool("_yolo")
    truth = [_square(tool, 0, 0.5, 0.5)]

    # 横向错开 0.06:交并比 0.14 × 0.2 / (0.08 - 0.028) = 0.538,算对上
    assert tool.match_detections(truth, [_square(tool, 0, 0.56, 0.5)])[0].matched is True
    # 横向错开 0.08:交并比 0.12 × 0.2 / (0.08 - 0.024) = 0.429,不算
    assert tool.match_detections(truth, [_square(tool, 0, 0.58, 0.5)])[0].matched is False
    assert tool.match_detections(truth, []) == []
    assert tool.match_detections([], [_square(tool, 0, 0.5, 0.5, conf=0.6)])[0].matched is False


def test_precision_and_recall_at_any_threshold_come_from_counting():
    tool = load_tool("_yolo")
    view = tool.ServiceView(
        truth={0: 4, 1: 2},
        scored=_scored(
            tool,
            (0, 0.95, True),
            (0, 0.90, True),
            (1, 0.85, True),
            (0, 0.60, True),
            (1, 0.40, False),
            (0, 0.30, False),
            (0, 0.10, True),
        ),
    )

    # 门槛 0.25:报出 6 个框,对了 4 个;人工标了 6 个目标,找到 4 个
    assert view.at(0.25) == (pytest.approx(4 / 6), pytest.approx(4 / 6))
    assert view.at(0.25, cls=0) == (pytest.approx(3 / 4), pytest.approx(3 / 4))
    assert view.at(0.25, cls=1) == (pytest.approx(1 / 2), pytest.approx(1 / 2))
    assert view.at(0.5) == (1.0, pytest.approx(4 / 6))
    assert view.at(0.05) == (pytest.approx(5 / 7), pytest.approx(5 / 6))
    assert view.at(0.99) == (None, 0.0)  # 一个框都不报:精确率算不出来,召回率是 0
    assert view.at(0.25, cls=7) == (None, None)  # 没有这个类别的目标,也没有这个类别的检出


def test_suggested_threshold_is_the_middle_of_the_widest_range_with_the_best_balance():
    tool = load_tool("_yolo")
    # 对的两个检出置信度是 0.9、0.8,多报的那个是 0.3:门槛落在 0.3 到 0.8 之间结果最好,取中间
    view = tool.ServiceView(
        truth={0: 2}, scored=_scored(tool, (0, 0.9, True), (0, 0.8, True), (0, 0.3, False))
    )
    assert view.best_conf() == pytest.approx(0.55)
    assert view.at(view.best_conf()) == (1.0, 1.0)

    # 「不自信」的模型:对的检出置信度都不到 0.2,默认门槛 0.25 下一个都留不住
    shy = tool.ServiceView(
        truth={0: 3},
        scored=_scored(tool, (0, 0.18, True), (0, 0.15, True), (0, 0.12, True), (0, 0.04, False)),
    )
    assert shy.at(0.25) == (None, 0.0)
    assert shy.best_conf() == pytest.approx(0.08)
    assert shy.at(shy.best_conf()) == (1.0, 1.0)


def test_suggested_threshold_always_lies_inside_the_range_it_stands_for():
    """实测 10 张图练 15 轮的模型:对的检出置信度都在 0.99 以上,多报的最高也到 0.99。
    最好的那一段的中点四舍五入到两位小数是 1.00——照它调用,一个框都留不下。"""
    tool = load_tool("_yolo")
    view = tool.ServiceView(
        truth={0: 2},
        scored=_scored(tool, (0, 0.999, True), (0, 0.998, True), (0, 0.993, False)),
    )

    best = view.best_conf()

    assert 0.993 < best <= 0.998
    assert view.at(best) == (1.0, 1.0)
    metrics = _metrics(tool, 0.9, 0.4, precise=0.45)
    metrics.best_conf = best
    assert f"把 conf_threshold 调到 {best:g} 左右" in tool.format_metrics(metrics)

    # 实测 10 张图练 15 轮的另一个模型:对的与多报的检出都挤在 0.9998 以上
    crowded = tool.ServiceView(
        truth={0: 2},
        scored=_scored(tool, (0, 0.99999, True), (0, 0.99998, True), (0, 0.99991, False)),
    )
    tight = crowded.best_conf()
    assert crowded.at(tight) == (1.0, 1.0)
    assert tight == round(tight, 5), "写出来不该是一长串小数"


def test_no_threshold_is_suggested_when_there_is_nothing_to_balance():
    tool = load_tool("_yolo")

    assert tool.ServiceView(truth={0: 0}, scored=_scored(tool, (0, 0.9, False))).best_conf() is None
    assert tool.ServiceView(truth={0: 2}, scored=[]).best_conf() is None


def test_truth_boxes_are_read_the_way_the_training_framework_reads_labels(tmp_path):
    tool = load_tool("_yolo")
    boxes = tmp_path / "boxes.txt"
    boxes.write_text(
        "0 0.5 0.5 0.2 0.4\n"
        "1 0.25 0.75 0.1 0.1\n"
        "0 0.5 0.5 0.2 0.4\n"  # 与第一行完全相同:重复的标注只算一个
        "0 0.3 0.3 0 0.1\n",  # 宽是 0:不算目标
        encoding="utf-8",
    )
    polygon = tmp_path / "polygon.txt"
    polygon.write_text("1 0.1 0.2 0.3 0.2 0.3 0.6 0.1 0.6\n", encoding="utf-8")
    wrong = tmp_path / "wrong.txt"
    wrong.write_text("7 0.5 0.5 0.2 0.2\n", encoding="utf-8")  # 没有类别 7

    def rows(path: Path):
        found = tool.read_truth(path, class_count=2)
        return [(b.cls, *(round(v, 6) for v in (b.cx, b.cy, b.w, b.h))) for b in found]

    assert rows(boxes) == [(0, 0.5, 0.5, 0.2, 0.4), (1, 0.25, 0.75, 0.1, 0.1)]
    assert rows(polygon) == [(1, 0.2, 0.4, 0.2, 0.4)]  # 多边形标注:取外接框
    assert tool.read_truth(tmp_path / "none.txt", class_count=2) == []  # 没有标签文件:背景图
    assert tool.read_truth(wrong, class_count=2) is None  # 标签有错:训练框架会把整张图丢掉


# ---------------------------------------------------------------------------
# 分辨率:默认用权重训练时的那个
# ---------------------------------------------------------------------------


def test_resolution_defaults_to_the_one_the_weights_were_trained_at():
    """服务推理时不指定分辨率,训练框架用的是权重里记着的训练分辨率。工具以前默认 640:
    实测按 320 训练的模型,评估时没写 --imgsz,mAP50-95 是 0.808(写了是 0.994,服务上 18 个目标
    检出 18 个);预标注时没写,120 张图里一点不用改的从 119 张变成 78 张。"""
    import inspect

    yolo = load_tool("_yolo")
    functions = (
        yolo.evaluate_weights,
        yolo.predict_boxes,
        yolo.train_model,
        load_tool("self_train").self_train,
    )
    for function in functions:
        assert inspect.signature(function).parameters["imgsz"].default is None, function.__name__
    for script in ("train.py", "evaluate.py", "auto_label.py", "self_train.py"):
        shown = "".join(run_tool(script, "--help").stdout.split())
        assert "--imgsz" in shown and "训练时的分辨率" in shown, script


def test_trained_resolution_is_taken_from_what_the_framework_keeps_with_the_weights():
    """这里只核对取值的规则。训练框架默认环境里没有装,用一个只带 overrides 属性的对象代替模型;
    「真实权重里确实记着、服务确实用它」由 tests/smoke/test_real_training.py 用真实训练验证。"""
    from types import SimpleNamespace

    tool = load_tool("_yolo")

    assert tool.trained_imgsz(SimpleNamespace(overrides={"imgsz": 320})) == 320
    assert tool.trained_imgsz(SimpleNamespace(overrides={"imgsz": [384, 640]})) == 640
    assert tool.trained_imgsz(SimpleNamespace(overrides={})) is None
    assert tool.trained_imgsz(SimpleNamespace()) is None


# ---------------------------------------------------------------------------
# 预测前自己读图
# ---------------------------------------------------------------------------


def test_images_are_read_the_way_the_training_framework_reads_them(tmp_path):
    """预标注与自训练自己把图读成数组再交给模型:读法与训练时一致(三通道、蓝绿红顺序),
    路径里有中文也读得出来。"""
    import cv2
    import numpy as np

    tool = load_tool("_yolo")
    pixels = np.zeros((48, 64, 3), dtype=np.uint8)
    pixels[:, :32] = (255, 0, 0)  # 左半边纯蓝(蓝绿红顺序)
    ok, encoded = cv2.imencode(".png", pixels)
    assert ok
    plain = tmp_path / "截图" / "关卡 一.png"
    plain.parent.mkdir()
    plain.write_bytes(encoded.tobytes())
    rgba = np.dstack([pixels, np.full((48, 64), 128, dtype=np.uint8)])
    ok, encoded = cv2.imencode(".png", rgba)
    assert ok
    (tmp_path / "rgba.png").write_bytes(encoded.tobytes())
    ok, encoded = cv2.imencode(".png", pixels[:, :, 0])
    assert ok
    (tmp_path / "gray.png").write_bytes(encoded.tobytes())

    image = tool.read_image(plain)

    assert image.shape == (48, 64, 3) and image.dtype == np.uint8
    assert np.array_equal(image, pixels)
    assert tool.read_image(tmp_path / "rgba.png").shape == (48, 64, 3)  # 透明通道丢掉
    assert tool.read_image(tmp_path / "gray.png").shape == (48, 64, 3)  # 灰度图补成三通道


def test_unreadable_images_are_reported_as_none_instead_of_raising(tmp_path):
    """读不出来的图(不是图片、空文件、只剩文件头、文件不存在)返回 None:调用方把它们单独列出来,
    不让一张坏图拖垮整批,也不把它交给训练框架(框架打不开图时会尝试联网安装图片格式插件)。"""
    tool = load_tool("_yolo")
    (tmp_path / "garbage.png").write_bytes(b"this is not an image")
    (tmp_path / "empty.png").write_bytes(b"")
    (tmp_path / "header_only.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"garbage" * 20)

    for name in ("garbage.png", "empty.png", "header_only.png", "missing.png"):
        assert tool.read_image(tmp_path / name) is None, name


# ---------------------------------------------------------------------------
# 图片很少时:每一轮至少更新一次权重
# ---------------------------------------------------------------------------


def test_tiny_training_sets_update_the_weights_at_least_once_per_epoch():
    """训练框架默认攒够 64 张图的梯度才更新一次权重(参数 nbs)。训练集比这还小的时候,
    一轮下来更新不到一次:10 张图练 60 轮,权重其实只更新了 15 次。
    实测(10 张图,ultralytics 8.4.251):默认设置练 15 轮 mAP50-95 0.421、30 轮 0.327,
    调整之后 15 轮 0.890、30 轮 0.866。"""
    tool = load_tool("_yolo")

    assert tool.nominal_batch_size(10, None) == 16  # 一轮只有 1 批:每一批都更新
    assert tool.nominal_batch_size(40, None) == 48  # 一轮 3 批:攒 3 批,正好每轮更新一次
    assert tool.nominal_batch_size(48, None) == 48
    assert tool.nominal_batch_size(10, 4) == 12  # 自己指定了每批 4 张:一轮 3 批
    assert tool.nominal_batch_size(1, None) == 16


def test_training_sets_that_are_large_enough_keep_the_framework_default():
    tool = load_tool("_yolo")

    assert tool.nominal_batch_size(49, None) is None  # 一轮 4 批:默认的「攒 4 批」正好每轮一次
    assert tool.nominal_batch_size(64, None) is None
    assert tool.nominal_batch_size(5000, None) is None
    assert tool.nominal_batch_size(100, 4) is None
    assert tool.nominal_batch_size(10, 128) is None  # 一批就超过 64 张:本来就是每批都更新


def test_unknown_batch_size_or_empty_training_set_is_left_alone():
    tool = load_tool("_yolo")

    assert tool.nominal_batch_size(10, -1) is None  # -1 = 让框架自己挑每批多少张
    assert tool.nominal_batch_size(0, None) is None


@pytest.mark.parametrize("batch", [None, 2, 4, 8, 12, 16, 24, 32, 64])
def test_every_training_set_size_gets_at_least_one_update_per_epoch(batch):
    """逐个核对 1~300 张图:按训练框架自己的算法(每攒 round(nbs / 每批张数) 批更新一次,至少 1),
    一轮里的批数总是不少于「攒几批」。"""
    import math

    tool = load_tool("_yolo")
    size = 16 if batch is None else batch
    for images in range(1, 301):
        nbs = tool.nominal_batch_size(images, batch) or 64
        batches_per_epoch = math.ceil(images / size)
        accumulate = max(round(nbs / size), 1)
        assert accumulate <= batches_per_epoch, (images, batch, nbs)


def test_counting_training_images_follows_the_data_yaml(tmp_path):
    """训练集有几张图,按 data.yaml 里 train 指向的目录(可以有多个)数真实的图片文件。"""
    tool = load_tool("_yolo")
    data = _dataset(tmp_path / "ds")  # 4 张训练图 + 2 张验证图
    assert tool.count_training_images(data) == 4

    extra = tmp_path / "more" / "images"
    for index in range(3):
        write_image(extra / f"extra{index}.png", seed=100 + index)
    (extra / "notes.txt").write_text("不是图片\n", encoding="utf-8")
    config = yaml.safe_load(Path(data).read_text(encoding="utf-8"))
    config["train"] = [config["train"], str(extra)]
    Path(data).write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")

    assert tool.count_training_images(data) == 7


# ---------------------------------------------------------------------------
# 输出编码写不出中文的环境(英文 Windows 上输出被重定向)
# ---------------------------------------------------------------------------

# training/ 下能直接运行的脚本(下划线开头的是给它们共用的模块)
_SCRIPTS = sorted(path.name for path in TRAINING.glob("*.py") if not path.name.startswith("_"))


def _run_with_ascii_output(script: str, *args: str | Path) -> subprocess.CompletedProcess[bytes]:
    """像英文 Windows 上把输出重定向到文件那样运行脚本:标准输出的编码容不下中文。

    PYTHONIOENCODING=ascii 在任何平台上都能复现这种环境(与 tests/unit/test_console_encoding.py
    对服务命令行的做法相同)。其余用例走的 run_tool 把输出编码固定成了 UTF-8,碰不到这条路。
    """
    return subprocess.run(
        [sys.executable, str(TRAINING / script), *(str(arg) for arg in args)],
        capture_output=True,
        env={**os.environ, "PYTHONIOENCODING": "ascii"},
        check=False,
        timeout=120,
    )


def test_every_runnable_script_is_covered():
    assert _SCRIPTS == [
        "auto_label.py",
        "check_dataset.py",
        "evaluate.py",
        "make_demo_dataset.py",
        "register_model.py",
        "self_train.py",
        "split_dataset.py",
        "train.py",
    ]


@pytest.mark.parametrize("script", _SCRIPTS)
def test_help_survives_an_output_encoding_without_chinese(script):
    """每个脚本的说明文字都是中文:写不出来时改成 \\uXXXX 转义,而不是抛 UnicodeEncodeError。"""
    done = _run_with_ascii_output(script, "--help")

    assert done.returncode == 0, done.stderr.decode(errors="replace")
    assert b"usage:" in done.stdout
    assert b"\\u" in done.stdout  # 中文说明以转义的形式写出来了
    assert b"UnicodeEncodeError" not in done.stderr


def test_a_real_run_survives_an_output_encoding_without_chinese(tmp_path):
    """不只是说明文字:真的干活时打印的中文(这里是体检报告)同样不能让脚本崩掉。"""
    data = _dataset(tmp_path / "ds")

    done = _run_with_ascii_output("check_dataset.py", "--data", data)

    assert done.returncode == 0, done.stderr.decode(errors="replace")
    assert "结论".encode("unicode_escape") in done.stdout
    assert b"UnicodeEncodeError" not in done.stderr


_FRAMEWORK_IMPORT_PROBE = """
import _yolo
from _common import make_stdout_safe

make_stdout_safe()
print("导入之前")
_yolo._ultralytics()
print("导入之后")
"""


def test_importing_the_framework_does_not_switch_the_output_encoding(tmp_path):
    """训练框架在 Windows 上被导入时把标准输出改成 UTF-8。脚本在导入它之前(体检报告)、之后(指标表)
    都打印中文:不改回去的话,同一次运行的输出前一半是系统编码、后一半是 UTF-8。

    默认测试环境不装训练框架,而且它只在 Windows 上这样做,所以这里放一个替身包,导入时做
    同一句 `sys.stdout.reconfigure(encoding="utf-8")`;真实的框架由 Windows 上的真实训练冒烟核对。
    """
    package = tmp_path / "standin" / "ultralytics"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        'import sys\n\nsys.stdout.reconfigure(encoding="utf-8")\n', encoding="utf-8"
    )

    done = subprocess.run(
        [sys.executable, "-c", _FRAMEWORK_IMPORT_PROBE],
        capture_output=True,
        env={
            **os.environ,
            "PYTHONIOENCODING": "ascii",
            "PYTHONPATH": os.pathsep.join([str(tmp_path / "standin"), str(TRAINING)]),
        },
        check=False,
        timeout=120,
    )

    assert done.returncode == 0, done.stderr.decode(errors="replace")
    assert done.stdout.splitlines() == [
        "导入之前".encode("unicode_escape"),
        "导入之后".encode("unicode_escape"),
    ]
