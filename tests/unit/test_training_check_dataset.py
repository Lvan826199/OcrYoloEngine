"""数据集体检(training/check_dataset.py):用真实的图片与标签文件,像用户一样运行脚本。

体检要解决的问题:训练框架遇到有问题的图片或标签,只是打一行警告、把这张图丢掉。
所以这里的每个用例都是「造一个带某种毛病的真实数据集 → 体检必须把它指出来」。
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from tests.fixtures.training_tools import (
    BOX,
    COIN,
    load_tool,
    make_dataset,
    run_tool,
    write_image,
    write_label,
)

GOOD = {f"t{index}": [BOX, COIN] for index in range(6)}
GOOD_VAL = {"v0": [BOX, COIN], "v1": [BOX]}


def _rows(count: int) -> list[str]:
    """count 个互不相同的目标,两个类别各一半。"""
    return [f"{index % 2} {0.1 + 0.04 * index:.2f} 0.5 0.1 0.1" for index in range(count)]


# 每个类别 20 个目标的训练集:数量上不会触发任何提醒
PLENTY = {f"t{index}": _rows(10) for index in range(4)}


def _check(data_yaml: Path, *extra: str, cwd: Path | None = None):
    return run_tool("check_dataset.py", "--data", data_yaml, *extra, cwd=cwd)


def _report(tmp_path: Path, data_yaml: Path) -> dict:
    target = tmp_path / "report.json"
    _check(data_yaml, "--json", target)
    return json.loads(target.read_text(encoding="utf-8"))


def test_generated_demo_dataset_passes_and_counts_match_the_label_files(tmp_path):
    """教程里的演示数据集:体检通过,报告里的数量与标签文件里的行数一致。"""
    out = tmp_path / "demo"
    generated = run_tool("make_demo_dataset.py", "--out", out, "--train", "30", "--val", "8")
    assert generated.returncode == 0, generated.stderr

    done = _check(out / "data.yaml")

    assert done.returncode == 0, done.stdout
    assert "没有错误" in done.stdout or "没有发现问题" in done.stdout
    report = _report(tmp_path, out / "data.yaml")
    assert report["errors"] == []
    for split, images in (("train", 30), ("val", 8)):
        rows = [
            line.split()[0]
            for label in (out / "labels" / split).glob("*.txt")
            for line in label.read_text(encoding="utf-8").splitlines()
        ]
        stats = report["splits"][split]
        assert (stats["images"], stats["labeled"], stats["background"]) == (images, images, 0)
        assert stats["instances"] == {"0": rows.count("0"), "1": rows.count("1")}


def test_clean_dataset_has_nothing_to_report(tmp_path):
    data_yaml = make_dataset(tmp_path / "ds", train=PLENTY, val=GOOD_VAL)

    done = _check(data_yaml)

    assert done.returncode == 0
    assert "结论:没有发现问题,可以训练。" in done.stdout
    assert "警告" not in done.stdout and "错误" not in done.stdout


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ("5 0.5 0.5 0.2 0.2", "类别索引 5 不在 data.yaml 的 names 里(可用的是 0~1)"),
        ("0 320 240 64 48", "看起来是像素坐标"),
        ("0 0.5 0.5 1.2 0.2", "坐标应该在 0~1 之间"),
        ("0 -0.3 0.5 0.2 0.2", "坐标应该在 0~1 之间"),
        ("0 0.5 0.5 0.2", "现在是 4 列"),
        ("0 0.5 0.5 0.2 0.2 0.9", "现在是 6 列"),
        ("enemy 0.5 0.5 0.2 0.2", "有不是数字的内容"),
        ("0.5 0.5 0.5 0.2 0.2", "类别索引应该是不小于 0 的整数"),
        # 负得再少也不行:新版训练框架遇到负的宽高会把整张图丢掉
        ("0 0.5 0.5 -0.004 0.2", "框的宽或高是负数"),
        # nan / inf 也能被当成「数字」读进来:坐标是 nan 时,大小比较全都不成立,以前被当成正常
        # 的目标;类别索引是 nan / inf 时,以前体检直接崩溃
        ("0 nan 0.5 0.2 0.2", "nan、inf 不能当数字用"),
        ("0 0.5 0.5 0.2 nan", "nan、inf 不能当数字用"),
        ("0 0.5 inf 0.2 0.2", "nan、inf 不能当数字用"),
        ("nan 0.5 0.5 0.2 0.2", "nan、inf 不能当数字用"),
        ("inf 0.5 0.5 0.2 0.2", "nan、inf 不能当数字用"),
        ("1e400 0.5 0.5 0.2 0.2", "nan、inf 不能当数字用"),
    ],
)
def test_bad_label_row_is_an_error_that_names_the_file_and_line(tmp_path, row, expected):
    train = dict(GOOD) | {"broken": [BOX, row]}
    data_yaml = make_dataset(tmp_path / "ds", train=train, val=GOOD_VAL)

    done = _check(data_yaml)

    assert done.returncode == 1
    assert "labels/train/broken.txt:第 2 行" in done.stdout
    assert expected in done.stdout
    assert "训练前需要修正" in done.stdout


def test_image_with_a_bad_label_is_not_counted(tmp_path):
    """训练框架会把标签有错的图整张丢掉,所以统计里不算它(连同它上面写对了的那几行)。"""
    train = dict(GOOD) | {"broken": [BOX, BOX.replace("0.5 0.5", "0.4 0.4"), "9 0.5 0.5 0.2 0.2"]}
    data_yaml = make_dataset(tmp_path / "ds", train=train, val=GOOD_VAL)

    stats = _report(tmp_path, data_yaml)["splits"]["train"]

    assert stats["images"] == 7
    assert stats["labeled"] == 6
    assert stats["instances"] == {"0": 6, "1": 6}


def test_coordinates_within_the_tolerance_of_the_trainer_are_accepted(tmp_path):
    """标注工具偶尔会写出 1.004 这样略微越界的数;训练框架容许 1% 以内,体检也不报错。"""
    train = dict(GOOD) | {"edge": ["0 0.95 0.5 1.004 0.2", "1 0.0 -0.004 0.1 0.1"]}
    data_yaml = make_dataset(tmp_path / "ds", train=train, val=GOOD_VAL)

    report = _report(tmp_path, data_yaml)

    assert report["errors"] == []
    assert report["splits"]["train"]["labeled"] == 7


def test_unreadable_and_tiny_images_are_errors(tmp_path):
    data_yaml = make_dataset(tmp_path / "ds", train=GOOD, val=GOOD_VAL)
    images = tmp_path / "ds" / "images" / "train"
    (images / "garbage.png").write_bytes(b"this is not a png")
    (images / "empty.jpg").write_bytes(b"")
    write_image(images / "tiny.png", width=5, height=40)
    for stem in ("garbage", "empty", "tiny"):
        write_label(tmp_path / "ds" / "labels" / "train" / f"{stem}.txt", [BOX])

    done = _check(data_yaml)

    assert done.returncode == 1
    assert "images/train/garbage.png:图片无法解码" in done.stdout
    assert "images/train/empty.jpg:图片无法解码" in done.stdout
    assert "images/train/tiny.png:图片太小(5x40)" in done.stdout


def test_labels_in_the_wrong_place_are_reported_with_the_expected_location(tmp_path):
    """最常见的毛病:标签没放在与图片对应的位置,训练框架会当作「全是背景图」。"""
    data_yaml = make_dataset(tmp_path / "ds", train=GOOD, val=GOOD_VAL)
    shutil.move(str(tmp_path / "ds" / "labels" / "train"), str(tmp_path / "ds" / "train_labels"))

    done = _check(data_yaml)

    assert done.returncode == 1
    assert "train 的 6 张图一个标签文件都没找到" in done.stdout
    assert "第一张图的标签应该是 labels/train/t0.txt" in done.stdout


def test_label_lookup_follows_the_last_images_directory(tmp_path):
    """标签位置的规则与训练框架相同:把路径里最后一个 images 目录换成 labels。"""
    root = tmp_path / "images" / "project"  # 上层目录恰好也叫 images
    data_yaml = make_dataset(root, train=GOOD, val=GOOD_VAL)

    assert _report(tmp_path, data_yaml)["splits"]["train"]["labeled"] == 6

    common = load_tool("_common")
    image = Path("/data/images/game/images/train/a.png")
    assert common.label_path_for(image) == Path("/data/images/game/labels/train/a.txt")
    beside = Path("/data/shots/a.jpg")
    assert common.label_path_for(beside) == Path("/data/shots/a.txt")


@pytest.mark.parametrize(
    ("yaml_text", "expected"),
    [
        ("train: images/train\nval: images/val\n", "缺少 names"),
        ("train: images/train\nval: images/val\nnames:\n  0: a\n  2: b\n", "从 0 开始连续编号"),
        ("train: images/train\nval: images/val\nnames: {a: 0}\n", "names 的键应该是整数索引"),
        ("train: images/train\nnames: [a, b]\n", "缺少 val"),
        ("train: images/train.txt\nval: images/val\nnames: [a, b]\n", "图片清单文件"),
        ("path: /definitely/not/here\ntrain: a\nval: b\nnames: [a]\n", "数据根目录不存在"),
        ("train: [images/train\n", "不是合法的 YAML"),
        ("- just\n- a list\n", "「键: 值」的形式"),
    ],
)
def test_broken_data_yaml_is_explained(tmp_path, yaml_text, expected):
    make_dataset(tmp_path / "ds", train=GOOD, val=GOOD_VAL)
    data_yaml = tmp_path / "ds" / "data.yaml"
    data_yaml.write_text(yaml_text, encoding="utf-8")

    done = _check(data_yaml)

    assert done.returncode == 1
    assert expected in done.stdout
    assert done.stderr == ""


def test_missing_data_yaml_and_missing_split_directory(tmp_path):
    done = _check(tmp_path / "nope.yaml")
    assert done.returncode == 1 and "找不到数据集配置文件" in done.stdout

    data_yaml = make_dataset(tmp_path / "ds", train=GOOD, val=GOOD_VAL)
    shutil.rmtree(tmp_path / "ds" / "images" / "val")
    done = _check(data_yaml)
    assert done.returncode == 1 and "val 的图片目录不存在" in done.stdout


def test_names_as_a_list_and_several_directories_per_split(tmp_path):
    root = tmp_path / "ds"
    make_dataset(root, train=GOOD, val=GOOD_VAL)
    write_image(root / "images" / "extra" / "x0.png", seed=99)
    write_label(root / "labels" / "extra" / "x0.txt", [COIN])
    (root / "data.yaml").write_text(
        "train: [images/train, images/extra]\nval: images/val\nnames: [enemy, coin]\n",
        encoding="utf-8",
    )

    report = _report(tmp_path, root / "data.yaml")

    assert report["names"] == {"0": "enemy", "1": "coin"}
    assert report["splits"]["train"]["images"] == 7
    assert report["splits"]["train"]["instances"] == {"0": 6, "1": 7}


def test_warnings_do_not_fail_unless_strict(tmp_path):
    train = dict(PLENTY) | {"dup": [BOX, BOX]}
    data_yaml = make_dataset(tmp_path / "ds", train=train, val=GOOD_VAL)
    root = tmp_path / "ds"
    write_label(root / "labels" / "train" / "ghost.txt", [BOX])  # 没有对应图片的标签
    shutil.copyfile(root / "images" / "train" / "t0.png", root / "images" / "val" / "same.png")
    write_label(root / "labels" / "val" / "same.txt", [BOX])  # 训练集里的图混进了验证集

    done = _check(data_yaml)

    assert done.returncode == 0
    assert "labels/train/dup.txt:第 2 行:与前面某一行完全相同" in done.stdout
    assert "labels/train/ghost.txt:train 里这个标签文件没有对应的图片" in done.stdout
    assert (
        "images/val/same.png:这张验证图与训练集里的 images/train/t0.png 是同一张图" in done.stdout
    )
    assert "结论:没有错误,有 3 处警告" in done.stdout
    assert _check(data_yaml, "--strict").returncode == 1


def test_class_coverage_warnings(tmp_path):
    train = {f"t{index}": [BOX] for index in range(12)}
    data_yaml = make_dataset(
        tmp_path / "ds", train=train, val={"v0": [BOX]}, names=["enemy", "coin", "boss"]
    )
    write_label(tmp_path / "ds" / "labels" / "train" / "t0.txt", [BOX, "2 0.2 0.2 0.1 0.1"])

    done = _check(data_yaml)

    assert done.returncode == 0
    assert "类别 1(coin)在训练集里一个目标都没有,模型学不到它" in done.stdout
    assert "类别 2(boss)在训练集里只有 1 个目标" in done.stdout
    assert "类别 1(coin)在验证集里一个目标都没有,它的指标算不出来" in done.stdout


def test_images_without_objects_count_as_background(tmp_path):
    train = dict(GOOD) | {"empty_label": []}
    data_yaml = make_dataset(tmp_path / "ds", train=train, val=GOOD_VAL)
    write_image(tmp_path / "ds" / "images" / "train" / "no_label.png", seed=77)

    stats = _report(tmp_path, data_yaml)["splits"]["train"]

    assert (stats["images"], stats["labeled"], stats["background"]) == (8, 6, 2)


def test_mostly_background_training_set_gets_a_warning(tmp_path):
    data_yaml = make_dataset(tmp_path / "ds", train=GOOD, val=GOOD_VAL)
    for index in range(8):
        write_image(tmp_path / "ds" / "images" / "train" / f"bg{index}.png", seed=200 + index)

    done = _check(data_yaml)

    assert done.returncode == 0
    assert "train 里 8 / 14 张图没有任何目标" in done.stdout


def test_relative_path_is_resolved_like_the_trainer_and_gets_a_note(tmp_path):
    """data.yaml 里的 path 写相对路径时,训练框架按「运行命令时的当前目录」解析;体检照做并提醒。"""
    make_dataset(tmp_path / "ds", train=GOOD, val=GOOD_VAL)
    data_yaml = tmp_path / "ds" / "data.yaml"
    data_yaml.write_text("path: ds\n" + data_yaml.read_text(encoding="utf-8"), encoding="utf-8")

    from_parent = _check(data_yaml, cwd=tmp_path)
    assert from_parent.returncode == 0
    assert "path 写的是相对路径(ds)" in from_parent.stdout

    elsewhere = _check(data_yaml, cwd=tmp_path / "ds")
    assert elsewhere.returncode == 1
    assert "数据根目录不存在" in elsewhere.stdout


def test_polygon_labels_are_counted_and_mixing_them_with_boxes_is_an_error(tmp_path):
    polygon = "1 0.1 0.1 0.4 0.1 0.4 0.4 0.1 0.4"
    triangle = "1 0.5 0.5 0.9 0.5 0.7 0.9"
    train = {f"t{index}": [polygon, triangle] for index in range(6)}
    data_yaml = make_dataset(tmp_path / "ds", train=train, val={"v0": [polygon], "v1": [BOX]})
    assert _report(tmp_path, data_yaml)["splits"]["train"]["instances"] == {"0": 0, "1": 12}

    write_label(tmp_path / "ds" / "labels" / "train" / "t0.txt", [polygon, BOX])
    done = _check(data_yaml)
    assert done.returncode == 1
    assert "混用了矩形框(5 列)和多边形标注" in done.stdout


def test_long_lists_of_the_same_problem_are_truncated_but_complete_in_json(tmp_path):
    train = {f"t{index:02d}": ["7 0.5 0.5 0.2 0.2"] for index in range(30)}
    data_yaml = make_dataset(tmp_path / "ds", train=train, val=GOOD_VAL)

    done = _check(data_yaml, "--limit", "5")

    assert done.stdout.count("类别索引 7 不在") == 5
    assert "还有 25 处同类的问题没有列出" in done.stdout
    assert len(_report(tmp_path, data_yaml)["errors"]) == 30


def test_parse_label_text_directly():
    tool = load_tool("check_dataset")

    classes, errors, warnings = tool.parse_label_text("0 0.5 0.5 0.2 0.2\n\n1 0.1 0.1 0.1 0.1\n", 2)
    assert (classes, errors, warnings) == ([0, 1], [], [])

    classes, errors, warnings = tool.parse_label_text("0 0.5 0.5 0 0.2\n", 2)
    assert classes == [0] and errors == []
    assert warnings == ["第 1 行:框的宽或高是 0,这个目标不会参与训练"]

    assert tool.parse_label_text("", 2) == ([], [], [])
