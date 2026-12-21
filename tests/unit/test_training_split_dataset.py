"""数据集划分(training/split_dataset.py):真实的图片与标签文件,像用户一样运行脚本。"""

from __future__ import annotations

import hashlib
import itertools
import random
from collections import Counter
from pathlib import Path

import yaml

from tests.fixtures.training_tools import load_tool, run_tool, write_image, write_label


def _export(directory: Path, count: int = 20, *, classes_txt: bool = True) -> Path:
    """模拟标注工具导出的目录:图片与同名 .txt 放在一起,外加 classes.txt。"""
    for index in range(count):
        write_image(directory / f"shot_{index:03d}.png", seed=index)
        rows = [f"{index % 2} 0.5 0.5 0.2 0.2", f"{(index + 1) % 2} 0.2 0.2 0.1 0.1"]
        write_label(directory / f"shot_{index:03d}.txt", rows)
    if classes_txt:
        (directory / "classes.txt").write_text("enemy\ncoin\n", encoding="utf-8")
    return directory


def _split(*args: str | Path):
    return run_tool("split_dataset.py", *args)


def _snapshot(directory: Path) -> dict[str, str]:
    return {
        item.relative_to(directory).as_posix(): hashlib.sha1(item.read_bytes()).hexdigest()
        for item in sorted(directory.rglob("*"))
        if item.is_file()
    }


def _stems(directory: Path) -> list[str]:
    return sorted(item.stem for item in directory.iterdir())


def test_export_directory_becomes_a_trainable_dataset(tmp_path):
    source = _export(tmp_path / "export")
    before = _snapshot(source)
    out = tmp_path / "dataset"

    done = _split("--images", source, "--out", out)

    assert done.returncode == 0, done.stdout + done.stderr
    assert "训练集 16 张,验证集 4 张" in done.stdout
    assert "结论:没有" in done.stdout  # 划分完自动体检,且没有错误
    train, val = _stems(out / "images" / "train"), _stems(out / "images" / "val")
    assert len(train) == 16 and len(val) == 4
    assert sorted(train + val) == [f"shot_{index:03d}" for index in range(20)]  # 不重不漏
    assert _stems(out / "labels" / "train") == train and _stems(out / "labels" / "val") == val
    for split in ("train", "val"):
        for image in (out / "images" / split).iterdir():
            assert image.read_bytes() == (source / image.name).read_bytes()
            label = out / "labels" / split / f"{image.stem}.txt"
            assert label.read_text(encoding="utf-8") == (source / label.name).read_text(
                encoding="utf-8"
            )
    config = yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))
    assert config == {
        "train": "images/train",
        "val": "images/val",
        "names": {0: "enemy", 1: "coin"},
    }
    assert _snapshot(source) == before, "原始目录不应被改动"


def test_dataset_can_be_moved_because_data_yaml_has_no_absolute_path(tmp_path):
    out = tmp_path / "dataset"
    assert _split("--images", _export(tmp_path / "export"), "--out", out).returncode == 0
    moved = tmp_path / "elsewhere" / "renamed"
    moved.parent.mkdir()
    out.rename(moved)

    done = run_tool("check_dataset.py", "--data", moved / "data.yaml")

    assert done.returncode == 0, done.stdout
    assert f"数据根目录:{moved.resolve()}" in done.stdout


def test_same_seed_gives_the_same_split_and_another_seed_a_different_one(tmp_path):
    source = _export(tmp_path / "export", 30)
    results = []
    for name, seed in (("a", "7"), ("b", "7"), ("c", "8")):
        out = tmp_path / name
        assert _split("--images", source, "--out", out, "--seed", seed).returncode == 0
        results.append(_stems(out / "images" / "val"))

    assert results[0] == results[1]
    assert results[0] != results[2]


def test_val_ratio_controls_the_share(tmp_path):
    source = _export(tmp_path / "export", 20)
    out = tmp_path / "dataset"

    assert _split("--images", source, "--out", out, "--val-ratio", "0.5").returncode == 0

    assert len(_stems(out / "images" / "val")) == 10
    for bad in ("0", "1", "1.5"):
        refused = _split("--images", source, "--out", tmp_path / "x", "--val-ratio", bad)
        assert refused.returncode == 1 and "--val-ratio 应该在 0 和 1 之间" in refused.stdout


def test_labels_in_a_separate_directory_and_names_from_the_command_line(tmp_path):
    images, labels = tmp_path / "shots", tmp_path / "txt"
    for index in range(6):
        write_image(images / f"s{index}.jpg", seed=index)
        write_label(labels / f"s{index}.txt", ["1 0.5 0.5 0.2 0.2"])
    out = tmp_path / "dataset"

    done = _split("--images", images, "--labels", labels, "--out", out, "--names", "boss, 金币")

    assert done.returncode == 0, done.stdout
    config = yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))
    assert config["names"] == {0: "boss", 1: "金币"}
    assert len(list((out / "images" / "train").glob("*.jpg"))) == 5


def test_class_names_that_yaml_would_misread_are_quoted(tmp_path):
    """类别名是 on、123、带冒号的词时,写进 data.yaml 再读出来必须还是原来的字符串。"""
    source = _export(tmp_path / "export", 6, classes_txt=False)
    out = tmp_path / "dataset"

    done = _split("--images", source, "--out", out, "--names", "on,123")
    assert done.returncode == 0, done.stdout
    config = yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))
    assert config["names"] == {0: "on", 1: "123"}

    common = load_tool("_common")
    for name in ("on", "null", "123", "1.5", "a: b", "# 不是注释", "带 空格", "金币", "x'y\"z"):
        text = f"names:\n  0: {common.yaml_scalar(name)}\n"
        assert yaml.safe_load(text) == {"names": {0: name}}, name


def test_images_without_a_label_file_are_left_out_unless_asked(tmp_path):
    source = _export(tmp_path / "export", 10)
    for index in range(3):
        write_image(source / f"unlabeled_{index}.png", seed=100 + index)

    default = tmp_path / "default"
    done = _split("--images", source, "--out", default)
    assert done.returncode == 0
    assert "有 3 张图没有同名的标签文件,没有纳入" in done.stdout
    kept = _stems(default / "images" / "train") + _stems(default / "images" / "val")
    assert len(kept) == 10 and not any(stem.startswith("unlabeled") for stem in kept)

    included = tmp_path / "included"
    done = _split("--images", source, "--out", included, "--include-unlabeled")
    assert done.returncode == 0
    assert "其中 3 张没有标签的图按背景图纳入" in done.stdout
    labels = list((included / "labels").rglob("unlabeled_*.txt"))
    assert len(labels) == 3 and all(label.read_text(encoding="utf-8") == "" for label in labels)


def test_existing_output_is_not_overwritten_without_force(tmp_path):
    source = _export(tmp_path / "export", 10)
    out = tmp_path / "dataset"
    assert _split("--images", source, "--out", out).returncode == 0
    (out / "notes.txt").write_text("我自己的笔记", encoding="utf-8")
    before = _snapshot(out)

    refused = _split("--images", source, "--out", out, "--seed", "9")
    assert refused.returncode == 1
    assert "输出目录里已经有数据了" in refused.stdout
    assert _snapshot(out) == before

    forced = _split("--images", source, "--out", out, "--seed", "9", "--force")
    assert forced.returncode == 0
    after = _snapshot(out)
    assert after != before
    assert (out / "notes.txt").read_text(encoding="utf-8") == "我自己的笔记"  # 别的文件不动
    assert len([name for name in after if name.startswith("images/")]) == 10  # 没有旧文件残留


def _project(directory: Path, count: int = 6) -> Path:
    """原始数据按 images/、labels/ 两个目录放的项目(不少人就是这样整理截图和标签的)。"""
    for index in range(count):
        write_image(directory / "images" / f"shot_{index}.png", seed=index)
        write_label(directory / "labels" / f"shot_{index}.txt", ["0 0.5 0.5 0.2 0.2"])
    return directory


def test_output_on_top_of_the_originals_is_refused_and_nothing_is_deleted(tmp_path):
    """原始图片在 proj/images、标签在 proj/labels,输出目录写成 proj:划分结果要写进 proj/images
    和 proj/labels——那正是原始目录。以前先是提示「加 --force 覆盖」,加了之后原始图片和标签
    被删光。"""
    project = _project(tmp_path / "proj")
    before = _snapshot(project)

    for extra in ([], ["--force"]):
        done = _split(
            *("--images", project / "images", "--labels", project / "labels"),
            *("--out", project, "--names", "a", *extra),
        )

        assert done.returncode == 1, done.stdout + done.stderr
        assert "重叠" in done.stdout
        assert "--force" not in done.stdout, "这种情况下不能再劝人加 --force"
        assert _snapshot(project) == before, "原始图片和标签一个都不能少"


def test_output_inside_or_around_the_originals_is_refused(tmp_path):
    """输出目录在原始目录里面(下次划分会把这次生成的图当成原始截图),或者原始目录在输出的
    images / labels 里面(--force 会连它一起删),都不行;放在旁边可以。"""
    shots = _export(tmp_path / "shots", 6)
    inside = _split("--images", shots, "--out", shots / "dataset")
    assert inside.returncode == 1 and "重叠" in inside.stdout
    assert not (shots / "dataset").exists()

    nested = tmp_path / "nested"
    for index in range(6):
        write_image(nested / "images" / "raw" / f"shot_{index}.png", seed=index)
        write_label(nested / "images" / "raw" / f"shot_{index}.txt", ["0 0.5 0.5 0.2 0.2"])
    before = _snapshot(nested)
    around = _split(
        "--images", nested / "images" / "raw", "--out", nested, "--names", "a", "--force"
    )
    assert around.returncode == 1 and "重叠" in around.stdout
    assert _snapshot(nested) == before

    project = _project(tmp_path / "proj")
    before = _snapshot(project / "images") | _snapshot(project / "labels")
    beside = _split(
        *("--images", project / "images", "--labels", project / "labels"),
        *("--out", project / "dataset", "--names", "a"),
    )
    assert beside.returncode == 0, beside.stdout + beside.stderr
    assert _snapshot(project / "images") | _snapshot(project / "labels") == before
    assert len(_stems(project / "dataset" / "images" / "train")) == 5


def test_inputs_that_cannot_be_split_are_explained(tmp_path):
    source = _export(tmp_path / "export", 6, classes_txt=False)

    no_names = _split("--images", source, "--out", tmp_path / "a")
    assert no_names.returncode == 1 and "不知道类别名" in no_names.stdout

    write_image(source / "shot_000.jpg", seed=50)  # 与 shot_000.png 主文件名相同
    clash = _split("--images", source, "--out", tmp_path / "b", "--names", "a,b")
    assert clash.returncode == 1 and "主文件名相同" in clash.stdout

    missing = _split("--images", tmp_path / "nope", "--out", tmp_path / "c", "--names", "a")
    assert missing.returncode == 1 and "图片目录不存在" in missing.stdout

    empty = tmp_path / "only_images"
    write_image(empty / "a.png")
    write_image(empty / "b.png", seed=2)
    unlabeled = _split("--images", empty, "--out", tmp_path / "d", "--names", "a")
    assert unlabeled.returncode == 1 and "能用的图片不足 2 张" in unlabeled.stdout

    duplicated = _split("--images", empty, "--out", tmp_path / "e", "--names", "a,a")
    assert duplicated.returncode == 1 and "类别名有重复" in duplicated.stdout
    for name in "abcde":
        assert not (tmp_path / name).exists(), "被拒绝的划分不应留下输出目录"


def test_split_that_produces_broken_data_exits_non_zero(tmp_path):
    """划分完自动体检;标签有错(这里是类别索引超出类别数)时退出码非 0。"""
    source = _export(tmp_path / "export", 6)
    write_label(source / "shot_000.txt", ["5 0.5 0.5 0.2 0.2"])

    done = _split("--images", source, "--out", tmp_path / "dataset")

    assert done.returncode == 1
    assert "类别索引 5 不在 data.yaml 的 names 里" in done.stdout
    assert "下一步训练" not in done.stdout


def test_plan_keeps_every_class_on_both_sides_when_possible():
    tool = load_tool("split_dataset")
    common = [(f"img{index:02d}", {0}) for index in range(40)]
    rare = [("rare_a", {0, 1}), ("rare_b", {1})]  # 类别 1 只出现在两张图里
    lonely = [("lonely", {2})]  # 类别 2 只出现在一张图里:没法两边都有

    for seed in range(25):
        train, val = tool.plan_split(common + rare + lonely, 0.2, seed)
        assert sorted(train + val) == sorted(name for name, _ in common + rare + lonely)
        assert len({"rare_a", "rare_b"} & set(train)) == 1, f"seed={seed}"
        assert len({"rare_a", "rare_b"} & set(val)) == 1, f"seed={seed}"
        assert "lonely" in train, f"seed={seed}: 只有一张图的类别要留在训练集(放验证集就学不到了)"
        assert 7 <= len(val) <= 10, f"seed={seed}: 验证集 {len(val)} 张"

    assert tool.plan_split(common, 0.2, 3) == tool.plan_split(list(reversed(common)), 0.2, 3)
    assert tool.plan_split([("a", {0}), ("b", {0})], 0.01, 0) in ((["a"], ["b"]), (["b"], ["a"]))


def test_plan_never_takes_a_class_away_from_training():
    """为了让验证集也有某个类别而「挪一张过去」时不能顾此失彼:挪的那张图上还有别的类别,
    挪走之后训练集可能就没有那个类别了。以前 2 万个随机的小数据集里有 742 个是这样——类别明明
    不止一张图,训练集里却一张都没有。"""
    tool = load_tool("split_dataset")

    for trial in range(3000):
        rng = random.Random(trial)
        items = [
            (f"i{index}", {cls for cls in range(3) if rng.random() < 0.4})
            for index in range(rng.randint(3, 8))
        ]
        classes = dict(items)

        train, val = tool.plan_split(items, 0.2, trial)

        assert sorted(train + val) == sorted(classes) and train and val, f"trial={trial}"
        images_with = Counter(cls for _, found in items for cls in found)
        for cls, count in images_with.items():
            if count >= 2:
                assert any(cls in classes[name] for name in train), (
                    f"trial={trial}: 类别 {cls} 有 {count} 张图,训练集里却没有:"
                    f"{items} → {train} / {val}"
                )
        # 验证集不为了凑类别越挪越大:超出比例的话,里面的每一张都得是某个类别在验证集里的独苗
        wanted = min(max(round(len(items) * 0.2), 1), len(items) - 1)
        in_val = Counter(cls for name in val for cls in classes[name])
        spare = [name for name in val if all(in_val[cls] >= 2 for cls in classes[name])]
        assert len(val) <= wanted or not spare, f"trial={trial}: {items} → 验证集 {val}"
        # 验证集里缺的类别数,不比穷举所有分法(训练集一个类别都不缺的那些)能做到的多
        fewest = _fewest_classes_missing_from_validation(classes)
        if fewest is not None:
            missing = sum(1 for cls, count in images_with.items() if count >= 2 and not in_val[cls])
            assert missing == fewest, f"trial={trial}: {items} → {train} / {val}"


def _fewest_classes_missing_from_validation(classes: dict[str, set[int]]) -> int | None:
    """穷举所有分法:训练集一个类别都不缺的前提下,验证集最少缺几个「不止一张图」的类别。
    没有哪种分法能让训练集不缺类别时返回 None。"""
    every = set().union(*classes.values())
    several = [cls for cls in every if sum(cls in found for found in classes.values()) >= 2]
    fewest: int | None = None
    for size in range(1, len(classes)):
        for val in itertools.combinations(classes, size):
            train = [name for name in classes if name not in val]
            if set().union(*(classes[name] for name in train)) != every:
                continue
            missing = sum(1 for cls in several if not any(cls in classes[name] for name in val))
            fewest = missing if fewest is None else min(fewest, missing)
    return fewest


def test_plan_keeps_the_validation_set_small_on_a_tiny_dataset():
    """5 张图按 0.2 划分:以前验证集能有 3 张(训练集只剩 2 张)。"""
    tool = load_tool("split_dataset")
    items = [("i0", {0, 2}), ("i1", {0, 1}), ("i2", {2}), ("i3", set()), ("i4", set())]
    classes = dict(items)

    for seed in range(20):
        train, val = tool.plan_split(items, 0.2, seed)

        assert len(val) == 1, f"seed={seed}: 验证集 {val}"
        assert {cls for name in train for cls in classes[name]} == {0, 1, 2}, f"seed={seed}"
