"""训练工具链的真实端到端:真实训练(ultralytics + torch,CPU)、真实服务进程。

默认测试环境不装训练框架,这些用例只在 `uv run pytest -m smoke` 里跑(GitHub 的 Smoke 流水线在
Linux 与 Windows 上各跑一遍,用的是锁定版本的依赖)。数据是 training/make_demo_dataset.py 生成的
合成数据集(两类目标:红色方块 enemy、金黄色圆 coin),几十张 320x320 的小图。

整个文件共用一次训练(`trained` 夹具):训练时服务进程已经在跑,训练脚本带着 --register 与
--notify,训练完自己登记、自己通知服务——和使用者的操作完全一样。
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from tests.fixtures.http_service import ServiceProcess
from tests.fixtures.training_tools import TRAINING, load_tool, run_tool, write_image

pytestmark = pytest.mark.smoke

IMGSZ = 320
EPOCHS = 20
NAMES = {0: "enemy", 1: "coin"}
# 分辨率只在第一次训练时指定。之后的评估、预标注、自训练、接着练都不写:训练框架把训练时的
# 分辨率和权重存在一起,服务推理时用的就是它,工具默认也用它
_CPU = ("--device", "cpu")
_TRAIN = ("--imgsz", str(IMGSZ), *_CPU, "--workers", "0")


def _tool(script: str, *args: object) -> subprocess.CompletedProcess[str]:
    """运行训练脚本。工作目录就是跑测试时所在的目录(与其他冒烟用例一样):预训练权重
    yolov8n.pt 不在这里时,训练框架会下载到这里,下次直接复用。"""
    return run_tool(script, *(str(arg) for arg in args))


def _truth(label: Path) -> list[tuple[str, float, float]]:
    """人工标签里的目标:(类别名, 中心 x, 中心 y),坐标是像素。"""
    rows = []
    for line in label.read_text(encoding="utf-8").splitlines():
        if line.strip():
            cls, cx, cy, _w, _h = line.split()
            rows.append((NAMES[int(cls)], float(cx) * IMGSZ, float(cy) * IMGSZ))
    return rows


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    pytest.importorskip("ultralytics")
    root = tmp_path_factory.mktemp("training")
    made = _tool("make_demo_dataset.py", "--out", root / "ds", "--unlabeled", "24")
    assert made.returncode == 0, made.stdout + made.stderr
    data = root / "ds" / "data.yaml"

    service = ServiceProcess(root)
    try:
        service.wait_ready()
        train = _tool(
            "train.py", "--data", data, "--epochs", EPOCHS, *_TRAIN,
            "--project", root / "runs", "--name", "first",
            "--register", "demo", "--models-config", root / "models.yaml",
            "--store", root / "store", "--notify", service.base,
        )  # fmt: skip
        if "加载权重 yolov8n.pt 失败" in train.stdout:
            pytest.skip(f"无法获取 yolov8n 预训练权重:{train.stdout[-300:]}")
        yield SimpleNamespace(
            root=root,
            data=data,
            service=service,
            train=train,
            run_dir=root / "runs" / "first",
            best=root / "runs" / "first" / "weights" / "best.pt",
        )
    finally:
        service.stop()


def test_training_registers_the_model_and_the_running_service_detects_with_it(trained):
    """训练 → 登记 → 通知 → 检测:服务全程没有重启。"""
    output = trained.train.stdout
    assert trained.train.returncode == 0, output[-3000:] + trained.train.stderr[-3000:]
    assert "数据集体检" in output and "没有发现问题" in output
    assert "已登记模型 demo(版本 v1)" in output
    assert "服务已重新读取配置,demo(版本 v1)现在就能用" in output

    metrics = json.loads((trained.run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["images"] == 10
    assert [row["name"] for row in metrics["classes"]] == ["enemy", "coin"]
    assert metrics["map50"] > 0.8, metrics  # 两类目标一眼就能分开,练 20 轮之后远高于这个数
    # 「按服务默认门槛调用时的召回率」:mAP 高不代表服务检得出来(置信度可能普遍偏低),
    # 所以单独算、单独报;下面再用真实服务对一遍
    assert metrics["conf"] == 0.25
    assert metrics["recall_at_conf"] >= 0.6, metrics
    assert "精确率@0.25" in output and "召回率@0.25" in output
    assert metrics["imgsz"] == metrics["trained_imgsz"] == IMGSZ

    # 训练集只有 40 张图(一轮 3 批):训练工具把「攒多少张图的梯度更新一次权重」从框架默认的 64
    # 调成 48,保证每一轮至少更新一次。框架把实际生效的参数写在产物目录的 args.yaml 里
    assert "训练集只有 40 张图" in output
    used = yaml.safe_load((trained.run_dir / "args.yaml").read_text(encoding="utf-8"))
    assert (used["batch"], used["nbs"]) == (16, 48), (used["batch"], used["nbs"])

    registered = yaml.safe_load((trained.root / "models.yaml").read_text(encoding="utf-8"))
    entry = registered["models"]["demo"]
    assert entry["version"] == "v1" and entry["classes"] == NAMES
    assert Path(entry["path"]).read_bytes() == trained.best.read_bytes()

    yolo = load_tool("_yolo")
    index_of = {name: index for index, name in NAMES.items()}
    scored = []  # 服务返回的每一个框:对没对上人工标签(用训练工具自己的规则对)
    truth_total = matched = 0
    labels_seen: set[str] = set()
    for image in sorted((trained.root / "ds" / "images" / "val").glob("*.png")):
        label_file = trained.root / "ds" / "labels" / "val" / f"{image.stem}.txt"
        truth = _truth(label_file)
        encoded = base64.b64encode(image.read_bytes()).decode()
        status, body = trained.service.request(
            "POST",
            "/v1/detect",
            {"image": {"base64": encoded}, "model": "demo", "conf_threshold": 0.25},
        )
        assert status == 200, body
        result = body["method_results"]["yolo"]
        assert result["model_version"] == "v1"
        found = []
        boxes = []
        for item in result["detections"]:
            left, top, right, bottom = item["bbox"]
            found.append((item["label"], (left + right) / 2, (top + bottom) / 2))
            boxes.append(
                yolo.Box(
                    index_of[item["label"]],
                    (left + right) / 2 / IMGSZ,
                    (top + bottom) / 2 / IMGSZ,
                    (right - left) / IMGSZ,
                    (bottom - top) / IMGSZ,
                    item["confidence"],
                )
            )
        scored.extend(yolo.match_detections(yolo.read_truth(label_file, class_count=2), boxes))
        labels_seen.update(label for label, _x, _y in found)
        truth_total += len(truth)
        for label, x, y in truth:  # 人工标的每个目标:服务有没有在它中心 10 像素之内报出同一类别
            matched += any(
                name == label and abs(fx - x) < 10 and abs(fy - y) < 10 for name, fx, fy in found
            )
    assert labels_seen <= {"enemy", "coin"}, labels_seen  # 类别名来自登记时写进配置的类别表
    assert matched >= truth_total * 0.6, f"人工标注 {truth_total} 个目标,服务只对上 {matched} 个"
    # 训练时记下的「精确率@0.25 / 召回率@0.25」说的就是服务按默认门槛对这些图实际返回的结果:
    # 服务报了多少个框、其中多少个对上了人工标签,和训练工具自己数出来的完全一样
    right_boxes = sum(item.matched for item in scored)
    assert metrics["recall_at_conf"] == pytest.approx(right_boxes / truth_total), (
        len(scored),
        right_boxes,
    )
    assert metrics["precision_at_conf"] == pytest.approx(right_boxes / len(scored)), (
        len(scored),
        right_boxes,
    )


def test_registration_refuses_a_class_table_the_weights_were_not_trained_with(trained):
    """给错了类别表(个数不对、顺序不对)拒绝登记,什么都不动;只是改了名字的照常登记。

    权重里记着训练时的类别表(这里是 0=enemy, 1=coin)。拿另一份 data.yaml 来登记、或者手写
    --classes 时把顺序写反,服务会按错的索引给检出起名——这正是登记脚本要消灭的那类问题。
    """
    config, store = trained.root / "regcheck.yaml", trained.root / "regcheck_store"
    common = ("--weights", trained.best, "--models-config", config, "--store", store)

    wrong_count = _tool("register_model.py", *common, "--name", "m", "--classes", "a,b,c")
    assert wrong_count.returncode == 1, wrong_count.stdout
    assert "这份权重训练时是 2 个类别(0=enemy, 1=coin)" in wrong_count.stdout
    wrong_order = _tool("register_model.py", *common, "--name", "m", "--classes", "coin,enemy")
    assert wrong_order.returncode == 1, wrong_order.stdout
    assert "顺序" in wrong_order.stdout
    assert not config.exists() and not store.exists()

    renamed = _tool("register_model.py", *common, "--name", "m", "--classes", "怪物,金币")
    assert renamed.returncode == 0, renamed.stdout + renamed.stderr
    entry = yaml.safe_load(config.read_text(encoding="utf-8"))["models"]["m"]
    assert entry["classes"] == {0: "怪物", 1: "金币"}
    assert (store / "m-v1.pt").read_bytes() == trained.best.read_bytes()


def test_evaluate_gives_the_numbers_training_wrote_down_and_compares_two_weights(trained):
    report = trained.root / "eval.json"
    alone = _tool("evaluate.py", "--weights", trained.best, "--data", trained.data, *_CPU,
                  "--json", report)  # fmt: skip
    assert alone.returncode == 0, alone.stdout[-2000:]
    written = json.loads((trained.run_dir / "metrics.json").read_text(encoding="utf-8"))
    current = json.loads(report.read_text(encoding="utf-8"))["current"]
    # 没写 --imgsz:按权重训练时的分辨率(320)评估,所以和训练结束时记下的一样
    assert current["imgsz"] == IMGSZ
    assert current["map50_95"] == pytest.approx(written["map50_95"], abs=1e-6)
    assert current["classes"] == written["classes"]
    assert "注意:这份权重是按分辨率" not in alone.stdout

    other = trained.root / "eval640.json"
    at_640 = _tool("evaluate.py", "--weights", trained.best, "--data", trained.data, *_CPU,
                   "--imgsz", "640", "--json", other)  # fmt: skip
    assert at_640.returncode == 0, at_640.stdout[-2000:]
    assert "注意:这份权重是按分辨率 320 训练的,服务推理时也用它" in at_640.stdout
    elsewhere = json.loads(other.read_text(encoding="utf-8"))["current"]
    assert (elsewhere["imgsz"], elsewhere["trained_imgsz"]) == (640, IMGSZ)
    # 「照服务的方式」的两项不跟着 --imgsz 变:服务推理时用的是训练时的分辨率
    for key in ("precision_at_conf", "recall_at_conf", "best_conf"):
        assert elsewhere[key] == current[key], key

    same = _tool(
        "evaluate.py", "--weights", trained.best, "--compare", trained.best,
        "--data", trained.data, *_CPU, "--require-better",
    )  # fmt: skip
    assert same.returncode == 1  # 没有更好:带 --require-better 时以退出码 1 结束
    assert "两份权重的 mAP50-95 相同" in same.stdout
    assert "(+0.000)" in same.stdout

    stock = _tool("evaluate.py", "--weights", "yolov8n.pt", "--data", trained.data, *_CPU)
    assert stock.returncode == 1
    assert "认识 80 个类别,data.yaml 里是 2 个" in stock.stdout


def test_auto_label_output_can_be_turned_into_a_dataset(trained):
    """预标注 → 划分 → 体检:中间夹一张坏图,不能拖垮整批。"""
    raw = trained.root / "raw"
    raw.mkdir()
    for image in sorted((trained.root / "ds" / "unlabeled").glob("*.png")):
        (raw / image.name).write_bytes(image.read_bytes())
    (raw / "broken.png").write_bytes(b"this is not an image")
    out = trained.root / "labeled"

    done = _tool(
        "auto_label.py", "--images", raw, "--out", out, "--weights", trained.best,
        "--data", trained.data, *_CPU,
    )  # fmt: skip

    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    assert "预标注完成:24 张图" in done.stdout
    assert "有 1 张图读不出来" in done.stdout
    assert (out / "classes.txt").read_text(encoding="utf-8") == "enemy\ncoin\n"
    assert not (out / "labels" / "broken.txt").exists()
    assert "broken.png\t读不出来" in (out / "review.txt").read_text(encoding="utf-8")
    labels = sorted((out / "labels").glob("*.txt"))
    assert len(labels) == 24
    parse = load_tool("check_dataset").parse_label_text
    boxes = 0
    for label in labels:
        classes, errors, _warnings = parse(label.read_text(encoding="utf-8"), class_count=2)
        assert errors == [], (label.name, errors)
        boxes += len(classes)
    assert boxes >= 24, "每张图至少有一个目标,练过 20 轮的模型不该大面积漏掉"

    (raw / "broken.png").unlink()
    split = _tool(
        "split_dataset.py", "--images", raw, "--labels", out / "labels",
        "--classes-file", out / "classes.txt", "--out", trained.root / "ds2",
    )  # fmt: skip
    assert split.returncode == 0, split.stdout[-2000:]
    assert "没有发现问题" in split.stdout


def test_self_training_never_ends_up_with_a_worse_model(trained):
    """真实跑一轮自训练。新模型好不好由真实训练决定,这里验证的是不管哪种结果都守住的规矩:
    验证集的图不会混进训练集;新模型没有更好就原样保留旧模型;每一步都有记录。"""
    pool = trained.root / "pool"
    pool.mkdir()
    for image in sorted((trained.root / "ds" / "unlabeled").glob("*.png")):
        (pool / image.name).write_bytes(image.read_bytes())
    val_image = trained.root / "ds" / "images" / "val" / "val_000.png"
    (pool / "sneaked_in.png").write_bytes(val_image.read_bytes())
    pool_before = {path.name: path.read_bytes() for path in pool.iterdir()}
    out = trained.root / "selftrain"

    done = _tool(
        "self_train.py", "--data", trained.data, "--unlabeled", pool, "--weights", trained.best,
        "--out", out, "--rounds", "1", "--epochs", "3", *_CPU, "--workers", "0",
    )  # fmt: skip

    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    assert "有 1 张已经在数据集里" in done.stdout
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["excluded_known"] == 1
    (record,) = summary["rounds"]
    assert record["pool"] == 24
    assert record["selected"] + record["skipped_ambiguous"] + record["skipped_empty"] == 24
    if record["selected"] == 0:
        assert summary["final_weights"] == str(trained.best)
        assert "没有一张图是模型有把握的" in done.stdout
        return

    # 没写 --imgsz:这一轮沿用起点权重训练时的分辨率
    used = yaml.safe_load((out / "round1" / "train" / "args.yaml").read_text(encoding="utf-8"))
    assert used["imgsz"] == IMGSZ
    # 这一轮的数据集:原来的 40 张原地引用 + 挑中的图(复制一份);验证集还是人工标注的那 10 张
    assert record["train_images"] == 40 + record["selected"]
    round_dir = out / "round1" / "dataset"
    written = yaml.safe_load((round_dir / "data.yaml").read_text(encoding="utf-8"))
    assert Path(written["train"][0]) == (trained.root / "ds" / "images" / "train").resolve()
    assert Path(written["val"]) == (trained.root / "ds" / "images" / "val").resolve()
    copies = list((round_dir / "images" / "train").iterdir())
    assert len(copies) == record["selected"]
    assert val_image.read_bytes() not in {image.read_bytes() for image in copies}
    # 没有标注的原图所在的目录:没有被改动,也没有多出标签、缓存之类的文件
    assert {path.name: path.read_bytes() for path in pool.iterdir()} == pool_before
    assert record["before"] == pytest.approx(summary["start_map"])
    assert record["after"] is not None
    if record["accepted"]:
        assert record["after"] >= record["before"] + 0.005
        assert summary["final_weights"] == record["weights"] != str(trained.best)
        assert Path(summary["final_weights"]).is_file()
        assert summary["final_map"] == pytest.approx(record["after"])
    else:
        assert summary["final_weights"] == str(trained.best)
        assert summary["final_map"] == pytest.approx(summary["start_map"])
        assert "保留原来的模型" in done.stdout


def test_output_keeps_its_encoding_after_the_framework_is_loaded(trained):
    """Windows 上训练框架一被导入就把标准输出改成 UTF-8;评估结果是在那之后打印的,编码不能已经
    被换掉——否则同一次运行的输出前一半是系统编码、后一半是 UTF-8。

    让输出编码容不下中文(与英文 Windows 上把输出重定向到文件相同):中文应当是 \\uXXXX 转义,
    整个输出里没有别的编码的字节。其他系统上框架不改编码,这条用例在那里只是照常通过。
    """
    done = subprocess.run(
        [sys.executable, str(TRAINING / "evaluate.py")]
        + ["--data", str(trained.data), "--weights", str(trained.best), *_CPU, "--workers", "0"],
        capture_output=True,
        env={**os.environ, "PYTHONIOENCODING": "ascii"},
        check=False,
        timeout=900,
    )

    tail = done.stdout[-2000:] + done.stderr[-2000:]
    assert done.returncode == 0, tail
    assert "数据集".encode("unicode_escape") in done.stdout, tail
    assert "精确率".encode("unicode_escape") in done.stdout, tail
    assert done.stdout.isascii(), tail


def _installed(package: str) -> bool:
    """当前环境里能不能导入这个包(另起一个进程看,不受本进程已导入内容的影响)。"""
    probe = (
        f"import importlib.util, sys; sys.exit(0 if importlib.util.find_spec({package!r}) else 1)"
    )
    return subprocess.run([sys.executable, "-c", probe], check=False).returncode == 0


def test_a_broken_image_does_not_make_the_framework_install_packages(trained):
    """训练框架遇到打不开的图,默认会自己联网安装一个图片格式插件(连带升级 Pillow)——
    依赖锁定的环境就这样被悄悄改掉了。训练工具默认关掉这个行为:评估一份带坏图的数据集,
    照常给出指标、提醒有坏图,环境里的包不变。"""
    if _installed("pi_heif"):
        pytest.skip("环境里已经有 pi_heif,看不出它有没有被自动安装")
    broken = trained.root / "ds_broken"
    for kind, suffix in (("images", ".png"), ("labels", ".txt")):
        target = broken / kind / "val"
        target.mkdir(parents=True)
        for source in sorted((trained.root / "ds" / kind / "val").glob(f"*{suffix}")):
            (target / source.name).write_bytes(source.read_bytes())
    (broken / "images" / "val" / "broken.png").write_bytes(b"this is not an image")
    (broken / "labels" / "val" / "broken.txt").write_text(BOX + "\n", encoding="utf-8")
    train_dir = (trained.root / "ds" / "images" / "train").as_posix()
    (broken / "data.yaml").write_text(
        f"train: {json.dumps(train_dir)}\nval: images/val\nnames:\n  0: enemy\n  1: coin\n",
        encoding="utf-8",
    )

    done = _tool("evaluate.py", "--weights", trained.best, "--data", broken / "data.yaml", *_CPU)

    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    assert "数据集体检发现 1 处错误" in done.stdout
    assert "全部" in done.stdout  # 指标照常给出(只算读得出来的那 10 张)
    assert not _installed("pi_heif"), "训练框架在运行中自己装了包"


def test_interrupted_training_picks_up_where_it_stopped(trained):
    """训练到一半进程没了(断电、被杀),用 --resume 接上,把剩下的轮数练完。"""
    run_dir = trained.root / "runs" / "interrupted"
    results, last = run_dir / "results.csv", run_dir / "weights" / "last.pt"
    command = [
        sys.executable, str(TRAINING / "train.py"), "--data", str(trained.data),
        "--epochs", "4", *_TRAIN, "--project", str(trained.root / "runs"),
        "--name", "interrupted", "--skip-check",
    ]  # fmt: skip
    process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 600
        stable_size = -1
        while time.monotonic() < deadline and process.poll() is None:
            # 第 1 轮的指标已经记下、权重也写完了(大小不再变)就动手:这时第 2 轮还在练
            done_epochs = len(results.read_text().splitlines()) - 1 if results.is_file() else 0
            if done_epochs >= 1 and last.is_file():
                if last.stat().st_size == stable_size:
                    break
                stable_size = last.stat().st_size
            time.sleep(0.2)
        assert process.poll() is None, "训练在被打断之前就结束了,这条用例没有测到接着练"
    finally:
        process.kill()
        process.wait(30)
    finished_before = len(results.read_text().splitlines()) - 1
    assert 1 <= finished_before < 4

    resumed = _tool("train.py", "--resume", last)

    assert resumed.returncode == 0, resumed.stdout[-3000:] + resumed.stderr[-3000:]
    assert "训练完成" in resumed.stdout
    assert len(results.read_text().splitlines()) - 1 == 4  # 一共 4 轮,接上之后练满
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["imgsz"] == IMGSZ and metrics["images"] == 10


# ---------------------------------------------------------------------------
# 数据集体检的规则,与训练框架自己的标签校验对照
# ---------------------------------------------------------------------------

BOX = "0 0.5 0.5 0.2 0.2"
# (名字, 标签内容;None = 没有标签文件, 图片:ok / corrupt / tiny)
LABEL_CASES: list[tuple[str, str | None, str]] = [
    ("ok", BOX, "ok"),
    ("two_boxes", f"{BOX}\n1 0.3 0.3 0.1 0.1", "ok"),
    ("empty_label", "", "ok"),
    ("no_label_file", None, "ok"),
    ("duplicate_rows", f"{BOX}\n{BOX}", "ok"),
    ("zero_width", "0 0.5 0.5 0 0.2", "ok"),
    ("slightly_over_one", "0 1.005 0.5 0.2 0.2", "ok"),
    ("slightly_below_zero", "0 -0.005 0.5 0.2 0.2", "ok"),
    ("polygon", "0 0.1 0.1 0.9 0.1 0.9 0.9", "ok"),
    ("class_out_of_range", "2 0.5 0.5 0.2 0.2", "ok"),
    ("negative_class", "-1 0.5 0.5 0.2 0.2", "ok"),
    ("coordinate_above_one", "0 1.5 0.5 0.2 0.2", "ok"),
    ("pixel_coordinates", "0 320 240 50 50", "ok"),
    ("negative_coordinate", "0 -0.5 0.5 0.2 0.2", "ok"),
    ("four_columns", "0 0.5 0.5 0.2", "ok"),
    ("six_columns", "0 0.5 0.5 0.2 0.2 0.9", "ok"),
    ("ragged_rows", f"{BOX}\n0 0.5 0.5 0.2", "ok"),
    ("not_a_number", "enemy 0.5 0.5 0.2 0.2", "ok"),
    ("polygon_with_odd_point", "0 0.1 0.1 0.9 0.1 0.9 0.9 0.5", "ok"),
    ("corrupt_image", BOX, "corrupt"),
    ("not_an_image", BOX, "garbage"),
    ("tiny_image", BOX, "tiny"),
]
# 体检有意比训练框架严的地方:老版本的框架照单全收(把 0.5 当成类别 0、把矩形框当成两个点的
# 多边形、接受负的宽度),新版本已经改成拒绝。这几种不管框架收不收,体检都报错。
STRICTER_THAN_OLD_FRAMEWORK: list[tuple[str, str | None, str]] = [
    ("fractional_class", "0.5 0.5 0.5 0.2 0.2", "ok"),
    ("box_and_polygon_mixed", f"{BOX}\n0 0.1 0.1 0.9 0.1 0.9 0.9", "ok"),
    ("slightly_negative_width", "0 0.5 0.5 -0.005 0.2", "ok"),
]


# 把每一对(图片, 标签)交给训练框架自己的校验函数,打印被它当成「损坏」丢掉的那些。
# 放在单独的进程里跑、并且不让框架自己装包:它遇到打不开的图会去联网安装图片格式插件。
_FRAMEWORK_VERDICT = """
import json, os, sys
from ultralytics.data.utils import verify_image_label

images, labels, names = sys.argv[1], sys.argv[2], sys.argv[3:]
dropped = []
for name in names:
    pair = (os.path.join(images, name + ".png"), os.path.join(labels, name + ".txt"))
    if verify_image_label((*pair, "", False, 2, 0, 0, False))[8]:
        dropped.append(name)
print("DROPPED=" + json.dumps(dropped))
"""


def test_dataset_check_flags_exactly_the_images_the_training_framework_would_drop(tmp_path):
    """训练框架遇到有问题的图只打一行警告、把图丢掉。体检的价值在于把这些图一张不漏地报出来,
    所以它的判定必须和框架一致——这里把每一种情况同时交给两边,逐一对照。"""
    pytest.importorskip("ultralytics")
    cases = LABEL_CASES + STRICTER_THAN_OLD_FRAMEWORK
    images, labels = tmp_path / "images" / "train", tmp_path / "labels" / "train"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    for number, (name, text, image_kind) in enumerate(cases):
        if image_kind == "corrupt":
            (images / f"{name}.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"garbage" * 20)
        elif image_kind == "garbage":
            (images / f"{name}.png").write_bytes(b"this is not an image")
        elif image_kind == "tiny":
            write_image(images / f"{name}.png", width=8, height=8, seed=number)
        else:
            write_image(images / f"{name}.png", seed=number)
        if text is not None:
            (labels / f"{name}.txt").write_text(text + "\n" if text else "", encoding="utf-8")
    write_image(tmp_path / "images" / "val" / "v.png", seed=999)
    (tmp_path / "labels" / "val").mkdir()
    (tmp_path / "labels" / "val" / "v.txt").write_text(BOX + "\n", encoding="utf-8")
    data = tmp_path / "data.yaml"
    data.write_text("train: images/train\nval: images/val\nnames:\n  0: a\n  1: b\n")

    report = load_tool("check_dataset").check_dataset(data)
    flagged = {Path(problem.where).stem for problem in report.errors}

    names = [name for name, _text, _image_kind in cases]
    framework = subprocess.run(
        [sys.executable, "-c", _FRAMEWORK_VERDICT, str(images), str(labels), *names],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "YOLO_AUTOINSTALL": "false"},
        check=False,
    )
    verdict = [line for line in framework.stdout.splitlines() if line.startswith("DROPPED=")]
    assert verdict, framework.stdout[-2000:] + framework.stderr[-2000:]
    dropped = set(json.loads(verdict[-1].removeprefix("DROPPED=")))

    assert dropped <= flagged, f"框架会丢掉、体检却没报的:{sorted(dropped - flagged)}"
    stricter = {name for name, _text, _image_kind in STRICTER_THAN_OLD_FRAMEWORK}
    assert stricter <= flagged, f"这几种体检应该报错:{sorted(stricter - flagged)}"
    plain = {name for name, _text, _image_kind in LABEL_CASES}
    kept_anyway = sorted((flagged - dropped) & plain)
    assert flagged & plain == dropped & plain, f"体检报了、框架其实照收的:{kept_anyway}"
