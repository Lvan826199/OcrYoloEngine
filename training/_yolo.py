"""训练、评估、预测:对 ultralytics 的一层薄封装,供本目录的几个脚本共用。

ultralytics(连同 torch)只在真正调用这里的函数时才导入,所以只看帮助信息、只做数据集体检
都不需要装它。安装:`uv sync --extra dev --extra yolo`。
"""

from __future__ import annotations

import json
import math
import os
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from _common import keep_output_encoding, label_path_for, list_images, load_data_yaml

# 服务默认的置信度门槛(OYE_DEFAULT_CONF_THRESHOLD 的默认值):请求里不写 conf_threshold 时用它。
# 评估时额外照服务的方式把图预测一遍,给出「按这个门槛调用,报出来的框有多少是对的、目标能找到
# 多少」——mAP 很高的模型,接到服务上可能什么都检不出来(置信度普遍偏低),也可能多报一倍的框
# (还分不清),只看 mAP 两种都看不出来。
SERVICE_CONF = 0.25
# 检出的框和人工标的框类别相同、重合(交并比)不低于它,才算对上。
MATCH_IOU = 0.5
# 评估时照服务的方式预测用的门槛。比服务默认门槛低得多:置信度不低于某个门槛的检出,和直接按那个
# 门槛预测得到的是同一批,所以预测这一遍就能算出任意门槛下的情况(用来建议「门槛调到多少合适」)。
SWEEP_CONF = 0.01

# 训练框架的几个默认值:每批 16 张图(batch);攒够 64 张图的梯度才更新一次权重(nbs);
# 分辨率 640(权重里没有记训练分辨率时用它)。
FRAMEWORK_BATCH = 16
FRAMEWORK_NOMINAL_BATCH = 64
FRAMEWORK_IMGSZ = 640


class ToolError(Exception):
    """训练工具跑不下去时的错误(带一句给人看的说明)。"""


def _ultralytics() -> Any:
    # 训练框架默认会在运行中自己联网装包:比如数据集里有一张它打不开的图,它就去装一个图片格式
    # 插件,顺带把 Pillow 也升级掉。依赖由 uv.lock 锁定的环境不该被悄悄改动,所以这里默认关掉
    # (这个开关在框架第一次被导入时读取,必须在导入之前设好)。确实想让它自己装的,
    # 运行前设环境变量 YOLO_AUTOINSTALL=true。
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    try:
        # Windows 上它一被加载就把标准输出改成 UTF-8,加载完改回去。包本身是懒加载的
        # (`import ultralytics` 几乎什么都不做),改编码的那句在 ultralytics.utils 里,
        # 所以这里把 utils 也一并导入——否则要等到后面取 ultralytics.YOLO 时才执行,就管不到了。
        with keep_output_encoding():
            import ultralytics
            import ultralytics.utils  # noqa: F401
    except ImportError as exc:
        raise ToolError(
            "没有安装 ultralytics(YOLO 训练与推理框架)。安装:uv sync --extra dev --extra yolo"
        ) from exc
    return ultralytics


def load_model(weights: str | os.PathLike[str], *, open_vocabulary: bool = False) -> Any:
    """加载一份权重。只写文件名(如 yolov8n.pt)且本地没有时,框架会自动下载官方的预训练权重。"""
    module = _ultralytics()
    text = str(weights)
    path = Path(text)
    if len(path.parts) > 1 and not path.is_file():
        raise ToolError(f"找不到权重文件:{path}")
    loader = module.YOLOWorld if open_vocabulary else module.YOLO
    try:
        return loader(text)
    except Exception as exc:  # 框架在这里抛的异常五花八门:下载失败、文件损坏、不是权重文件
        raise ToolError(f"加载权重 {text} 失败:{exc}") from exc


def model_classes(model: Any) -> dict[int, str]:
    return {int(index): str(name) for index, name in model.names.items()}


def require_same_classes(
    weights_classes: dict[int, str], data_classes: dict[int, str], weights: object
) -> None:
    """权重认识的类别要和 data.yaml 对得上:标签里写的是类别索引,对不上的话指标和标签全是错的。

    只是改了名字(个数相同、名字不同)不算错——索引才是对应关系。
    """
    if len(weights_classes) != len(data_classes):
        raise ToolError(
            f"权重 {weights} 认识 {len(weights_classes)} 个类别,data.yaml 里是 "
            f"{len(data_classes)} 个,对不上。这里要用在这份数据集上训练出来的权重。"
        )
    same_names = set(weights_classes.values()) == set(data_classes.values())
    if same_names and weights_classes != data_classes:
        raise ToolError(
            f"权重 {weights} 的类别顺序和 data.yaml 不一样"
            f"(权重:{_class_list(weights_classes)};data.yaml:{_class_list(data_classes)})。"
            "标签里写的是类别索引,顺序不同就全对错了;请把 data.yaml 的 names 改回训练时的顺序。"
        )


def _class_list(classes: dict[int, str]) -> str:
    return ", ".join(f"{index}={classes[index]}" for index in sorted(classes))


@dataclass
class ClassMetrics:
    index: int
    name: str
    instances: int  # 验证集里这个类别的目标数
    precision: float | None  # 验证集里没有这个类别时为 None(算不出来)
    recall: float | None
    map50: float | None
    map50_95: float | None
    # 照服务的方式(默认门槛)实际预测时:人工标的目标里找到的比例、报出来的框里对的比例
    recall_at_conf: float | None = None
    precision_at_conf: float | None = None


@dataclass
class Metrics:
    """一份权重在某个数据集划分上的指标。mAP50-95 是比较两个模型时用的主指标。"""

    weights: str
    data: str
    split: str
    imgsz: int
    images: int
    precision: float
    recall: float
    map50: float
    map50_95: float
    classes: list[ClassMetrics] = field(default_factory=list)
    # 上面的精确率、召回率是训练框架在「模型自己最合适的门槛」下算的。下面几项说的是实际调用时的
    # 情况:照服务的方式把这些图预测一遍,和人工标签逐个对出来的(全部类别合在一起数)
    conf: float = SERVICE_CONF  # 服务默认的置信度门槛
    recall_at_conf: float | None = None  # 按这个门槛调用:人工标的目标里找到的比例
    precision_at_conf: float | None = (
        None  # 按这个门槛调用:报出来的框里对的比例(一个框都没报时为 None)
    )
    best_conf: float | None = None  # 在这份数据上最均衡的门槛
    best_precision: float | None = None  # 门槛调到 best_conf 时的精确率
    best_recall: float | None = None  # 门槛调到 best_conf 时的召回率
    # 这份权重训练时的分辨率(服务推理时用的就是它)。和上面的 imgsz 不同时,
    # mAP 等几项与服务上的表现对不上
    trained_imgsz: int | None = None
    # 体检在这个划分里发现的错误数:有问题的图会被训练框架丢掉,上面的指标只算剩下的图
    dataset_errors: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_weights(
    weights: str | os.PathLike[str],
    data: str | os.PathLike[str],
    *,
    imgsz: int | None = None,
    device: str | None = None,
    split: str = "val",
    workers: int | None = None,
) -> Metrics:
    """在数据集的某个划分(默认验证集)上评估一份权重。

    imgsz 不给时用这份权重训练时的分辨率——服务推理时用的就是它。
    """
    from check_dataset import check_dataset  # 目标数直接数标签文件,不依赖框架的统计

    _ultralytics()  # 没装框架的话先说这个,而不是先说别的
    weights_path = Path(weights)
    if not weights_path.is_file():
        raise ToolError(f"找不到权重文件:{weights_path}")
    config = load_data_yaml(data)
    if split not in config.splits:
        raise ToolError(f"data.yaml 里没有 {split} 这个划分")
    report = check_dataset(data)
    stats = report.splits[split]
    model = load_model(weights_path)
    require_same_classes(model_classes(model), config.names, weights_path)
    trained = trained_imgsz(model)
    imgsz = imgsz or trained or FRAMEWORK_IMGSZ

    options: dict[str, Any] = {
        "data": str(config.yaml_path),
        "imgsz": imgsz,
        "split": split,
        "plots": False,
        "verbose": False,
    }
    if device is not None:
        options["device"] = device
    if workers is not None:
        options["workers"] = workers
    result = model.val(**options)

    box = result.box
    by_class = {int(cls): position for position, cls in enumerate(result.ap_class_index)}
    view = service_view(weights_path, config, split, device=device)
    precision_at, recall_at = view.at(SERVICE_CONF)
    best_conf = view.best_conf()
    best_precision, best_recall = view.at(best_conf) if best_conf is not None else (None, None)
    classes = []
    for index, name in config.names.items():
        instances = stats.instances.get(index, 0)
        class_precision_at, class_recall_at = view.at(SERVICE_CONF, index)
        numbers: tuple[float | None, ...] = (None, None, None, None)
        if index in by_class:
            numbers = tuple(float(v) for v in box.class_result(by_class[index]))
        classes.append(
            ClassMetrics(index, name, instances, *numbers, class_recall_at, class_precision_at)
        )
    return Metrics(
        weights=str(weights_path.resolve()),
        data=str(config.yaml_path),
        split=split,
        imgsz=imgsz,
        images=stats.images,
        precision=float(box.mp),
        recall=float(box.mr),
        map50=float(box.map50),
        map50_95=float(box.map),
        classes=classes,
        recall_at_conf=recall_at,
        precision_at_conf=precision_at,
        best_conf=best_conf,
        best_precision=best_precision,
        best_recall=best_recall,
        trained_imgsz=trained,
        dataset_errors=_errors_in_split(report, config.splits[split]),
    )


def clearly_worse(candidate: Metrics, baseline: Metrics, tolerance: float = 0.05) -> list[str]:
    """新模型比旧模型明显变差的地方,每处一句话;没有就是空列表。

    看两样:每个类别的 mAP50-95(整体变好、个别类别被带偏,是自训练最常见的出错方式);照服务的
    方式(默认置信度门槛)实际预测时的召回率与精确率(mAP 不看置信度的绝对高低:模型整体变得
    「不自信」、或者多报的框变多的时候 mAP 可以照涨,接到服务上却是漏得更多、错得更多)。
    低出 tolerance 以内的当作指标本身的波动,不算。
    """
    found = []
    before = {row.index: row.map50_95 for row in baseline.classes}
    classes = []
    for row in candidate.classes:
        old = before.get(row.index)
        if row.map50_95 is not None and old is not None and old - row.map50_95 > tolerance:
            classes.append(f"{row.name}({old:.3f} → {row.map50_95:.3f})")
    if classes:
        found.append(f"这些类别明显变差:{'、'.join(classes)}")
    for title, old_value, new_value in (
        ("召回率", baseline.recall_at_conf, candidate.recall_at_conf),
        ("精确率", baseline.precision_at_conf, candidate.precision_at_conf),
    ):
        if old_value is not None and new_value is not None and old_value - new_value > tolerance:
            found.append(
                f"按服务默认门槛 {candidate.conf:g} 调用时的{title} "
                f"{old_value:.3f} → {new_value:.3f},明显变差"
            )
    return found


def trained_imgsz(model: Any) -> int | None:
    """这份权重训练时的分辨率(训练框架把它和权重存在一起);没有记就返回 None。

    服务推理时不指定分辨率,框架用的就是它。评估、预标注、自训练默认也用它,结果才和服务上的一致:
    实测按 320 训练的模型,按 640 评估时 mAP50-95 是 0.808,按 320 是 0.994(服务上 18 个目标
    检出 18 个)。
    """
    value = getattr(model, "overrides", {}).get("imgsz")
    if isinstance(value, list | tuple):
        value = max(value, default=None)
    return int(value) if value else None


@dataclass
class Scored:
    """一个检出和人工标签对过之后:哪个类别、置信度多少、对没对上。"""

    cls: int
    conf: float
    matched: bool


@dataclass
class ServiceView:
    """照服务的方式把一批图预测一遍、和人工标签逐个对过之后的结果。"""

    truth: dict[int, int]  # 类别索引 -> 人工标了多少个目标
    scored: list[Scored] = field(default_factory=list)  # 每一个检出
    images: int = 0  # 对了多少张图

    def at(self, conf: float, cls: int | None = None) -> tuple[float | None, float | None]:
        """按门槛 conf 调用时的(精确率, 召回率);cls 不给就是全部类别合在一起数。

        精确率:报出来的框里对的比例(一个框都没报时算不出来);
        召回率:人工标的目标里找到的比例(没有目标时算不出来)。
        """
        kept = [item for item in self.scored if item.conf >= conf and cls in (None, item.cls)]
        matched = sum(item.matched for item in kept)
        total = sum(self.truth.values()) if cls is None else self.truth.get(cls, 0)
        return (matched / len(kept) if kept else None, matched / total if total else None)

    def best_conf(self) -> float | None:
        """在这份数据上,门槛调到多少最均衡(精确率与召回率的调和平均最高)。

        门槛落在相邻两个置信度之间时留下的检出不变,所以逐段算;最好的那一段取中点
        (一样好的有几段时取最宽的一段:离两头都远,换一批图也不容易偏)。没有目标、没有检出、
        或者一个都没对上时返回 None。
        """
        total = sum(self.truth.values())
        ordered = sorted(self.scored, key=lambda item: -item.conf)
        best, low, high = 0.0, 0.0, 0.0
        matched = 0
        for position, item in enumerate(ordered):
            matched += item.matched
            below = ordered[position + 1].conf if position + 1 < len(ordered) else SWEEP_CONF
            if below >= item.conf or not total:
                continue  # 置信度相同的检出要么都留,要么都不留
            balance = 2 * matched / (position + 1 + total)
            wider = item.conf - below > high - low
            if balance > best + 1e-9 or (balance > best - 1e-9 and wider and best > 0):
                best, low, high = balance, below, item.conf
        if best <= 0:
            return None
        middle = (low + high) / 2
        for digits in range(2, 8):  # 取整之后还得落在这一段里(0.993~0.998 的中点取两位是 1.00)
            if low < round(middle, digits) <= high:
                return round(middle, digits)
        return middle


def _overlap(a: Box, b: Box) -> float:
    """两个框的交并比。"""
    width = min(a.cx + a.w / 2, b.cx + b.w / 2) - max(a.cx - a.w / 2, b.cx - b.w / 2)
    height = min(a.cy + a.h / 2, b.cy + b.h / 2) - max(a.cy - a.h / 2, b.cy - b.h / 2)
    shared = max(0.0, width) * max(0.0, height)
    union = a.w * a.h + b.w * b.h - shared
    return shared / union if union > 0 else 0.0


def match_detections(truth: list[Box], found: list[Box]) -> list[Scored]:
    """把一张图上的检出和人工标的框逐个对,返回每个检出对没对上(按置信度从高到低排)。

    对上:类别相同、交并比不低于 MATCH_IOU。一个目标只能被一个检出对上——同一个目标报了两次,
    第二次算多报。置信度高的检出先挑,挑和自己重合最多的那个还没被对上的目标。这样排在前面的
    检出对没对上,不受排在后面的影响,所以按任何门槛截断,结果都和直接按那个门槛预测再对一样。
    """
    taken: set[int] = set()
    scored = []
    for box in sorted(found, key=lambda item: -item.conf):
        chosen, most = None, MATCH_IOU
        for index, target in enumerate(truth):
            if index in taken or target.cls != box.cls:
                continue
            overlap = _overlap(box, target)
            if overlap >= most:
                chosen, most = index, overlap
        if chosen is not None:
            taken.add(chosen)
        scored.append(Scored(box.cls, box.conf, chosen is not None))
    return scored


def read_truth(label: Path, class_count: int) -> list[Box] | None:
    """一张图的人工标签。没有标签文件是背景图(空列表);标签有错返回 None——训练框架会把
    这样的图整张丢掉,评估时也不算它。"""
    from check_dataset import parse_label_rows  # 与体检用同一套规则

    if not label.is_file():
        return []
    try:
        text = label.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    rows, errors, _warnings = parse_label_rows(text, class_count)
    if errors:
        return None
    return [Box(cls, x, y, w, h, 1.0) for cls, x, y, w, h in rows if w > 0 and h > 0]


def service_view(
    weights: str | os.PathLike[str],
    config: Any,
    split: str,
    *,
    device: str | None = None,
) -> ServiceView:
    """照服务的方式把一个划分的图预测一遍,和人工标签逐个对。

    训练框架验证时给的精确率 / 召回率曲线不能直接拿来说「接到服务上会怎样」:它验证时一个框可以
    同时报几个类别,服务预测时一个框只报一个。实测同一个模型同一批图,曲线在门槛 0.25 处给出的
    精确率是 0.226,照服务的方式数出来是 0.450(报出 40 个框,对 18 个)。

    「照服务的方式」:重新加载一份权重(验证会改动内存里的模型),一次一张图,分辨率用权重训练时
    的那个——服务就是这样调用的。
    """
    model = load_model(weights)
    view = ServiceView(truth={index: 0 for index in config.names})
    images = [image for directory in config.splits[split] for image in list_images(directory)]
    found = predict_boxes(model, images, conf=SWEEP_CONF, device=device, batch=1)
    for image in images:
        truth = read_truth(label_path_for(image), len(config.names))
        if image not in found or truth is None:
            continue  # 读不出来的图、标签有错的图:训练框架也不算它们
        view.images += 1
        for box in truth:
            view.truth[box.cls] += 1
        view.scored.extend(match_detections(truth, found[image]))
    return view


def _errors_in_split(report: Any, directories: list[Path]) -> int:
    """体检报告里,落在这个划分(它的图片目录、标签目录)里的错误有多少处。"""
    roots = list(directories) + [label_path_for(d / "x.png").parent for d in directories]
    count = 0
    for problem in report.errors:
        path = Path(report.root) / problem.where
        count += any(root == path or root in path.parents for root in roots)
    return count


def _display_width(text: str) -> int:
    """在终端里占几列:中文等全角字符占两列。"""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def _pad(text: str, width: int, *, right: bool = False) -> str:
    """按终端里的显示宽度补空格(Python 自带的对齐按字符数算,中文会对不齐)。"""
    space = " " * max(0, width - _display_width(text))
    return space + text if right else text + space


def format_metrics(metrics: Metrics, baseline: Metrics | None = None) -> str:
    """指标表。给了 baseline 时每个数后面带上相对它的变化。"""
    column = 10 if baseline is None else 19
    at_precision, at_recall = f"精确率@{metrics.conf:g}", f"召回率@{metrics.conf:g}"
    keys = ("precision", "recall", "map50", "map50_95", "precision_at_conf", "recall_at_conf")
    titles = ("精确率", "召回率", "mAP50", "mAP50-95", at_precision, at_recall)
    widths = (column, column, column, column, column + 3, column + 3)

    def cell(value: float | None, old: float | None, width: int) -> str:
        if value is None:
            return _pad("—", width, right=True)
        text = f"{value:.3f}"
        if baseline is not None and old is not None:
            text += f" ({value - old:+.3f})"
        elif baseline is not None:
            text += " " * 9
        return _pad(text, width, right=True)

    def row_text(name: str, instances: int, current: object, old: object) -> str:
        line = "  " + _pad(name, name_width) + _pad(str(instances), 8, right=True)
        for key, width in zip(keys, widths, strict=True):
            line += cell(getattr(current, key), getattr(old, key) if old else None, width)
        return line

    name_width = max([_display_width(row.name) for row in metrics.classes] + [4])
    header = "  " + _pad("类别", name_width) + _pad("目标数", 8, right=True)
    for title, width in zip(titles, widths, strict=True):
        header += _pad(title, width, right=True)
    lines = [header]
    old_rows = {row.index: row for row in baseline.classes} if baseline else {}
    for row in metrics.classes:
        lines.append(row_text(row.name, row.instances, row, old_rows.get(row.index)))
    total = sum(row.instances for row in metrics.classes)
    lines.append(row_text("全部", total, metrics, baseline))
    lines.append(
        f"  ({at_precision}、{at_recall}:照服务的方式(默认置信度门槛 {metrics.conf:g})把这些图"
        "实际预测一遍,"
        "\n   报出来的框里对的比例、人工标的目标里找到的比例;"
        "\n   精确率、召回率两列是训练框架在模型自己最合适的门槛下算的)"
    )
    missing = [row.name for row in metrics.classes if row.map50 is None]
    if missing:
        lines.append(f"  (验证集里没有这些类别的目标,指标算不出来:{', '.join(missing)})")
    if metrics.trained_imgsz and metrics.imgsz != metrics.trained_imgsz:
        lines.append(
            f"  注意:这份权重是按分辨率 {metrics.trained_imgsz} 训练的,服务推理时也用它;"
            f"精确率到 mAP50-95 这四列是按 {metrics.imgsz} 评估的,"
            "\n        和服务上的表现对不上(最后两列不受影响)。"
        )
    lines.extend(_threshold_advice(metrics))
    return "\n".join(lines)


def _threshold_advice(metrics: Metrics) -> list[str]:
    """默认门槛下明显不如「最均衡的门槛」时,把情况和可以怎么办直接说出来。"""
    best_precision, best_recall = metrics.best_precision, metrics.best_recall
    if metrics.best_conf is None or best_precision is None or best_recall is None:
        return []
    shown = f"{metrics.best_conf:.2f}"
    if abs(float(shown) - metrics.best_conf) > 1e-9:
        shown = f"{metrics.best_conf:g}"  # 两位小数写不准的(如 0.996)照实写
    change = f"或者调用时把 conf_threshold 调到 {shown} 左右"
    margin = ""  # 建议的门槛太靠边时:留不出余量,换一批图就可能不对
    if metrics.best_conf >= 0.9:
        margin = ";\n         这个门槛已经很高,说明多报的框置信度也不低,只适合临时用"
    elif metrics.best_conf <= 0.1:
        margin = ";\n         这个门槛已经很低,说明模型整体不自信,只适合临时用"
    lines = []
    found, right = metrics.recall_at_conf, metrics.precision_at_conf
    if found is not None and found + 0.05 < best_recall:
        lines.append(
            f"  提醒:模型给出的置信度普遍偏低,按默认门槛 {metrics.conf:g} 调用会漏掉不少目标"
            f"(只找到 {found:.0%})。"
            f"\n        多练一些轮数通常就好了(图片少的时候尤其需要);{change}"
            f"\n        (在这份数据上,那样能找到 {best_recall:.0%} 的目标,"
            f"报出来的框 {best_precision:.0%} 是对的{margin})。"
        )
    if right is not None and right + 0.05 < best_precision:
        lines.append(
            f"  提醒:按默认门槛 {metrics.conf:g} 调用,报出来的框只有 {right:.0%} 是对的"
            "(其余是多报的)。"
            f"\n        多练一些轮数通常就好了;{change}"
            f"\n        (在这份数据上,那样报出来的框 {best_precision:.0%} 是对的,"
            f"能找到 {best_recall:.0%} 的目标{margin})。"
        )
    return lines


def nominal_batch_size(train_images: int, batch: int | None) -> int | None:
    """图片很少时,把「攒多少张图的梯度才更新一次权重」调小,保证每一轮至少更新一次。

    返回要传给训练框架的 nbs;None 表示不用动(框架默认的 64 已经能做到每轮至少一次)。

    框架每攒 round(nbs / 每批张数) 批才更新一次权重,默认是 4 批。训练集不到 4 批的时候,
    一轮下来更新不到一次:10 张图练 60 轮,权重其实只更新 15 次。实测(10 张图,
    ultralytics 8.4.251,mAP50-95 验证集 / 测试集):默认设置 15 轮 0.421 / 0.404、
    30 轮 0.327 / 0.293、60 轮 0.894 / 0.901;每轮更新一次则是 0.890 / 0.896、
    0.866 / 0.812、0.915 / 0.911。只把它调到「每轮正好一次」为止,不再往小调:
    40 张图(一轮 3 批)上,5 / 10 / 20 轮的验证集 mAP50-95 是默认 0.833 / 0.940 / 0.913、
    每轮一次 0.903 / 0.954 / 0.930、每批都更新 0.880 / 0.860 / 0.919——再小没有稳定的好处。
    """
    size = FRAMEWORK_BATCH if batch is None else batch
    if size <= 0 or train_images <= 0:  # 每批张数交给框架自己挑(-1)时不知道一轮有几批,不动
        return None
    per_epoch = math.ceil(train_images / size) * size  # 一轮的批数 × 每批张数
    return per_epoch if per_epoch < FRAMEWORK_NOMINAL_BATCH else None


def count_training_images(data: str | os.PathLike[str]) -> int:
    """训练集有几张图:数 data.yaml 里 train 指向的目录(可以有多个)下的图片文件。"""
    return sum(len(list_images(directory)) for directory in load_data_yaml(data).splits["train"])


@dataclass
class TrainResult:
    best: Path  # 验证集上表现最好的权重
    run_dir: Path  # 这次训练的产物目录(曲线图、每轮指标等)
    metrics: Metrics


def train_model(
    data: str | os.PathLike[str],
    *,
    weights: str = "yolov8n.pt",
    epochs: int = 100,
    imgsz: int | None = None,
    device: str | None = None,
    batch: int | None = None,
    patience: int | None = None,
    workers: int | None = None,
    seed: int = 0,
    project: str | os.PathLike[str] = "runs/detect",
    name: str = "train",
    exist_ok: bool = False,
    resume: bool = False,
    quiet: bool = False,
) -> TrainResult:
    """训练一个模型,训练完用最优权重在验证集上评估一遍,把指标写进产物目录的 metrics.json。

    imgsz 不给时沿用起点权重训练时的分辨率(官方预训练权重是 640)。
    resume=True 时 weights 应该是上次训练留下的 last.pt,从中断的地方接着练。
    """
    if resume and not Path(weights).is_file():
        raise ToolError(f"找不到要接着练的权重文件:{weights}")
    model = load_model(weights)
    if resume:
        model.train(resume=True)
        # 接着练的时候,数据集和分辨率都以上次训练记下来的为准
        data_yaml = Path(str(model.trainer.args.data))
    else:
        data_yaml = load_data_yaml(data).yaml_path
        options: dict[str, Any] = {
            "data": str(data_yaml),
            "epochs": epochs,
            "seed": seed,
            # 必须给绝对路径:不同版本的 ultralytics 对相对路径的处理不一样(新版会再套一层目录)
            "project": str(Path(project).resolve()),
            "name": name,
            "exist_ok": exist_ok,
            "verbose": not quiet,
        }
        for key, value in (
            ("imgsz", imgsz),
            ("device", device),
            ("batch", batch),
            ("patience", patience),
            ("workers", workers),
        ):
            if value is not None:
                options[key] = value
        train_images = count_training_images(data_yaml)
        nbs = nominal_batch_size(train_images, batch)
        if nbs is not None:
            options["nbs"] = nbs
            if not quiet:
                print(
                    f"训练集只有 {train_images} 张图:改为每攒 {nbs} 张图的梯度更新一次权重"
                    f"(框架默认攒 {FRAMEWORK_NOMINAL_BATCH} 张,图这么少的话一轮更新不到一次)。"
                )
        model.train(**options)

    trainer = model.trainer
    best = Path(str(trainer.best)).resolve()
    run_dir = Path(str(trainer.save_dir)).resolve()
    if not best.is_file():
        raise ToolError(f"训练结束了,但没有找到最优权重:{best}")
    # 不指定分辨率:用刚训练出来的权重里记着的那个
    metrics = evaluate_weights(best, data_yaml, device=device, workers=workers)
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return TrainResult(best=best, run_dir=run_dir, metrics=metrics)


@dataclass
class Box:
    """一个检测框:类别索引 + 相对图片宽高的中心点与宽高(0~1)+ 置信度。"""

    cls: int
    cx: float
    cy: float
    w: float
    h: float
    conf: float

    def label_row(self) -> str:
        return f"{self.cls} {self.cx:.6f} {self.cy:.6f} {self.w:.6f} {self.h:.6f}"


def load_detector(
    weights: str | os.PathLike[str], prompts: list[str] | None = None
) -> tuple[Any, dict[int, str]]:
    """加载用来预测的模型,返回(模型, 类别索引 → 类别名)。

    prompts 不为空时按开放词汇模型(YOLO-World)加载:类别就是这些文字提示词,不需要训练。
    """
    if prompts:
        model = load_model(weights, open_vocabulary=True)
        try:
            model.set_classes(prompts)
        except ImportError as exc:  # 文字提示词要靠 clip 编码,它没装上
            raise ToolError(
                f"开放词汇模型需要的依赖没有装全({exc})。安装:uv sync --extra dev --extra yolo"
            ) from exc
        return model, dict(enumerate(prompts))
    model = load_model(weights)
    return model, model_classes(model)


def read_image(path: Path) -> Any | None:
    """把图片读成交给模型的数组(三通道,蓝绿红顺序,与训练时框架读图的方式一致);读不出来返回 None。

    自己读、不把路径交给框架,原因有三:框架拿到一批路径时,其中一张打不开就让整批预测失败;
    它打不开图还会尝试联网安装图片格式插件;路径里有中文时,OpenCV 自己按路径读图在 Windows 上
    读不出来(这里先把文件读成字节再解码,不受影响)。
    """
    import cv2  # 懒加载:只看帮助信息时不必加载
    import numpy as np

    try:
        raw = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if raw.size == 0:
        return None
    try:
        return cv2.imdecode(raw, cv2.IMREAD_COLOR)  # 解不出来时返回 None
    except cv2.error:
        return None


def predict_boxes(
    model: Any,
    images: list[Path],
    *,
    conf: float = 0.25,
    imgsz: int | None = None,
    device: str | None = None,
    batch: int = 16,
) -> dict[Path, list[Box]]:
    """对一批图片做预测,返回每张图的检测框(置信度不低于 conf 的)。

    imgsz 不给时用权重训练时的分辨率(服务推理时也是这样)。
    读不出来的图(文件损坏、不是图片)不在返回值里,由调用方单独列出来。
    """
    found: dict[Path, list[Box]] = {}
    options: dict[str, Any] = {"conf": conf, "verbose": False}
    if imgsz is not None:
        options["imgsz"] = imgsz
    if device is not None:
        options["device"] = device
    for start in range(0, len(images), batch):
        loaded = [(path, read_image(path)) for path in images[start : start + batch]]
        readable = [(path, image) for path, image in loaded if image is not None]
        if not readable:
            continue
        results = model.predict([image for _path, image in readable], **options)
        for (path, _image), result in zip(readable, results, strict=True):
            boxes = result.boxes
            rows = zip(boxes.cls.tolist(), boxes.xywhn.tolist(), boxes.conf.tolist(), strict=True)
            found[path] = [
                Box(int(cls), float(x), float(y), float(w), float(h), float(score))
                for cls, (x, y, w, h), score in rows
            ]
    return found


def images_in(directory: str | os.PathLike[str]) -> list[Path]:
    path = Path(directory)
    if not path.is_dir():
        raise ToolError(f"图片目录不存在:{path}")
    images = list_images(path)
    if not images:
        raise ToolError(f"图片目录里没有图片:{path}")
    return images
