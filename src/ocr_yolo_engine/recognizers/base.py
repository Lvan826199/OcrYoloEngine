"""识别器统一抽象与原始结果结构。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import cv2
import numpy as np

from ocr_yolo_engine.schemas import Method


def rgb_to_bgr(image: np.ndarray) -> np.ndarray:
    """把管线的 RGB 图转成 OpenCV 原生的 BGR(连续内存),供按 BGR 口径吃 ndarray 的第三方库使用。

    ultralytics 与 PaddleOCR 自己读文件得到的都是 BGR,对传入的 ndarray 也按 BGR 处理;
    直接把 RGB 递过去,模型看到的就是红蓝对调的图。
    """
    bgr: np.ndarray = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return bgr


@dataclass
class RawDetection:
    """识别器原始输出:bbox 基于传入识别器的那张图(可能是 ROI 裁剪图)。"""

    source: Method
    label: str | None
    text: str | None
    confidence: float
    bbox: list[float]  # [x1, y1, x2, y2]


@dataclass
class InferContext:
    """单次推理上下文。"""

    conf_threshold: float
    model: str | None = None
    templates: list[str] = field(default_factory=list)
    # 开放词汇提示词(仅 yolo_world 用),保序:下标即类别下标。
    classes: list[str] = field(default_factory=list)
    # 这次推理实际用的模型版本,管线据此写响应里的 model_version。管线在推理开始时先按当前
    # 配置填上;基于模型注册表的识别器取到模型后,应改成与那份权重配套的版本号(权重、类别表、
    # 版本号出自同一份配置,服务运行中换配置也不会对不上)。放进工作进程的识别器带不回它的改动;
    # 目前只有 OCR 走进程隔离,它不用模型注册表。
    model_version: str | None = None


class Recognizer(ABC):
    """所有识别器的统一契约:吃预处理图 + 上下文,吐 RawDetection。"""

    # 推理是否需要按 model_key 串行:底层引擎非线程安全(PaddleOCR/YOLO)时为 True;
    # 纯函数式计算(如 OpenCV 模板匹配)可置 False,由执行器跳过模型锁以提升吞吐。
    requires_serial_inference: bool = True

    # 是否从模型注册表按 ctx.model 取模型:执行器锁键与响应 model_version 回填据此判断,
    # 上层不再对方法名做硬编码分支。
    uses_model_registry: bool = False

    # 同一个模型键最多同时执行几次推理。None = 由 requires_serial_inference 决定(串行 1 个 /
    # 不限);自带并发容量的识别器(如工作进程池)填具体数字,执行器按它发放名额。
    max_concurrency: int | None = None

    @abstractmethod
    def infer(self, image: np.ndarray, ctx: InferContext) -> list[RawDetection]:
        """image 为 RGB;坐标基于输入图,偏移与归一化由上层 finalize_detections 完成。"""
        raise NotImplementedError

    def warm_up(self) -> None:  # noqa: B027 - 有意提供空的默认实现,不强制子类覆盖
        """把第一次推理之前要做的准备(加载引擎、拉起工作进程)提前做掉;默认无事可做,可重复调用。"""

    def close(self) -> None:  # noqa: B027 - 有意提供空的默认实现,不强制子类覆盖
        """释放识别器占用的外部资源(如工作进程);默认无事可做,可重复调用。"""
