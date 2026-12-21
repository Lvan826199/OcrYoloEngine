"""进程隔离识别器测试用的识别器工厂。

工作进程用 spawn 启动,只能按「模块路径:函数名」导入工厂,所以工厂必须放在可导入的模块里
(不能是测试函数里的闭包)。这里建的都是真实识别器(真实模板库 + 真实模板图)。
"""

from __future__ import annotations

import logging
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np

from ocr_yolo_engine.errors import EngineError, ErrorCode
from ocr_yolo_engine.recognizers.base import InferContext, RawDetection
from ocr_yolo_engine.recognizers.template import TemplateRecognizer
from ocr_yolo_engine.templates.store import TemplateSpec, TemplateStore

TEMPLATE_NAME = "button"


def _store(
    template_path: str, threshold: float, scales: list[float] | None, name: str = TEMPLATE_NAME
) -> TemplateStore:
    params: dict[str, Any] = {"threshold": threshold}
    if scales:
        params["scales"] = scales
    return TemplateStore({name: TemplateSpec(name, template_path, "v1", params)})


def template_recognizer(
    template_path: str,
    threshold: float = 0.9,
    scales: list[float] | None = None,
    name: str = TEMPLATE_NAME,
) -> TemplateRecognizer:
    """真实模板匹配识别器(关闭请求内并行,行为最简单)。"""
    return TemplateRecognizer(store=_store(template_path, threshold, scales, name), max_parallel=1)


class _ChattyTemplateRecognizer(TemplateRecognizer):
    """推理时读写标准输入输出的识别器:模拟第三方库(如 PaddleOCR 的日志)的行为。"""

    def infer(self, image: np.ndarray, ctx: InferContext) -> list[RawDetection]:
        print("STDOUT-NOISE:python-print", flush=True)
        os.write(1, b"STDOUT-NOISE:fd-write\n")  # 绕过 sys.stdout、直接写文件描述符 1(C 库的做法)
        swallowed = os.read(0, 4096)  # 直接读文件描述符 0:没隔离的话会抢走父进程标准输入里的内容
        print(f"STDIN-READ:{swallowed!r}", flush=True)
        return super().infer(image, ctx)


def chatty_template_recognizer(template_path: str) -> TemplateRecognizer:
    print("STDOUT-NOISE:factory", flush=True)
    return _ChattyTemplateRecognizer(store=_store(template_path, 0.9, None), max_parallel=1)


class _MarkingTemplateRecognizer(TemplateRecognizer):
    """每次推理一开始就建一个标记文件:测试据此确切知道「工作进程已经在推理了」。"""

    marker = ""

    def infer(self, image: np.ndarray, ctx: InferContext) -> list[RawDetection]:
        Path(self.marker).touch()
        return super().infer(image, ctx)


def marking_template_recognizer(
    template_path: str, marker: str, scales: list[float] | None = None
) -> TemplateRecognizer:
    recognizer = _MarkingTemplateRecognizer(
        store=_store(template_path, 0.9, scales), max_parallel=1
    )
    recognizer.marker = marker
    return recognizer


def logging_template_recognizer(template_path: str, message: str) -> TemplateRecognizer:
    """建识别器时用标准 logging 打一条 INFO 和一条 WARNING(真实识别器加载模型时也这么打日志)。"""
    worker_logger = logging.getLogger("oye.test.worker")
    worker_logger.info(message)
    worker_logger.warning(message)
    return template_recognizer(template_path)


def missing_dependency() -> TemplateRecognizer:
    """建识别器时报「依赖未安装」:验证工作进程启动阶段的 EngineError 原样传回。"""
    raise EngineError(
        ErrorCode.DEPENDENCY_NOT_INSTALLED,
        "演示依赖未安装",
        details={"method": "demo", "package": "demo-pkg", "install": "uv sync --extra demo"},
    )


def broken() -> TemplateRecognizer:
    """建识别器时抛未预期的异常。"""
    raise RuntimeError("boom")


def downloading_template_recognizer(
    template_path: str, assets: str, hold_s: float = 1.0
) -> TemplateRecognizer:
    """建识别器之前先把它要用的文件「下载」到 assets 目录,做法与 PaddleOCR 下载模型相同:

    正式的文件不在,就往一个固定名字的临时文件里写,写完再挪成正式的名字。几个进程同时这样做
    会互相踩——真实的 PaddleOCR 上,后挪的那个进程报 FileNotFoundError(临时文件已经被挪走)。
    每个进程把自己「开始 / 结束」的时刻记在 assets 目录里,供用例核对谁和谁是同时在加载。
    """
    started = time.time()
    final = Path(assets) / "model.bin"
    if not final.exists():
        temporary = Path(assets) / "model.bin.tmp"
        temporary.write_bytes(b"model")
        time.sleep(hold_s)  # 下载要花时间
        shutil.move(str(temporary), str(final))
    else:
        time.sleep(hold_s)  # 文件已经在了:只是加载,同样要花时间
    (Path(assets) / f"loaded-{os.getpid()}.txt").write_text(f"{started} {time.time()}")
    return template_recognizer(template_path)


def fails_once_template_recognizer(template_path: str, marker: str) -> TemplateRecognizer:
    """第一次建识别器时失败(并留下标记),之后都成功。"""
    if not Path(marker).exists():
        Path(marker).touch()
        raise RuntimeError("第一次加载失败")
    return template_recognizer(template_path)
