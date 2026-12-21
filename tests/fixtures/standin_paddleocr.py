"""默认测试环境里顶替**第三方的 PaddleOCR 类**的最小替身。

默认环境不装 paddleocr。替身只记下「识别器用什么参数构造它、让它识别了哪些图」,并能照真实
出现过的几种方式失败;被测的识别器、服务代码都是真实的。真实 PaddleOCR 上的兜底在 tests/smoke/。
"""

from __future__ import annotations

import sys
import types
from typing import Any

import numpy as np
import pytest

# 真实 PaddleOCR 2.10 下载模型失败时抛的就是这一句(ppocr/utils/network.py::_download)
DOWNLOAD_FAILURE = (
    "Download from https://paddleocr.bj.bcebos.com/PP-OCRv4/chinese/ch_PP-OCRv4_det_infer.tar "
    "failed. Retry limit reached"
)


class PaddleOcrStandIn:
    """记录每次构造的参数与每次推理收到的图。fail_at 指定怎么失败:

    - "build" / "infer":带线程数的那套配置在构造时 / 推理时不可用(真实 paddle 上都出现过);
    - "load":引擎根本建不起来(模型下载不下来)。
    """

    built: list[dict[str, Any]] = []
    seen: list[np.ndarray] = []
    fail_at: str | None = None

    def __init__(self, **kwargs: Any) -> None:
        type(self).built.append(kwargs)
        if type(self).fail_at == "load":
            raise RuntimeError(DOWNLOAD_FAILURE)
        self._tuned = bool(kwargs.get("enable_mkldnn"))
        if self._tuned and type(self).fail_at == "build":
            raise AttributeError("'AnalysisConfig' object has no attribute 'set_mkldnn'")

    def ocr(self, image: np.ndarray, cls: bool = True) -> list[list[Any]]:
        type(self).seen.append(image)
        if self._tuned and type(self).fail_at == "infer":
            raise RuntimeError("OneDNN: Filter must be defined")
        return [[]]


def install(monkeypatch: pytest.MonkeyPatch) -> type[PaddleOcrStandIn]:
    """让 `from paddleocr import PaddleOCR` 拿到替身(状态清零);用例结束自动撤掉。"""
    PaddleOcrStandIn.built = []
    PaddleOcrStandIn.seen = []
    PaddleOcrStandIn.fail_at = None
    module = types.ModuleType("paddleocr")
    module.PaddleOCR = PaddleOcrStandIn  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "paddleocr", module)
    return PaddleOcrStandIn
