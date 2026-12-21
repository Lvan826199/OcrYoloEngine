"""在一个全新的进程里解码一批图片,报告每张的结果和进程峰值内存涨了多少。

为什么要单开进程:要看的是「解码器自己内部的缓冲区」占的内存,它不走 Python 的分配器,
只能看进程的峰值内存;而峰值只涨不落,在测试进程里看会被别的用例干扰。

用法:python decode_runner.py <任务.json>;结果以 JSON 打到标准输出的最后一行。任务二选一:
- {"samples_dir": 目录}:按文件名顺序逐个解码目录里的文件;
- {"fuzz": {"seed": 种子, "count": 每个变体改坏多少次}}:随机改坏 corrupt_images 里的每个样本。
公共字段:max_pixels、allow_unchecked_formats;raw_decoder 为真时不经过任何检查、
直接交给 OpenCV(用来对照「不检查会怎样」);current_sample 给了路径时,每个样本解码前
先写到这个文件(进程被解码器带崩时,留下的就是肇事样本)。fuzz 里可选 variants 只跑部分样本。
"""

from __future__ import annotations

import functools
import json
import random
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ocr_yolo_engine.errors import EngineError
from ocr_yolo_engine.image.loader import decode_image_bytes
from tests.fixtures.corrupt_images import corrupt, sample_images


def peak_rss_bytes() -> int | None:
    """进程到目前为止的峰值常驻内存;取不到时返回 None。"""
    if sys.platform == "win32":
        return _windows_peak_working_set()
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak) if sys.platform == "darwin" else int(peak) * 1024  # macOS 给字节,Linux 给 KB


def restart_peak_tracking() -> None:
    """让「峰值」从现在重新算起。只有 Linux 做得到,其他平台什么也不做。

    峰值只涨不落:进程启动、导入各个库时的短暂高点会把它垫高,之后一次不超过那个高点的
    大块分配就看不出来(GitHub 的 Linux 机器上实测垫高了约 100 MB:声明 300 MB 的 PNG 只量出
    200 MB 的涨幅)。从这一刻重新算起,量到的才是解码本身占的内存。
    """
    if sys.platform.startswith("linux"):
        try:
            Path("/proc/self/clear_refs").write_text("5", encoding="ascii")
        except OSError:
            pass  # 个别沙箱不让写:退回到「可能量少」的旧口径,用例的阈值留了余量


@functools.lru_cache(maxsize=1)
def _windows_memory_reader() -> Callable[[], int | None]:
    """建好读取 Windows 进程内存计数的函数。整个进程只建一次:

    每次调用都新建一个 ctypes 结构体类的话,ctypes 会把它的指针类型永久留在缓存里,
    量内存的代码自己就在涨内存——GitHub 的 Windows 机器上实测,每个样本量两次,
    8400 个样本涨了 126 MB,而解码本身是平的(50.6 → 53.1 MB)。
    """
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    psapi = ctypes.WinDLL("psapi", use_last_error=True)  # type: ignore[attr-defined]
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(Counters),
        wintypes.DWORD,
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

    def read() -> int | None:
        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        handle = kernel32.GetCurrentProcess()
        if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return None
        return int(counters.PeakWorkingSetSize)

    return read


def _windows_peak_working_set() -> int | None:
    try:
        return _windows_memory_reader()()
    except (OSError, AttributeError):
        return None


def _decode(data: bytes, task: dict[str, Any]) -> str:
    try:
        if task.get("raw_decoder", False):  # 不经过任何检查,直接交给 OpenCV(对照用)
            raw = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
            if raw is None:
                return "解码器返回空"
            image = raw
        else:
            image = decode_image_bytes(
                data,
                max_pixels=task["max_pixels"],
                allow_unchecked_formats=task.get("allow_unchecked_formats", False),
            )
    except EngineError as exc:
        return exc.code.value
    except cv2.error:
        return "解码器报错"
    except Exception as exc:  # noqa: BLE001 - 把漏出来的异常如实报告给用例
        return f"漏出异常 {type(exc).__name__}"
    height, width = image.shape[:2]
    return f"ok {width}x{height}"


def main() -> None:
    task = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    samples = sample_images()
    # 预热:解码器、报错路径都先走一遍,基线才稳定
    for data in samples.values():
        _decode(data, task)
        _decode(data[: len(data) // 2], task)
    restart_peak_tracking()
    baseline = peak_rss_bytes()

    outcomes: list[str] = []
    worst: dict[str, Any] | None = None
    # 解码器要是把整个进程带崩(段错误),这里的内存状态都没了:解码之前先把样本落盘
    current = Path(task["current_sample"]) if "current_sample" in task else None

    def run(label: str, data: bytes) -> None:
        nonlocal worst
        if current is not None:
            current.write_bytes(data)
            current.with_suffix(".txt").write_text(label, encoding="utf-8")
        before = peak_rss_bytes()
        outcomes.append(_decode(data, task))
        after = peak_rss_bytes()
        if before is not None and after is not None and after > before:
            if worst is None or after - before > worst["growth"]:
                worst = {"label": label, "growth": after - before, "bytes": len(data)}

    if "samples_dir" in task:
        for path in sorted(Path(task["samples_dir"]).iterdir()):
            run(path.name, path.read_bytes())
    else:
        rnd = random.Random(task["fuzz"]["seed"])
        wanted = task["fuzz"].get("variants")
        for name, base in samples.items():
            if wanted is not None and name not in wanted:
                continue
            for index in range(task["fuzz"]["count"]):
                run(f"{name} 第 {index} 次", corrupt(rnd, base))

    peak = peak_rss_bytes()
    report = {
        "outcomes": outcomes,
        "baseline": baseline,
        "peak": peak,
        "growth": None if baseline is None or peak is None else peak - baseline,
        "worst": worst,
    }
    print(json.dumps(report, ensure_ascii=True))


if __name__ == "__main__":
    main()
