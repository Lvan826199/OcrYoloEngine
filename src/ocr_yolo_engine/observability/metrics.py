"""轻量进程内指标:按识别方法统计请求数与推理耗时,以 Prometheus 文本格式暴露。

故意不引入 prometheus_client 依赖,保持零额外依赖;够用即可,后续如需多维标签再替换。
"""

from __future__ import annotations

import threading
from collections import defaultdict

from ocr_yolo_engine.observability.logging import current_caller

_lock = threading.Lock()
# (method, status, caller) -> 次数;caller 由鉴权层绑定 contextvar(归因,基数=调用方数,有限)。
_requests: dict[tuple[str, str, str], int] = defaultdict(int)
_seconds_sum: dict[str, float] = defaultdict(float)  # method -> 累计耗时(秒)
_seconds_count: dict[str, int] = defaultdict(int)  # method -> 次数
_cache_events: dict[str, int] = defaultdict(int)  # event(hit/miss) -> 次数
# (识别方式, 事件) -> 次数;事件为 started / lost / timeout(仅进程隔离的识别器会产生)。
_worker_events: dict[tuple[str, str], int] = defaultdict(int)


def record(method: str, elapsed_ms: float, ok: bool = True) -> None:
    """记录一次识别:方法、耗时(毫秒)、是否成功。"""
    status = "ok" if ok else "error"
    caller = current_caller()
    with _lock:
        _requests[(method, status, caller)] += 1
        _seconds_sum[method] += elapsed_ms / 1000.0
        _seconds_count[method] += 1


def cache_event(event: str) -> None:
    """记录一次结果缓存事件:event 为 "hit" 或 "miss"。"""
    with _lock:
        _cache_events[event] += 1


def worker_event(recognizer: str, event: str) -> None:
    """记录一次识别工作进程事件:event 为 "started"(拉起)/ "lost"(失联)/ "timeout"(超时被杀)。"""
    with _lock:
        _worker_events[(recognizer, event)] += 1


def reset() -> None:
    """清空所有计数(主要给测试用)。"""
    with _lock:
        _requests.clear()
        _seconds_sum.clear()
        _seconds_count.clear()
        _cache_events.clear()
        _worker_events.clear()


def render() -> str:
    """渲染为 Prometheus 文本暴露格式。"""
    lines: list[str] = []
    with _lock:
        lines.append("# HELP oye_requests_total 各识别方法处理的请求数")
        lines.append("# TYPE oye_requests_total counter")
        for (method, status, caller), count in sorted(_requests.items()):
            lines.append(
                f'oye_requests_total{{method="{method}",status="{status}",caller="{caller}"}}'
                f" {count}"
            )
        lines.append("# HELP oye_inference_seconds 各识别方法推理累计耗时(秒)")
        lines.append("# TYPE oye_inference_seconds summary")
        for method in sorted(_seconds_count):
            lines.append(
                f'oye_inference_seconds_sum{{method="{method}"}} {_seconds_sum[method]:.6f}'
            )
            lines.append(
                f'oye_inference_seconds_count{{method="{method}"}} {_seconds_count[method]}'
            )
        lines.append("# HELP oye_cache_events_total 结果缓存命中/未命中次数")
        lines.append("# TYPE oye_cache_events_total counter")
        for event in sorted(_cache_events):
            lines.append(f'oye_cache_events_total{{event="{event}"}} {_cache_events[event]}')
        lines.append("# HELP oye_worker_events_total 识别工作进程的拉起/失联/超时次数")
        lines.append("# TYPE oye_worker_events_total counter")
        for (recognizer, event), count in sorted(_worker_events.items()):
            lines.append(
                f'oye_worker_events_total{{recognizer="{recognizer}",event="{event}"}} {count}'
            )
    return "\n".join(lines) + "\n"
