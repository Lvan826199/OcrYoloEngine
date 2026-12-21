"""有界工作池 + 每模型并发名额 + 背压:推理在线程池跑,过载 503,超时 504。"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import TypeVar

from ocr_yolo_engine.errors import EngineError, ErrorCode

T = TypeVar("T")


class InferenceExecutor:
    """有界工作池:限制并发与排队总量,按模型限制同时执行的任务数,超时与过载分别上报 504/503。

    每个模型键有一组并发名额(串行模型 1 个)。名额在**调用线程**里等——它本来就要阻塞到
    结果返回——拿到名额的任务才进入工作线程池。这样排队等某个模型的请求不占工作线程,
    别的模型的任务不会被它们堵住。
    """

    def __init__(self, max_workers: int, max_queue: int, timeout_s: float) -> None:
        self._pool = ThreadPoolExecutor(max_workers=max_workers)
        self._slots = threading.Semaphore(max_queue + max_workers)
        self._timeout = timeout_s
        # (模型键, 名额数) -> 名额信号量。
        self._gates: dict[tuple[str, int], threading.Semaphore] = {}
        self._gates_guard = threading.Lock()
        self._closed = False

    def _gate(self, key: str, limit: int) -> threading.Semaphore:
        with self._gates_guard:
            gate = self._gates.get((key, limit))
            if gate is None:
                gate = self._gates[(key, limit)] = threading.Semaphore(limit)
            return gate

    def _timeout_error(self) -> EngineError:
        return EngineError(ErrorCode.TIMEOUT, "推理超时", details={"timeout_s": self._timeout})

    @staticmethod
    def _closing_error() -> EngineError:
        return EngineError(ErrorCode.OVERLOADED, "服务正在关停", details={"retry_after": 1})

    def submit(
        self,
        model_key: str,
        fn: Callable[[], T],
        serialize: bool = True,
        max_concurrency: int | None = None,
    ) -> T:
        """提交推理任务并等待结果。

        max_concurrency:同一个 model_key 最多同时执行几个任务。不传时由 serialize 决定:
        True = 1 个(底层引擎非线程安全),False = 不限(任务自身线程安全,如模板匹配)。
        """
        if self._closed:
            raise self._closing_error()
        if not self._slots.acquire(blocking=False):
            raise EngineError(
                ErrorCode.OVERLOADED, "服务繁忙,请稍后重试", details={"retry_after": 1}
            )
        deadline = time.monotonic() + self._timeout
        limit = max_concurrency if max_concurrency is not None else (1 if serialize else 0)
        gate = self._gate(model_key, limit) if limit > 0 else None
        if gate is not None and not gate.acquire(timeout=max(0.0, deadline - time.monotonic())):
            # 等到超时也没轮到:任务没有开始,槽位立即归还。
            self._slots.release()
            raise self._timeout_error()

        def finished(_future: Future[T] | None) -> None:
            # 名额与槽位在任务真正结束(含被取消)时才归还:超时后线程仍在跑(无法中断),
            # 若提前归还,同一模型会并发执行,过载保护也会放进新请求继续堆积。
            if gate is not None:
                gate.release()
            self._slots.release()

        try:
            future = self._pool.submit(fn)
        except BaseException as exc:
            finished(None)
            if self._closed and isinstance(exc, RuntimeError):
                # 等名额期间服务关停了:线程池不再接任务,给调用方一个明确的 503。
                raise self._closing_error() from exc
            raise
        future.add_done_callback(finished)
        try:
            return future.result(timeout=max(0.0, deadline - time.monotonic()))
        except FutureTimeout as exc:
            future.cancel()  # 尚未开跑则取消(取消同样触发回调归还名额与槽位)
            raise self._timeout_error() from exc
        except CancelledError as exc:
            # 排在线程池队列里还没开跑,关停时被取消。
            raise self._closing_error() from exc

    def shutdown(self) -> None:
        self._closed = True
        self._pool.shutdown(wait=False, cancel_futures=True)
