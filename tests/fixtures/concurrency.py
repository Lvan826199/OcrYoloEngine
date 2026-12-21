"""并发用例的辅助:让「两步之间被别的线程插进来」的竞态很快就能撞上。"""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager


@contextmanager
def keep_doing(action: Callable[[], None]) -> Iterator[None]:
    """with 块执行期间,后台线程不停地执行 action;action 抛出的异常在退出时重新抛出。

    同时把解释器的线程切换间隔调到最小:默认 5 毫秒才切换一次,几微秒宽的竞态窗口
    要跑很久才撞得上;调小之后几百次以内就能撞上。退出时恢复原值。
    """
    stop = threading.Event()
    errors: list[BaseException] = []

    def loop() -> None:
        try:
            while not stop.is_set():
                action()
        except BaseException as exc:  # noqa: BLE001 - 原样带回主线程
            errors.append(exc)

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    worker = threading.Thread(target=loop, daemon=True)
    worker.start()
    try:
        yield
    finally:
        stop.set()
        worker.join()
        sys.setswitchinterval(interval)
    if errors:
        raise errors[0]
