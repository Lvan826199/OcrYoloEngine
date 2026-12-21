import threading
import time

import pytest

from ocr_yolo_engine.concurrency.executor import InferenceExecutor
from ocr_yolo_engine.errors import EngineError, ErrorCode


def test_submit_returns_result():
    ex = InferenceExecutor(max_workers=2, max_queue=8, timeout_s=5)
    assert ex.submit("m", lambda: 41 + 1) == 42
    ex.shutdown()


def test_same_model_serialized():
    ex = InferenceExecutor(max_workers=4, max_queue=16, timeout_s=5)
    active = 0
    max_active = 0
    lock = threading.Lock()

    def work():
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.05)
        with lock:
            active -= 1
        return True

    threads = [threading.Thread(target=lambda: ex.submit("same", work)) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert max_active == 1
    ex.shutdown()


def test_overload_raises_503():
    ex = InferenceExecutor(max_workers=1, max_queue=1, timeout_s=5)
    started = threading.Event()
    release = threading.Event()

    def block():
        started.set()
        release.wait()
        return 1

    t = threading.Thread(target=lambda: ex.submit("m", block))
    t.start()
    started.wait()
    errors = []

    def try_submit():
        try:
            ex.submit("m", lambda: 1)
        except EngineError as e:
            errors.append(e.code)

    extra = [threading.Thread(target=try_submit) for _ in range(3)]
    for th in extra:
        th.start()
    for th in extra:
        th.join(timeout=2)
    release.set()
    t.join()
    # 拿到槽位的那个请求在阻塞任务结束后才轮到执行:等它跑完再关停,别把它留给关停去取消。
    for th in extra:
        th.join(timeout=5)
    assert ErrorCode.OVERLOADED in errors
    ex.shutdown()


def test_timeout_raises_504():
    ex = InferenceExecutor(max_workers=1, max_queue=4, timeout_s=0)

    def slow():
        time.sleep(0.2)
        return 1

    with pytest.raises(EngineError) as ei:
        ex.submit("m", slow)
    assert ei.value.code is ErrorCode.TIMEOUT
    ex.shutdown()


def test_non_serialized_tasks_run_concurrently():
    """serialize=False(线程安全识别器,如模板匹配):同 key 任务应真并发。

    用 Barrier 证明两个任务同时在跑——若仍被模型锁串行,Barrier 等待会超时。
    """
    ex = InferenceExecutor(max_workers=2, max_queue=4, timeout_s=5)
    barrier = threading.Barrier(2, timeout=2)

    def work():
        barrier.wait()
        return True

    results = []
    threads = [
        threading.Thread(target=lambda: results.append(ex.submit("same", work, serialize=False)))
        for _ in range(2)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results == [True, True]
    ex.shutdown()


def test_timeout_zombie_keeps_slot_until_task_ends():
    """超时返回 504 后任务线程仍在跑(僵尸):槽位在任务真正结束前不归还。

    否则后续请求会继续涌入排队,背压保护失真。真实线程验证:
    超时后立刻再提交应 503 过载;任务结束后槽位归还,提交恢复成功。
    """
    ex = InferenceExecutor(max_workers=1, max_queue=0, timeout_s=0.05)
    release = threading.Event()

    def slow():
        release.wait(5)
        return 1

    with pytest.raises(EngineError) as ei:
        ex.submit("m", slow)
    assert ei.value.code is ErrorCode.TIMEOUT

    # 僵尸任务还占着唯一槽位 → 新提交必须立刻 503,而不是排进队列。
    with pytest.raises(EngineError) as ei2:
        ex.submit("m", lambda: 1)
    assert ei2.value.code is ErrorCode.OVERLOADED

    release.set()
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        try:
            assert ex.submit("m", lambda: 2) == 2
            break
        except EngineError:
            time.sleep(0.01)
    else:
        pytest.fail("任务结束后槽位未归还")
    ex.shutdown()


def test_waiters_for_busy_model_do_not_occupy_pool_workers():
    """同一个模型排队的请求不能占住工作线程。

    模型 A 有 3 个请求(1 个在跑、2 个排队),执行器只有 2 个工作线程。排队的请求如果在
    工作线程里干等模型锁,两个线程就都被 A 占住,别的模型的任务无线程可用——
    默认 4 个工作线程时,4 个 OCR 请求就能让模板匹配请求全部卡住。
    """
    ex = InferenceExecutor(max_workers=2, max_queue=16, timeout_s=2)
    running = threading.Event()
    release = threading.Event()

    def slow() -> str:
        running.set()
        release.wait(5)
        return "slow"

    results: list[str] = []
    busy = [threading.Thread(target=lambda: results.append(ex.submit("A", slow))) for _ in range(3)]
    for t in busy:
        t.start()
    assert running.wait(2)
    time.sleep(0.2)  # 让另外两个 A 请求进入排队

    started = time.perf_counter()
    assert ex.submit("B", lambda: "quick") == "quick"
    assert time.perf_counter() - started < 1.0, "别的模型的任务应立刻执行,不该等 A 排完队"

    release.set()
    for t in busy:
        t.join(5)
    assert results == ["slow", "slow", "slow"]
    ex.shutdown()


def test_max_concurrency_limits_parallel_tasks_per_key():
    """max_concurrency=N:同一个键最多 N 个任务同时在跑(工作进程池这类识别器用)。"""
    ex = InferenceExecutor(max_workers=8, max_queue=16, timeout_s=5)
    lock = threading.Lock()
    active = 0
    peak = 0
    both_running = threading.Barrier(2, timeout=2)

    def work() -> bool:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            both_running.wait()  # 两个任务必须真的同时在跑,否则 Barrier 超时
        except threading.BrokenBarrierError:
            pass
        time.sleep(0.05)
        with lock:
            active -= 1
        return True

    results: list[bool] = []
    threads = [
        threading.Thread(target=lambda: results.append(ex.submit("pool", work, max_concurrency=2)))
        for _ in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    assert results == [True] * 4
    assert peak == 2, f"同时在跑的任务数应恰为 2,实际峰值 {peak}"
    ex.shutdown()


def test_request_waiting_for_model_turn_times_out_and_returns_slot():
    """排队等模型的请求超时返回 504,且把自己占的过载槽位还回去(不泄漏)。"""
    ex = InferenceExecutor(max_workers=2, max_queue=0, timeout_s=0.2)
    running = threading.Event()
    release = threading.Event()

    def slow() -> int:
        running.set()
        release.wait(5)
        return 1

    first_error: list[ErrorCode] = []

    def first() -> None:
        try:
            ex.submit("A", slow)
        except EngineError as exc:
            first_error.append(exc.code)

    holder = threading.Thread(target=first)
    holder.start()
    assert running.wait(2)

    # A 正被占用:第二个 A 请求在等待轮次时超时。
    with pytest.raises(EngineError) as ei:
        ex.submit("A", lambda: 2)
    assert ei.value.code is ErrorCode.TIMEOUT

    # 槽位共 2 个:第一个 A 仍占 1 个;超时的那个必须已归还,别的模型才能继续用。
    assert ex.submit("B", lambda: 3) == 3

    # 第一个请求自己也在 0.2 秒后超时返回;它的任务还在跑(僵尸),A 的轮次仍被它占着。
    holder.join(5)
    assert first_error == [ErrorCode.TIMEOUT]
    release.set()
    # A 的任务真正结束后,轮次归还,新的 A 请求恢复正常。
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        try:
            assert ex.submit("A", lambda: 4) == 4
            break
        except EngineError:
            time.sleep(0.01)
    else:
        pytest.fail("A 的任务结束后轮次未归还")
    ex.shutdown()


def test_requests_pending_at_shutdown_get_clean_503():
    """关停时还在排队的请求拿到明确的 503(OVERLOADED),而不是线程池的原始异常。

    两种排队位置都覆盖:等模型名额的(在调用线程里等),和已进线程池队列但没开跑的。
    """
    ex = InferenceExecutor(max_workers=1, max_queue=8, timeout_s=5)
    running = threading.Event()
    release = threading.Event()

    def slow() -> int:
        running.set()
        release.wait(5)
        return 1

    outcomes: dict[str, object] = {}

    def call(tag: str, key: str, serialize: bool) -> None:
        try:
            outcomes[tag] = ex.submit(key, lambda: 2, serialize=serialize)
        except BaseException as exc:  # noqa: BLE001 - 要看清到底抛了什么类型
            outcomes[tag] = exc

    holder = threading.Thread(target=lambda: ex.submit("A", slow))
    holder.start()
    assert running.wait(2)
    waiting_for_turn = threading.Thread(target=call, args=("turn", "A", True))
    queued_in_pool = threading.Thread(target=call, args=("queue", "B", False))
    waiting_for_turn.start()
    queued_in_pool.start()
    time.sleep(0.2)  # 两个请求各自进入排队位置

    ex.shutdown()
    # 关停之后才来的请求:立刻被拒,不会再去排队等模型轮次(A 此刻还被占着)。
    started = time.perf_counter()
    with pytest.raises(EngineError) as ei:
        ex.submit("A", lambda: 3)
    assert ei.value.code is ErrorCode.OVERLOADED
    assert time.perf_counter() - started < 1.0

    release.set()
    holder.join(5)
    waiting_for_turn.join(5)
    queued_in_pool.join(5)

    for tag in ("turn", "queue"):
        outcome = outcomes[tag]
        assert isinstance(outcome, EngineError), f"{tag}: 应为 EngineError,实际 {outcome!r}"
        assert outcome.code is ErrorCode.OVERLOADED
