"""进程隔离识别器:把另一个识别器放进独立的工作进程里执行。

为什么需要:PaddleOCR 推理期间几乎全程占着 GIL(paddlepaddle 2.6 / 3.3 实测都是),同进程的
其他请求只能干等,OCR 自己在一个进程里也无法并行。放进独立进程后,服务进程的 GIL 不再被它
占用,多个工作进程还能真正并行。

机制与具体识别器无关:宿主只认「识别器工厂的导入路径 + 参数」,任何 Recognizer 都能托管。

- 启动方式固定 spawn:服务进程是多线程的,且可能已加载 torch,fork 不安全。
- 懒启动:第一次推理才拉起工作进程;并发上来再按需补到上限。
- 图像经管道原样传过去,结果以普通元组传回。
- 工作进程没了:空闲时没的,下次取用时无感重建;请求还没送达就没了,换一个重发;
  推理中途没的,本次请求报错,下一个请求用新进程。
- 推理超时:杀掉该工作进程——线程里的推理无法中断,进程可以。只计「送出请求到拿回结果」
  的时间,不含排队和拉起进程。
- 父进程退出时管道关闭,工作进程读到 EOF 自行退出,不留孤儿。
- 工作进程不碰父进程的标准输入输出:stdout 改指 stderr,stdin 改指空设备。MCP stdio 模式下
  这两个描述符是协议通道,第三方库(及其 C 代码)的读写都不能落到上面。
"""

from __future__ import annotations

import dataclasses
import importlib
import logging
import multiprocessing
import os
import signal
import sys
import threading
import time
import traceback
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from multiprocessing.process import BaseProcess
from typing import Any, Protocol, cast

import numpy as np

from ocr_yolo_engine.errors import EngineError, ErrorCode
from ocr_yolo_engine.observability import metrics
from ocr_yolo_engine.observability.logging import setup_logging
from ocr_yolo_engine.recognizers.base import InferContext, RawDetection, Recognizer

logger = logging.getLogger(__name__)

# 等消息时的分段时长:每段结束顺带确认工作进程还活着。
_POLL_STEP_S = 0.5
# 结束工作进程时给它自行退出的时间,超过就强制杀掉。
_STOP_GRACE_S = 2.0


class _Channel(Protocol):
    """父子进程间的双向管道(multiprocessing 的 Connection,各平台类名不同,这里只约定用到的方法)。"""

    def send(self, obj: Any) -> None: ...
    def recv(self) -> Any: ...
    def send_bytes(self, buf: Any, offset: int = 0, size: int | None = None) -> None: ...
    def recv_bytes(self, maxlength: int | None = None) -> bytes: ...
    def recv_bytes_into(self, buf: Any, offset: int = 0) -> int: ...
    def poll(self, timeout: float | None = 0.0) -> bool: ...
    def close(self) -> None: ...


# ---------------------------------------------------------------------------
# 工作进程一侧
# ---------------------------------------------------------------------------


def _isolate_standard_streams() -> None:
    """让工作进程的标准输出指向 stderr、标准输入指向空设备(文件描述符与 sys.* 都改)。"""
    try:
        sys.stdout.flush()
    except (AttributeError, OSError, ValueError):
        pass
    try:
        os.dup2(2, 1)
    except OSError:
        pass
    sys.stdout = sys.stderr
    try:
        devnull = os.open(os.devnull, os.O_RDONLY)
        if devnull != 0:
            try:
                os.dup2(devnull, 0)
            finally:
                os.close(devnull)
    except OSError:
        pass


def _resolve_factory(path: str) -> Callable[..., Recognizer]:
    module_name, _, attr = path.partition(":")
    return cast(Callable[..., Recognizer], getattr(importlib.import_module(module_name), attr))


def _send(conn: _Channel, message: tuple[Any, ...]) -> bool:
    """给对端发一条消息;对端已经不在(管道断开)时返回 False。"""
    try:
        conn.send(message)
    except (OSError, ValueError):
        return False
    return True


def _byte_view(array: np.ndarray) -> Any:
    """C 连续数组的一维字节视图(不拷贝);空数组没有可用的视图,给空字节串。"""
    return array.data.cast("B") if array.size else b""


def _crash_reply(prefix: str, exc: BaseException) -> tuple[Any, ...]:
    return ("crash", f"{prefix}{type(exc).__name__}: {exc}", traceback.format_exc())


def _worker_main(conn: _Channel, factory: str, kwargs: dict[str, Any]) -> None:
    """工作进程入口:建识别器 → 报告就绪 → 循环处理推理请求,直到父进程关闭管道。"""
    _isolate_standard_streams()
    setup_logging()  # 与服务进程同一种日志格式,写到 stderr
    try:
        # Ctrl+C 会发给整个前台进程组:由父进程统一处理关停,工作进程不各自抛 KeyboardInterrupt。
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except (OSError, ValueError):
        pass
    try:
        recognizer = _resolve_factory(factory)(**kwargs)
    except EngineError as exc:
        _send(conn, ("error", exc.code.value, exc.message, exc.details))
        return
    except Exception as exc:  # noqa: BLE001 - 任何启动失败都要报给父进程
        _send(conn, _crash_reply("", exc))
        return
    if not _send(conn, ("ready", os.getpid())):
        return

    while True:
        try:
            message = conn.recv()
        except (EOFError, OSError):
            return  # 父进程不在了(或主动关了管道)
        if not isinstance(message, tuple) or message[0] != "infer":
            return  # "stop" 或不认识的消息:退出
        _, shape, dtype, fields = message
        image = np.empty(shape, dtype=np.dtype(dtype))
        try:
            if image.size:
                conn.recv_bytes_into(_byte_view(image))
            else:
                conn.recv_bytes()
        except (EOFError, OSError):
            return
        reply: tuple[Any, ...]
        try:
            raws = recognizer.infer(image, InferContext(**fields))
            reply = ("ok", [(r.source, r.label, r.text, r.confidence, r.bbox) for r in raws])
        except EngineError as exc:
            reply = ("error", exc.code.value, exc.message, exc.details)
        except Exception as exc:  # noqa: BLE001 - 单次推理出错不该带走整个工作进程
            reply = _crash_reply("", exc)
        try:
            conn.send(reply)
        except (OSError, ValueError):
            return
        except Exception as exc:  # noqa: BLE001 - 结果里有传不过去的对象(序列化先于写管道,通道仍可用)
            if not _send(conn, _crash_reply("结果无法传回:", exc)):
                return


# ---------------------------------------------------------------------------
# 服务进程一侧
# ---------------------------------------------------------------------------


class _WorkerLost(Exception):
    """工作进程已不在(退出、被杀或管道断开)。"""


class _WorkerTimeout(Exception):
    """等工作进程的消息超时。"""


@dataclass(eq=False)
class _Worker:
    process: BaseProcess
    conn: _Channel
    pid: int


class ProcessIsolatedRecognizer(Recognizer):
    """在独立工作进程里执行另一个识别器。

    factory 是工作进程里用来建识别器的函数,写成 "包.模块:函数名"(工作进程要能导入它);
    factory_kwargs 原样传给它(须可序列化)。precheck 在拉起工作进程之前于本进程执行,
    用来在不起进程的情况下提前报出「依赖没装」之类的错误。

    约定:一个工作进程的管道,只由当前正在使用它的线程读写和关闭(跨线程关闭正在读写的
    句柄不安全);close() 对正在推理的工作进程只结束进程,管道留给使用它的线程收尾。
    """

    # 并发由工作进程池自己承载:执行器按 max_concurrency(= 工作进程数)发放名额。
    requires_serial_inference = False

    # 同一时刻只有一个线程在拉起进程(握手等待不在锁内,多个工作进程可以同时加载模型——
    # 第一个除外,见 _start_worker)。
    _spawn_lock = threading.Lock()

    def __init__(
        self,
        factory: str,
        *,
        name: str,
        factory_kwargs: Mapping[str, Any] | None = None,
        workers: int = 1,
        infer_timeout_s: float = 30.0,
        start_timeout_s: float = 600.0,
        precheck: Callable[[], None] | None = None,
    ) -> None:
        if workers < 1:
            raise ValueError("workers 必须为正整数")
        if ":" not in factory:
            raise ValueError("factory 应写成 '包.模块:函数名'")
        self.max_concurrency = workers
        self._factory = factory
        self._factory_kwargs = dict(factory_kwargs or {})
        self._name = name
        self._workers = workers
        self._infer_timeout_s = infer_timeout_s
        self._start_timeout_s = start_timeout_s
        self._precheck = precheck
        self._cond = threading.Condition()
        self._idle: list[_Worker] = []
        self._all: set[_Worker] = set()
        self._count = 0  # 已就绪的 + 正在启动的工作进程数
        self._spawned = 0  # 累计拉起过多少个工作进程(含启动失败的)
        self._closed = False
        # 第一个工作进程单独启动(见 _start_worker);有过一个就绪的之后,其余的可以同时启动。
        self._first_start = threading.Lock()
        self._ever_ready = False

    # ---------- 对外 ----------

    def infer(self, image: np.ndarray, ctx: InferContext) -> list[RawDetection]:
        payload = np.ascontiguousarray(image)
        header = ("infer", payload.shape, payload.dtype.str, dataclasses.asdict(ctx))
        worker, deadline = self._dispatch(header, payload)
        try:
            reply = self._wait_message(worker, deadline)
        except _WorkerTimeout as exc:
            self._retire(worker)
            raise self._timed_out(worker) from exc
        except _WorkerLost as exc:
            self._retire(worker)
            if self._closed:
                raise self._closing_error() from exc
            if time.monotonic() >= deadline:
                # 看门狗恰好在请求送完的瞬间结束了它:按超时报。
                raise self._timed_out(worker) from exc
            raise self._lost(worker, "在推理中途退出") from exc
        except BaseException:
            # 其他任何意外(如回复解不开):这个工作进程的状态已不可信,换掉,不能借走不还。
            self._retire(worker)
            raise
        self._checkin(worker)
        return self._decode(reply)

    def warm_up(self) -> None:
        """不等请求来,先把工作进程全部拉起来;已经在的不重复起。有起不来的,抛出它的错误。

        第一个在调用线程里单独拉起(它起不来,其余的不必再试),其余的同时拉起。全部到手之后
        才一起归还:边拿边还的话,后一个拿到的会是前一个刚还回去的那个,而不是新起一个。
        """
        held: list[_Worker] = []
        errors: list[BaseException] = []
        guard = threading.Lock()
        waiting = True

        def take() -> None:
            try:
                worker = self._checkout()
            except BaseException as exc:  # noqa: BLE001 - 带回调用线程再抛
                errors.append(exc)
                return
            with guard:
                if waiting:
                    held.append(worker)
                    return
            self._checkin(worker)  # 调用线程已经不等了(被打断):自己还回去

        try:
            take()
            if not errors:
                helpers = [
                    threading.Thread(target=take, name=f"oye-{self._name}-warm-up", daemon=True)
                    for _ in range(self._workers - 1)
                ]
                for helper in helpers:
                    helper.start()
                for helper in helpers:
                    helper.join()
        finally:
            with guard:
                waiting = False
                mine = list(held)
            for worker in mine:
                self._checkin(worker)
        if errors:
            raise errors[0]

    def close(self) -> None:
        """结束全部工作进程;之后的推理请求一律拒绝。可重复调用。"""
        with self._cond:
            if self._closed:
                return
            self._closed = True
            idle = list(self._idle)
            busy = [worker for worker in self._all if worker not in idle]
            self._all.clear()
            self._idle.clear()
            self._count = 0
            self._cond.notify_all()
        for worker in busy:
            # 正在推理的:只结束进程。它的管道由正在用它的线程去关,那个线程随即收到「工作进程没了」。
            self._kill(worker)
        for worker in idle:
            self._stop(worker)

    def stats(self) -> dict[str, Any]:
        """工作进程池现状(排障与测试用)。"""
        with self._cond:
            pids = sorted(w.pid for w in self._all if w.process.is_alive())
            return {
                "capacity": self._workers,
                "alive": len(pids),
                "idle": len(self._idle),
                "pids": pids,
                "spawned": self._spawned,
            }

    # ---------- 错误 ----------

    def _closing_error(self) -> EngineError:
        return EngineError(ErrorCode.OVERLOADED, "服务正在关停", details={"retry_after": 1})

    def _timed_out(self, worker: _Worker) -> EngineError:
        metrics.worker_event(self._name, "timeout")
        logger.warning(
            "%s 推理超过 %s 秒,已结束工作进程(pid=%s)",
            self._name,
            self._infer_timeout_s,
            worker.pid,
        )
        return EngineError(
            ErrorCode.TIMEOUT,
            f"{self._name} 推理超时,工作进程已重置",
            details={"timeout_s": self._infer_timeout_s},
        )

    def _lost(self, worker: _Worker, when: str) -> EngineError:
        metrics.worker_event(self._name, "lost")
        logger.warning("%s 工作进程%s(pid=%s)", self._name, when, worker.pid)
        return EngineError(
            ErrorCode.INTERNAL,
            f"{self._name} 工作进程异常退出,请重试",
            details={"recognizer": self._name, "exit_code": worker.process.exitcode},
        )

    # ---------- 取用与归还 ----------

    def _checkout(self) -> _Worker:
        """取一个空闲的工作进程;没有空闲且未到上限时新起一个;到上限则等别人归还。"""
        found: _Worker | None = None
        dead: list[_Worker] = []
        with self._cond:
            while found is None:
                if self._closed:
                    raise self._closing_error()
                while self._idle and found is None:
                    candidate = self._idle.pop()  # 后进先出:优先复用刚用过的(缓存是热的)
                    if candidate.process.is_alive():
                        found = candidate
                    else:
                        # 空闲时没了(被杀、内存不足等):悄悄清掉,请求不受影响。
                        self._all.discard(candidate)
                        self._count -= 1
                        dead.append(candidate)
                if found is None:
                    if self._count < self._workers:
                        self._count += 1  # 先占住名额,进程在锁外拉起
                        break
                    self._cond.wait()
        for worker in dead:
            metrics.worker_event(self._name, "lost")
            logger.warning("%s 工作进程在空闲时退出(pid=%s),已清理", self._name, worker.pid)
            self._reap(worker)
        if found is not None:
            return found
        try:
            return self._start_worker()
        except BaseException:
            with self._cond:
                if not self._closed:
                    self._count -= 1
                self._cond.notify()
            raise

    def _checkin(self, worker: _Worker) -> None:
        with self._cond:
            if not self._closed:
                self._idle.append(worker)
                self._cond.notify()
                return
        # 归还时发现已经关停:close() 没动这个正在使用中的工作进程,由使用者自己收尾。
        self._stop(worker)

    def _retire(self, worker: _Worker) -> None:
        """把工作进程从池里摘掉并结束它(失联或超时后,由正在使用它的线程调用)。"""
        with self._cond:
            if worker in self._all:
                self._all.discard(worker)
                self._count -= 1
                self._cond.notify()
        self._reap(worker)

    def _dispatch(self, header: tuple[Any, ...], payload: np.ndarray) -> tuple[_Worker, float]:
        """把请求发给一个工作进程,返回它和本次推理的截止时刻。

        请求还没送达工作进程就没了(存活检查之后被杀、发到一半断开),说明推理没有开始,
        换一个工作进程重发一次是安全的。
        """
        for attempt in (1, 2):
            worker = self._checkout()
            deadline = time.monotonic() + self._infer_timeout_s
            # 工作进程活着却不读管道(被挂起等)时,发送会一直阻塞:到时限由看门狗结束它,
            # 阻塞的发送随即失败返回。
            watchdog = threading.Timer(self._infer_timeout_s, self._kill, args=(worker,))
            watchdog.daemon = True
            try:
                watchdog.start()
                worker.conn.send(header)
                worker.conn.send_bytes(_byte_view(payload))
                return worker, deadline
            except OSError as exc:
                self._retire(worker)
                if self._closed:
                    raise self._closing_error() from exc
                if time.monotonic() >= deadline:
                    raise self._timed_out(worker) from exc
                error = self._lost(worker, "在请求送达前退出")
                if attempt == 2:
                    raise error from exc
            except BaseException:
                self._retire(worker)  # 请求可能只发了一半:这个工作进程不能再用
                raise
            finally:
                watchdog.cancel()
        raise AssertionError("不可达")  # pragma: no cover

    # ---------- 进程生命周期 ----------

    def _start_worker(self) -> _Worker:
        """拉起一个工作进程,等它就绪。还没有任何一个就绪过时,一次只拉起一个。

        识别器第一次加载时可能要下载模型文件(PaddleOCR 就是),几个进程同时下载会互相踩:
        实测全新的环境里两个工作进程同时启动,一个成功,另一个报 FileNotFoundError(下载用的
        临时文件被对方挪走了)。第一个就绪说明文件已经在了,之后的照常同时启动。
        """
        if not self._ever_ready:
            with self._first_start:
                if not self._ever_ready:
                    if self._closed:  # 等前一个启动的工夫,服务关停了
                        raise self._closing_error()
                    worker = self._launch()
                    self._ever_ready = True
                    return worker
        return self._launch()

    def _launch(self) -> _Worker:
        if self._precheck is not None:
            self._precheck()
        started = time.perf_counter()
        ctx = multiprocessing.get_context("spawn")
        parent_conn, child_conn = ctx.Pipe(duplex=True)
        process = ctx.Process(
            target=_worker_main,
            args=(child_conn, self._factory, self._factory_kwargs),
            name=f"oye-{self._name}-worker",
            daemon=True,
        )
        try:
            with self._spawn_lock:
                process.start()
        except Exception as exc:
            # 起不了进程(如本进程自己是守护进程、句柄或内存耗尽):给调用方一个明确的错误。
            parent_conn.close()
            raise EngineError(
                ErrorCode.INTERNAL,
                f"{self._name} 工作进程无法启动:{type(exc).__name__}: {exc}",
                details={"recognizer": self._name},
            ) from exc
        finally:
            # 父进程不留子端句柄:工作进程退出时,父端才能读到 EOF。
            child_conn.close()
        worker = _Worker(process=process, conn=parent_conn, pid=process.pid or 0)
        with self._cond:
            self._spawned += 1
        try:
            message = self._wait_message(worker, time.monotonic() + self._start_timeout_s)
        except _WorkerTimeout as exc:
            self._reap(worker)
            raise EngineError(
                ErrorCode.INTERNAL,
                f"{self._name} 工作进程启动超时",
                details={"recognizer": self._name, "timeout_s": self._start_timeout_s},
            ) from exc
        except _WorkerLost as exc:
            self._reap(worker)
            raise EngineError(
                ErrorCode.INTERNAL,
                f"{self._name} 工作进程启动失败",
                details={"recognizer": self._name, "exit_code": process.exitcode},
            ) from exc
        except BaseException:
            self._reap(worker)
            raise
        kind = message[0]
        if kind != "ready":
            self._reap(worker)
            if kind == "error":
                raise EngineError(ErrorCode(message[1]), message[2], message[3])
            logger.error("%s 工作进程启动失败:\n%s", self._name, message[2])
            raise EngineError(
                ErrorCode.INTERNAL,
                f"{self._name} 工作进程启动失败:{message[1]}",
                details={"recognizer": self._name},
            )
        with self._cond:
            closed = self._closed
            if not closed:
                self._all.add(worker)
        if closed:
            self._stop(worker)
            raise self._closing_error()
        metrics.worker_event(self._name, "started")
        logger.info(
            "%s 工作进程已就绪(pid=%s,启动耗时 %.1f 秒)",
            self._name,
            worker.pid,
            time.perf_counter() - started,
        )
        return worker

    def _wait_message(self, worker: _Worker, deadline: float) -> tuple[Any, ...]:
        """等工作进程发来一条消息;到截止时刻抛 _WorkerTimeout,进程不在了抛 _WorkerLost。"""
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _WorkerTimeout()
            try:
                if worker.conn.poll(min(remaining, _POLL_STEP_S)):
                    return cast(tuple[Any, ...], worker.conn.recv())
            except (EOFError, OSError) as exc:
                raise _WorkerLost() from exc
            if not worker.process.is_alive():
                # 进程退出前可能刚好写完最后一条消息。
                try:
                    if worker.conn.poll(0):
                        return cast(tuple[Any, ...], worker.conn.recv())
                except (EOFError, OSError):
                    pass
                raise _WorkerLost()

    def _decode(self, reply: tuple[Any, ...]) -> list[RawDetection]:
        kind = reply[0]
        if kind == "ok":
            return [
                RawDetection(source=source, label=label, text=text, confidence=conf, bbox=list(box))
                for source, label, text, conf, box in reply[1]
            ]
        if kind == "error":
            raise EngineError(ErrorCode(reply[1]), reply[2], reply[3])
        # 推理里抛了未预期的异常:工作进程本身没事,只是这次请求失败。
        logger.error("%s 工作进程内推理出错:\n%s", self._name, reply[2])
        raise EngineError(
            ErrorCode.INTERNAL,
            f"{self._name} 推理出错:{reply[1]}",
            details={"recognizer": self._name},
        )

    def _stop(self, worker: _Worker) -> None:
        """请工作进程退出并等它结束,超时未退出就杀掉(只对没有别的线程在用的工作进程调用)。"""
        _send(worker.conn, ("stop",))
        self._close_channel(worker)
        worker.process.join(_STOP_GRACE_S)
        self._kill(worker)
        worker.process.join(_STOP_GRACE_S)

    def _reap(self, worker: _Worker) -> None:
        """立即结束工作进程并回收(失联、超时、启动失败时,由正在使用它的线程调用)。"""
        self._close_channel(worker)
        self._kill(worker)
        worker.process.join(_STOP_GRACE_S)

    @staticmethod
    def _close_channel(worker: _Worker) -> None:
        try:
            worker.conn.close()
        except OSError:
            pass

    @staticmethod
    def _kill(worker: _Worker) -> None:
        """结束工作进程(不碰它的管道);进程已经不在时什么都不做。"""
        try:
            if worker.process.is_alive():
                worker.process.kill()
        except (OSError, ValueError):
            pass
