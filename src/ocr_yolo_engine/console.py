"""命令行输出的编码兜底。

Windows 上标准输出被重定向(`> 文件`、被别的程序接管、作为服务运行)时,Python 用系统 ANSI
代码页编码:英文系统是 cp1252,一打印中文就抛 UnicodeEncodeError;中文系统是 GBK,遇到 GBK
以外的字符(OCR 可能识别出来)同样会崩。这里只做兜底——写得出的照常写,写不出的转义,
不改变原有的输出编码(调用方按系统代码页读输出的用法不受影响)。

另外提供 `library_output_to_stderr`:标准输出只留给结果的命令,用它把识别期间底层库自己写到
标准输出的东西改道去标准错误;以及 `keep_output_encoding`:底层库中途把输出编码改掉时改回去。
"""

from __future__ import annotations

import json
import os
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

# 可重入:同一个线程里嵌套使用(加载一个模型的过程中又加载另一个)不会把自己锁住
_KEEP_ENCODING_LOCK = threading.RLock()


def make_stdout_safe() -> None:
    """标准输出遇到当前编码写不出的字符时,改为输出 \\uXXXX 转义,而不是抛异常。可重复调用。"""
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is None:
        return
    try:
        reconfigure(errors="backslashreplace")
    except (OSError, ValueError):
        pass


@contextmanager
def keep_output_encoding() -> Iterator[None]:
    """这段时间里标准输出、标准错误的编码被改掉的话,结束时改回去。

    给「导入 ultralytics」用。Windows 上它被导入时发现 `sys.stdout` 不是 UTF-8(输出接到了管道
    或文件上),就把它改成 UTF-8——为的是它自己日志里的表情符号。不改回去的话,同一个进程的输出
    前一半是系统编码、后一半是 UTF-8:按系统代码页读输出的一方(PowerShell 的管道与重定向、
    用 subprocess 调命令的程序)读到的后一半是乱码。改回去之后它的日志也按原来的编码写,
    写不出的字符照 `make_stdout_safe` 的做法转义。

    同一时刻只让一个线程进来:两个模型同时第一次加载时,后进来的会把「已经被改掉、还没改回去」
    的编码当成原来的编码记下,出去时再「改回」成它。
    """
    with _KEEP_ENCODING_LOCK:
        # 两个名字可能指着同一个流(library_output_to_stderr 期间),只记一次
        streams: list[Any] = list({id(s): s for s in (sys.stdout, sys.stderr)}.values())
        before = [(stream, _encoding_of(stream)) for stream in streams]
        try:
            yield
        finally:
            for stream, settings in before:
                if settings is None or _encoding_of(stream) == settings:
                    continue
                try:
                    stream.reconfigure(encoding=settings[0], errors=settings[1])
                except (OSError, ValueError, LookupError):
                    pass


def _encoding_of(stream: Any) -> tuple[str, str] | None:
    """这个流现在的(编码, 写不出时的处理方式);不是能改编码的文本流就返回 None。"""
    encoding, errors = getattr(stream, "encoding", None), getattr(stream, "errors", None)
    if not isinstance(encoding, str) or not isinstance(errors, str):
        return None
    return (encoding, errors) if hasattr(stream, "reconfigure") else None


@contextmanager
def library_output_to_stderr() -> Iterator[None]:
    """这段时间里凡是写到标准输出的东西都改道去标准错误;结束后标准输出恢复原样。

    给「标准输出只留给最后那份结果」的命令用。识别过程中底层库自己会往标准输出写东西——
    PaddleOCR 加载时打一行参数、第一次使用时打下载模型的提示——混在结果前面,接在后面解析 JSON
    的程序就读不了。库的写法有三种,都要拦:

    - `print` / `sys.stdout.write`:把 `sys.stdout` 这个名字换成标准错误;
    - 这期间才建的、写标准输出的日志处理器(PaddleOCR 是这一种):它记下的是建它时的
      `sys.stdout`,同样靠换名字——换回去之后它仍然写标准错误;
    - 绕过 Python、直接写 1 号文件描述符的(C 扩展、子进程):把 1 号文件描述符也指向标准错误。
      C 扩展多半用 printf,输出接着管道或文件时先攒在 C 运行库自己的缓冲区里,所以改道前后
      各冲一次——不冲的话,这期间攒的要等进程退出才写出去,那时 1 号文件描述符已经指回
      标准输出,正好落在结果后面。
    """
    original = sys.stdout
    _flush(original)
    _flush_c_library()  # 之前攒下的:趁 1 号文件描述符还指着标准输出写出去
    saved_fd = _point_stdout_fd_at_stderr()
    sys.stdout = sys.stderr
    try:
        yield
    finally:
        _flush(sys.stderr)
        _flush(original)  # 这期间有人拿着原来的对象写过:趁文件描述符还指着标准错误写出去
        _flush_c_library()  # 这期间攒在 C 运行库里的:同样趁现在写出去
        sys.stdout = original
        _restore_stdout_fd(saved_fd)


def _flush(stream: Any) -> None:
    try:
        stream.flush()
    except (AttributeError, OSError, ValueError):
        pass


def _flush_c_library() -> None:
    """让 C 运行库把它攒着的输出写出去(Python 的 flush 管不到它)。做不到就算了。

    管得到的是进程共用的那一份 C 运行库(Windows 上是 ucrtbase,Python 自己和绝大多数扩展用的
    都是它);自带一份运行库的扩展、关掉了与 C 同步的 C++ 流,各有各的缓冲区,够不着。
    """
    import ctypes  # 只有 ocr-yolo infer 用得到,不让别的命令为它多花启动时间

    try:
        library = ctypes.CDLL("ucrtbase" if os.name == "nt" else None)
        library.fflush(None)  # 参数是空指针:冲掉所有输出流
    except (OSError, AttributeError):
        pass


def _point_stdout_fd_at_stderr() -> int | None:
    """把 1 号文件描述符指向标准错误,返回原来那个的副本(恢复时用);做不到就返回 None。"""
    try:
        saved = os.dup(1)
    except OSError:
        return None  # 标准输出本来就是关着的
    try:
        os.dup2(2, 1)
    except OSError:
        os.close(saved)
        return None
    return saved


def _restore_stdout_fd(saved: int | None) -> None:
    if saved is None:
        return
    try:
        os.dup2(saved, 1)
    except OSError:
        pass
    finally:
        os.close(saved)


def print_json(payload: Any, indent: int | None = 2) -> None:
    """把 payload 以 JSON 打到标准输出。

    当前输出编码容不下其中的字符时,整体退回纯 ASCII 写法(非 ASCII 字符写成 \\uXXXX):
    仍是合法 JSON,解析后内容一个字不丢。
    """
    text = json.dumps(payload, ensure_ascii=False, indent=indent)
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        text.encode(encoding)
    except (UnicodeEncodeError, LookupError):
        text = json.dumps(payload, ensure_ascii=True, indent=indent)
    print(text)
