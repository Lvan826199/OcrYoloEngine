"""命令行输出的编码兜底。

Windows 上标准输出被重定向(`> 文件`、被别的程序接管、作为服务运行)时,Python 用系统 ANSI
代码页编码:英文系统是 cp1252,一打印中文就抛 UnicodeEncodeError;中文系统是 GBK,遇到 GBK
以外的字符(OCR 可能识别出来)同样会崩。这里只做兜底——写得出的照常写,写不出的转义,
不改变原有的输出编码(调用方按系统代码页读输出的用法不受影响)。

另外提供 `library_output_to_stderr`:标准输出只留给结果的命令,用它把识别期间底层库自己写到
标准输出的东西改道去标准错误。
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any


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
def library_output_to_stderr() -> Iterator[None]:
    """这段时间里凡是写到标准输出的东西都改道去标准错误;结束后标准输出恢复原样。

    给「标准输出只留给最后那份结果」的命令用。识别过程中底层库自己会往标准输出写东西——
    PaddleOCR 加载时打一行参数、第一次使用时打下载模型的提示——混在结果前面,接在后面解析 JSON
    的程序就读不了。库的写法有三种,都要拦:

    - `print` / `sys.stdout.write`:把 `sys.stdout` 这个名字换成标准错误;
    - 这期间才建的、写标准输出的日志处理器(PaddleOCR 是这一种):它记下的是建它时的
      `sys.stdout`,同样靠换名字——换回去之后它仍然写标准错误;
    - 绕过 Python、直接写 1 号文件描述符的(C 扩展、子进程):把 1 号文件描述符也指向标准错误。
    """
    original = sys.stdout
    _flush(original)
    saved_fd = _point_stdout_fd_at_stderr()
    sys.stdout = sys.stderr
    try:
        yield
    finally:
        _flush(sys.stderr)
        _flush(original)  # 这期间有人拿着原来的对象写过:趁文件描述符还指着标准错误写出去
        sys.stdout = original
        _restore_stdout_fd(saved_fd)


def _flush(stream: Any) -> None:
    try:
        stream.flush()
    except (AttributeError, OSError, ValueError):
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
