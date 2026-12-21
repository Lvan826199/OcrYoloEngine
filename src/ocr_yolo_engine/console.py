"""命令行输出的编码兜底。

Windows 上标准输出被重定向(`> 文件`、被别的程序接管、作为服务运行)时,Python 用系统 ANSI
代码页编码:英文系统是 cp1252,一打印中文就抛 UnicodeEncodeError;中文系统是 GBK,遇到 GBK
以外的字符(OCR 可能识别出来)同样会崩。这里只做兜底——写得出的照常写,写不出的转义,
不改变原有的输出编码(调用方按系统代码页读输出的用法不受影响)。
"""

from __future__ import annotations

import json
import sys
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
