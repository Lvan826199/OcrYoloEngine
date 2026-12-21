"""训练脚本共用的小工具。

training/ 与服务代码隔离(不打包、不被 src 引用,也不引用 src),这个目录可以整个拷走单独使用,
所以公共代码放在这里,而不是从 ocr_yolo_engine 导入。
"""

from __future__ import annotations

import sys


def make_stdout_safe() -> None:
    """标准输出遇到当前编码写不出的字符时,改为输出 \\uXXXX 转义,而不是抛异常。

    Windows 上输出被重定向时用系统 ANSI 代码页编码,英文系统(cp1252)一打印中文就会崩。
    """
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is None:
        return
    try:
        reconfigure(errors="backslashreplace")
    except (OSError, ValueError):
        pass
