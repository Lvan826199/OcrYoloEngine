"""命令行输出在「当前编码写不出中文」的环境里不能崩。

Windows 上输出被重定向(`> 文件`、被别的程序接管、作为服务运行)时,Python 用系统 ANSI 代码页
编码 stdout:英文系统是 cp1252,一打印中文就抛 UnicodeEncodeError;中文系统是 GBK,OCR 识别出
GBK 以外的字符时同样会崩。这里用 PYTHONIOENCODING=ascii 在任何平台上复现这种环境,
全部以真实子进程执行真实入口。
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

from tests.fixtures.standin_ultralytics import write_stand_in_ultralytics

_ROOT = Path(__file__).resolve().parents[2]
_FIXTURES = _ROOT / "tests" / "fixtures"


def _env(workdir: Path, **extra: str) -> dict[str, str]:
    (workdir / "templates.yaml").write_text(
        "templates:\n  按钮:\n"
        f"    path: {json.dumps(str(_FIXTURES / 'golden_patch.png'))}\n"
        "    version: v1\n    params:\n      threshold: 0.8\n",
        encoding="utf-8",
    )
    (workdir / "models.yaml").write_text("models: {}\n", encoding="utf-8")
    return {
        **os.environ,
        "PYTHONIOENCODING": "ascii",  # 输出编码容不下中文(等同英文 Windows 上被重定向的 stdout)
        "PYTHONPATH": os.pathsep.join(
            [str(_ROOT / "src"), str(_ROOT), os.environ.get("PYTHONPATH", "")]
        ),
        "OYE_TEMPLATES_CONFIG_PATH": str(workdir / "templates.yaml"),
        "OYE_MODELS_CONFIG_PATH": str(workdir / "models.yaml"),
        "OYE_MANAGED_TEMPLATES_DIR": str(workdir / "managed"),
        "OYE_API_KEYS": "[]",
        **extra,
    }


def _run(args: list[str], workdir: Path) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        [sys.executable, *args], capture_output=True, env=_env(workdir), cwd=workdir, timeout=120
    )


def test_cli_help_does_not_crash(tmp_path):
    """`ocr-yolo --help` 的说明文字是中文:写不出时转义输出,而不是崩溃。"""
    done = _run(["-m", "ocr_yolo_engine.cli", "--help"], tmp_path)

    assert done.returncode == 0, done.stderr.decode(errors="replace")
    assert b"serve" in done.stdout and b"infer" in done.stdout


def test_cli_infer_prints_valid_json_with_non_ascii_content(tmp_path):
    """`ocr-yolo infer` 的结果里有中文(这里是模板名;OCR 时是识别出的文字):
    输出仍是合法 JSON,内容一个字不丢。"""
    done = _run(
        ["-m", "ocr_yolo_engine.cli", "infer", str(_FIXTURES / "golden_scene.png")]
        + ["--methods", "template", "--templates", "按钮"],
        tmp_path,
    )

    assert done.returncode == 0, done.stderr.decode(errors="replace")
    body = json.loads(done.stdout.decode("ascii"))
    detections = body["method_results"]["template"]["detections"]
    assert detections and detections[0]["label"] == "按钮"


def test_cli_serve_starts_and_answers(tmp_path):
    """`ocr-yolo serve` 启动时会打印中文提示:不能因此起不来。"""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    proc = subprocess.Popen(
        [sys.executable, "-m", "ocr_yolo_engine.cli", "serve"]
        + ["--host", "127.0.0.1", "--port", str(port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=_env(tmp_path),
        cwd=tmp_path,
    )
    try:
        deadline = time.monotonic() + 60
        status = None
        while time.monotonic() < deadline and proc.poll() is None:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    status = r.status
                    break
            except OSError:
                time.sleep(0.1)
        if status is None:
            proc.kill()
            _, err = proc.communicate(timeout=10)
            pytest.fail(f"服务没有起来,stderr:\n{err.decode(errors='replace')[-1500:]}")
        assert status == 200
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(10)


@pytest.mark.parametrize(
    "args",
    [
        ["training/make_demo_dataset.py", "--out", "{tmp}/ds", "--train", "2", "--val", "1"],
        ["scripts/probe_gil.py", "--methods", "no-such-method"],
    ],
    ids=["training/make_demo_dataset.py", "scripts/probe_gil.py"],
)
def test_helper_scripts_do_not_crash(tmp_path, args):
    """训练与诊断脚本的提示都是中文:同样不能在这种环境里崩掉。"""
    resolved = [str(_ROOT / args[0])] + [a.replace("{tmp}", str(tmp_path)) for a in args[1:]]

    done = _run(resolved, tmp_path)

    assert done.returncode == 0, done.stderr.decode(errors="replace")
    assert done.stdout.strip(), "脚本应有输出(转义后的提示)"


# ---------------------------------------------------------------------------
# 底层库中途改了输出编码:要改回去
# ---------------------------------------------------------------------------

# ultralytics 在 Windows 上一被用到,发现标准输出不是 UTF-8 就把它改成 UTF-8(为了它日志里的
# 表情符号;ultralytics/utils/__init__.py::set_logging)。下面的探针和替身包
# (tests/fixtures/standin_ultralytics.py)做的是同一句 `sys.stdout.reconfigure(encoding="utf-8")`,
# 这样在任何平台、不装 ultralytics 也能走到这条路;真实的 ultralytics 由 Windows 上的
# 真实模型冒烟核对。


def _escaped(text: str) -> bytes:
    """这段中文在「写不出就转义」的输出里应有的样子。"""
    return text.encode("unicode_escape")


_KEEP_ENCODING_PROBE = """
import sys

from ocr_yolo_engine.console import keep_output_encoding, library_output_to_stderr, make_stdout_safe

make_stdout_safe()
print("改之前")
with keep_output_encoding():
    sys.stdout.reconfigure(encoding="utf-8")
print("改之后")
with library_output_to_stderr():  # ocr-yolo infer 识别期间:sys.stdout 这个名字指着标准错误
    with keep_output_encoding():
        sys.stdout.reconfigure(encoding="utf-8")
print("出错说明", file=sys.stderr)
"""


def test_output_encoding_changed_by_a_library_is_put_back(tmp_path):
    """库把输出编码改掉之后要改回去:否则同一个进程的输出前一半是系统编码、后一半是 UTF-8,
    按系统编码读输出的一方(PowerShell 的管道、用 subprocess 调命令的程序)读到的后一半是乱码。"""
    done = _run(["-c", _KEEP_ENCODING_PROBE], tmp_path)

    assert done.returncode == 0, done.stderr.decode(errors="replace")
    assert done.stdout.splitlines() == [_escaped("改之前"), _escaped("改之后")]
    assert done.stderr.splitlines() == [_escaped("出错说明")]


_C_LIBRARY_BUFFER_PROBE = """
import ctypes
import os

from ocr_yolo_engine.console import library_output_to_stderr

c_library = ctypes.CDLL("ucrtbase" if os.name == "nt" else None)
c_library.puts(b"before")
with library_output_to_stderr():
    c_library.puts(b"during")
print("after")
"""


def test_output_buffered_inside_the_c_library_goes_where_it_was_written(tmp_path):
    """C 扩展用 printf / puts 写标准输出,输出接着管道或文件时先攒在 C 运行库自己的缓冲区里,
    Python 的 flush 管不到。改道前后各冲一次:改道之前写的留在标准输出,改道期间写的去标准错误。
    不冲的话,两行都要等进程退出才写出去——那时标准输出已经恢复,全落在结果后面。"""
    done = _run(["-c", _C_LIBRARY_BUFFER_PROBE], tmp_path)

    assert done.returncode == 0, done.stderr.decode(errors="replace")
    assert done.stdout.splitlines() == [b"before", b"after"]
    assert done.stderr.splitlines() == [b"during"]


_KEEP_ENCODING_TWO_THREADS_PROBE = """
import sys
import threading
import time

from ocr_yolo_engine.console import keep_output_encoding, make_stdout_safe

make_stdout_safe()
changed, first_done = threading.Event(), threading.Event()


def first():  # 第一个加载模型的线程:库在它手里把编码改了
    with keep_output_encoding():
        sys.stdout.reconfigure(encoding="utf-8")
        changed.set()
        time.sleep(0.3)  # 给第二个线程留出进来的时间
    first_done.set()


def second():  # 另一个模型同时在加载:编码正处在「被改掉、还没改回去」的状态;它比第一个晚出去
    changed.wait()
    with keep_output_encoding():
        first_done.wait(5)


threads = [threading.Thread(target=first), threading.Thread(target=second)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
print("两个都加载完")
"""


def test_two_models_loading_at_once_still_end_with_the_original_encoding(tmp_path):
    """两个模型同时第一次加载:后进来的不能把「被改掉的编码」当成原来的编码记下来。"""
    done = _run(["-c", _KEEP_ENCODING_TWO_THREADS_PROBE], tmp_path)

    assert done.returncode == 0, done.stderr.decode(errors="replace")
    assert done.stdout.splitlines() == [_escaped("两个都加载完")]


def test_cli_infer_error_after_loading_the_framework_keeps_the_encoding(tmp_path):
    """`ocr-yolo infer` 加载 YOLO 权重失败:报错是在导入 ultralytics 之后打印的,编码不能已经被换掉。

    默认测试环境不装 ultralytics,而且它只在 Windows 上改编码,所以这里用替身包走真实的命令行;
    真实的 ultralytics 见 tests/smoke 里同名意思的用例。
    """
    env = _env(tmp_path)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(write_stand_in_ultralytics(tmp_path / "standin")), env["PYTHONPATH"]]
    )
    (tmp_path / "models.yaml").write_text(
        "models:\n  gone:\n    path: gone.pt\n    version: v1\n", encoding="utf-8"
    )

    done = subprocess.run(
        [sys.executable, "-m", "ocr_yolo_engine.cli", "infer"]
        + [str(_FIXTURES / "golden_scene.png"), "--methods", "yolo", "--model", "gone"],
        capture_output=True,
        env=env,
        cwd=tmp_path,
        timeout=120,
    )

    assert done.returncode == 1, done.stderr.decode(errors="replace")
    assert done.stdout == b""
    first_line = done.stderr.splitlines()[0]
    assert first_line.startswith(_escaped("识别失败") + b"(MODEL_LOAD_FAILED)"), done.stderr
