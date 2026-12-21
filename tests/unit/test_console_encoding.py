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
