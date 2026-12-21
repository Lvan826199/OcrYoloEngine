"""真实 HTTP 服务进程的测试辅助:起 `ocr-yolo serve` 子进程,日志(stdout + stderr)落到文件。

给需要「真实进程 + 真实日志」的用例用:配置全走环境变量,与实际部署的用法一致。
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = _ROOT / "tests" / "fixtures"


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


class ServiceProcess:
    """一个真实的服务进程;用完必须 stop()。"""

    def __init__(self, workdir: Path, extra_env: dict[str, str] | None = None) -> None:
        self.port = _free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.log_path = workdir / "service.log"
        (workdir / "templates.yaml").write_text("templates: {}\n", encoding="utf-8")
        (workdir / "models.yaml").write_text("models: {}\n", encoding="utf-8")
        env = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join(
                [str(_ROOT / "src"), str(_ROOT), os.environ.get("PYTHONPATH", "")]
            ),
            "OYE_TEMPLATES_CONFIG_PATH": str(workdir / "templates.yaml"),
            "OYE_MODELS_CONFIG_PATH": str(workdir / "models.yaml"),
            "OYE_MANAGED_TEMPLATES_DIR": str(workdir / "managed"),
            "OYE_API_KEYS": "[]",
            **(extra_env or {}),
        }
        self._log = self.log_path.open("wb")
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "ocr_yolo_engine.cli", "serve"]
            + ["--host", "127.0.0.1", "--port", str(self.port)],
            stdout=self._log,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=workdir,
        )

    def wait_ready(self, timeout_s: float = 60.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline and self.proc.poll() is None:
            try:
                status, _ = self.request("GET", "/health", timeout=2)
            except OSError:
                time.sleep(0.1)
                continue
            if status == 200:
                return
        raise AssertionError(f"服务没有起来,日志:\n{self.log_text()[-2000:]}")

    def request(
        self, method: str, path: str, body: Any | None = None, timeout: float = 300
    ) -> tuple[int, Any]:
        """发一个请求,返回 (状态码, 解析后的 JSON 响应体);4xx / 5xx 不抛异常。"""
        data = None if body is None else json.dumps(body).encode()
        headers = {"content-type": "application/json"} if data is not None else {}
        req = urllib.request.Request(self.base + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                return response.status, json.loads(response.read() or b"null")
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read() or b"null")

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(10)
        self._log.close()

    def log_text(self) -> str:
        return self.log_path.read_text(encoding="utf-8", errors="replace")

    def log_records(self) -> list[dict[str, Any]]:
        """日志里的 JSON 行(服务自己的结构化日志);其他行(第三方库的输出)跳过。"""
        records = []
        for line in self.log_text().splitlines():
            if line.startswith("{"):
                try:
                    records.append(json.loads(line))
                except ValueError:
                    continue
        return records

    def access_log(self) -> list[tuple[str, int]]:
        """访问日志里的 (路径, 状态码),不含就绪探测用的 /health。"""
        return [
            (record["path"], record["status"])
            for record in self.log_records()
            if record.get("logger") == "ocr_yolo_engine.access" and record.get("path") != "/health"
        ]
