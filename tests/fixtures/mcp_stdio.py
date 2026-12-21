"""真实 MCP stdio 服务进程的测试辅助:起 `ocr-yolo mcp` 子进程,按协议逐行收发 JSON-RPC。

契约测试(模板匹配)与真实模型冒烟(OCR)共用。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = _ROOT / "tests" / "fixtures"


class StdioMcpProcess:
    """起一个真实的 MCP stdio 服务进程,按协议逐行收发 JSON-RPC 消息。"""

    def __init__(self, workdir: Path, extra_env: dict[str, str] | None = None) -> None:
        (workdir / "templates.yaml").write_text(
            "templates:\n  patch:\n"
            f"    path: {json.dumps(str(FIXTURES / 'golden_patch.png'))}\n"
            "    version: v1\n    params:\n      threshold: 0.8\n",
            encoding="utf-8",
        )
        (workdir / "models.yaml").write_text("models: {}\n", encoding="utf-8")
        env = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join(
                [str(_ROOT / "src"), str(_ROOT), os.environ.get("PYTHONPATH", "")]
            ),
            "OYE_TEMPLATES_CONFIG_PATH": str(workdir / "templates.yaml"),
            "OYE_MODELS_CONFIG_PATH": str(workdir / "models.yaml"),
            "OYE_MANAGED_TEMPLATES_DIR": str(workdir / "managed"),
            **(extra_env or {}),
        }
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "ocr_yolo_engine.cli", "mcp", "--allow-root", str(FIXTURES)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            cwd=workdir,
        )
        self.not_protocol: list[str] = []
        self._stderr: list[bytes] = []
        self._drain = threading.Thread(target=self._read_stderr, daemon=True)
        self._drain.start()

    def _read_stderr(self) -> None:
        assert self.proc.stderr is not None
        self._stderr.append(self.proc.stderr.read())

    @property
    def stderr(self) -> str:
        return b"".join(self._stderr).decode(errors="replace")

    def send(self, message: dict[str, Any]) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write((json.dumps(message) + "\n").encode())
        self.proc.stdin.flush()

    def reply_to(self, message_id: int) -> dict[str, Any]:
        """读 stdout 直到拿到指定 id 的响应;途中不是协议消息的行都记下来。"""
        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise AssertionError(f"服务提前退出,stderr:\n{self.stderr[-2000:]}")
            text = line.decode(errors="replace").rstrip("\r\n")
            try:
                message = json.loads(text)
            except ValueError:
                self.not_protocol.append(text)
                continue
            if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
                self.not_protocol.append(text)
            elif message.get("id") == message_id:
                return message

    def initialize(self) -> dict[str, Any]:
        self.send(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "stdio-contract-test", "version": "0"},
                },
            }
        )
        reply = self.reply_to(1)
        self.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        return reply

    def call_tool(self, message_id: int, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.send(
            {
                "jsonrpc": "2.0",
                "id": message_id,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            }
        )
        result = self.reply_to(message_id)["result"]
        assert isinstance(result, dict)
        return result

    def close(self) -> int:
        """客户端断开(关闭 stdin):服务应自行退出。返回退出码。"""
        assert self.proc.stdin is not None
        self.proc.stdin.close()
        try:
            code = self.proc.wait(60)
        finally:
            if self.proc.poll() is None:
                self.proc.kill()
                self.proc.wait(10)
        self._drain.join(10)
        return code
