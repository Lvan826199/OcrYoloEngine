import socket

import pytest

from ocr_yolo_engine.cli import _find_free_port, build_parser


def test_parser_serve_defaults():
    args = build_parser().parse_args(["serve"])
    assert args.command == "serve"
    assert args.host == "0.0.0.0"
    assert args.port == 8000


def test_parser_infer_args():
    args = build_parser().parse_args(
        ["infer", "img.png", "--methods", "ocr,yolo", "--model", "game", "--conf", "0.4"]
    )
    assert args.command == "infer"
    assert args.image == "img.png"
    assert args.methods == "ocr,yolo"
    assert args.model == "game"
    assert args.conf == 0.4


def test_parser_requires_command():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_find_free_port_returns_none_when_exhausted():
    """候选端口全被占用时返回 None(而非静默返回必然失败的原端口)。"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        occupied = s.getsockname()[1]
        assert _find_free_port("127.0.0.1", occupied, max_tries=1) is None


def test_find_free_port_skips_occupied_port():
    """起始端口被占时自动顺延到下一个空闲端口。"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        occupied = s.getsockname()[1]
        got = _find_free_port("127.0.0.1", occupied, max_tries=5)
        assert got is not None
        assert got != occupied


def test_parser_accepts_mcp_subcommand_with_allow_root():
    args = build_parser().parse_args(["mcp", "--allow-root", "/a", "--allow-root", "/b"])
    assert args.command == "mcp"
    assert args.allow_root == ["/a", "/b"]


def test_parser_mcp_allow_root_defaults_empty():
    args = build_parser().parse_args(["mcp"])
    assert args.command == "mcp"
    assert args.allow_root == []


def test_mcp_command_never_writes_to_stdout_and_shuts_down_executor(monkeypatch, capsys):
    """stdout 是 MCP 协议通道:构建与退出全程不得有任何 stdout 输出;
    退出时必须关停推理线程池(生命周期编排测试,run 本身以立即返回替代真实阻塞)。
    """
    from ocr_yolo_engine import cli

    shutdown_calls: list[str] = []
    run_calls: list[str] = []

    class _FakeServer:
        def run(self, transport: str = "stdio") -> None:
            run_calls.append(transport)

    def fake_build_server(ctx):
        # 挂住真实 ctx 的 shutdown 以断言其被调用。
        real_shutdown = ctx.executor.shutdown

        def tracked() -> None:
            shutdown_calls.append("shutdown")
            real_shutdown()

        ctx.executor.shutdown = tracked  # type: ignore[method-assign]
        return _FakeServer()

    monkeypatch.setattr("ocr_yolo_engine.mcp_server.server.build_server", fake_build_server)

    rc = cli.main(["mcp", "--allow-root", "/tmp"])

    assert rc == 0
    assert run_calls == ["stdio"]
    assert shutdown_calls == ["shutdown"]
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "command",
    [
        ["serve", "--port", "18990"],
        ["infer", "tests/fixtures/golden_scene.png", "--methods", "template", "--templates", "x"],
        ["mcp"],
    ],
)
@pytest.mark.parametrize(
    ("broken", "content", "expected"),
    [
        ("models", "models:\n  game_a:\n    version: v3\n", "模型 game_a 缺少 path"),
        ("templates", "templates:\n  icon:\n    params: {}\n", "模板 icon 缺少 path"),
    ],
)
def test_broken_config_stops_startup_with_one_clear_line(
    tmp_path, command, broken, content, expected
):
    """配置文件写错:三个命令都不该启动,也不该甩出一屏调用栈——说清楚哪个文件、错在哪就够了。"""
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    (tmp_path / "models.yaml").write_text("models: {}\n", encoding="utf-8")
    (tmp_path / "templates.yaml").write_text("templates: {}\n", encoding="utf-8")
    (tmp_path / f"{broken}.yaml").write_text(content, encoding="utf-8")
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(root / "src"), os.environ.get("PYTHONPATH", "")]),
        "PYTHONIOENCODING": "utf-8",
        "OYE_MODELS_CONFIG_PATH": str(tmp_path / "models.yaml"),
        "OYE_TEMPLATES_CONFIG_PATH": str(tmp_path / "templates.yaml"),
        "OYE_MANAGED_TEMPLATES_DIR": str(tmp_path / "managed"),
    }

    done = subprocess.run(
        [sys.executable, "-m", "ocr_yolo_engine.cli", *command],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        cwd=root,
        timeout=120,
        stdin=subprocess.DEVNULL,
        check=False,
    )

    assert done.returncode == 2, done.stdout + done.stderr
    assert f"配置有误,无法启动:{expected}" in done.stderr
    assert f"{broken}.yaml" in done.stderr  # 指出是哪个文件
    assert "Traceback" not in done.stderr
    assert done.stdout == ""  # 没有启动成功的提示;mcp 的标准输出是协议通道,更不能有东西


def test_damaged_managed_template_registry_stops_startup_with_one_clear_line(tmp_path):
    """经接口上传的模板记在 <托管目录>/registry.yaml 里;它被改坏时,启动同样只给一句说明。"""
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    (tmp_path / "models.yaml").write_text("models: {}\n", encoding="utf-8")
    (tmp_path / "templates.yaml").write_text("templates: {}\n", encoding="utf-8")
    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "registry.yaml").write_text("templates:\n  icon:\n    version: v1\n", "utf-8")
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(root / "src"), os.environ.get("PYTHONPATH", "")]),
        "PYTHONIOENCODING": "utf-8",
        "OYE_MODELS_CONFIG_PATH": str(tmp_path / "models.yaml"),
        "OYE_TEMPLATES_CONFIG_PATH": str(tmp_path / "templates.yaml"),
        "OYE_MANAGED_TEMPLATES_DIR": str(managed),
    }

    done = subprocess.run(
        [sys.executable, "-m", "ocr_yolo_engine.cli", "serve", "--port", "18991"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        cwd=root,
        timeout=120,
        stdin=subprocess.DEVNULL,
        check=False,
    )

    assert done.returncode == 2, done.stdout + done.stderr
    assert "配置有误,无法启动:托管模板的登记表损坏:模板 icon 缺少 path" in done.stderr
    assert str(managed / "registry.yaml") in done.stderr
    assert "Traceback" not in done.stderr
    assert done.stdout == ""
