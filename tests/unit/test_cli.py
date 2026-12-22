import socket

import pytest

from ocr_yolo_engine import cli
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


# ---------------------------------------------------------------------------
# 配置项(环境变量 / .env)写错:一句话说清楚是哪一项、该怎么写
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "value", "expected"),
    [
        # 列表 / 字典类型的配置项要写成 JSON:最容易写错的一类
        (
            "OYE_PRELOAD_MODELS",
            "game_a",
            'OYE_PRELOAD_MODELS(环境变量)的值不是合法的 JSON:列表要写成 ["a", "b"] 这样',
        ),
        (
            "OYE_API_KEY_NAMES",
            "k1=agent-01",
            'OYE_API_KEY_NAMES(环境变量)的值不是合法的 JSON:要写成 {"key": "名字"} 这样',
        ),
        ("OYE_API_KEYS", '"only-one"', 'OYE_API_KEYS 要写成 JSON 列表:["a", "b"] 这样'),
        ("OYE_MAX_WORKERS", "abc", "OYE_MAX_WORKERS 要填整数"),
        ("OYE_MAX_WORKERS", "0", "OYE_MAX_WORKERS 不能小于 1"),
        ("OYE_REQUEST_TIMEOUT_S", "0", "OYE_REQUEST_TIMEOUT_S 要大于 0"),
        ("OYE_DEFAULT_CONF_THRESHOLD", "1.5", "OYE_DEFAULT_CONF_THRESHOLD 不能大于 1.0"),
        ("OYE_DEFAULT_CONF_THRESHOLD", "high", "OYE_DEFAULT_CONF_THRESHOLD 要填数字"),
        ("OYE_DEVICE", "gpu", "OYE_DEVICE 只能是 auto、cpu、cuda 之一"),
        ("OYE_PRELOAD_OCR", "maybe", "OYE_PRELOAD_OCR 要填 true 或 false"),
    ],
)
def test_a_bad_setting_is_explained_in_one_line(
    monkeypatch, tmp_path, capsys, name, value, expected
):
    """配置项写错:说清楚是哪一项、该怎么写。改之前是一屏调用栈(实测 46 行),要从里面
    自己找出是哪个环境变量。"""
    monkeypatch.chdir(tmp_path)  # 不受开发机上 .env 的影响
    monkeypatch.setenv(name, value)

    assert cli.main(["serve"]) == 2

    said = capsys.readouterr()
    assert said.out == ""
    assert said.err.splitlines()[0] == f"配置项有误,无法启动:{expected}"


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("OYE_API_KEYS", "sk-live-0123456789"),  # 不是 JSON
        ("OYE_API_KEYS", '["sk-live-0123456789", 7]'),  # 有一项不是字符串
        ("OYE_API_KEYS", '"sk-live-0123456789"'),  # 是 JSON,但不是列表
        ("OYE_API_KEY_NAMES", '{"sk-live-0123456789": 5}'),  # 名字不是字符串
    ],
)
def test_the_explanation_never_repeats_what_was_written(monkeypatch, tmp_path, capsys, name, value):
    """说明里不带写错的值,字典的键也不带:这两项里放的是密钥。改之前后两种写法会让密钥
    进启动日志(实测):pydantic 的报错里有 `input_value='<写的值>'` 和 `api_key_names.<键>`。"""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(name, value)

    assert cli.main(["serve"]) == 2

    said = capsys.readouterr().err
    assert said.startswith(f"配置项有误,无法启动:{name}")
    assert "sk-live-0123456789" not in said


def test_several_bad_settings_are_all_listed(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OYE_MAX_WORKERS", "abc")
    monkeypatch.setenv("OYE_MAX_QUEUE", "-3")

    assert cli.main(["serve"]) == 2

    lines = capsys.readouterr().err.splitlines()
    assert lines[0] == "配置项有误,无法启动:"
    assert lines[1:3] == ["  OYE_MAX_WORKERS 要填整数", "  OYE_MAX_QUEUE 不能小于 0"]


def test_a_bad_setting_in_the_dotenv_file_says_where_it_is(monkeypatch, tmp_path, capsys):
    """配置项也可以写在启动目录的 .env 里:写错的是那里的,就说是那里。"""
    (tmp_path / ".env").write_text("OYE_ALLOWED_PATH_ROOTS=/data\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    assert cli.main(["serve"]) == 2

    assert capsys.readouterr().err.splitlines()[0] == (
        "配置项有误,无法启动:OYE_ALLOWED_PATH_ROOTS(.env 文件)的值不是合法的 JSON:"
        '列表要写成 ["a", "b"] 这样'
    )


@pytest.mark.parametrize("encoding", ["gbk", "utf-16"])
def test_a_dotenv_file_in_another_encoding_is_named_as_the_problem(
    monkeypatch, tmp_path, capsys, encoding
):
    """.env 按 UTF-8 读。旧版记事本存出来的是 GBK(带中文注释就读不出来),Windows PowerShell 的
    `>` 写出来的是 UTF-16:说的是「编码不对」这件事,而不是「某个配置项不是合法的 JSON」
    (这类错误和它是同一个基类,第一版就这样说错了)。"""
    (tmp_path / ".env").write_bytes("# 并发数(默认 4)\nOYE_MAX_WORKERS=2\n".encode(encoding))
    monkeypatch.chdir(tmp_path)

    assert cli.main(["serve"]) == 2

    assert capsys.readouterr().err.splitlines()[0] == (
        "配置项有误,无法启动:启动目录下的 .env 文件不是 UTF-8 编码,读不出来(另存为 UTF-8 即可)"
    )


@pytest.mark.parametrize(
    "command",
    [
        ["serve", "--port", "18992"],
        ["infer", "tests/fixtures/golden_scene.png", "--methods", "template", "--templates", "x"],
        ["mcp"],
    ],
)
def test_a_bad_setting_stops_every_command_without_a_traceback(command):
    """真的运行三个命令:都不启动,退出码 2,标准输出不出东西(mcp 的标准输出是协议通道)。"""
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(root / "src"), os.environ.get("PYTHONPATH", "")]),
        "PYTHONIOENCODING": "utf-8",
        "OYE_PRELOAD_MODELS": "game_a",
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
    assert done.stderr.startswith("配置项有误,无法启动:OYE_PRELOAD_MODELS(环境变量)")
    assert "Traceback" not in done.stderr
    assert done.stdout == ""
