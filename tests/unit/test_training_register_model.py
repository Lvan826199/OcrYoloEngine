"""登记模型(training/register_model.py):真实的配置文件与权重文件,像用户一样运行脚本;
登记的结果用服务自己的配置加载代码读回来核对。

登记这一步只拷文件、改配置,所以这里的「权重」是任意内容的真实文件(不是训练框架存的检查点,
「类别表与权重是否一致」的核对对它们不适用);真实权重从训练到登记再到服务检出的整条链路、
给错类别表时拒绝登记,由 tests/smoke/ 里的真实训练用例覆盖。
"""

from __future__ import annotations

import shutil
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
import yaml

from ocr_yolo_engine.config_loader import load_model_specs
from tests.fixtures.training_tools import ROOT, load_tool, make_dataset, run_tool

EXAMPLE = ROOT / "configs" / "models.yaml.example"


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """一个刚拉下来的仓库的样子:只有配置模板,还没有自己的 models.yaml。"""
    (tmp_path / "configs").mkdir()
    shutil.copyfile(EXAMPLE, tmp_path / "configs" / "models.yaml.example")
    make_dataset(
        tmp_path / "dataset",
        train={"t0": ["0 0.5 0.5 0.2 0.2"]},
        val={"v0": ["1 0.5 0.5 0.2 0.2"]},
        names=["boss", "金币"],
    )
    (tmp_path / "best.pt").write_bytes(b"weights of the first training run")
    return tmp_path


def _register(workspace: Path, *args: str | Path):
    return run_tool("register_model.py", *args, cwd=workspace)


def _specs(workspace: Path):
    return load_model_specs(str(workspace / "configs" / "models.yaml"))


def test_first_registration_starts_from_the_template_and_keeps_its_models(workspace):
    done = _register(
        workspace, "--weights", "best.pt", "--name", "game_a", "--data", "dataset/data.yaml"
    )

    assert done.returncode == 0, done.stdout + done.stderr
    assert "已登记模型 game_a(版本 v1)" in done.stdout
    assert "类别:0=boss, 1=金币" in done.stdout
    stored = workspace / "models_store" / "game_a-v1.pt"
    assert stored.read_bytes() == (workspace / "best.pt").read_bytes()

    specs = _specs(workspace)  # 服务自己的加载代码读到的样子
    assert set(specs) == {"yolov8n", "yolov8s-world", "game_a"}
    spec = specs["game_a"]
    assert (spec.path, spec.version, spec.kind) == ("models_store/game_a-v1.pt", "v1", "yolo")
    assert spec.classes == {0: "boss", 1: "金币"}
    assert specs["yolov8n"] == load_model_specs(str(EXAMPLE))["yolov8n"]

    text = (workspace / "configs" / "models.yaml").read_text(encoding="utf-8")
    template = EXAMPLE.read_text(encoding="utf-8")
    assert text.startswith(template.rstrip("\n")), "模板原有的内容(含注释)应原样保留"
    assert not (workspace / "configs" / "models.yaml.bak").exists()  # 之前没有文件,无可备份


def test_registering_again_bumps_the_version_and_keeps_the_old_weights(workspace):
    args = ("--weights", "best.pt", "--name", "game_a", "--data", "dataset/data.yaml")
    assert _register(workspace, *args).returncode == 0
    config = workspace / "configs" / "models.yaml"
    first = config.read_text(encoding="utf-8")
    (workspace / "best.pt").write_bytes(b"weights of the second, better run")

    done = _register(workspace, *args)

    assert done.returncode == 0, done.stdout
    assert "已更新模型 game_a(版本 v2)" in done.stdout
    store = workspace / "models_store"
    assert (store / "game_a-v1.pt").read_bytes() == b"weights of the first training run"
    assert (store / "game_a-v2.pt").read_bytes() == b"weights of the second, better run"
    spec = _specs(workspace)["game_a"]
    assert (spec.path, spec.version) == ("models_store/game_a-v2.pt", "v2")
    assert (workspace / "configs" / "models.yaml.bak").read_text(encoding="utf-8") == first
    second = config.read_text(encoding="utf-8")
    assert second == first.replace("game_a-v1.pt", "game_a-v2.pt").replace(
        "version: v1\n    classes:\n      0: boss", "version: v2\n    classes:\n      0: boss"
    ), "除了这个模型的路径和版本号,别的一个字都不该变"


def test_explicit_version_and_classes_from_the_command_line(workspace):
    done = _register(
        workspace,
        "--weights",
        "best.pt",
        "--name",
        "ui.v2-beta",
        "--classes",
        "ok button, on ,123",
        "--version",
        "2026-12-21",
    )

    assert done.returncode == 0, done.stdout
    spec = _specs(workspace)["ui.v2-beta"]
    assert spec.version == "2026-12-21"
    assert spec.path == "models_store/ui.v2-beta-2026-12-21.pt"
    assert spec.classes == {0: "ok button", 1: "on", 2: "123"}  # 会被 YAML 误读的名字也原样读回

    again = _register(workspace, "--weights", "best.pt", "--name", "ui.v2-beta", "--classes", "a")
    assert again.returncode == 1
    assert "没法自动加一" in again.stdout and "--version" in again.stdout


def test_an_existing_version_is_never_overwritten_with_different_weights(workspace):
    """版本号是用来区分不同权重的。同一个版本号换了权重:旧权重没了(说好留着方便回退),而且服务
    按「路径 + 版本号」判断模型换没换,重新读取配置之后它用的还是内存里的旧权重。"""
    args = ("--weights", "best.pt", "--name", "game_a", "--classes", "a,b", "--version", "v1")
    assert _register(workspace, *args).returncode == 0
    config = workspace / "configs" / "models.yaml"
    stored = workspace / "models_store" / "game_a-v1.pt"
    before = config.read_text(encoding="utf-8")

    same = _register(workspace, *args)  # 同一份权重再登记一次:什么都没变,不算错
    assert same.returncode == 0, same.stdout
    assert config.read_text(encoding="utf-8") == before

    (workspace / "best.pt").write_bytes(b"weights of another run")
    refused = _register(workspace, *args)

    assert refused.returncode == 1, refused.stdout
    assert "game_a-v1.pt 已经在了,内容和这次要登记的权重不一样" in refused.stdout
    assert "--version" in refused.stdout
    assert stored.read_bytes() == b"weights of the first training run"
    assert config.read_text(encoding="utf-8") == before


def test_automatic_version_skips_a_number_whose_weights_are_already_there(workspace):
    """回退过的情况:配置里是 v1,models_store 里还留着以前登记的 v2。自动取号不能把它盖掉。"""
    args = ("--weights", "best.pt", "--name", "game_a", "--classes", "a")
    assert _register(workspace, *args).returncode == 0
    store = workspace / "models_store"
    (store / "game_a-v2.pt").write_bytes(b"the v2 that was rolled back")
    (workspace / "best.pt").write_bytes(b"weights of the third run")

    done = _register(workspace, *args)

    assert done.returncode == 0, done.stdout
    assert "已更新模型 game_a(版本 v3)" in done.stdout
    assert "v2" in done.stdout and "跳过" in done.stdout
    assert (store / "game_a-v2.pt").read_bytes() == b"the v2 that was rolled back"
    assert (store / "game_a-v3.pt").read_bytes() == b"weights of the third run"
    assert _specs(workspace)["game_a"].version == "v3"


def test_entry_without_a_version_is_updated_starting_from_v1(workspace):
    config = workspace / "configs" / "models.yaml"
    config.write_text("models:\n  game_a:\n    path: hand_written.pt\n", encoding="utf-8")

    done = _register(workspace, "--weights", "best.pt", "--name", "game_a", "--classes", "a")

    assert done.returncode == 0, done.stdout
    assert "已更新模型 game_a(版本 v1)" in done.stdout


@pytest.mark.parametrize("name", ["null", "123", "on", "1.10", "007", "True"])
def test_names_that_yaml_would_read_as_something_else(workspace, name):
    """这些名字合乎命名规则,可 YAML 会把它们当成空值、数字、布尔。以前登记不上,报的是
    「改完之后重新读取,这个模型的条目与预期不一致」。"""
    done = _register(workspace, "--weights", "best.pt", "--name", name, "--classes", "a")

    assert done.returncode == 0, done.stdout
    spec = _specs(workspace)[name]  # 服务读到的名字和登记的一样
    assert (spec.name, spec.path, spec.version) == (name, f"models_store/{name}-v1.pt", "v1")

    again = _register(workspace, "--weights", "best.pt", "--name", name, "--classes", "a,b")
    assert again.returncode == 0, again.stdout
    assert f"已更新模型 {name}(版本 v2)" in again.stdout  # 认得出这是已有的条目:就地更新
    spec = _specs(workspace)[name]
    assert (spec.version, spec.classes) == ("v2", {0: "a", 1: "b"})
    text = (workspace / "configs" / "models.yaml").read_text(encoding="utf-8")
    assert text.count(f"  '{name}':\n") == 1, "条目只应该有一份"


def test_custom_config_and_store_locations(workspace):
    done = _register(
        workspace,
        "--weights",
        "best.pt",
        "--name",
        "m",
        "--classes",
        "a",
        "--models-config",
        "deploy/my_models.yaml",
        "--store",
        "weights/prod",
    )

    assert done.returncode == 0, done.stdout
    specs = load_model_specs(str(workspace / "deploy" / "my_models.yaml"))
    assert set(specs) == {"m"}  # 这个位置没有模板,从空文件起步
    assert specs["m"].path == "weights/prod/m-v1.pt"
    assert (workspace / "weights" / "prod" / "m-v1.pt").is_file()


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (
            ["--weights", "best.pt", "--name", "bad name", "--classes", "a"],
            "模型名 'bad name' 不合适",
        ),
        (["--weights", "best.pt", "--name", "../x", "--classes", "a"], "不合适"),
        (["--weights", "nope.pt", "--name", "m", "--classes", "a"], "找不到权重文件"),
        (["--weights", "best.pt", "--name", "m"], "不知道类别名"),
        (["--weights", "best.pt", "--name", "m", "--classes", "a,,b"], "有空的类别名"),
        (["--weights", "best.pt", "--name", "m", "--data", "nope.yaml"], "找不到数据集配置文件"),
        (
            ["--weights", "best.pt", "--name", "yolov8s-world", "--classes", "a"],
            "现在登记的是另一种模型(kind: yolo_world)",
        ),
        # 版本号会出现在权重文件名里:带斜杠的以前直接崩溃(FileNotFoundError)
        (
            ["--weights", "best.pt", "--name", "m", "--classes", "a", "--version", "2026/01"],
            "版本号 '2026/01' 不合适",
        ),
        (
            ["--weights", "best.pt", "--name", "m", "--classes", "a", "--version", "..\\v1"],
            "不合适",
        ),
        (["--weights", "best.pt", "--name", "m", "--classes", "a", "--version", " "], "不合适"),
    ],
)
def test_refused_registrations_change_nothing(workspace, args, expected):
    done = _register(workspace, *args)

    assert done.returncode == 1
    assert expected in done.stdout
    assert done.stderr == ""
    assert not (workspace / "models_store").exists()
    assert not (workspace / "configs" / "models.yaml").exists()


def test_config_that_cannot_be_edited_safely_is_left_alone(workspace):
    config = workspace / "configs" / "models.yaml"
    for text, expected in (
        ("models: {yolov8n: {path: a.pt}}\n", "写法不是「models:」单独一行"),
        ("models:\n\tyolov8n:\n\t\tpath: a.pt\n", "不是合法的 YAML"),
        ("- a\n- b\n", "结构不认识"),
        ("models:\n  - a\n", "结构不认识"),
    ):
        config.write_text(text, encoding="utf-8")

        done = _register(workspace, "--weights", "best.pt", "--name", "m", "--classes", "a")

        assert done.returncode == 1, text
        assert expected in done.stdout, done.stdout
        assert config.read_text(encoding="utf-8") == text
        assert not (workspace / "models_store").exists()


ENTRY = {"path": "models_store/game_a-v1.pt", "version": "v1", "classes": {0: "boss", 1: "coin"}}


def _update(text: str, name: str = "game_a", entry: dict | None = None):
    return load_tool("register_model").update_models_yaml(text, name, entry or ENTRY)


def test_update_creates_the_models_block_when_it_is_missing():
    for text in ("", "\n", "# 只有注释\n", "other: 1\n", "models:\n", "models:   # 还没有模型\n"):
        result, replaced = _update(text)

        assert replaced is False
        data = yaml.safe_load(result)
        assert data["models"] == {"game_a": ENTRY}, repr(text)
        assert data.get("other") == (1 if "other" in text else None)
        for line in text.splitlines():
            assert line in result.splitlines(), f"原有的行 {line!r} 应该保留"


def test_update_turns_an_empty_inline_models_value_into_a_block():
    """「models: {}」是很常见的空配置写法,要能直接往里登记。"""
    for text, first_line in (
        ("models: {}\n", "models:"),
        ("models: { }\n", "models:"),
        ("models: ~\n", "models:"),
        ("models: null   # 还没有模型\n", "models:  # 还没有模型"),
        ("# 头\nmodels: {}\nother: 1\n", "# 头"),
    ):
        result, replaced = _update(text)

        assert replaced is False
        assert result.splitlines()[0] == first_line
        data = yaml.safe_load(result)
        assert data["models"] == {"game_a": ENTRY}, repr(text)
        assert data.get("other") == (1 if "other" in text else None)


def test_update_replaces_only_the_named_entry_and_keeps_comments_around_it():
    text = (
        "# 文件头注释\n"
        "models:\n"
        "  first:\n"
        "    path: a.pt\n"
        "    version: v1\n"
        "\n"
        "  # game_a 的说明\n"
        "  game_a:   # 行尾注释\n"
        "    path: old.pt\n"
        "    version: v7\n"
        "    classes:\n"
        "      0: x\n"
        "      # 条目内部的注释\n"
        "      1: y\n"
        "\n"
        "  # 下一个模型的说明(与 game_a 同级,属于后面的条目)\n"
        "  game_ab:\n"
        "    path: b.pt\n"
        "other_top_level: keep me\n"
    )

    result, replaced = _update(text)

    assert replaced is True
    assert result == (
        "# 文件头注释\n"
        "models:\n"
        "  first:\n"
        "    path: a.pt\n"
        "    version: v1\n"
        "\n"
        "  # game_a 的说明\n"
        "  game_a:\n"
        "    path: models_store/game_a-v1.pt\n"
        "    version: v1\n"
        "    classes:\n"
        "      0: boss\n"
        "      1: coin\n"
        "\n"
        "  # 下一个模型的说明(与 game_a 同级,属于后面的条目)\n"
        "  game_ab:\n"
        "    path: b.pt\n"
        "other_top_level: keep me\n"
    )


def test_update_appends_inside_the_models_block_before_other_top_level_keys():
    text = "models:\n  first:\n    path: a.pt\n\n\nsettings:\n  x: 1\n"

    result, replaced = _update(text)

    assert replaced is False
    assert result == (
        "models:\n  first:\n    path: a.pt\n"
        "\n"
        "  game_a:\n    path: models_store/game_a-v1.pt\n    version: v1\n"
        "    classes:\n      0: boss\n      1: coin\n"
        "\n\nsettings:\n  x: 1\n"
    )


def test_update_replaces_an_entry_written_on_one_line():
    """手写的配置常把一个模型写成一行:`game_a: {path: ..., version: ...}`。以前认不出这是
    已有的条目,在文件末尾又追加了一份——同一个名字出现两次。"""
    for existing in (
        "  game_a: {path: old.pt, version: v0, classes: {0: x}}   # 手写的\n",
        "  game_a: {path: old.pt,\n           version: v0}\n",
        "  'game_a': {path: old.pt}\n",
        "  game_a: null\n",
    ):
        text = "models:\n  first: {path: a.pt}\n" + existing + "  last:\n    path: z.pt\n"

        result, replaced = _update(text)

        assert replaced is True, existing
        assert result == (
            "models:\n  first: {path: a.pt}\n"
            "  game_a:\n    path: models_store/game_a-v1.pt\n    version: v1\n"
            "    classes:\n      0: boss\n      1: coin\n"
            "  last:\n    path: z.pt\n"
        ), existing


def test_update_refuses_a_file_that_names_a_model_twice():
    text = (
        "models:\n  game_a:\n    path: a.pt\n  other:\n    path: o.pt\n  game_a:\n    path: b.pt\n"
    )
    tool = load_tool("register_model")

    with pytest.raises(tool.RegisterError, match="game_a.*写了两次"):
        tool.update_models_yaml(text, "new_one", ENTRY)


def test_update_appends_before_comments_that_introduce_the_next_section():
    text = "models:\n  first:\n    path: a.pt\n\n# ---- 以下是其他设置 ----\nsettings:\n  x: 1\n"

    result, replaced = _update(text)

    assert replaced is False
    assert result == (
        "models:\n  first:\n    path: a.pt\n"
        "\n"
        "  game_a:\n    path: models_store/game_a-v1.pt\n    version: v1\n"
        "    classes:\n      0: boss\n      1: coin\n"
        "\n# ---- 以下是其他设置 ----\nsettings:\n  x: 1\n"
    )


def test_update_follows_the_indentation_and_quoting_of_the_file():
    four_spaces = "models:\n    first:\n        path: a.pt\n"
    result, _ = _update(four_spaces)
    assert "\n    game_a:\n        path: models_store/game_a-v1.pt\n" in result
    assert "\n            0: boss\n" in result

    quoted = 'models:\n  "game_a":\n    path: old.pt\n  game:\n    path: keep.pt\n'
    result, replaced = _update(quoted)
    assert replaced is True
    assert yaml.safe_load(result)["models"] == {"game_a": ENTRY, "game": {"path": "keep.pt"}}

    prefix = "models:\n  game_a_big:\n    path: keep.pt\n  game:\n    path: keep2.pt\n"
    result, replaced = _update(prefix)
    assert replaced is False  # 名字只是别人的前缀或被别人当前缀,都不算同一个
    assert yaml.safe_load(result)["models"] == {
        "game_a_big": {"path": "keep.pt"},
        "game": {"path": "keep2.pt"},
        "game_a": ENTRY,
    }


def test_update_writes_class_names_so_that_they_read_back_unchanged():
    names = ["on", "null", "123", "a: b", "# x", "金币", "it's", "  空格  ".strip(), "~"]
    entry = {"path": "p.pt", "version": "1.0", "classes": dict(enumerate(names))}

    result, _ = _update("models:\n", "m", entry)

    assert yaml.safe_load(result)["models"]["m"] == entry
    specs_text = yaml.safe_load(result)["models"]["m"]["classes"]
    assert list(specs_text.values()) == names


def test_class_table_must_be_the_one_the_weights_were_trained_with():
    """权重里记着训练时的类别表。个数不同,或者同一批名字换了顺序,说明给错了类别表:
    登记上去的话,服务按索引给检出起名,标签全是错的。只是改了名字(个数相同)不算错。"""
    tool = load_tool("register_model")
    trained = {0: "enemy", 1: "coin"}

    assert tool.class_table_problem(trained, {0: "enemy", 1: "coin"}, "data.yaml") is None
    assert tool.class_table_problem(trained, {0: "怪物", 1: "金币"}, "data.yaml") is None

    count = tool.class_table_problem(trained, {0: "a", 1: "b", 2: "c"}, "--classes")
    assert "这份权重训练时是 2 个类别(0=enemy, 1=coin)" in count
    assert "--classes 给的是 3 个(0=a, 1=b, 2=c)" in count

    order = tool.class_table_problem(trained, {0: "coin", 1: "enemy"}, "data.yaml")
    assert "顺序" in order
    assert "权重:0=enemy, 1=coin" in order and "data.yaml:0=coin, 1=enemy" in order


def test_the_check_is_skipped_when_the_class_table_cannot_be_read_from_the_file(workspace):
    """登记只是拷文件、改配置,部署机上往往没装训练框架;文件也可能不是训练框架存的检查点。
    读不出类别表就不核对,照常登记(本文件其他用例登记的都是这种文件)。有没有装训练框架,
    这里的结果都一样;真的权重、真的拒绝见 tests/smoke/ 的
    test_registration_refuses_a_class_table_the_weights_were_not_trained_with。"""
    import zipfile

    tool = load_tool("register_model")
    with zipfile.ZipFile(workspace / "archive.pt", "w") as archive:
        archive.writestr("readme.txt", "和检查点一样是 zip 文件,但里面不是权重")

    assert tool.classes_in_weights(workspace / "best.pt") is None  # 不是检查点的格式
    assert tool.classes_in_weights(workspace / "archive.pt") is None  # 格式像,但读不出来
    assert tool.classes_in_weights(workspace / "nope.pt") is None  # 文件不存在


def test_next_version():
    tool = load_tool("register_model")
    assert tool.next_version(None) == "v1"
    assert tool.next_version("v1") == "v2"
    assert tool.next_version("v19") == "v20"
    for odd in ("unknown", "1.2", "V1", "v1-beta"):
        with pytest.raises(tool.RegisterError):
            tool.next_version(odd)


def test_notify_failure_is_reported_but_the_registration_stands(workspace):
    """服务没在跑:登记照常完成,退出码 2,并说明下一步怎么办。"""
    done = _register(
        workspace,
        "--weights",
        "best.pt",
        "--name",
        "game_a",
        "--classes",
        "a",
        "--notify",
        "http://127.0.0.1:9",  # 9 号端口(discard)上没有服务
    )

    assert done.returncode == 2, done.stdout
    assert "登记已完成,但通知服务失败" in done.stdout
    assert "curl -X POST http://127.0.0.1:9/v1/models/reload-config" in done.stdout
    assert "game_a" in _specs(workspace)


@pytest.mark.parametrize("body", [b"[1, 2]", b"null", b'{"models": 3}', b"not json at all"])
def test_notify_answer_in_an_unexpected_shape_is_reported_not_crashed(workspace, body):
    """--notify 指到了别的服务(或者中间隔着一层网关):返回的不是预期的格式。以前直接崩溃
    (AttributeError: 'list' object has no attribute 'get')。"""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        done = _register(
            *(workspace, "--weights", "best.pt", "--name", "game_a", "--classes", "a"),
            *("--notify", f"http://127.0.0.1:{server.server_port}"),
        )
    finally:
        server.shutdown()
        server.server_close()

    assert done.returncode == 2, done.stdout + done.stderr
    assert "Traceback" not in done.stdout + done.stderr
    assert "登记已完成" in done.stdout
    assert "game_a" in _specs(workspace)
