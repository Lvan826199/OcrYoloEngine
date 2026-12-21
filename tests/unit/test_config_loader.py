import pytest

from ocr_yolo_engine.config_loader import load_model_specs, load_template_specs


def test_load_model_specs_reads_kind_and_default_classes(tmp_path):
    p = tmp_path / "models.yaml"
    p.write_text(
        "models:\n"
        "  world:\n"
        "    path: yolov8s-worldv2.pt\n"
        "    version: v2\n"
        "    kind: yolo_world\n"
        "    default_classes: [person, health bar, coin]\n",
        encoding="utf-8",
    )
    specs = load_model_specs(str(p))
    assert specs["world"].kind == "yolo_world"
    assert specs["world"].default_classes == ["person", "health bar", "coin"]


def test_load_model_specs_defaults_kind_to_yolo(tmp_path):
    """旧配置(无 kind/default_classes)零改动兼容。"""
    p = tmp_path / "models.yaml"
    p.write_text("models:\n  old:\n    path: old.pt\n    version: v1\n", encoding="utf-8")
    specs = load_model_specs(str(p))
    assert specs["old"].kind == "yolo"
    assert specs["old"].default_classes == []


def test_load_model_specs_rejects_unknown_kind(tmp_path):
    p = tmp_path / "models.yaml"
    p.write_text(
        "models:\n  bad:\n    path: bad.pt\n    version: v1\n    kind: onnx\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="kind"):
        load_model_specs(str(p))


def test_load_model_specs(tmp_path):
    p = tmp_path / "models.yaml"
    p.write_text(
        "models:\n"
        "  game_a:\n"
        "    path: models_store/game_a.pt\n"
        "    version: v1\n"
        "    classes:\n"
        "      0: boss\n"
        "      1: coin\n",
        encoding="utf-8",
    )
    specs = load_model_specs(str(p))
    assert specs["game_a"].path == "models_store/game_a.pt"
    assert specs["game_a"].version == "v1"
    assert specs["game_a"].classes == {0: "boss", 1: "coin"}


def test_load_model_specs_missing_file_returns_empty(tmp_path):
    assert load_model_specs(str(tmp_path / "nope.yaml")) == {}


def test_load_model_specs_falls_back_to_example(tmp_path):
    """实际文件不存在但 .example 存在时,回退读取 .example。"""
    example = tmp_path / "models.yaml.example"
    example.write_text(
        "models:\n  demo:\n    path: demo.pt\n    version: v1\n",
        encoding="utf-8",
    )
    # 传入实际文件路径(不存在),应回退到同名 .example
    specs = load_model_specs(str(tmp_path / "models.yaml"))
    assert specs["demo"].path == "demo.pt"


def test_load_model_specs_prefers_real_file_over_example(tmp_path):
    """实际文件存在时优先用实际文件,忽略 .example。"""
    real = tmp_path / "models.yaml"
    real.write_text("models:\n  real:\n    path: real.pt\n    version: v2\n", encoding="utf-8")
    (tmp_path / "models.yaml.example").write_text(
        "models:\n  demo:\n    path: demo.pt\n    version: v1\n", encoding="utf-8"
    )
    specs = load_model_specs(str(real))
    assert "real" in specs
    assert "demo" not in specs


def test_load_template_specs_falls_back_to_example(tmp_path):
    """模板配置同样支持回退到 .example。"""
    example = tmp_path / "templates.yaml.example"
    example.write_text(
        "templates:\n  demo_block:\n    path: patch.png\n    version: v1\n",
        encoding="utf-8",
    )
    specs = load_template_specs(str(tmp_path / "templates.yaml"))
    assert specs["demo_block"].path == "patch.png"


def test_load_template_specs(tmp_path):
    p = tmp_path / "templates.yaml"
    p.write_text(
        "templates:\n"
        "  settings_icon:\n"
        "    path: templates_store/settings.png\n"
        "    version: v1\n"
        "    params:\n"
        "      threshold: 0.85\n",
        encoding="utf-8",
    )
    specs = load_template_specs(str(p))
    assert specs["settings_icon"].path == "templates_store/settings.png"
    assert specs["settings_icon"].params == {"threshold": 0.85}


def test_load_template_specs_normalizes_scales(tmp_path):
    """templates.yaml 的 params.scales:加载期规范化为 float 列表。"""
    p = tmp_path / "templates.yaml"
    p.write_text(
        "templates:\n"
        "  same_res_icon:\n"
        "    path: a.png\n"
        "    params:\n"
        "      threshold: 0.95\n"
        "      scales: [1]\n"
        "  single_number:\n"
        "    path: b.png\n"
        "    params:\n"
        "      scales: 1.0\n"
        "  default_scales:\n"
        "    path: c.png\n",
        encoding="utf-8",
    )
    specs = load_template_specs(str(p))
    assert specs["same_res_icon"].params == {"threshold": 0.95, "scales": [1.0]}
    assert specs["single_number"].params == {"scales": [1.0]}
    assert "scales" not in specs["default_scales"].params


def test_load_template_specs_rejects_bad_scales(tmp_path):
    """scales 写错必须在加载期就报错并点名模板,而不是等到请求时才炸。"""
    import pytest

    p = tmp_path / "templates.yaml"
    p.write_text(
        "templates:\n  broken_icon:\n    path: a.png\n    params:\n      scales: [0, 1.0]\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="broken_icon"):
        load_template_specs(str(p))


# ---------------------------------------------------------------------------
# 写错的模型配置:点名报错(服务启动与「重新读取模型配置」都靠这些信息定位)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("models:\n  a:\n    version: v1\n", "模型 a 缺少 path"),
        ("models:\n  a:\n    path: ''\n", "模型 a 缺少 path"),
        ("models:\n  a:\n    path: 5\n", "模型 a 缺少 path"),
        ("models:\n  a: just-a-string\n", "模型 a 的配置应该是"),
        ("models:\n  a:\n", "模型 a 的配置应该是"),
        ("models:\n  - a\n  - b\n", "models 下面应该是"),
        ("- a\n- b\n", "最外层应该是"),
        ("models:\n  a:\n    path: a.pt\n    classes: [boss, coin]\n", "模型 a 的 classes"),
        ("models:\n  a:\n    path: a.pt\n    classes:\n      x: boss\n", "模型 a 的 classes"),
        (
            "models:\n  a:\n    path: a.pt\n    default_classes: person\n",
            "模型 a 的 default_classes",
        ),
        ("models:\n  a:\n    path: a.pt\n  bad: [\n", "不是合法的 YAML"),
        ("models:\n\ta:\n\t\tpath: a.pt\n", "不是合法的 YAML"),
        # 下面这些以前都被悄悄接受了:名字成了 "None",类别索引 0.7 成了 0、true 成了 1,
        # 没写名字的类别叫 "None"
        ("models:\n  ~:\n    path: a.pt\n", "模型名不能为空"),
        ("models:\n  '':\n    path: a.pt\n", "模型名不能为空"),
        ("models:\n  a:\n    path: a.pt\n    classes:\n      0.7: boss\n", "模型 a 的 classes"),
        ("models:\n  a:\n    path: a.pt\n    classes:\n      true: boss\n", "模型 a 的 classes"),
        ("models:\n  a:\n    path: a.pt\n    classes:\n      -1: boss\n", "模型 a 的 classes"),
        ("models:\n  a:\n    path: a.pt\n    classes:\n      1:\n", "模型 a 的类别 1 没有写名字"),
        ("models:\n  a:\n    path: a.pt\n    classes:\n      1: [x]\n", "模型 a 的类别 1"),
        (
            "models:\n  a:\n    path: a.pt\n    classes:\n      0: x\n      00: y\n",
            "模型 a 的 classes 里类别索引 0 出现了两次",
        ),
        (
            "models:\n  a:\n    path: a.pt\n    default_classes:\n      - person\n      -\n",
            "模型 a 的 default_classes",
        ),
        (
            "models:\n  a:\n    path: a.pt\n    default_classes: [person, [a, b]]\n",
            "模型 a 的 default_classes",
        ),
        ("models:\n  a:\n    path: a.pt\n    version: [1, 2]\n", "模型 a 的 version"),
    ],
)
def test_load_model_specs_names_what_is_wrong(tmp_path, text, expected):
    p = tmp_path / "models.yaml"
    p.write_text(text, encoding="utf-8")

    with pytest.raises(ValueError, match=expected):
        load_model_specs(str(p))


def test_load_model_specs_accepts_an_empty_file_and_an_empty_models_block(tmp_path):
    p = tmp_path / "models.yaml"
    for text in ("", "# 只有注释\n", "models:\n", "models: {}\n", "other: 1\n"):
        p.write_text(text, encoding="utf-8")
        assert load_model_specs(str(p)) == {}, repr(text)


def test_load_model_specs_turns_non_string_model_names_into_strings(tmp_path):
    """YAML 里写成数字的模型名(如 2024)读进来是整数;请求里的 model 是字符串,不转就永远对不上。"""
    p = tmp_path / "models.yaml"
    p.write_text("models:\n  2024:\n    path: a.pt\n    version: 3\n", encoding="utf-8")

    specs = load_model_specs(str(p))

    assert list(specs) == ["2024"]
    assert (specs["2024"].name, specs["2024"].version) == ("2024", "3")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("templates:\n  icon:\n    version: v1\n", "模板 icon 缺少 path"),
        ("templates:\n  icon:\n    path: ''\n", "模板 icon 缺少 path"),
        ("templates:\n  icon: just-a-string\n", "模板 icon 的配置应该是"),
        ("templates:\n  icon:\n", "模板 icon 的配置应该是"),
        ("templates:\n  - a\n  - b\n", "templates 下面应该是"),
        ("- a\n- b\n", "最外层应该是"),
        ("templates:\n  icon:\n    path: a.png\n    params: fast\n", "模板 icon 的 params"),
        (
            "templates:\n  icon:\n    path: a.png\n    params:\n      threshold: 高\n",
            "模板 icon 的 params 非法:threshold 必须是 0 到 1 之间的数",
        ),
        (
            "templates:\n  icon:\n    path: a.png\n    params:\n      threshold: 1.5\n",
            "模板 icon 的 params 非法:threshold 必须是 0 到 1 之间的数",
        ),
        (
            "templates:\n  icon:\n    path: a.png\n    params:\n      treshold: 0.9\n",
            "模板 icon 的 params 非法:不认识的参数 treshold",
        ),
        ("templates:\n  icon:\n    path: a.png\n  bad: [\n", "不是合法的 YAML"),
        ("templates:\n  ~:\n    path: a.png\n", "模板名不能为空"),
        ("templates:\n  icon:\n    path: a.png\n    version: {a: 1}\n", "模板 icon 的 version"),
    ],
)
def test_load_template_specs_names_what_is_wrong(tmp_path, text, expected):
    p = tmp_path / "templates.yaml"
    p.write_text(text, encoding="utf-8")

    with pytest.raises(ValueError, match=expected):
        load_template_specs(str(p))


def test_load_template_specs_accepts_an_empty_file_and_an_empty_templates_block(tmp_path):
    p = tmp_path / "templates.yaml"
    for text in ("", "# 只有注释\n", "templates:\n", "templates: {}\n", "other: 1\n"):
        p.write_text(text, encoding="utf-8")
        assert load_template_specs(str(p)) == {}, repr(text)


def test_config_mistakes_are_one_kind_of_error(tmp_path):
    """两份配置写错时抛的是同一种异常(也是 ValueError):启动命令靠它把「配置有误」
    和别的故障分开,只给一句说明,不给调用栈。"""
    from ocr_yolo_engine.errors import ConfigError

    assert issubclass(ConfigError, ValueError)
    p = tmp_path / "broken.yaml"
    p.write_text("models:\n  a:\n    version: v1\ntemplates:\n  t:\n    version: v1\n")
    with pytest.raises(ConfigError, match="模型 a 缺少 path"):
        load_model_specs(str(p))
    with pytest.raises(ConfigError, match="模板 t 缺少 path"):
        load_template_specs(str(p))


# ---------------------------------------------------------------------------
# 名字、版本号、类别名:写的是什么,读到的就是什么
# ---------------------------------------------------------------------------

# YAML 会把这些认成布尔、空值、数字、日期。它们当名字再平常不过——开关的两个状态叫 on / off,
# 数字模板叫 007,版本号叫 1.10。
_READ_AS_SOMETHING_ELSE = [
    *("on", "off", "yes", "no", "True", "null"),
    *("1.10", "007", "0x10", "1e3", "1_000", "2026-12-21", "12:30"),
]


@pytest.mark.parametrize("name", _READ_AS_SOMETHING_ELSE)
def test_names_are_read_as_written(tmp_path, name):
    """以前 `on:` 登记成了 "True"、`007:` 成了 "7"、`1.10:` 成了 "1.1":请求里按写的名字来找,
    找不到(MODEL_NOT_FOUND / TEMPLATE_NOT_FOUND)。"""
    models = tmp_path / "models.yaml"
    models.write_text(f"models:\n  {name}:\n    path: a.pt\n", encoding="utf-8")
    templates = tmp_path / "templates.yaml"
    templates.write_text(f"templates:\n  {name}:\n    path: a.png\n", encoding="utf-8")

    model_specs, template_specs = load_model_specs(str(models)), load_template_specs(str(templates))

    assert list(model_specs) == [name] and model_specs[name].name == name
    assert list(template_specs) == [name] and template_specs[name].name == name


def test_versions_and_class_names_are_read_as_written(tmp_path):
    models = tmp_path / "models.yaml"
    models.write_text(
        "models:\n"
        "  switch:\n"
        "    path: a.pt\n"
        "    version: 1.10\n"
        "    classes:\n"
        "      0: on\n"
        "      1: off\n"
        "      2: 007\n"
        "      3: null\n"
        "      010: yes\n"  # 以前按八进制读成了类别 8
        "    default_classes: [on, 1.50, no]\n",
        encoding="utf-8",
    )
    templates = tmp_path / "templates.yaml"
    templates.write_text(
        "templates:\n  t:\n    path: a.png\n    version: 2.50\n    params:\n      threshold: 0.9\n",
        encoding="utf-8",
    )

    spec = load_model_specs(str(models))["switch"]
    template = load_template_specs(str(templates))["t"]

    assert spec.version == "1.10"
    assert spec.classes == {0: "on", 1: "off", 2: "007", 3: "null", 10: "yes"}
    assert spec.default_classes == ["on", "1.50", "no"]
    assert template.version == "2.50"
    assert template.params == {"threshold": 0.9}  # 参数仍然按数字读


@pytest.mark.parametrize("version", ["", " ~", " ''"])
def test_a_version_left_empty_counts_as_not_given(tmp_path, version):
    """`version:` 后面什么都没写:以前版本号成了 "None"。"""
    models = tmp_path / "models.yaml"
    models.write_text(f"models:\n  a:\n    path: a.pt\n    version:{version}\n", encoding="utf-8")
    templates = tmp_path / "templates.yaml"
    templates.write_text(
        f"templates:\n  t:\n    path: a.png\n    version:{version}\n", encoding="utf-8"
    )

    assert load_model_specs(str(models))["a"].version == "unknown"
    assert load_template_specs(str(templates))["t"].version == "unknown"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "models:\n  a:\n    path: a.pt\n  b:\n    path: b.pt\n  a:\n    path: c.pt\n",
            "a 写了两次\\(第 2 行和第 6 行\\)",
        ),
        ("models:\n  1:\n    path: a.pt\n  '1':\n    path: b.pt\n", "1 写了两次"),
        ("models:\n  a:\n    path: a.pt\n    path: b.pt\n", "path 写了两次"),
        (
            "models:\n  a:\n    path: a.pt\n    classes:\n      0: x\n      0: y\n",
            "0 写了两次",
        ),
        ("templates:\n  t:\n    path: a.png\n  t:\n    path: b.png\n", "t 写了两次"),
    ],
)
def test_a_name_written_twice_is_an_error(tmp_path, text, expected):
    """同一个名字写了两次(多半是复制一段忘了改名):以前悄悄只认后一个,前一个模型就这样没了。"""
    from ocr_yolo_engine.errors import ConfigError

    p = tmp_path / "config.yaml"
    p.write_text(text, encoding="utf-8")
    load = load_template_specs if text.startswith("templates") else load_model_specs

    with pytest.raises(ConfigError, match=expected):
        load(str(p))


def test_entries_can_still_share_settings_through_yaml_merge(tmp_path):
    """`<<: *别的条目` 是 YAML 的合并写法,不是「写了两次」;自己写的覆盖合并进来的。"""
    p = tmp_path / "models.yaml"
    p.write_text(
        "shared: &shared\n"
        "  version: 1.10\n"
        "  classes: {0: on, 1: off}\n"
        "models:\n"
        "  a:\n"
        "    <<: *shared\n"
        "    path: a.pt\n"
        "  b:\n"
        "    <<: *shared\n"
        "    path: b.pt\n"
        "    version: v4\n",
        encoding="utf-8",
    )

    specs = load_model_specs(str(p))

    assert (specs["a"].version, specs["b"].version) == ("1.10", "v4")
    assert specs["a"].classes == specs["b"].classes == {0: "on", 1: "off"}


def test_a_quoted_tilde_is_a_name(tmp_path):
    """没加引号的 `~` 在 YAML 里是「空」;加了引号,它就是一个波浪号,和别的名字一样。"""
    p = tmp_path / "models.yaml"
    p.write_text(
        "models:\n  '~':\n    path: a.pt\n    version: '~'\n    classes:\n      0: '~'\n",
        encoding="utf-8",
    )

    spec = load_model_specs(str(p))["~"]

    assert (spec.name, spec.version, spec.classes) == ("~", "~", {0: "~"})


def test_a_reference_that_loops_back_to_itself_is_an_error(tmp_path):
    from ocr_yolo_engine.errors import ConfigError

    p = tmp_path / "models.yaml"
    p.write_text(
        "models:\n  a:\n    path: a.pt\n    default_classes: &loop [person, *loop]\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match="绕回自己"):
        load_model_specs(str(p))


def test_nested_references_are_not_expanded_over_and_over(tmp_path):
    """别名套别名(每层把上一层引用两次)套 18 层,展开来是 26 万项。读配置时每个节点只该看一次。

    量的是「读这份文件一共调了多少次函数」,不是耗时(耗时随机器负载变):
    不展开是几千次,展开至少 50 万次。层数特意不取大:就算哪天真展开了,
    也只是多花一秒、几十 MB,不会把跑用例的机器拖死。
    """
    import sys

    from ocr_yolo_engine.errors import ConfigError

    levels = ["l0: &l0 [x, x]"] + [f"l{n}: &l{n} [*l{n - 1}, *l{n - 1}]" for n in range(1, 19)]
    p = tmp_path / "models.yaml"
    p.write_text(
        "\n".join(levels) + "\nmodels:\n  a:\n    path: a.pt\n    default_classes: *l18\n",
        encoding="utf-8",
    )
    calls = 0

    def count(_frame, event, _arg):
        nonlocal calls
        calls += event == "call"

    previous = sys.getprofile()
    sys.setprofile(count)
    try:
        with pytest.raises(ConfigError, match="模型 a 的 default_classes"):  # 提示词里套了列表
            load_model_specs(str(p))
    finally:
        sys.setprofile(previous)

    assert calls < 100_000, f"读一份 23 行的配置调了 {calls} 次函数:别名被展开了"


@pytest.mark.parametrize("tag", ["bool", "int", "float", "timestamp"])
def test_a_value_marked_as_a_type_it_cannot_be_is_text(tmp_path, tag):
    """`!!bool maybe`:明说了是布尔,内容却不是。以前读配置直接崩溃(KeyError / ValueError)。"""
    from ocr_yolo_engine.errors import ConfigError

    models = tmp_path / "models.yaml"
    models.write_text(
        f"models:\n  a:\n    path: a.pt\n    version: !!{tag} maybe\n", encoding="utf-8"
    )
    templates = tmp_path / "templates.yaml"
    templates.write_text(
        f"templates:\n  t:\n    path: a.png\n    params:\n      threshold: !!{tag} maybe\n",
        encoding="utf-8",
    )

    assert load_model_specs(str(models))["a"].version == "maybe"
    with pytest.raises(ConfigError, match="模板 t 的 params 非法"):
        load_template_specs(str(templates))


@pytest.mark.parametrize("text", ["2026-02-30", "2026-13-01", "0x_"])
def test_text_that_only_looks_like_a_date_or_a_number_is_text(tmp_path, text):
    """`2026-02-30` 的样子是日期,却没有这一天;`0x_` 的样子是十六进制数,却没有数字。

    YAML 认了它们的样子,转的时候才发现转不出来——以前读配置就这样崩溃(ValueError)。
    按日期起版本号很常见,这种写法就是一段文字。
    """
    models = tmp_path / "models.yaml"
    models.write_text(
        "models:\n"
        "  a:\n"
        "    path: a.pt\n"
        f"    version: {text}\n"
        f"    classes:\n      0: {text}\n"
        f"    default_classes: [{text}]\n",
        encoding="utf-8",
    )
    templates = tmp_path / "templates.yaml"
    templates.write_text(
        f"templates:\n  t:\n    path: a.png\n    version: {text}\n", encoding="utf-8"
    )

    spec = load_model_specs(str(models))["a"]

    assert (spec.version, spec.classes, spec.default_classes) == (text, {0: text}, [text])
    assert load_template_specs(str(templates))["t"].version == text


def test_a_template_parameter_that_only_looks_like_a_number_is_named(tmp_path):
    from ocr_yolo_engine.errors import ConfigError

    p = tmp_path / "templates.yaml"
    p.write_text(
        "templates:\n  t:\n    path: a.png\n    params:\n      threshold: 0x_\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match="模板 t 的 params 非法"):
        load_template_specs(str(p))
