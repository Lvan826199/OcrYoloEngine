import threading
import time

import pytest

from ocr_yolo_engine.errors import EngineError, ErrorCode
from ocr_yolo_engine.models.registry import ModelRegistry, ModelSpec


def _specs():
    return {
        "a": ModelSpec(name="a", path="a.pt", version="v1", classes={0: "cat"}),
        "b": ModelSpec(name="b", path="b.pt", version="v1", classes={0: "dog"}),
        "c": ModelSpec(name="c", path="c.pt", version="v1", classes={}),
    }


def test_get_lazy_loads_and_caches():
    calls = []
    reg = ModelRegistry(
        _specs(), loader_fn=lambda s: calls.append(s.name) or f"obj-{s.name}", cache_size=3
    )
    assert reg.get("a") == "obj-a"
    assert reg.get("a") == "obj-a"
    assert calls == ["a"]


def test_get_unknown_raises():
    reg = ModelRegistry(_specs(), loader_fn=lambda s: object(), cache_size=3)
    with pytest.raises(EngineError) as ei:
        reg.get("zzz")
    assert ei.value.code is ErrorCode.MODEL_NOT_FOUND


def test_lru_eviction():
    loaded = []
    reg = ModelRegistry(_specs(), loader_fn=lambda s: loaded.append(s.name) or s.name, cache_size=2)
    reg.get("a")
    reg.get("b")
    reg.get("a")
    reg.get("c")
    assert "b" not in reg.loaded_names()
    assert set(reg.loaded_names()) == {"a", "c"}


def test_unload_and_reload():
    loaded = []
    reg = ModelRegistry(_specs(), loader_fn=lambda s: loaded.append(s.name) or s.name, cache_size=3)
    reg.get("a")
    reg.unload("a")
    assert "a" not in reg.loaded_names()
    reg.get("a")
    assert loaded == ["a", "a"]


def test_slow_load_does_not_block_cached_get():
    """加载模型(可能数秒)不得持全局锁:并发取已缓存模型必须立即返回。"""

    def loader(s):
        if s.name == "a":
            time.sleep(0.3)  # 模拟慢加载
        return f"obj-{s.name}"

    reg = ModelRegistry(_specs(), loader_fn=loader, cache_size=3)
    reg.get("b")  # 预热 b(瞬时)

    slow_started = threading.Event()

    def load_slow():
        slow_started.set()
        reg.get("a")

    t = threading.Thread(target=load_slow)
    t.start()
    slow_started.wait()
    time.sleep(0.05)  # 确保慢加载已进入 loader
    begin = time.perf_counter()
    assert reg.get("b") == "obj-b"
    elapsed = time.perf_counter() - begin
    t.join()
    assert elapsed < 0.15, f"取缓存模型被慢加载阻塞了 {elapsed:.3f}s"


def test_concurrent_get_same_model_loads_once():
    """并发取同一未加载模型:loader 只执行一次(per-name 锁 + 双重检查)。"""
    calls = []
    lock = threading.Lock()

    def loader(s):
        with lock:
            calls.append(s.name)
        time.sleep(0.1)
        return f"obj-{s.name}"

    reg = ModelRegistry(_specs(), loader_fn=loader, cache_size=3)
    results = []
    threads = [threading.Thread(target=lambda: results.append(reg.get("a"))) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results == ["obj-a"] * 4
    assert calls == ["a"]


def test_spec_version_lookup():
    reg = ModelRegistry(_specs(), loader_fn=lambda s: s.name, cache_size=3)
    assert reg.spec("a").version == "v1"
    assert reg.list_models() == ["a", "b", "c"]


# ---------------------------------------------------------------------------
# 重新读取模型配置(服务不重启就换上新登记的模型)
# ---------------------------------------------------------------------------


def _loader_that_records(loaded: list[str]):
    def loader(spec: ModelSpec) -> str:
        loaded.append(f"{spec.name}@{spec.version}")
        return f"obj-{spec.name}@{spec.version}"

    return loader


def test_replace_specs_reports_what_changed_and_drops_only_those_instances():
    loaded: list[str] = []
    reg = ModelRegistry(_specs(), loader_fn=_loader_that_records(loaded), cache_size=3)
    for name in ("a", "b", "c"):
        reg.get(name)

    changes = reg.replace_specs(
        {
            "a": ModelSpec(name="a", path="a.pt", version="v1", classes={0: "cat"}),  # 没变
            "b": ModelSpec(name="b", path="b-v2.pt", version="v2", classes={0: "dog"}),  # 变了
            "d": ModelSpec(name="d", path="d.pt", version="v1"),  # 新增;c 被删掉
        }
    )

    assert (changes.added, changes.changed, changes.removed) == (["d"], ["b"], ["c"])
    assert reg.list_models() == ["a", "b", "d"]
    assert reg.loaded_names() == ["a"], "没变的模型保持加载状态,变了的和删掉的丢弃实例"
    assert reg.get("a") == "obj-a@v1"
    assert reg.get("b") == "obj-b@v2"
    assert loaded == ["a@v1", "b@v1", "c@v1", "b@v2"]  # a 没有重新加载
    with pytest.raises(EngineError) as ei:
        reg.get("c")
    assert ei.value.code is ErrorCode.MODEL_NOT_FOUND


def test_replace_specs_with_identical_specs_changes_nothing():
    loaded: list[str] = []
    reg = ModelRegistry(_specs(), loader_fn=_loader_that_records(loaded), cache_size=3)
    reg.get("a")

    changes = reg.replace_specs(_specs())  # 内容相同的另一批对象

    assert (changes.added, changes.changed, changes.removed) == ([], [], [])
    assert not changes
    assert reg.loaded_names() == ["a"]


@pytest.mark.parametrize(
    "new_spec",
    [
        ModelSpec(name="a", path="other.pt", version="v1", classes={0: "cat"}),
        ModelSpec(name="a", path="a.pt", version="v2", classes={0: "cat"}),
        ModelSpec(name="a", path="a.pt", version="v1", classes={0: "cat", 1: "dog"}),
        ModelSpec(name="a", path="a.pt", version="v1", classes={0: "cat"}, kind="yolo_world"),
        ModelSpec(name="a", path="a.pt", version="v1", classes={0: "cat"}, default_classes=["x"]),
    ],
    ids=["路径", "版本", "类别", "种类", "默认提示词"],
)
def test_any_difference_in_a_spec_counts_as_changed(new_spec):
    reg = ModelRegistry(_specs(), loader_fn=lambda s: object(), cache_size=3)
    reg.get("a")

    changes = reg.replace_specs({**_specs(), "a": new_spec})

    assert changes.changed == ["a"]
    assert reg.loaded_names() == []


def test_resolve_returns_the_instance_together_with_the_spec_it_was_loaded_from():
    reg = ModelRegistry(_specs(), loader_fn=lambda s: f"obj-{s.name}@{s.version}", cache_size=3)

    obj, spec = reg.resolve("a")

    assert obj == "obj-a@v1"
    assert spec == _specs()["a"]
    again, same_spec = reg.resolve("a")
    assert again is obj and same_spec is spec


def test_model_being_loaded_while_the_config_changes_is_used_once_but_not_kept():
    """一个请求正在加载旧版本的权重,这时配置换成了新版本:
    这个请求拿到的是旧实例配旧规格(两者配套,结果不会张冠李戴),但旧实例不留在注册表里——
    否则之后的请求会一直用到已经被换掉的权重。
    """
    entered, release = threading.Event(), threading.Event()
    loaded: list[str] = []

    def loader(spec: ModelSpec) -> str:
        loaded.append(spec.version)
        if spec.version == "v1":
            entered.set()
            assert release.wait(10)
        return f"obj-{spec.version}"

    reg = ModelRegistry(_specs(), loader_fn=loader, cache_size=3)
    in_flight: list[tuple[str, ModelSpec]] = []
    thread = threading.Thread(target=lambda: in_flight.append(reg.resolve("a")))
    thread.start()
    assert entered.wait(10)

    new_spec = ModelSpec(name="a", path="a-v2.pt", version="v2", classes={0: "cat", 1: "dog"})
    reg.replace_specs({**_specs(), "a": new_spec})
    release.set()
    thread.join(10)

    obj, spec = in_flight[0]
    assert (obj, spec.version, spec.classes) == ("obj-v1", "v1", {0: "cat"})
    assert reg.loaded_names() == [], "旧版本的实例不该被留下"
    assert reg.resolve("a") == ("obj-v2", new_spec)
    assert loaded == ["v1", "v2"]


def test_model_removed_while_loading_is_not_kept_either():
    entered, release = threading.Event(), threading.Event()

    def loader(spec: ModelSpec) -> str:
        entered.set()
        assert release.wait(10)
        return "obj"

    reg = ModelRegistry(_specs(), loader_fn=loader, cache_size=3)
    results: list[object] = []
    thread = threading.Thread(target=lambda: results.append(reg.get("a")))
    thread.start()
    assert entered.wait(10)

    reg.replace_specs({})
    release.set()
    thread.join(10)

    assert results == ["obj"]  # 已经开始的请求照常完成
    assert reg.loaded_names() == [] and reg.list_models() == []


def test_reload_while_a_load_is_in_flight_still_reads_the_weights_again():
    """权重文件原地换成了新的,随后调 reload;此刻恰好有一个请求正在加载(读到的是旧文件)。
    reload 必须重新读文件,而不是等那次加载完、把它读到的旧权重当成结果。
    """
    entered, release = threading.Event(), threading.Event()
    loads: list[int] = []

    def loader(spec: ModelSpec) -> str:
        loads.append(len(loads) + 1)
        if loads[-1] == 1:  # 第一次加载:读的是「旧文件」,停在半路
            entered.set()
            assert release.wait(10)
            return "old weights"
        return "new weights"

    reg = ModelRegistry(_specs(), loader_fn=loader, cache_size=3)
    first = threading.Thread(target=lambda: reg.get("a"))
    first.start()
    assert entered.wait(10)

    reloaded: list[object] = []
    second = threading.Thread(target=lambda: reloaded.append(reg.reload("a")))
    second.start()
    time.sleep(0.1)  # 让 reload 先执行到「等前一次加载结束」
    release.set()
    first.join(10)
    second.join(10)

    assert reloaded == ["new weights"]
    assert reg.get("a") == "new weights"
    assert loads == [1, 2]


def test_list_specs_is_one_snapshot_of_every_registered_model():
    """列模型用的快照:名字与版本出自同一时刻。随后配置换了,已经拿到的这份不受影响。"""
    reg = ModelRegistry(_specs(), loader_fn=lambda s: object(), cache_size=3)

    snapshot = reg.list_specs()
    reg.replace_specs({"z": ModelSpec(name="z", path="z.pt", version="v9")})

    assert [(s.name, s.version) for s in snapshot] == [("a", "v1"), ("b", "v1"), ("c", "v1")]
    assert [(s.name, s.version) for s in reg.list_specs()] == [("z", "v9")]
