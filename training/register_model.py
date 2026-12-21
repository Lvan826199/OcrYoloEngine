"""把训练好的权重登记到服务里:拷权重、改 configs/models.yaml、(可选)通知运行中的服务。

手工做这一步要拷文件、手抄类别列表,类别索引抄错是最常见的问题(服务返回的标签对不上)。
这个脚本:

- 把权重拷到 models_store/<名字>-<版本>.pt(旧版本的文件留着,方便回退);
- 类别直接取自训练用的 data.yaml,不用手抄;权重里记着训练时的类别表,给的对不上
  (个数不同、顺序不同)就拒绝登记——没装训练框架的机器读不了权重,这一步核对跳过;
- 只改 models.yaml 里这一个模型的条目,其他条目和注释原样保留;改之前先备份(.bak),
  改完重新读一遍核对,核对不过就不落盘;
- 加 --notify 时通知运行中的服务重新读取配置,新模型不用重启就能用。

用法(在仓库根目录运行):
  uv run python training/register_model.py --weights runs/detect/train/weights/best.pt \\
      --name game_a --data dataset/data.yaml
  uv run python training/register_model.py ... --notify http://127.0.0.1:8000

版本号:没登记过的模型从 v1 开始;登记过的在原来的版本号上加一(v1 → v2)。也可以用 --version 指定。
一个版本号对应一份权重:models_store 里已经有这个版本号的文件、内容又不一样时,自动取号会跳过它,
用 --version 指定的会被拒绝——同一个版本号换了权重,服务不会重新加载(它按「路径 + 版本号」判断)。
"""

from __future__ import annotations

import argparse
import filecmp
import importlib.util
import json
import os
import re
import shutil
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from _common import DatasetError, load_data_yaml, make_stdout_safe, yaml_scalar

_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
# 顶格的 models 键:后面什么都没有(块写法),或者是空的行内写法({} / ~ / null)
_MODELS_KEY = re.compile(r"^models\s*:\s*(?P<empty>\{\s*\}|~|null)?\s*(?P<comment>#.*)?$")
_VERSION_PATTERN = re.compile(r"^v(\d+)$")


class RegisterError(Exception):
    """登记不下去(输入有问题,或者配置文件的写法这个脚本改不了)。"""


@dataclass
class Registration:
    name: str
    version: str
    weights_path: Path  # 权重拷到了哪里
    config_path: Path
    replaced: bool  # 是否覆盖了已有的条目
    backup_path: Path | None
    skipped: tuple[str, ...] = ()  # 自动取号时跳过的版本号(models_store 里已有它们的权重)


def render_entry(
    name: str, path: str, version: str, classes: dict[int, str], indent: str = "  "
) -> list[str]:
    """一个模型条目在 models.yaml 里的写法(几行文本)。"""
    lines = [
        f"{indent}{yaml_scalar(name)}:",  # null、123、on 这样的名字要加引号,否则读回来不是文字
        f"{indent * 2}path: {yaml_scalar(path)}",
        f"{indent * 2}version: {yaml_scalar(version)}",
        f"{indent * 2}classes:",
    ]
    lines += [
        f"{indent * 3}{index}: {yaml_scalar(label)}" for index, label in sorted(classes.items())
    ]
    return lines


def _indent_of(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _is_content(line: str) -> bool:
    stripped = line.strip()
    return bool(stripped) and not stripped.startswith("#")


class _RepeatedKey(Exception):
    def __init__(self, key: str, first_line: int, second_line: int) -> None:
        super().__init__(key)
        self.key, self.first_line, self.second_line = key, first_line, second_line


class _StrictLoader(yaml.SafeLoader):
    """与 yaml.safe_load 相同,只是同一张表里同一个键写了两次时报错,而不是悄悄只留后一个。"""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        seen: dict[Any, int] = {}
        for key_node, _value in node.value:
            if not isinstance(key_node, yaml.ScalarNode):
                continue
            if key_node.tag == "tag:yaml.org,2002:merge":
                continue  # `<<: *别的条目` 是合并,不是键
            key = self.construct_object(key_node)
            line = key_node.start_mark.line + 1
            if key in seen:
                raise _RepeatedKey(str(key_node.value), seen[key], line)
            seen[key] = line
        return super().construct_mapping(node, deep=deep)


def _load_yaml(text: str) -> Any:
    loader = _StrictLoader(text)
    try:
        return loader.get_single_data()
    finally:
        loader.dispose()


def _parse_config(text: str) -> dict[str, Any]:
    """解析模型配置的文本,并确认是认识的结构(最外层是映射,models 下面也是映射)。"""
    try:
        data = _load_yaml(text) if text.strip() else None
    except yaml.YAMLError as exc:
        raise RegisterError(f"模型配置文件不是合法的 YAML:{exc}") from exc
    except _RepeatedKey as exc:
        raise RegisterError(
            f"模型配置文件里 {exc.key} 写了两次(第 {exc.first_line} 行和第 {exc.second_line} 行),"
            "服务只会认后一个。先去掉一个(或改名)再登记"
        ) from exc
    if data is None:
        return {}
    if not isinstance(data, dict) or not isinstance(data.get("models") or {}, dict):
        raise RegisterError(
            "模型配置文件的结构不认识:最外层应该有一个 models,下面是「模型名: 配置」"
        )
    return data


def update_models_yaml(text: str, name: str, entry: dict[str, Any]) -> tuple[str, bool]:
    """在 models.yaml 的文本里放进(或替换)一个模型条目,返回(新文本, 是否替换了已有条目)。

    按文本改而不是「读进来再整个写回去」:后者会丢掉文件里的所有注释。改完重新解析核对:
    目标条目与预期一致、其他条目一个都没变;核对不过就抛 RegisterError,不返回半成品。
    换行符沿用原文件的(Windows 上编辑过的文件是 CRLF,改完仍是 CRLF)。
    """
    before = _parse_config(text)
    newline = "\r\n" if "\r\n" in text else "\n"
    lines = text.splitlines()
    top = next((i for i, line in enumerate(lines) if _MODELS_KEY.match(line)), None)
    if top is not None:
        found = _MODELS_KEY.match(lines[top])
        if found is not None and found["empty"]:
            # 「models: {}」这类空的行内写法:换成块写法,下面才放得进条目
            lines[top] = "models:" + (f"  {found['comment']}" if found["comment"] else "")
    else:
        if "models" in before:
            raise RegisterError(
                "模型配置文件里 models 的写法不是「models:」单独一行,这个脚本改不了"
            )
        if lines and lines[-1].strip():
            lines.append("")
        lines.append("models:")
        top = len(lines) - 1

    # models 这一块的范围:到下一个顶格写的内容行为止
    block_end = next(
        (
            i
            for i in range(top + 1, len(lines))
            if _is_content(lines[i]) and _indent_of(lines[i]) == 0
        ),
        len(lines),
    )
    children = [i for i in range(top + 1, block_end) if _is_content(lines[i])]
    indent = _indent_of(lines[children[0]]) if children else 2
    if indent == 0 or any("\t" in lines[i][: _indent_of(lines[i]) + 1] for i in children):
        raise RegisterError("模型配置文件的缩进不认识(要用空格缩进),这个脚本改不了")

    new_lines = render_entry(
        name, entry["path"], entry["version"], entry["classes"], indent=" " * indent
    )
    # 键后面可以什么都没有(块写法),也可以直接跟着值(`名字: {path: ...}` 这样写在一行里)
    key = re.compile(rf"^ {{{indent}}}(['\"]?){re.escape(name)}\1\s*:(\s|$)")
    start = next((i for i in range(top + 1, block_end) if key.match(lines[i])), None)
    replaced = start is not None
    if start is not None:
        # 这个条目到哪一行为止:下一个缩进不比它深的非空行(同级的注释属于后面的条目)
        end = next(
            (
                i
                for i in range(start + 1, block_end)
                if lines[i].strip() and _indent_of(lines[i]) <= indent
            ),
            block_end,
        )
        while end > start + 1 and not lines[end - 1].strip():
            end -= 1  # 条目后面的空行留在原处
        lines[start:end] = new_lines
    else:
        insert_at = block_end
        while insert_at > top + 1 and (
            not lines[insert_at - 1].strip() or lines[insert_at - 1].startswith("#")
        ):
            insert_at -= 1  # 空行、顶格的注释(多半在介绍后面那一节)留在新条目的后面
        addition = new_lines if insert_at == top + 1 else ["", *new_lines]
        lines[insert_at:insert_at] = addition

    result = newline.join(lines) + newline
    try:
        after = _load_yaml(result)
    except yaml.YAMLError as exc:
        raise RegisterError(f"改完之后的配置文件解析不了,没有落盘:{exc}") from exc
    except _RepeatedKey as exc:
        raise RegisterError(
            f"模型配置文件里 {exc.key} 的写法这个脚本认不出来(改完之后它出现了两次),没有落盘"
        ) from exc
    expected = {"path": entry["path"], "version": entry["version"], "classes": entry["classes"]}
    models_before = dict(before.get("models") or {})
    models_after = dict((after or {}).get("models") or {})
    if models_after.get(name) != expected:
        raise RegisterError("改完之后重新读取,这个模型的条目与预期不一致,没有落盘")
    models_before.pop(name, None)
    models_after.pop(name, None)
    others_before = {k: v for k, v in before.items() if k != "models"}
    others_after = {k: v for k, v in (after or {}).items() if k != "models"}
    if models_before != models_after or others_before != others_after:
        raise RegisterError("改完之后重新读取,发现其他条目被动到了,没有落盘")
    return result, replaced


def _read_text(path: Path) -> str:
    """按字节读再解码:不让 Python 在 Windows 上把换行符悄悄换掉。"""
    try:
        return path.read_bytes().decode("utf-8")
    except UnicodeDecodeError as exc:
        raise RegisterError(f"模型配置文件不是 UTF-8 编码:{path}") from exc


def next_version(current: str | None) -> str:
    """没登记过从 v1 开始;登记过的在 v<数字> 上加一。别的写法没法自动加,要求显式给出。"""
    if current is None:
        return "v1"
    match = _VERSION_PATTERN.match(current)
    if match is None:
        raise RegisterError(
            f"这个模型现在的版本号是 {current!r},不是 v1、v2 这样的写法,没法自动加一;"
            "请用 --version 指定"
        )
    return f"v{int(match.group(1)) + 1}"


def _read_classes(data: str | None, classes: str | None) -> dict[int, str]:
    if data:
        try:
            return load_data_yaml(data).names
        except DatasetError as exc:
            raise RegisterError(str(exc)) from exc
    if classes:
        names = [item.strip() for item in classes.split(",")]
        if any(not item for item in names):
            raise RegisterError("--classes 里有空的类别名")
        return dict(enumerate(names))
    raise RegisterError(
        "不知道类别名:请用 --data 指向训练用的 data.yaml(推荐),或者用 --classes 给出"
    )


# 训练框架存的检查点是 zip 文件,开头固定是这四个字节
_CHECKPOINT_MAGIC = b"PK\x03\x04"


def classes_in_weights(weights: Path) -> dict[int, str] | None:
    """权重文件里记着的类别表(训练时 data.yaml 的 names);读不出来返回 None。

    读不出来有三种情况,都不算错:文件不是训练框架存的检查点;这台机器没装训练框架(登记只是
    拷文件、改配置,部署机上往往没装);文件是坏的(服务加载它时会报 MODEL_LOAD_FAILED 并点名路径)。
    """
    try:
        with weights.open("rb") as handle:
            if handle.read(len(_CHECKPOINT_MAGIC)) != _CHECKPOINT_MAGIC:
                return None
    except OSError:
        return None
    if importlib.util.find_spec("ultralytics") is None:
        return None
    from _yolo import ToolError, load_model, model_classes  # 懒加载:只在真要读权重时才加载

    try:
        return model_classes(load_model(weights.resolve()))
    except ToolError:
        return None


def _class_list(classes: dict[int, str]) -> str:
    return ", ".join(f"{index}={classes[index]}" for index in sorted(classes))


def class_table_problem(stored: dict[int, str], classes: dict[int, str], source: str) -> str | None:
    """要登记的类别表与权重训练时的对不上时,返回原因;对得上返回 None。

    服务按类别索引给检出起名,所以个数、顺序必须和训练时一致。只是改了名字(个数相同、
    名字不同)不算错——索引才是对应关系。source 是类别表的来源(data.yaml 或 --classes)。
    """
    if len(stored) != len(classes):
        return (
            f"这份权重训练时是 {len(stored)} 个类别({_class_list(stored)}),"
            f"{source} 给的是 {len(classes)} 个({_class_list(classes)}),对不上。"
            "请换成训练这份权重时用的类别表。"
        )
    if set(stored.values()) == set(classes.values()) and stored != classes:
        return (
            f"类别的顺序和这份权重训练时的不一样(权重:{_class_list(stored)};"
            f"{source}:{_class_list(classes)})。服务按类别索引给检出起名,顺序不同标签就全错了。"
        )
    return None


def register_model(
    weights: Path,
    name: str,
    classes: dict[int, str],
    *,
    version: str | None = None,
    config_path: Path = Path("configs/models.yaml"),
    store: Path = Path("models_store"),
) -> Registration:
    if not _NAME_PATTERN.match(name):
        raise RegisterError(
            f"模型名 {name!r} 不合适:只用字母、数字、下划线、短横线和点,且以字母或数字开头"
            "(它会出现在请求的 model 字段和接口路径里)"
        )
    if version is not None and not _NAME_PATTERN.match(version):
        raise RegisterError(
            f"版本号 {version!r} 不合适:只用字母、数字、下划线、短横线和点,且以字母或数字开头"
            "(它会出现在权重文件名里)"
        )
    if not weights.is_file():
        raise RegisterError(f"找不到权重文件:{weights}")
    if not classes:
        raise RegisterError("类别列表是空的")

    example = config_path.with_name(config_path.name + ".example")
    if config_path.is_file():
        text = _read_text(config_path)
        source_for_backup: Path | None = config_path
    elif example.is_file():
        # 还没有自己的配置文件:服务此前读的是模板,从模板起步才不会把模板里的模型弄丢
        text = _read_text(example)
        source_for_backup = None
    else:
        text = ""
        source_for_backup = None

    existing = (_parse_config(text).get("models") or {}).get(name)
    existing_version: str | None = None
    if isinstance(existing, dict) and existing.get("version") is not None:
        existing_version = str(existing["version"])
    if isinstance(existing, dict) and existing.get("kind", "yolo") != "yolo":
        raise RegisterError(
            f"{name} 现在登记的是另一种模型(kind: {existing.get('kind')}),换一个名字登记"
        )

    def stored_as(candidate: str) -> Path:
        return store / f"{name}-{candidate}{weights.suffix or '.pt'}"

    def taken(candidate: str) -> bool:
        """这个版本号的权重文件已经在了,而且是另一份权重。"""
        there = stored_as(candidate)
        return there.is_file() and not filecmp.cmp(there, weights, shallow=False)

    skipped: list[str] = []
    if version is not None:
        final_version = version
        if taken(final_version):
            raise RegisterError(
                f"{stored_as(final_version)} 已经在了,内容和这次要登记的权重不一样。"
                "一个版本号对应一份权重:同一个版本号换了权重,旧的那份就没了,服务也不会重新加载"
                "(它按「路径 + 版本号」判断模型换没换)。换一个版本号(--version),"
                "或者不写 --version 自动取下一个"
            )
    else:
        final_version = next_version(existing_version)
        while taken(final_version):  # 回退过的话,后面的版本号可能还留着权重:不盖掉它
            skipped.append(final_version)
            final_version = next_version(final_version)

    target = stored_as(final_version)
    entry = {"path": target.as_posix(), "version": final_version, "classes": classes}
    new_text, replaced = update_models_yaml(text, name, entry)  # 先确认配置改得了,再动文件

    store.mkdir(parents=True, exist_ok=True)
    if target.resolve() != weights.resolve():
        shutil.copyfile(weights, target)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    backup: Path | None = None
    if source_for_backup is not None:
        backup = config_path.with_name(config_path.name + ".bak")
        shutil.copyfile(source_for_backup, backup)
    temp = config_path.with_name(config_path.name + ".tmp")
    temp.write_bytes(new_text.encode("utf-8"))
    os.replace(temp, config_path)
    return Registration(
        name=name,
        version=final_version,
        weights_path=target,
        config_path=config_path,
        replaced=replaced,
        backup_path=backup,
        skipped=tuple(skipped),
    )


def notify_service(
    base_url: str, api_key: str | None = None, timeout: float = 30.0
) -> dict[str, Any]:
    """让运行中的服务重新读取模型配置。失败时抛 RegisterError(带原因)。"""
    url = base_url.rstrip("/") + "/v1/models/reload-config"
    request = urllib.request.Request(url, data=b"", method="POST")
    if api_key:
        request.add_header("X-API-Key", api_key)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise RegisterError(f"服务返回 {exc.code}:{detail}") from exc
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise RegisterError(f"连不上服务({url}):{exc}") from exc
    if not isinstance(body, dict) or not isinstance(body.get("models"), list):
        # 地址指到了别的服务,或者中间隔着一层会改写返回内容的网关
        raise RegisterError(f"{url} 返回的不是本服务的格式(应该有一个 models 列表)")
    return body


def announce(
    done: Registration, classes: dict[int, str], notify: str | None, api_key: str | None
) -> int:
    """打印登记结果;给了服务地址就让它重新读取配置,并确认新模型在服务那边生效了。

    返回退出码:0 = 都成了;2 = 登记成了,但服务那边没有生效(连不上,或者它读的不是这份配置)。
    """
    action = "已更新" if done.replaced else "已登记"
    print(f"{action}模型 {done.name}(版本 {done.version})")
    print(f"  权重:{done.weights_path}")
    print(
        f"  配置:{done.config_path}"
        + (f"(原文件备份在 {done.backup_path})" if done.backup_path else "")
    )
    print("  类别:" + ", ".join(f"{index}={label}" for index, label in sorted(classes.items())))
    if done.skipped:
        print(
            f"  版本号跳过了 {'、'.join(done.skipped)}:{done.weights_path.parent} 里已经有"
            "这些版本的权重(另一份),没有动它们"
        )

    if not notify:
        print("\n服务正在运行的话,让它重新读取配置(不用重启):")
        print("  curl -X POST http://127.0.0.1:8000/v1/models/reload-config")
        print(f'调用时在请求里写 "model": "{done.name}"')
        return 0

    reload_url = notify.rstrip("/") + "/v1/models/reload-config"
    try:
        result = notify_service(notify, api_key)
    except RegisterError as exc:
        print(f"\n登记已完成,但通知服务失败:{exc}")
        print("服务下次启动时会读到新配置;它已经在运行的话,让它重新读取:")
        print(f"  curl -X POST {reload_url}")
        return 2
    served = {
        model.get("name"): model.get("version")
        for model in result.get("models", [])
        if isinstance(model, dict)
    }
    if served.get(done.name) != done.version:
        print(f"\n登记已完成,服务也重新读取了配置,但它那边没有 {done.name}(版本 {done.version})。")
        print(
            "多半是服务读的不是这一份配置文件:服务读的是它启动目录下的 configs/models.yaml,"
            "或环境变量 OYE_MODELS_CONFIG_PATH 指向的文件。"
        )
        return 2
    print(f"\n服务已重新读取配置,{done.name}(版本 {done.version})现在就能用。")
    print(f'调用时在请求里写 "model": "{done.name}"')
    return 0


def main(argv: list[str] | None = None) -> int:
    make_stdout_safe()
    parser = argparse.ArgumentParser(description="把训练好的权重登记到服务里")
    parser.add_argument("--weights", required=True, help="训练得到的权重文件(如 best.pt)")
    parser.add_argument("--name", required=True, help="模型名(请求里的 model 字段用它)")
    parser.add_argument("--data", help="训练用的 data.yaml:类别列表从这里取(推荐)")
    parser.add_argument("--classes", help="类别名,逗号分隔,顺序就是类别索引(不给 --data 时用)")
    parser.add_argument("--version", help="版本号;默认 v1,已登记过的自动加一")
    parser.add_argument("--models-config", default="configs/models.yaml", help="模型配置文件")
    parser.add_argument("--store", default="models_store", help="权重存放目录")
    parser.add_argument(
        "--notify", help="运行中的服务地址(如 http://127.0.0.1:8000),登记后让它重新读取配置"
    )
    parser.add_argument(
        "--api-key", default=os.environ.get("OYE_API_KEY"), help="服务开了密钥验证时用"
    )
    args = parser.parse_args(argv)

    try:
        classes = _read_classes(args.data, args.classes)
        stored = classes_in_weights(Path(args.weights))
        if stored is not None:
            source = "data.yaml" if args.data else "--classes"
            problem = class_table_problem(stored, classes, source)
            if problem:
                raise RegisterError(problem)
        done = register_model(
            Path(args.weights),
            args.name,
            classes,
            version=args.version,
            config_path=Path(args.models_config),
            store=Path(args.store),
        )
    except RegisterError as exc:
        print(f"错误:{exc}")
        return 1

    return announce(done, classes, args.notify, args.api_key)


if __name__ == "__main__":
    sys.exit(main())
