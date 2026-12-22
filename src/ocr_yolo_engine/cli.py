"""CLI:serve 启动服务;infer 本地单图推理。重依赖懒加载。"""

from __future__ import annotations

import argparse
import os
import sys
from typing import TYPE_CHECKING, cast

from ocr_yolo_engine.console import library_output_to_stderr, make_stdout_safe, print_json
from ocr_yolo_engine.errors import ConfigError

if TYPE_CHECKING:
    from ocr_yolo_engine.schemas import RecognizeRequest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ocr-yolo", description="OcrYoloEngine 视觉识别服务")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="启动 HTTP 服务")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=8000)

    infer = sub.add_parser("infer", help="本地单图推理")
    infer.add_argument("image", help="本地图片路径")
    infer.add_argument("--methods", default="ocr", help="逗号分隔:ocr,yolo,yolo_world,template")
    infer.add_argument("--model", default=None, help="模型名(用 yolo / yolo_world 时必填)")
    infer.add_argument("--templates", default=None, help="逗号分隔模板名(用 template 时必填)")
    infer.add_argument(
        "--classes",
        default=None,
        help="逗号分隔的文字提示词(仅 yolo_world 用;不给则用模型登记的默认提示词)",
    )
    infer.add_argument("--conf", type=_conf, default=None, help="置信度门槛,0 到 1 之间")
    infer.add_argument(
        "--roi",
        type=_roi,
        default=None,
        metavar="x,y,w,h",
        help="只识别这一块(左上角坐标 + 宽高,像素);返回的坐标仍是整张图上的坐标",
    )

    mcp = sub.add_parser("mcp", help="以 MCP stdio 服务运行(供 AI Agent 调用)")
    mcp.add_argument(
        "--allow-root",
        action="append",
        default=[],
        dest="allow_root",
        help="允许 image_path 读取的目录白名单,可重复;不配置则拒绝一切路径(只能传 base64)",
    )
    return parser


class _UsageError(Exception):
    """命令行参数之间对不上(如用了 yolo 却没给 --model):说一句话、退出码 2,不给调用栈。"""


def _roi(text: str) -> tuple[int, int, int, int]:
    """--roi 的值。写错由 argparse 按用法错误处理(退出码 2)。"""
    problem = "--roi 要写成 x,y,w,h 四个整数(左上角坐标 + 宽高,宽高大于 0),如 100,200,300,150"
    try:
        x, y, w, h = (int(part) for part in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(problem) from None
    if x < 0 or y < 0 or w <= 0 or h <= 0:
        raise argparse.ArgumentTypeError(problem)
    return x, y, w, h


def _conf(text: str) -> float:
    """--conf 的值。"""
    problem = "--conf 要是 0 到 1 之间的数,如 0.5"
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(problem) from None
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(problem)
    return value


def _names(text: str | None) -> list[str] | None:
    """逗号分隔的名字列表;没给就是 None。"""
    if text is None:
        return None
    return [part.strip() for part in text.split(",") if part.strip()]


def build_infer_request(args: argparse.Namespace) -> RecognizeRequest:
    """把 `ocr-yolo infer` 的参数拼成一次识别请求;参数之间对不上时抛 _UsageError。"""
    from typing import get_args

    from pydantic import ValidationError

    from ocr_yolo_engine.schemas import ROI, ImageInput, Method, RecognizeRequest

    methods = _names(args.methods) or []
    known = get_args(Method)
    if not methods:
        raise _UsageError(f"--methods 不能为空(可用:{', '.join(known)})")
    for method in methods:
        if method not in known:
            raise _UsageError(
                f"--methods 里的 {method} 不是可用的识别方式(可用:{', '.join(known)})"
            )
    roi = None
    if args.roi is not None:
        x, y, w, h = args.roi
        roi = ROI(x=x, y=y, w=w, h=h)
    try:
        return RecognizeRequest(
            image=ImageInput(path=os.path.realpath(args.image)),
            methods=cast("list[Method]", methods),  # 上面逐个核对过
            model=args.model,
            templates=_names(args.templates),
            classes=_names(args.classes),
            conf_threshold=args.conf,
            roi=roi,
        )
    except ValidationError as exc:
        problems = []
        for error in exc.errors():
            where = ".".join(str(part) for part in error["loc"])
            what = str(error["msg"]).removeprefix("Value error, ")
            problems.append(f"{where}: {what}" if where else what)
        raise _UsageError(";".join(problems)) from None


def _find_free_port(host: str, start: int, max_tries: int = 10) -> int | None:
    """从 start 开始找一个没被占用的端口,最多尝试 max_tries 个;都被占返回 None。"""
    import socket

    for offset in range(max_tries):
        port = start + offset
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host if host != "0.0.0.0" else "127.0.0.1", port))
                return port
            except OSError:
                continue
    return None


def _cap_decoder(command: str) -> None:
    """在加载 OpenCV 之前,把它的解码像素上限设成与服务的分辨率上限一致。"""
    from ocr_yolo_engine.runtime import OPENCV_PIXEL_LIMIT_ENV, cap_opencv_decode_pixels
    from ocr_yolo_engine.settings import Settings

    if not cap_opencv_decode_pixels(Settings().max_image_pixels) and (
        OPENCV_PIXEL_LIMIT_ENV not in os.environ
    ):  # pragma: no cover - 只在别的代码抢先加载了 OpenCV 时出现
        print(
            f"提示:{command} 启动时 OpenCV 已经加载,它自己的解码像素上限未能设置。"
            "默认配置不受影响;放开了其他图片格式(OYE_ALLOW_UNCHECKED_IMAGE_FORMATS)的,"
            f"请在启动前设置环境变量 {OPENCV_PIXEL_LIMIT_ENV}",
            file=sys.stderr,
        )


def _say(line: str) -> None:
    """启动过程中的提示。立即送出:输出接到文件、容器日志时是整块缓冲的,预加载又可能要
    几十秒——不这样做的话,「正在预加载」这句要等加载完、服务写出别的内容时才一起出现。"""
    print(line, flush=True)


def _cmd_serve(args: argparse.Namespace) -> int:
    _cap_decoder("serve")  # 必须先于下面这些会加载 OpenCV 的导入

    import uvicorn  # 懒加载

    from ocr_yolo_engine.preload import PreloadError, preload
    from ocr_yolo_engine.service.app import create_app

    app = create_app()  # 先装配:配置写错在这里就停下,不先打印「打开浏览器」的提示
    ctx = app.state.ctx
    try:
        # 在打开端口之前做:加载期间端口不通,探活的一方自然等着;加载不了就不启动。
        preload(ctx, _say)
    except PreloadError as exc:
        ctx.close()
        print(f"预加载失败,无法启动:{exc}", file=sys.stderr)
        return 2
    except BaseException:
        ctx.close()  # 被 Ctrl+C 打断等:不留下已经拉起的工作进程
        raise
    port = _find_free_port(args.host, args.port)
    if port is None:
        ctx.close()
        print(f"端口 {args.port} 起的 10 个端口都被占用，请用 --port 指定其他端口", file=sys.stderr)
        return 1
    if port != args.port:
        _say(f"端口 {args.port} 已被占用，自动切换到 {port}")
    browse_host = "localhost" if args.host == "0.0.0.0" else args.host
    _say(f"浏览器打开 http://{browse_host}:{port}/docs 查看接口文档")
    uvicorn.run(app, host=args.host, port=port)
    return 0


def _cmd_infer(args: argparse.Namespace) -> int:
    import json

    from ocr_yolo_engine.errors import EngineError
    from ocr_yolo_engine.observability.logging import bind_caller, bind_request_id, new_request_id
    from ocr_yolo_engine.pipeline_runner import run_recognition
    from ocr_yolo_engine.service.deps import build_context
    from ocr_yolo_engine.settings import Settings

    bind_request_id(new_request_id())
    bind_caller("cli")

    # 用法上的错误(识别方式写错、用了 yolo 却没给模型名)和识别失败(图片不存在、模型没登记)
    # 都只说一两行、走标准错误、标准输出留空:调用栈对改命令没有帮助,
    # 接在后面读 JSON 的程序也不该读到半截内容。没预料到的异常照旧给调用栈。
    try:
        req = build_infer_request(args)
    except _UsageError as exc:
        print(f"参数有误:{exc}", file=sys.stderr)
        return 2

    root = os.path.dirname(os.path.realpath(args.image)) or "."
    # 标准输出只留给最后那份结果:加载模型、识别期间底层库自己往标准输出写的东西
    # (PaddleOCR 的调试输出、下载模型的提示)一律改道去标准错误。
    with library_output_to_stderr():
        # 单次推理没有「别的请求」可被拖慢:OCR 一律在本进程内跑,不另起工作进程。
        ctx = build_context(Settings(allowed_path_roots=[root], ocr_workers=0))
        try:
            resp = run_recognition(ctx, req)
        except EngineError as exc:
            print(f"识别失败({exc.code.value}):{exc.message}", file=sys.stderr)
            if exc.details:
                details = json.dumps(exc.details, ensure_ascii=False, default=str)
                print(f"  详情:{details}", file=sys.stderr)
            return 1
        finally:
            ctx.close()
    print_json(resp.model_dump())
    return 0


def _cmd_mcp(args: argparse.Namespace) -> int:
    """MCP stdio 服务:stdout 是协议通道,本函数内严禁 print,提示一律走 stderr。"""
    _cap_decoder("mcp")  # 必须先于下面这些会加载 OpenCV 的导入

    from ocr_yolo_engine.mcp_server.server import build_server
    from ocr_yolo_engine.observability.logging import setup_logging
    from ocr_yolo_engine.service.deps import build_context
    from ocr_yolo_engine.settings import Settings

    setup_logging()  # StreamHandler 默认输出 stderr,不污染 stdio 协议帧
    roots = [os.path.realpath(r) for r in args.allow_root]
    if not roots:
        print(
            "提示:未配置 --allow-root,image_path 将拒绝一切路径(仅 image_base64 可用)",
            file=sys.stderr,
        )
    ctx = build_context(Settings(allowed_path_roots=roots))
    server = build_server(ctx)
    try:
        server.run(transport="stdio")
    finally:
        # 客户端断开即退,不留孤儿推理线程与工作进程(对齐 serve 的 lifespan 与 infer 的收尾)。
        ctx.close()
    return 0


def _report_bad_settings() -> bool:
    """配置项(环境变量 / .env)写错时说清楚是哪一项、该怎么写,返回 True;没问题返回 False。

    三个命令都要读配置项,所以在分发之前先看一遍:否则是 pydantic 的一屏调用栈,要从里面自己
    找出是哪个环境变量,而且它会把写错的值(可能是密钥)原样打出来。走标准错误:mcp 的标准输出
    是协议通道。
    """
    from ocr_yolo_engine.settings import bad_settings_report

    report = bad_settings_report()
    if report is None:
        return False
    print(f"配置项有误,无法启动:{report}", file=sys.stderr)
    return True


def main(argv: list[str] | None = None) -> int:
    make_stdout_safe()  # 帮助与提示都是中文:输出编码写不出时转义,不能因此崩掉
    args = build_parser().parse_args(argv if argv is not None else sys.argv[1:])
    if _report_bad_settings():
        return 2
    try:
        if args.command == "serve":
            return _cmd_serve(args)
        if args.command == "infer":
            return _cmd_infer(args)
        if args.command == "mcp":
            return _cmd_mcp(args)
    except ConfigError as exc:
        # 配置文件写错:说清楚错在哪、是哪个文件就够了,调用栈对改配置没有帮助。
        # 走标准错误:mcp 的标准输出是协议通道。
        print(f"配置有误,无法启动:{exc}\n  配置文件:{exc.path}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
