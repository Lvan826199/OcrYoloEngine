#!/usr/bin/env bash
# 镜像构建完跑一遍:容器起得来,模板匹配、文字识别、目标检测在容器里真的跑得通。
#
#   bash scripts/docker_smoke.sh ocr-yolo:cpu           # CPU 镜像
#   bash scripts/docker_smoke.sh ocr-yolo:gpu cuda      # GPU 镜像(机器上要有显卡和 nvidia-container-toolkit)
#   bash scripts/docker_smoke.sh ocr-yolo:gpu cpu       # GPU 镜像,但只验证「装得上、跑得通」(没有显卡的机器)
#
# 会联网:文字识别与目标检测的模型在第一次使用时下载(与正常使用相同)。
# 全程只用容器里自带的 Python 发请求,宿主机上不需要 Python 和 curl。
set -euo pipefail

image=${1:?用法:docker_smoke.sh <镜像名> [cpu|cuda]}
device=${2:-cpu}
root=$(cd "$(dirname "$0")/.." && pwd)
name="oye-smoke-$$"

cleanup() {
  status=$?
  if [ "$status" -ne 0 ]; then
    echo "===== 容器日志(最后 80 行)====="
    docker logs "$name" 2>&1 | tail -80 || true
  fi
  docker rm -f "$name" >/dev/null 2>&1 || true
  exit "$status"
}
trap cleanup EXIT

run=(docker run -d --name "$name" -e "OYE_DEVICE=$device" -v "$root/tests/fixtures:/fixtures:ro")
if [ "$device" = cuda ]; then
  run+=(--gpus all)
fi
"${run[@]}" "$image" >/dev/null

docker exec -i "$name" python - <<'PY'
import base64
import json
import sys
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:8000"


def call(path, payload=None, patience=900):
    """发一个请求。第一次用到某个模型时服务要先下载它,网络慢的话这个请求会超时(504);
    下载在后台继续,所以遇到 504 就等一会儿再试,最多等 patience 秒。"""
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    deadline = time.time() + patience
    while True:
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode(errors="replace")[:500]
            if exc.code != 504 or time.time() > deadline:
                sys.exit(f"{path} 返回 {exc.code}:{body}")
            print(f"  {path} 超时(模型还在下载?),10 秒后再试", flush=True)
            time.sleep(10)


def image(name):
    with open(f"/fixtures/{name}", "rb") as f:
        return {"base64": base64.b64encode(f.read()).decode()}


def near(detection, center, tolerance):
    x, y = detection["center"]
    return abs(x - center[0]) <= tolerance and abs(y - center[1]) <= tolerance


deadline = time.time() + 180
while True:
    try:
        with urllib.request.urlopen(BASE + "/ready", timeout=5) as response:
            ready = json.load(response)
        break
    except Exception as exc:  # 服务还没起来
        if time.time() > deadline:
            sys.exit(f"服务 180 秒内没有就绪:{exc}")
        time.sleep(2)
print("服务就绪:", ready)

# 1. 模板匹配:镜像自带的示例模板 demo_block(期望值见 tests/fixtures/golden_scene.expected.json)
found = call("/v1/match", {"image": image("golden_scene.png"), "templates": ["demo_block"]})
found = found["method_results"]["template"]["detections"]
assert any(near(d, (90, 70), 3) for d in found), f"模板匹配没有找到示例黑块:{found}"
print("模板匹配:通过")

# 2. 文字识别:真实游戏截图(期望值见 tests/fixtures/game_race.expected.json)
started = time.time()
texts = call("/v1/ocr", image("game_race.jpg"))["method_results"]["ocr"]["detections"]
assert any("Cocoa River" in (d.get("text") or "") for d in texts), f"文字识别没有读出赛道名:{texts}"
print(f"文字识别:通过({len(texts)} 段文字,含首次下载与加载模型共 {time.time() - started:.0f} 秒)")

# 3. 目标检测:自带配置里的 yolov8n
started = time.time()
objects = call("/v1/detect", {"image": image("game_race.jpg"), "model": "yolov8n"})
objects = objects["method_results"]["yolo"]["detections"]
people = [d for d in objects if d["label"] == "person" and d["confidence"] >= 0.5]
assert any(near(d, (1106, 281), 40) for d in people), f"目标检测没有找到画面里的人物:{objects}"
print(f"目标检测:通过({len(objects)} 个目标,含首次下载与加载模型共 {time.time() - started:.0f} 秒)")

# 4. 开放词汇检测要用的文本编码器装上了(它是依赖里唯一从 git 仓库装的包;不实际跑,模型有几百 MB)
import clip  # noqa: E402,F401

print("开放词汇检测的文本编码器:已安装")
PY

echo "镜像 $image 验证通过(设备:$device)"
