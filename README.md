<a id="readme-top"></a>

<!--
门面型 README，结构参考 othneildrew/Best-README-Template
https://github.com/othneildrew/Best-README-Template
-->

<div align="center">

<h1 align="center">OcrYoloEngine</h1>

<p align="center">
  面向自动化测试的视觉识别 HTTP 服务。截图发过来，返回文字和目标的坐标，支持 OCR 文字识别、YOLO 目标检测、YOLO-World 开放词汇检测、模板匹配四种方式，统一接口统一格式，开箱即用。
  <br />
  <a href="#关于项目"><strong>探索文档 »</strong></a>
  <br />
  <br />
  <a href="https://gitee.com/xiaozai-van-liu/OcrYoloEngine/issues">报告问题</a>
  ·
  <a href="https://gitee.com/xiaozai-van-liu/OcrYoloEngine/issues">提出需求</a>
</p>

<!-- 徽章（占位，待 CI / License 等就绪后替换为真实徽章） -->

![语言](https://img.shields.io/badge/language-Python-blue)
![版本](https://img.shields.io/badge/version-0.4.0-blue)
![状态](https://img.shields.io/badge/status-Ready-brightgreen)
![许可证](https://img.shields.io/badge/license-MIT-green)

</div>

<details>
  <summary>目录</summary>
  <ol>
    <li><a href="#关于项目">关于项目</a>
      <ul>
        <li><a href="#技术栈">技术栈</a></li>
      </ul>
    </li>
    <li><a href="#快速开始">快速开始</a>
      <ul>
        <li><a href="#环境要求">环境要求</a></li>
        <li><a href="#安装与启动">安装与启动</a></li>
      </ul>
    </li>
    <li><a href="#使用方法">使用方法</a></li>
    <li><a href="#部署">部署</a></li>
    <li><a href="#开发文档">开发文档</a></li>
    <li><a href="#路线图">路线图</a></li>
    <li><a href="#贡献">贡献</a></li>
    <li><a href="#许可证">许可证</a></li>
    <li><a href="#联系方式">联系方式</a></li>
  </ol>
</details>

---

## 关于项目

`OcrYoloEngine` 是帮**自动化测试脚本"看懂"截图**的服务。你的脚本截了图发过来,服务看完告诉你"东西在哪、文字是什么、有多大把握",你的脚本再根据坐标去点击。**只负责看,不负责点**。

四种"看图"方式,互相配合:

- **文字识别（OCR）**:找出图里的文字和位置。
- **目标检测（YOLO）**:找特定物体（如游戏里的角色、道具），需要提前训练模型。
- **模板匹配**:按图索骥找固定图标（类似"找不同"）。

四种方式用**同一套接口、返回同一种格式**的结果——坐标、文字、把握程度,拿来就能用。

> ℹ️ 当前版本 **v0.4.0**:网页接口 + MCP 服务 + 四种识别(含 YOLO-World 开放词汇零训练检测) + 结果缓存 + 多方式合并 + 调试标注图 + 监控指标 + 训练工具链,默认 962 个测试全绿(少数只针对某个平台的用例在其他平台上跳过)，另有 37 个真实模型冒烟测试(Linux 与 Windows 各跑一遍)。模板匹配开箱即用(自带示例),YOLO 自带通用模型 `yolov8n`;要用自己的模型/模板时从 `configs/*.yaml.example` 复制一份再改。详见 [开发文档](#开发文档)。

<p align="right">(<a href="#readme-top">回到顶部</a>)</p>

### 技术栈

* [![Python][Python-badge]][Python-url]
* [![PyTorch][PyTorch-badge]][PyTorch-url]
* [![ONNX][ONNX-badge]][ONNX-url]

<p align="right">(<a href="#readme-top">回到顶部</a>)</p>

---

## 快速开始

> 完整版见 [快速开始](docs/快速开始.md)(含「从零开始(小白手把手)」一节,对命令行不熟也能跟着跑通)。

### 环境要求

* Python 3.11(不用自己装:仓库用 `.python-version` 固定了版本,`uv` 会自动下载。OCR/YOLO 依赖暂时没有 Python 3.14 的预编译包,不要手动换成更新的版本)
* [uv](https://docs.astral.sh/uv/) 包管理器(`curl -LsSf https://astral.sh/uv/install.sh | sh`)
* 模板匹配开箱即用(自带示例素材);YOLO 自带通用模型 `yolov8n`;OCR 首次使用自动下载内置模型

### 安装与启动

```sh
git clone https://gitee.com/xiaozai-van-liu/OcrYoloEngine.git
cd OcrYoloEngine

uv sync                          # 基础:HTTP 服务 + 模板匹配
uv sync --extra yolo --extra ocr # 需要 YOLO / OCR 时(会拉已验证组合的 torch / paddle 大包)
                                 # 没有显卡的 Linux 机器可把 yolo 换成 yolo-cpu(不带 CUDA 运行库,小 6 GB)

uv run ocr-yolo serve            # 启动服务,默认 8000 端口(被占自动切下一个)
```

启动后终端会打印浏览器地址，直接打开即可看到接口文档。健康检查:`curl http://localhost:8000/health` → `{"status":"ok"}`。

<p align="right">(<a href="#readme-top">回到顶部</a>)</p>

---

## 使用方法

把截图发给服务,拿回坐标和文字。仓库**自带示例素材**,安装完就能试（模板匹配,不需要额外装大包）:

```python
import base64, json, urllib.request

with open("tests/fixtures/golden_scene.png", "rb") as f:
    b64 = base64.b64encode(f.read()).decode()

req = urllib.request.Request(
    "http://localhost:8000/v1/match",
    data=json.dumps({
        "image": {"base64": b64},
        "templates": ["demo_block"],
    }).encode(),
    headers={"Content-Type": "application/json"},
)
data = json.loads(urllib.request.urlopen(req).read())
det = data["method_results"]["template"]["detections"][0]
print(f"坐标: {det['center']}, 把握: {det['confidence']:.2f}")
# 输出: 坐标: [90.0, 70.0], 把握: 0.99
```

返回结果里每个识别到的目标都有 `confidence`（把握程度）、`center`（中心点坐标）——**你的脚本直接点 `center` 坐标就行**。

主要接口：`/v1/ocr`（文字识别）、`/v1/detect`（目标检测）、`/v1/match`（模板匹配）、`/v1/recognize`（多种方式一起跑）、`/v1/recognize/upload`（文件上传）。命令行调试：`uv run ocr-yolo infer screenshot.png --methods ocr`。

> 全部端点、字段、错误码、配置项见 **[使用文档](docs/使用文档.md)**。

<p align="right">(<a href="#readme-top">回到顶部</a>)</p>

---

## 部署

- 本地直接跑：`uv run ocr-yolo serve --host 0.0.0.0 --port 8000`（可配成系统服务后台常驻）。
- Docker：`docker build -f docker/Dockerfile.cpu -t ocr-yolo:cpu .`（有显卡用 `Dockerfile.gpu`），模型/模板/配置用文件夹挂载。
- 正式环境建议开启密钥验证（`OYE_API_KEYS`）、限制允许读取的目录（`OYE_ALLOWED_PATH_ROOTS`）。

> 完整部署、调优与安全见 **[部署文档](docs/部署文档.md)**。

<p align="right">(<a href="#readme-top">回到顶部</a>)</p>

---

## 开发文档

项目的细节由 `docs/` 下 7 个文档维护：

- [项目说明](docs/项目说明.md) —— 这个服务是干什么的、怎么运转的
- [快速开始](docs/快速开始.md) —— 5 分钟跑起来 + 完全零基础的手把手教程
- [使用文档](docs/使用文档.md) —— 所有接口怎么调、命令行、配置、错误码
- [接口集成指南](docs/接口集成指南.md) —— **平台对接用**：Python 客户端类 + 每个接口的完整代码示例
- [部署文档](docs/部署文档.md) —— 怎么部署到服务器 / Docker / 性能调优 / 安全
- [设计与决策](docs/设计与决策.md) —— 技术方案和重要选择的记录
- [开发说明](docs/开发说明.md) —— 开发进度、约定、任务清单（开发者接手看这个）
- [bug修复日志](docs/bug修复日志.md) —— 长期累积的修复记录（现象/根因/修法/验证）

AI 助手规则以 `CLAUDE.md` 为唯一权威源；`AGENTS.md` 只作为 Codex 入口，要求 Codex 读取并遵守 `CLAUDE.md`，不复制规则正文。
`.claude/`、`.agent/`、`.agents/`、`.codex/`、`.Codex/` 是本机工具私有配置目录（权限、缓存、机器路径等），保持 gitignore，不跨工具同步。
要把这套规范复用到其他仓库，可参考仓库内的 skill：[agent-rules-single-source](skills/agent-rules-single-source/SKILL.md)。

<p align="right">(<a href="#readme-top">回到顶部</a>)</p>

---

### 已完成（v0.4.0）

- [x] 搭建项目骨架与依赖管理（uv）
- [x] 接入 YOLO 检测模块（含模型注册表 + 按需加载 + 热卸载/重载）
- [x] 接入 OCR 文字识别模块（PaddleOCR）
- [x] 接入模板匹配模块（自动缩放 + 去重）
- [x] 统一识别流程（预处理 / 排队限流 / 坐标换算）
- [x] 提供命令行与网页接口入口（含端口自动轮询、根路径跳转 `/docs`）
- [x] 真实模型端到端冒烟测试与标准样例回归（默认 962 个测试全绿，另有 37 个真实冒烟测试，含真实游戏截图回归）
- [x] `/recognize` 多方法合并（优先级/去重/汇总）、区域裁剪、结果缓存
- [x] 调试标注图输出与 Prometheus 运行指标监控端点
- [x] CPU/GPU Docker 镜像（uv 构建）与 CI 质量门禁
- [x] 资产配置 `.example` 模板模式（开箱即用 + 加载自动回退）
- [x] 全量文档小白友好化 + 平台对接集成指南 + `/docs` 中文接口说明
- [x] 全量代码校验修复批次：错误响应 request_id、上传接口校验契约、防解压炸弹、模板匹配防爆炸、背压语义、锁粒度与缓存键优化（v0.2.1）
- [x] 自定义 YOLO 模型训练端到端教程（`training/README.md`，含 AI 辅助标注建议、labelImg 步骤、零标注 demo 数据集生成器，CPU 实测全流程跑通）
- [x] YOLO-World 开放词汇检测（`/v1/detect/open`，传文字提示词零训练检测，含并发提示词安全与缓存区分）
- [x] MCP 服务封装（`ocr-yolo mcp`，识别能力做成 MCP 工具供 Claude Code 等 AI Agent 直接调用）
- [x] OCR 进程隔离（v0.4.0，默认关闭）：`OYE_OCR_WORKERS` 把 OCR 放进独立的工作进程，OCR 忙的时候不再拖慢模板匹配等其他请求；三个平台的实测与内存代价见 `docs/部署文档.md` 6.2
- [x] 不可信图片输入加固（v0.4.0）：解码之前核对格式、尺寸与文件结构，超大、损坏、刻意构造的图片不再能占满内存或让进程崩溃（137 KB 的 PNG 此前在被拒绝前占 853 MB）；默认只接受 PNG / JPEG / BMP / GIF / WebP。做法与实测见 `docs/部署文档.md` 7.1、`docs/设计与决策.md` ADR 0014
- [x] 训练工具链与不重启换模型（v0.4.0）：数据集体检 / 划分、训练后一步登记、评估与新旧对比、预标注、伪标签自训练（`training/README.md`，教程里的输出与数字都来自真实运行）；训练结果按服务的口径报告（照服务的方式实际预测、逐框核对，mAP 很高但接到服务上多报 / 漏报的模型一眼看得出）；`POST /v1/models/reload-config` 让新登记的模型不重启就生效。取舍见 `docs/设计与决策.md` ADR 0015 / 0016
- [x] 启动时预加载（v0.4.0，默认关闭）：`OYE_PRELOAD_OCR` / `OYE_PRELOAD_MODELS` 让服务在打开端口之前把文字识别、点了名的模型加载好，头一个请求不用再等（实测文字识别 3.7~3.8 → 0.9 秒，全新的机器上不再因为等下载而超时）；加载不了就不启动。实测与用法见 `docs/部署文档.md` 6.3
- [x] 容器镜像真实构建与瘦身（v0.4.0）：流水线真实构建 CPU / GPU 两个镜像并在容器里跑识别（两个镜像自 v0.3.0 起其实构建不出来，已修）；去掉留在镜像里的安装缓存，CPU 镜像改装不带 CUDA 运行库的 torch（依赖组 `yolo-cpu`），`docker image ls` 报告的大小 27.7 → 4 GB。见 `docs/部署文档.md` 3.4
- [x] 性能优化批次（v0.4.0）：模板匹配多核并行（单请求快 3~5 倍，结果逐位不变）、缓存命中免解码、模板可配置匹配尺度（`scales`）、YOLO / OCR 输入通道修正；实测数字与复现脚本见 `docs/bug修复日志.md`、`scripts/bench_template.py`、`scripts/bench_http.py`

### 规划中

- [ ] OCR 多语言支持（当前以中文为主）
- [ ] 可选 ONNX Runtime 推理后端（更轻量的部署）
- [ ] 客户端 SDK 打包（可 `pip install` 的对接库）

详见 [开放的 Issues](https://gitee.com/xiaozai-van-liu/OcrYoloEngine/issues)。

<p align="right">(<a href="#readme-top">回到顶部</a>)</p>

---

## 贡献

欢迎贡献！请先阅读 [CONTRIBUTING.md](CONTRIBUTING.md) 了解流程，并遵守 [行为准则](CODE_OF_CONDUCT.md)。变更记录见 [CHANGELOG.md](CHANGELOG.md)，重要架构决策记录见 [设计与决策](docs/设计与决策.md)。

<p align="right">(<a href="#readme-top">回到顶部</a>)</p>

---

## 许可证

基于 MIT 许可证分发，详见 [LICENSE](LICENSE)。

第三方样例图单独按其原许可归因:真实游戏截图样例来自 Wikimedia Commons,
许可证为 CC BY-SA 4.0,作者、来源链接与修改说明见
[tests/fixtures/README.md](tests/fixtures/README.md#外来样例图登记来源许可与修改)。

<p align="right">(<a href="#readme-top">回到顶部</a>)</p>

---

## 联系方式

vincent - Lvan826199@163.com

项目地址: [https://gitee.com/xiaozai-van-liu/OcrYoloEngine](https://gitee.com/xiaozai-van-liu/OcrYoloEngine)

<p align="right">(<a href="#readme-top">回到顶部</a>)</p>

<!-- 链接与徽章定义 -->
[Python-badge]: https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white
[Python-url]: https://www.python.org/
[PyTorch-badge]: https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white
[PyTorch-url]: https://pytorch.org/
[ONNX-badge]: https://img.shields.io/badge/ONNX-005CED?style=for-the-badge&logo=onnx&logoColor=white
[ONNX-url]: https://onnx.ai/
