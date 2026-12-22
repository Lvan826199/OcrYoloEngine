# 更新日志

本项目的所有重要变更都会记录在本文件中。

格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，
版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [未发布]

## [0.4.0] - 2026-12-22

### 性能
- **文字识别可以放进独立工作进程（`OYE_OCR_WORKERS`，默认 `0` 即关闭）**：PaddleOCR 识别期间几乎全程占着 Python 的全局锁，同一个进程里的其他请求只能等，文字识别自己也只能一个一个来。设成 `N` 后文字识别在 N 个独立进程里跑：有文字识别同时在跑时，1080p 模板匹配请求的中位延迟在三个实测环境分别从 287 → 171 ms（Linux）、441 → 280 ms（Windows）、872 → 111 ms（macOS）；多个进程还能同时识别（4 路并发吞吐，2 个进程对比进程内：Linux 7.93 → 9.35 次/秒，Windows 5.70 → 7.19；核多的 macOS 开发机上 4 个进程是 1.17 → 3.20）。调用方无感：同一个地址、同一套接口、同一种错误体，识别结果与之前逐条相同。代价是内存——每个进程各有一份模型（Linux + paddlepaddle 3.3 实测约 1.6 GB，macOS + 2.6 约 0.45~0.7 GB），以及第一个文字识别请求多等约 1~2 秒（启动工作进程）。另有 `OYE_OCR_WORKER_THREADS` 控制每个工作进程的推理线程数（默认不配置）。什么时候开、配几见部署文档 6.2，取舍见 ADR 0013。
- **排队等同一个模型的请求不再占住工作线程**：之前同一个模型排队的 N 个请求会占住 N 个工作线程（1 个在跑，其余干等），默认 4 个工作线程时 4 个文字识别请求就能让模板匹配、YOLO 请求无线程可用。现在排队发生在请求自己的线程里，拿到名额才进线程池。
- **模板匹配多核并行**：一次请求里的「模板 × 尺度」拆成小任务并行匹配，匹配结果与之前逐位相同。本机实测（i7-8700B，1080p 截图）单模板 217 → 56 ms、3 模板 684 → 172 ms，多轮范围 3~5 倍；模板没配阈值时后处理另有优化，合计 5~6.5 倍。HTTP 端到端 `/v1/match` 单模板 262 → 107 ms、3 模板 730 → 206 ms。并行度由新配置 `OYE_TEMPLATE_WORKERS` 控制（`0` 自动，`1` 关闭）；并行带来的额外内存有全局上限。**注意**：并行是把闲着的核用起来，总 CPU 用量基本没变，所以 CPU 已跑满的高并发场景提升有限（4 路并发吞吐 10.2 → 13.8 请求/秒）。取舍见 ADR 0011。
- **结果缓存命中不再解码图片**：缓存查询提前到图像解码之前，1080p 截图的命中耗时从 28~40 ms 降到 6~15 ms；`/v1/recognize/upload` 不再把上传的文件白白 base64 编码一遍，且与 JSON 请求共用同一条缓存。
- **流水线真实构建两个镜像并在容器里跑识别**：新增 `Docker` 流水线与 `scripts/docker_smoke.sh`——构建 CPU / GPU 镜像，起容器，在容器里跑模板匹配、文字识别、目标检测，再换一个容器确认模型留在了卷里（GPU 镜像在没有显卡的机器上按 CPU 跑）。改动 `docker/`、依赖声明或锁文件时触发，另外每周一次。上面两条镜像的问题都是这样发现的。
- **CI 覆盖 Windows**：默认测试在 Windows 上也跑一遍；真实模型冒烟（真实 PaddleOCR / YOLO / YOLO-World，含文字识别的进程隔离与 MCP stdio）新增 Windows 任务，用 Windows 的锁定依赖组合（paddlepaddle 2.6.2 / torch 2.5.1）。本批次的两个 Windows 缺陷（输出编码、日志消失）都是这样发现的。新增 `scripts/bench_ocr_isolation.py`（真实服务进程，量文字识别放进独立进程前后的延迟、吞吐与内存），手动触发冒烟流水线时把结果写进摘要页。
- **基准与诊断脚本**：新增 `scripts/bench_template.py`（内置改造前的算法作对照）与 `scripts/bench_http.py`（真实服务的延迟与并发吞吐），用入库的真实截图复现上述数字；新增 `scripts/probe_gil.py`，检查识别推理期间底层库是否一直占着 GIL（实测 PaddleOCR 在 paddlepaddle 2.6 与 3.3 上都会，同进程其他请求因此被拖慢，部署建议见部署文档 6.1）；冒烟流水线每次运行都会把这份诊断写进摘要页。

### 新增
- **不重启更换模型：`POST /v1/models/reload-config`**：服务重新读取 `configs/models.yaml`，新登记的模型马上能用，改过的条目（权重路径、版本号、类别表）丢弃旧实例、下次用到时按新配置加载，删掉的条目随之消失；返回新增 / 变化 / 删除了哪些模型。配置写错时返回 `422 VALIDATION_ERROR` 并说明错在哪，服务继续用原来的配置。受密钥验证保护；确有变化才清结果缓存。响应里的 `model_version` 与类别表保证出自同一份配置（取舍见 ADR 0015）。
- **启动时预加载（`OYE_PRELOAD_OCR` / `OYE_PRELOAD_MODELS`，默认都关）**：`ocr-yolo serve` 在打开端口之前先把文字识别、点了名的模型加载好，头一个请求不用再等。实测头一个请求（真实服务，i7-8700B，CPU）：文字识别 3.7~3.8 → 0.9 秒；全新的机器上不预加载要 28 秒以上、4 轮里 2 轮超过默认超时得到 `504`，预加载后 0.9 秒；开放词汇 `yolov8s-worldv2` 3.9~4.8 → 0.16 秒；`yolov8n` 0.22 → 0.09 秒。代价是启动变慢（1.7 → 4.6~4.8 秒，全新的机器上还要算上下载）。加载不了就不启动：退出码 2、一两行说明。文字识别开了工作进程时，工作进程全部提前拉起。只对 `serve` 生效。取舍见 ADR 0018，用法见部署文档 6.3。
- **新错误码 `MODEL_LOAD_FAILED`（HTTP 500）**：模型登记了、权重文件却读不出来（文件不存在、不完整、不是权重）时返回，消息点名模型与路径，`details.reason` 带训练框架给的原因；此前是含糊的 `500 INTERNAL`。把文件放到位之后不用重启，下一次请求照常加载。
- **`ocr-yolo infer` 新增 `--roi x,y,w,h` 与 `--classes`**：只识别画面里的一块（返回的坐标仍是整张图上的坐标）；给开放词汇检测传文字提示词。
- **自定义模型的训练工具链（`training/`）**：从截图到服务检出、再到持续改进，每一步都有脚本；教程 `training/README.md` 按真实运行的输出重写。工具与服务仍然严格隔离，只通过配置文件和 HTTP 接口打交道。
  - `check_dataset.py`：训练前体检。训练框架遇到有问题的图片或标签，多半只打一行警告、把图丢掉接着练；这里把它们在训练之前全部列出来（标签放错目录、类别索引越界、坐标写成像素、读不出来的图、训练集与验证集混进同一张图等），有错误时退出码非 0。
  - `split_dataset.py`：把「一堆截图 + 标注工具导出的标签」整理成能直接训练的数据集，写好 `data.yaml`（不写绝对路径，整个目录挪走照样能用），顺带体检。
  - `train.py`：开练前自动体检；练完打印每个类别的指标并存成 `metrics.json`；`--resume` 断点续训；`--register 名字 --notify 服务地址` 练完直接登记、通知服务，不用重启。
  - `evaluate.py`：评估一份权重，或比较新旧两份；`--require-better` 在新权重没有更好时以退出码 1 结束。
  - `register_model.py`：权重拷进 `models_store/`，类别表取自 `data.yaml` 写进 `configs/models.yaml`（其他条目与注释原样保留、留备份、版本号自动加一），`--notify` 让运行中的服务马上用上。给的类别表与权重训练时的对不上（个数不同、顺序不同）时拒绝登记。
  - `auto_label.py`：预标注——用自己训练的模型，或者用开放词汇模型加文字提示词（不用训练），先把框画出来，人只做检查和修正；没把握的图列进复核清单。
  - `self_train.py`：伪标签自训练——只挑模型有把握的图扩充训练集，每一轮由人工标注的验证集把关，没有更好就停下、保留原来的模型。实测效果与适用范围见教程第 3 节：合成的演示数据上它有提升，但不比「同样的轮数只多练」更好；一份真实数据上它没有带来提升（把关没有通过，模型保持原样），只有多标图明显有效。
- **训练结果按服务的口径报告**：指标表多出「精确率@0.25 / 召回率@0.25」两列——照服务的调用方式（默认置信度门槛、训练时的分辨率、一个框只报一个类别）把验证集实际预测一遍，再和人工标签逐框核对。mAP 只衡量排序，不看置信度的绝对高低：实测 mAP50-95 0.930 的模型接到服务上，18 个目标报了 40 个框，只看 mAP 看不出来；这两列给出的是 0.450 / 1.000，并附带「把门槛调到多少会怎样」的提醒。真实训练的测试里，这两个数与真实服务返回的结果逐框一致。新旧模型的比较（`evaluate.py --compare`、自训练的把关）也把这两项算进去：mAP 涨了但多报、漏报明显变多的，不算更好。
- **模板可配置匹配尺度**：模板 `params.scales`（`configs/templates.yaml`，或 `POST /v1/templates` 的 `scales` 表单字段）可覆盖默认的 0.8~1.2 五档。模板与待识别截图同分辨率时配 `scales: [1.0]`，只算一档，CPU 用量降到约五分之一（单模板 219 → 39 ms；4 路并发吞吐 13.8 → 34.2 请求/秒）。不配置时行为不变；写错在加载 / 上传时报错（上传返回 422）。
- **模板远程管理**：`POST /v1/templates`（multipart 上传模板图+登记，立即生效且持久化于 `templates_store/managed/`）与 `DELETE /v1/templates/{name}`；与静态配置同名返回 409 `TEMPLATE_CONFLICT`（新错误码），托管数量上限可配。多机 device_agent 可自助登记自己 App 的图标模板。
- **调用方归因**：`OYE_API_KEY_NAMES` 把 API key 映射为调用方名，所有日志自动带 `caller` 字段、`/metrics` 请求计数带 `caller` 标签（CLI/MCP 分别归因 `cli`/`mcp-local`）。部门级多调用方的用量归因与排障基础。新增默认测试 20 个（235 全绿）。取舍见 ADR 0010。

### 变更
- **CPU 镜像小了 10 GB：改装不带 CUDA 运行库的 torch**：Linux 上 PyPI 的 torch 带着 4 GB 多的 CUDA 库，没有显卡的镜像里用不上。新增依赖组 `yolo-cpu`（清单与 `yolo` 相同，只是 Linux 上 torch / torchvision 取 PyTorch 官方的 CPU 构建，版本号相同；两个依赖组只能装一个），`Dockerfile.cpu` 改用它。流水线上实测：`docker image ls` 报告的大小 14.4 → 4 GB，里面的 Python 环境 8.4 → 2.4 GB（镜像里全部文件的总和 2.9 GB），构建 10~12 分钟 → 2 分 15~20 秒；容器里的识别照常通过。没有显卡的 Linux 服务器直接部署时也可以用 `uv sync --extra ocr --extra yolo-cpu`。`uv sync --extra yolo` 装出来的东西不变（ADR 0019）。真实模型冒烟的流水线在 Linux 上两种构建各跑一遍（各 37 条通过）。
- **配置文件写错时，启动只给一句说明（退出码 2）**：`configs/models.yaml`、`configs/templates.yaml`、托管模板的登记表写错时，`ocr-yolo serve` / `infer` / `mcp` 不再甩出一屏调用栈，而是「配置有误,无法启动:模型 game_a 缺少 path(权重文件的路径)」加上是哪个文件。以前不报错的几种写错现在会被点名（**行为变更**）：模型的 `default_classes` 写成一个字符串（以前被拆成一个个字母当提示词）、模板的 `threshold` 不是 0~1 之间的数（以前写成 `1.5` 永远检不出、写成非数字则每次匹配请求都返回 500）、模板 `params` 里有不认识的键（以前拼错的 `treshold` 被悄悄忽略）。
- **`ocr-yolo infer` 出错时不再输出调用栈**：标准输出留空，原因用一两行写到标准错误——识别失败是 `识别失败(错误码):消息`（退出码 1），用法有误是 `参数有误:……`（退出码 2）。此前图片不存在、模型名写错等 7 种常见情况都是 16~44 行的调用栈。
- **服务的输出里不再有 PaddleOCR 的调试信息**：此前服务的标准输出上，加载文字识别模型时有一行两千多字符的参数清单，之后每个文字识别请求三行各阶段耗时（`ppocr DEBUG: dt_boxes num …`），不是 JSON，和服务自己的日志混在一起。现在关掉了；请求耗时照旧在响应的 `elapsed_ms` 与 `/metrics` 里。
- **调试标注图上画不出来的文字改写编号**：`debug: true` 的标注图用的字体只有英文字符，中文以前画成一串问号；现在写 `ocr#3 0.98`，对应 `method_results.ocr.detections[3]`。全是英文字符的照旧写原文。
- **`training/train.py` 的默认行为（行为变更）**：开练前先体检数据集，有错误就不开练（`--skip-check` 跳过）。`--imgsz` 不写时沿用起点权重训练时的分辨率——官方预训练权重是 640，与原来的默认值相同；在自己的模型上接着练时保持它原来的分辨率。训练集不足 4 批（每批 16 张时是 48 张以内）时自动改成每一轮更新一次权重，并打印一行说明：训练框架默认攒够 64 张图的梯度才更新一次，10 张图练 60 轮其实只更新 15 次；实测 10 张图练 15 轮，验证集 mAP50-95 从 0.421 提到 0.890（换一个随机种子是 0.371 → 0.784）。
- **训练工具不再让训练框架自己联网装包**：ultralytics 在运行中遇到打不开的图片会自己安装图片格式插件、顺带把 Pillow 换掉，锁定的环境就这样被改了。`training/` 下的工具默认把它关掉（确实想让它装，运行前设 `YOLO_AUTOINSTALL=true`）；服务进程不受影响。
- **ultralytics 的锁定版本 8.4.60 → 8.4.251**：旧版本训练开头至少 100 步是热身（学习率从零慢慢升上去），图片少的时候这段热身占掉大半个训练——40 张图练 20 轮（共 60 步）得到的模型，mAP50-95 有 0.963，按服务默认的置信度门槛 0.25 调用却一个目标都检不出（验证集 18 个目标对上 0 个）；新版本同样练 20 轮，18 个对上 18 个。服务的检测不受影响：同一张图、同一份 `yolov8n.pt`，两个版本检出的框与置信度相同，单次耗时中位数都是 53 ms（i7-8700B，CPU）。依赖随之变少：不再需要 matplotlib、polars 等 8 个包，新增 nvidia-ml-py、ultralytics-platform 两个，httpx2 2.12.0 → 2.18.1。训练结果图从 `results.png` 等 PNG 变为 `results.svg` 等 SVG。开放词汇检测换提示词这一步，新版本公开的 `set_classes` 每次都从磁盘重新加载文字编码器（实测每换一组提示词 3.13 秒，旧版本 0.25 秒），识别器因此改为把编码器加载一次、留着复用：0.38 秒，内存与旧版本相同。
- **模型 / 模板配置里的名字按写的原样读取（行为变更，ADR 0017）**：`configs/models.yaml`、`configs/templates.yaml` 里的模型名、模板名、版本号、类别名，写的是什么读到的就是什么，不用加引号。此前 YAML 会把 `on` / `off` 读成布尔（模板登记成了 `True` / `False`，请求里按 `on` 找不到）、把 `1.10` 读成 `1.1`、把 `007` 读成 `7`、把类别索引 `010` 按八进制读成 8；`version: 2026-02-30`（样子像日期，却没有这一天）让服务启动不了。靠这些改写「碰巧能用」的配置会跟着变：以前叫 `True` 的条目现在叫 `on`，`version: 1.10` 以前报告 `1.1`、现在是 `1.10`。同一个名字写了两次、名字是空的、类别索引不是整数、类别没写名字，以前能启动，现在启动（或重新读取配置）时报错并说明在哪一行。模板参数（`threshold`、`scales`）与 `path` 的读法不变。
- **`training/split_dataset.py` 的划分结果（行为变更）**：某个类别只落在训练集或验证集一边的数据集，同一个种子划分出来的结果和以前不同——现在训练集里一定有每个类别（只出现在一张图里的类别，那张图留在训练集），验证集里尽量有，两边的张数贴着给定的比例。每个类别两边本来就都有的数据集，结果不变。输出目录与原始的图片 / 标签目录重叠时不再划分。
- **`training/register_model.py` 不再覆盖已有版本的权重（行为变更）**：`models_store` 里已经有这个版本号的文件、内容又不一样时，`--version` 指定的登记被拒绝，自动取号的往后取。
- **配置项（环境变量 / `.env`）写错时只给一句说明，退出码 2（此前是调用栈，退出码 1）**：列表没写成 JSON（如 `OYE_PRELOAD_MODELS=game_a`）、该填数字的填了别的、超出范围时，`ocr-yolo serve` / `infer` / `mcp` 原先打印 24~48 行 pydantic 的调用栈，要从里面自己找出是哪个环境变量；而且有两种写法会把密钥原文带进启动日志（`OYE_API_KEYS` 写成了一个字符串、`OYE_API_KEY_NAMES` 的名字不是字符串）。现在说明是哪一项、该怎么写，值是从环境变量还是 `.env` 读来的，几处写错一次列全；说明里不带写的值。
- **开放词汇检测的文字编码器加载不了时返回 `MODEL_LOAD_FAILED`（此前是 `INTERNAL`）**：开放词汇模型第一次使用要联网下载一个约 350 MB 的文字编码器，下载不下来（离线、网络不通）时，请求原先得到含糊的「服务内部错误」，启动时预加载则是几十行调用栈。现在是 `500 MODEL_LOAD_FAILED`，`details` 是 `{"method": "yolo_world", "reason": 原因, "dir": 文件该放的目录}`，消息里也写着这个目录；把文件拷过去之后不用重启。预加载时是服务不启动（退出码 2）加几行说明。部署文档补了这个文件下到哪、离线环境怎么办。
- **文字识别的模型加载不了时返回 `MODEL_LOAD_FAILED`（此前是 `INTERNAL`）**：第一次用文字识别要联网下载模型，下载不下来（离线、网络不通）、模型目录写不了时，请求原先得到含糊的「服务内部错误」。现在与目标检测的权重读不出来一样是 `500 MODEL_LOAD_FAILED`，`details` 是 `{"method": "ocr", "reason": 原因}`，消息里说明模型下到哪、离线环境怎么办；原因消除之后不用重启。部署文档补了「文字识别的模型从哪来」。
- **默认只接受 PNG / JPEG / BMP / GIF / WebP 五种图片格式（行为变更）**：其他格式（TIFF、JPEG 2000、AVIF、HDR、PPM 等）现在返回 `400 INVALID_IMAGE`「不支持的图片格式」，`details.accepted_formats` 列出接受的格式；此前这些格式能识别。原因是这些格式没法在解码之前核对：实测一个 0.4 KB 的 TIFF 就能让解码器占 1 GB 内存，分辨率上限拦不住。确实需要、且调用方都可信的部署设 `OYE_ALLOW_UNCHECKED_IMAGE_FORMATS=true` 恢复原来的行为（风险与配套做法见部署文档 7.1）。上传模板图同理。取舍见 ADR 0014。
- **动画 PNG 按它的默认图像识别**：解码之前去掉动画部分。绝大多数动画 PNG 的默认图像就是第一帧，结果不变；默认图像不属于动画的少数文件，结果从「动画第一帧」变为「默认图像」。GIF 与 WebP 动图不变，仍取第一帧。
- **`IMAGE_TOO_LARGE` 的分辨率校验提前到解码之前**：`details.pixels` 现在是文件头里声明的像素数。整个请求体超过上限时同样返回 `413 IMAGE_TOO_LARGE`，消息是「请求体超过上限」，`details` 为 `{"body_bytes", "max_body_bytes"}`。

### 修复
- **`.env` 文件带 BOM 时，第一行的配置项被悄悄忽略**：Windows 上不少工具存 UTF-8 时会在文件开头加一个 BOM（旧版记事本、Windows PowerShell 的 `Out-File -Encoding utf8`）。它粘在第一行的名字前面，这一行就不被当成配置项——第一行要是 `OYE_API_KEYS`，服务就在**没有鉴权**的情况下启动，而且没有任何提示（实测）。现在带不带 BOM 都能读。`.env` 存成了别的编码（GBK、UTF-16）读不出来时，启动会直接说是编码的问题。
- **划分数据集时加 `--force` 会删掉原始图片和标签**：原始图片在 `proj/images`、标签在 `proj/labels`，把输出目录写成 `proj`，脚本先是提示「加 `--force` 覆盖」，加了之后原始文件全部被删（划分结果固定写进 `<输出目录>/images`、`labels`，清旧结果时删的正是原始目录）。现在动任何文件之前先检查输出与原始目录是否重叠，重叠就拒绝。
- **划分完训练集里缺了类别**：为了让验证集也有某个类别而「挪一张过去」时，挪的那张图上的其他类别可能就此从训练集消失；每挪一张，验证集多一张、没有往回找补（5 张图按 0.2 划分，验证集能有 3 张）。2 万个随机小数据集上实测，「不止一张图却在训练集缺席」的类别 672 个 → 0 个。
- **标签里的 `nan` / `inf` 被当成正常的数字**：坐标是 `nan` 的标注行通过了体检；类别索引是 `nan` / `inf` 时体检直接崩溃。现在按错误行报告。
- **登记模型的几处问题**：同一个版本号换了权重，旧权重被盖掉，而服务不会重新加载（它按「路径 + 版本号」判断模型换没换）；配置里写成一行的 `名字: {path: ...}` 认不出来，在文件末尾又追加了一份；`--version 2026/01` 直接崩溃；名字叫 `null`、`123`、`on` 的模型登记不上；`--notify` 的地址返回的不是预期格式时崩溃。
- **`ocr-yolo infer` 的结果后面可能多出几行**：识别过程中 C 扩展用 `printf` 写到标准输出的内容，在输出接着管道或文件时先攒在 C 运行库的缓冲区里，等进程退出才写出去——落在结果 JSON 后面，解析的一方报 `Extra data`。现在改道前后各冲一次缓冲。
- **模型配置里同一个名字写了两次，前一个悄悄消失**：见上面「变更」里配置读法的那一条。
- **文字识别开多个工作进程时，全新环境里同时到的头两个请求有一个失败**：`OYE_OCR_WORKERS=2`、机器上还没下载过 PaddleOCR 的模型，两个工作进程同时下载、互相踩文件，一个请求成功，另一个返回 `500 INTERNAL`（`FileNotFoundError`）。现在第一个工作进程单独启动，它就绪之后其余的才开始。
- **两个 Docker 镜像构建不出来**：`yolo` 依赖里的 `clip`（开放词汇检测的文本编码器）从 git 仓库安装，而镜像里没有 git，`uv sync` 报 `Git executable not found`——从 v0.3.0 加入 YOLO-World 起，CPU 与 GPU 镜像就都构建不出来。现在镜像里装上了 git。
- **镜像里带着一整份安装缓存**：uv 的下载缓存留在镜像里，每个包存了两份。去掉之后，`docker image ls` 报告的大小 CPU 镜像 27.7 → 14.4 GB、GPU 镜像 33.1 → 19.8 GB（流水线上实测）。
- **`ocr-yolo infer` 做文字识别时，标准输出不是合法 JSON**：PaddleOCR 把自己的调试信息也打在标准输出上，结果 JSON 的前面多出 4 行，`json.loads`、`| jq` 都读不了。现在加载模型与识别期间，底层库写到标准输出的东西（调试信息、第一次使用时下载模型的提示）一律改道去标准错误，标准输出只有结果。
- **演示数据集挪个位置就不能训练**：`training/make_demo_dataset.py` 生成的 `data.yaml` 写死了生成时的绝对路径，把目录挪走或拷到另一台机器（比如拷到有 GPU 的机器上训练）就找不到图片；路径里有 ` #` 或 `: ` 时这个文件还会读错。现在不写绝对路径，数据根目录就是 `data.yaml` 所在的目录。
- **查模型 / 模板列表时撞上并发的变更，列表接口返回 404**：`GET /v1/models`、`GET /v1/templates`（以及 MCP 的两个列表工具）先取名字、再逐个取版本，两步之间有人重读了模型配置或删了模板，就会报某个模型 / 模板「未注册」。现在名字与版本一次取齐。
- **清空缓存的那一刻正在算的请求，把旧结果又写了回去**：开着结果缓存时换模型或换模板，服务会清空缓存；但清空时正算到一半的请求（用的是换之前的资产）算完又把结果写进缓存，之后同一张图的请求一直拿到这份旧结果，默认不过期。现在这样的结果不再写入。
- **Windows 上把输出接到管道或文件时，同一次运行的输出前后两种编码**：ultralytics 在 Windows 上被导入时会把标准输出改成 UTF-8，于是训练脚本的输出前一半（体检报告）是系统编码、后一半（训练日志、指标表）是 UTF-8，`ocr-yolo infer` 加载 YOLO 权重失败的报错也是 UTF-8——PowerShell 的管道与重定向、用 `subprocess` 调命令的程序按系统编码读，读到的是乱码。现在导入完把编码改回去，输出自始至终是一种编码。直接显示在终端里的输出不受影响。
- **重新加载模型撞上并发的首次加载，之后的请求一直用旧权重**：`POST /v1/models/{name}/reload` 与另一个请求触发的首次加载同时发生时，后加载完的那份（读的可能是换文件之前的权重）会留在缓存里。现在重新加载之后，正加载到一半的那次不会被留下。
- **文档里「改好 `configs/models.yaml` 再调一次 reload 就生效」的说法不成立**：`reload` 只重新读权重文件，不重新读配置；实测配置里的版本号改了之后调 `reload`，服务报告的仍是旧版本。使用文档与部署文档已改正，换模型的三种情况（只换权重文件 / 改了配置 / 新登记）各该调哪个接口见使用文档 3.1。
- **超限的图在被拒绝之前不再占内存**：分辨率上限原先在解码之后才校验，一张 137 KB 的 PNG（12000×12000）被拒绝之前先解码 872 ms、进程内存 50 → 853 MB。现在只读文件头就拒绝，耗时 0 ms，内存不变。
- **请求体有了总大小上限**：原先 300 MiB 的请求体会被全部收进内存（服务进程 62 → 1176 MB）之后才返回 413，声明了很大的长度却不发数据的请求会一直挂到客户端自己断开。现在超过上限（由 `OYE_MAX_IMAGE_BYTES` 自动推出，默认约 14.3 MiB）的请求体不再接收，同样的请求内存 62 → 78 MB。超限的上传文件、本地路径文件也不再先读进内存。
- **损坏的 PNG 不再能让服务占 2 GB 内存或崩溃**：OpenCV 4.13 按 PNG 数据块声明的长度先分配内存，一个 105 字节的损坏 PNG 让进程内存 28 → 2077 MB；帧数据损坏的动画 PNG 能让解码器段错误，整个服务进程退出。现在交给解码器之前先核对文件结构，这两种文件分别被拒绝、按静态图识别。把 21 种真实小图随机改坏共 690 万次交给解码入口，没有一次崩溃，进程内存最多涨 32 MB。
- **上传的模板图受分辨率上限约束**：原先 `POST /v1/templates` 上传超过 `OYE_MAX_IMAGE_PIXELS` 的图也能登记成功。
- **图片问题不再返回纯文本的 500**：文件头声明的尺寸超过解码器自身上限的图、空的上传文件，原先让解码器抛出的异常直接冒出去，调用方收到一段纯文本的 `500`。现在分别是 `413 IMAGE_TOO_LARGE` 与 `400 INVALID_IMAGE`。其他没预料到的内部错误也统一返回 `500 INTERNAL` 的 JSON 错误体（带 `request_id`，细节只写进服务日志）。
- **处理过一次文字识别请求后，访问日志就不再输出（paddlepaddle 2.6，即 Windows 上的锁定版本）**：paddle 在导入时把根日志器的级别改成了 WARNING，服务自己的 INFO 日志（每个请求一条的访问日志等）从此全部消失。真实服务实测：`/ready`、`/v1/ocr`、`/ready` 三个请求只有第一个有记录。现在本项目的日志级别不再跟着根日志器走。
- **Windows 上输出被重定向时，命令行一打印中文就崩溃**：`ocr-yolo serve > 日志文件`、被别的程序接管输出、作为服务运行时，Python 按系统代码页编码，英文系统（cp1252）写不出中文直接抛 `UnicodeEncodeError`——服务起不来，`ocr-yolo infer`、训练脚本、诊断脚本同样会崩；中文系统（GBK）遇到 GBK 以外的字符也一样。现在写不出的字符转义输出；`ocr-yolo infer` 的结果仍是合法 JSON，内容不丢。
- **服务关停瞬间还在排队的请求返回 500**：现在返回 503（`OVERLOADED`，带 `Retry-After`），调用方按「稍后重试」处理即可；关停之后才到的请求立即被拒，不再排队等到超时。
- **YOLO / OCR 输入通道顺序**：管线内部是 RGB，而 ultralytics 与 PaddleOCR 对数组输入按 BGR 处理，模型此前看到的是红蓝对调的图。真实模型实测同一张截图：yolov8n 自己读文件检出 4 个目标，经服务只检出 1 个且框有偏移；OCR 置信度与框位置有偏差。现在识别器在调库前转回 BGR，服务结果与库自己读文件的结果一致（新增 2 个真实模型冒烟用例守护）。**升级后 YOLO / OCR 的检出数量、置信度、坐标会与之前不同（与库的原生结果对齐）**，依赖具体数值的调用方请留意。取舍见 ADR 0012。
- **新机器 / CI 上全量依赖装不上**：仓库没有固定 Python 版本，`uv` 会挑机器上最新的解释器；而 paddlepaddle / torch 的预编译包总是晚于新 Python 发布，系统 Python 是 3.14（或没装 Python、由 uv 下载最新版）时 `uv sync --extra ocr --extra yolo` 直接失败。新增 `.python-version` 固定为 3.11（与 CPU 镜像一致，uv 自动下载），GPU 镜像显式设置 `UV_PYTHON=3.11`；3 个守门用例按锁文件里的实际预编译包范围校验。
- **GPU 上 YOLO 取结果报错**：结果张量先搬回主机内存再转 numpy，避免模型跑在 GPU 时 `TypeError`（CPU 实测等价；GPU 未实测）。
- **依赖声明平台化**:torch/torchvision(Windows shm.dll)与 paddlepaddle/albumentations(Windows OneDNN)的版本上界改用 `sys_platform == 'win32'` 限定,非 Windows 平台分叉到各自实测组合(Linux: torch 2.10.x / torchvision 0.25.x / paddlepaddle 3.3.x / albumentations 2.0.x,真实冒烟全绿);`uv sync` 不再把非 Windows 环境强行降级到 Windows 组合。clip git 依赖钉定 commit;`scripts/check.sh` 的 sync 改 `--inexact`,不再删除环境中多装的 OCR/YOLO 栈。新增 5 个声明守门测试(默认 215 全绿)。每条 pin 的来源问题与实测证据见 `docs/设计与决策.md` ADR 0009 归因表;Windows 侧 dry-run 已确认 torch/torchvision/paddlepaddle/albumentations 解析零变化。

## [0.3.0] - 2026-08-20

### 新增
- **MCP 服务封装（给 AI Agent 用）**：新增 `ocr-yolo mcp [--allow-root PATH]` 子命令，以 MCP stdio 方式把识别能力暴露成 7 个工具（ocr / detect / detect_open / match / recognize / list_models / list_templates），Claude Code 等 Agent 可直接调用本引擎"看"截图。双层结构（纯业务层零 SDK 依赖 + 装配薄层懒加载）；不暴露 unload/reload 运维操作；出参剔除 debug_image 保护 Agent 上下文；stdio 无网络面故不做 API Key，安全边界为 image_path 文件白名单（默认拒绝一切路径）。依赖官方 `mcp>=2,<3`（新 `mcp` extra，dev 同步纳入保证 CI 覆盖），契约测试用 2.0 原生内存传输做真实协议往返。新增默认测试 17 个（209 全绿）。取舍见 ADR 0008。
- **YOLO-World 开放词汇检测（第四种识别方式 `yolo_world`）**：传一组文字提示词（`classes`，如 `["red button", "health bar"]`）即可零训练检测，消掉「先标注再训练」的使用门槛。新增 `POST /v1/detect/open` 单方式接口；`/v1/recognize` 与 `/v1/recognize/upload` 支持 `methods` 含 `yolo_world` + `classes` 参数；`configs/models.yaml` 支持 `kind: yolo_world` 与 `default_classes` 登记（示例自带 `yolov8s-world`，权重首次使用自动下载）。提示词保序（下标即类别下标），结果缓存键纳入 `classes`，同图不同提示词互不串扰；开放词汇模型经模型锁串行推理，`set_classes` 与 `predict` 同锁执行并做同提示词 memo（CPU 实测省 ~200ms/次），并发不同提示词不串 label（ADR 0007，冒烟含专门守护用例）。`yolo` extra 抬升 `ultralytics>=8.3` 并显式声明 CLIP 文本编码器依赖（避免运行时联网 AutoUpdate）。新增默认测试 21 个、真实冒烟 2 个（共 10 个）。
- **AI 助手规则单源化**：`CLAUDE.md` 作为唯一规则源，`AGENTS.md` 只作为 Codex 入口引用 `CLAUDE.md`，不再复制规则正文，避免两份规范漂移；新增可复用 skill `skills/agent-rules-single-source`，便于在其他仓库落地同一规范。
- **自定义 YOLO 模型训练端到端教程**：`training/README.md` 重写为完整教程（采集 → 标注 → 组织数据集 → 训练 → 看懂结果 → 上线服务 → 迭代）；新增 `training/make_demo_dataset.py` 零标注合成数据集生成器（5 分钟 demo 通道）。CPU 实测全流程：40 轮训练 2.2 分钟、mAP50 两类均 0.995、自训模型经服务 `/v1/detect` 检出目标坐标偏差 <0.005。`train.py` 修复无 GPU 机器默认参数必崩的问题（默认自动选设备），训练完打印权重路径与上线三步提示。教程补充了 **AI 辅助标注优先** 的建议、`X-AnyLabeling` / `labelImg` 选型与 `predefined_classes.txt` 兼容说明；同时保留「预标注自举」流程：用第一版模型批量预标注（`yolo predict save_txt`），人工只修不画，实测预标坐标与真值偏差 <0.003。
- **`X-Request-ID` 响应头**：所有响应（成功与错误）都带该头，与 body 的 `request_id` 一致，便于调用方/网关做日志关联。
- **JSON 结构化访问日志**：每个请求记一条（method / path / status / elapsed_ms / request_id），与现有 JSON 日志同格式。
- **夜间真实模型冒烟流水线**：`.github/workflows/smoke.yml` 每日定时 + 手动触发跑 `pytest -m smoke`，缓存 uv 依赖、PaddleOCR 模型与 yolov8n 权重。
- **覆盖率门禁**：`scripts/check.sh` 的测试步骤加 `--cov-fail-under=85`（当前实测 88%），防覆盖率滑坡。
- **真实游戏截图固定回归**：`tests/fixtures/` 收录开源游戏 SuperTuxKart 的两张真实截图（菜单 + 竞速 HUD，Wikimedia Commons，CC BY-SA 4.0，来源见该目录 README）。默认套件新增"从菜单截图裁真实按钮再找回"的模板匹配回归与防爆炸保护回归；冒烟套件新增真实 PaddleOCR 读 HUD 文字（计时器/圈数/赛道名）、读菜单标签、真实 yolov8n 检出画面角色 3 个用例。测试 143→148（默认 140 + 冒烟 8），全部通过。

### 变更
- **外来样例图归因补齐**：`tests/fixtures/README.md` 对 SuperTuxKart 截图样例补齐作者、原始日期、Wikimedia Commons 来源、CC BY-SA 4.0 许可链接与入库修改说明；README 与项目说明增加归因入口。
- **expected.json 字段规范**：`tests/fixtures/` 的期望结果文件统一字段结构（`scene`/`scene_size`/`description` + 按方法分组的 `expectations`），3 个既有文件迁移到位；新增 `scripts/gen_expected.py` 对样例图跑真实识别生成期望草稿，保证"期望值出自真实运行"。规范写入 `tests/fixtures/README.md`。
- **bug 修复日志改为长期文档**：迁移至 `docs/bug修复日志.md`（倒序累积，现象/根因/修法/验证），`plan/` 目录今后只放计划类文档；文档同步策略与 Bug 修复策略正式写入 `CLAUDE.md`。
- **跨机共享的项目记忆**：新增根目录 `MEMORY.md`（工作偏好 + 跨会话注意事项），由 `CLAUDE.md` 经 `@MEMORY.md` import 自动加载，随 git 在多台电脑间同步。
- **本地工具配置隔离**：`.claude/`、`.agent/`、`.agents/`、`.codex/`、`.Codex/` 统一视为本机私有目录，只放权限、缓存、机器路径等内容，不跨工具同步、不入库。

### 修复
- **OCR/YOLO Windows 运行时依赖**：OCR extra 锁定 `paddlepaddle>=2.6,<3` 与 `albumentations<2`，修复 PaddleOCR 2.x 在新解析依赖组合下的 OneDNN 运行时错误和间接触发 `torch shm.dll` 的问题；服务启动与真实上下文装配时预加载 `torch`，修复 `/v1/detect` 工作线程懒加载以及“先 `/v1/ocr` 后 `/v1/recognize` 跑 YOLO”两类 `shm.dll` 失败。新增 5 个默认测试，默认测试 166→171。
- **全量依赖安装可用性**：`ocr` extra 显式补充 `setuptools>=70`，避免 PaddleOCR 在精简虚拟环境中导入失败；`yolo` extra 固定到当前 Windows 已验证可导入的 `torch 2.5.x` / `torchvision 0.20.x` 组合，避免新解析到的 PyTorch 版本触发 `shm.dll` 加载失败。
- **可选依赖错误契约**：未安装 OCR/YOLO 可选依赖时不再裸抛 `ModuleNotFoundError` 导致 ASGI 500 堆栈；`/v1/ocr` 缺 `paddleocr`、YOLO 缺 `ultralytics` 统一返回 `503 DEPENDENCY_NOT_INSTALLED`，并在 `details.install` 给出 `uv sync --extra ocr/yolo` 安装命令。新增 3 个默认测试，默认测试 163→166。
- **工程收口修复批次**：结果缓存键保留 `methods` / `templates` 原始顺序，避免 `merge=priority` 等顺序敏感请求串缓存；Docker 镜像显式带上开箱 demo 小体积 fixture，根目录 `.dockerignore` 才作为真实构建上下文过滤规则；API Key 401 与请求校验 422 统一返回 `{request_id,error_code,message,details}`；运行配置补充范围约束；`/v1/recognize/upload` 补齐 `roi/debug/cache/merge` 字段；Windows 路径白名单比较支持大小写不敏感路径。新增 14 个默认测试，默认测试 149→163（含冒烟共 171）。
- **upload 解码前限额补齐**：`/v1/recognize/upload` 现在与 base64/path 输入一致，先校验 `max_image_bytes` 再解码，超限返回 `413 IMAGE_TOO_LARGE`。
- **单方式接口请求体简化**：`/v1/detect` 可只传 `image + model`，`/v1/match` 可只传 `image + templates`，不再强制额外传 `methods`；旧请求格式继续兼容。新增 3 个契约测试，默认测试 146→149（含冒烟共 157）。

## [0.2.1] - 2026-06-10

> 全量代码校验后的集中修复批次，计划见 `plan/2026-06-10-代码校验修复计划.md`,逐条修复记录见 `docs/bug修复日志.md`。

### 修复
- **错误响应 `request_id` 恒为 `"-"`**：request_id 改在 async 中间件绑定（线程池里绑定的 contextvar 传不回异常处理器），4xx/5xx 响应现在带真实 request_id，可关联日志排查。
- **`/v1/recognize/upload` 传非法参数返回裸 500**：非法 `methods`、yolo 缺 `model` 等现在与 JSON 接口一致返回 422 + 校验详情。
- **指标遗漏失败请求**：超时/过载/识别异常现在记入 `oye_requests_total{status="error"}`，此前只统计成功。
- **解压炸弹防护**：图片字节上限改在解码前校验（base64 与本地路径两条加载路径），恶意小文件无法再先吃光内存。
- **模板匹配候选框爆炸**：模板未配置相似度门槛时借用的全局门槛设 0.5 下限 + 每缩放档候选 top-200 截断；显式配置的门槛不受影响。设计见 ADR 0005。
- **超时后背压失真**：并发槽位改在任务真正结束时归还，超时的僵尸任务不再提前释放名额放新请求涌入。设计见 ADR 0006。
- **依赖前向兼容**：锁定 `paddleocr>=2.7,<3`（3.x 移除了现用 API，新装环境会启动失败）。

### 变更
- **性能**：结果缓存键改为哈希原始压缩字节（免去对解码后大数组做 sha256）；模型注册表改 per-name 加载锁（慢加载不再阻塞其他模型取用）；模板匹配（线程安全）不再被模型锁串行；upload 接口消除重复解码；模板灰度图按名缓存。
- **清理**：移除从未生效的 `OYE_WARMUP` 配置；API Key 改常数时间比较；服务关停时正确关闭推理线程池；JSON 日志增加 UTC 时间戳 `time` 字段；`serve` 在候选端口全被占用时明确报错（此前静默用必然失败的端口）。
- 测试新增 16 个（默认 122→138，含真实冒烟共 143 个，全部通过）。

## [0.2.0] - 2026-06-09

### 新增
- **资产配置改为 `.example` 模板模式**：`configs/models.yaml`、`configs/templates.yaml` 不再入库(改为 gitignore)，改为入库 `*.yaml.example` 模板(含 `yolov8n`/`demo_block` demo)。`config_loader` 在实际文件不存在时**自动回退**读取 `.example`，因此装完仍开箱即用；用户 `cp` 一份改自己的配置则不会与上游冲突、不会误提交。新增 3 个回退测试(默认测试 119→122，共 127 全绿)。
- 初始化项目脚手架：README、CLAUDE.md、贡献指南、行为准则、许可证、ADR 模板。
- 视觉识别服务设计文档（spec）与分阶段实现计划。
- 开发主线文档 `docs/DEVELOPMENT.md`（文档地图 + 进度表 + 约定速查）。
- CLAUDE.md 增补「文档引用规则」与「报错必修」强制规则；README 增设「开发文档」入口。
- 文档分类整理:`docs/specs`、`docs/plans`、`docs/adr`,并新增 `docs/README.md` 文档中心索引。
- **视觉识别服务首版骨架(22 个任务,全 TDD)**:
  - 工程脚手架(uv + pyproject + ruff/mypy/pytest)、集中配置 `settings`、统一错误契约 `errors`、数据模型 `schemas`。
  - 图片加载(base64/本地路径白名单防穿越)与预处理(通道统一、输入上限、ROI 裁剪与坐标回映射)。
  - 识别器统一抽象 + 三识别器:模板匹配(多尺度 + 归一化 SAD + NMS)、PaddleOCR、YOLO(均重依赖懒加载)。
  - 模型注册表(懒加载 + LRU + 卸载/重载)与模板库(加载缓存 + 版本)。
  - 并发工作池(有界池 + 每模型锁 + 背压 503 / 超时 504)、结构化日志 + request_id。
  - FastAPI `/v1` 路由(ocr/detect/match/recognize/upload/models/templates/health/ready)、API Key 鉴权、依赖注入与可注入 fake。
  - CLI(`serve`/`infer`)、隔离训练入口 `training/`、CPU/GPU Dockerfile、pre-commit 质量门禁。
  - 测试:单元 + HTTP 契约 + golden/smoke 约定,81 个测试全绿。
- 架构决策记录 ADR 0002:模板匹配采用归一化 SAD 置信度。
- 移除全部第三方 Claude Code 插件引用(保留 claude-hud),文档去除插件相关命名。
- 新增**使用指南** `docs/guide/`:快速开始、小白操作文档、使用文档(API/CLI/配置/错误码)、部署文档(本地/Docker/调优)、项目详细文档(流程/核心技术/架构);完善 README 的快速开始/使用方法/部署。
- `uv.lock` 纳入版本管理(锁定依赖版本)。
- 文档收敛:整合为 6 个中文文件名文档(项目说明/快速开始/使用文档/部署文档/设计与决策/开发说明),移除分散的 guide/specs/plans/adr 目录。
- **测试改造为真实数据**:移除全部假识别器(`FakeRecognizer`),契约/管线/模板测试改用真实 `TemplateRecognizer` + 真实图;新增真实模型冒烟测试(真实 PaddleOCR / yolov8n / 模板 HTTP 端到端);写入「测试用真实数据(强制)」规则与 `.env.example`。
- `debug=true` 时返回识别结果的**标注图**(在原图上画框,base64 PNG)。
- 新增**模型热管理 HTTP 接口**:`POST /v1/models/{name}/unload`、`POST /v1/models/{name}/reload`(不重启切换/刷新模型)。
- 新增 **golden 真实样例回归测试**(`tests/fixtures/` 提交确定性样例图 + 期望结果)。
- 新增**持续集成**:`scripts/check.sh`(门禁单一事实来源)、`Makefile` 快捷命令、`.github/workflows/ci.yml`(GitHub Actions),并说明 Gitee Go 接入方式。
- 新增 **Prometheus 指标端点** `GET /metrics`:各识别方法的请求数与推理累计耗时(零额外依赖,文本暴露格式)。
- **Docker 改用 uv**:CPU/GPU 镜像由 `pip install` 改为 `uv sync --frozen --no-dev --extra ocr --extra yolo`,按 `uv.lock` 安装,与开发/CI 同工具链、版本可复现、构建更快。
- 新增**可插拔结果缓存(默认关闭)**:`OYE_RESULT_CACHE_SIZE=0` 时核心管线零开销、行为与现状一致;开启后对相同图 + 参数的请求命中缓存直接返回。支持请求级三模式 `cache`(`auto`/`refresh`/`off`)、`from_cache` 字段与 `X-Cache` 响应头(HIT/MISS/BYPASS)、TTL 过期与 LRU 淘汰;模型 `unload`/`reload` 自动清空缓存;新增指标 `oye_cache_events_total{event="hit|miss"}`。设计见 ADR 0003。
- 新增 **`/recognize` 可插拔多方法合并策略**:`RecognizeRequest.merge`(`none`/`priority`/`dedup`/`concat`,默认 `none` 即现状,`merged=None`)、`RecognizeResponse.merged` 统一检测列表。`priority` 按 `methods` 顺序命中即停(省后续算力)、`dedup` 跨方法 NMS 去重(IoU ≥ 0.5)、`concat` 按置信度降序汇总;仅 `/recognize` 生效,单方法端点不受影响。与结果缓存兼容(缓存键含 `merge`、`merged` 进缓存,不同策略不串味)。设计见 ADR 0004。

### 修复
- **本地路径传图绕过文件大小限制**:`load_from_path` 现在返回原始字节用于大小校验,修复了 `OYE_MAX_IMAGE_BYTES` 对本地路径传图无效的问题。
- **OCR 的 `auto` 设备设置被忽略**:`OYE_DEVICE=auto` 时 OCR 现在正确检测 GPU 可用性,而非始终走 CPU。
- **OCR 引擎懒加载竞态**:加入双重检查锁,防止并发首次调用时重复创建引擎实例。
- **base64 图片双重解码浪费**:重构 `_load_bytes_and_image`,base64 只解码一次同时获得原始字节和图像。

### 变更
- 文档同步:`项目说明`/`使用文档`/`部署文档`/`开发说明`/`设计与决策` 更新真实数据测试、新端点(`/metrics`、模型热管理)、debug 标注图、Docker(uv)等;去除过时的 fake/计数描述。
- **全量文档小白友好化改写**:6 个核心文档 + README 全部重写为通俗易懂的简体中文,去除大量专业术语（如 LRU/NMS/IoU/背压/依赖注入/pydantic 等）,改用大白话解释,保持技术准确性。README 路线图更新为实际完成状态。
- 开发说明新增"需要手动测试的部分"清单,标注出自动化测试无法覆盖的 5 个功能点。
- **文档体系梳理**：消除使用文档、接口集成指南、快速开始之间的大量重复内容。接口集成指南精简为纯代码指南(862→300行)；快速开始合并两个版本为单一流程(403→110行)；各文档职责明确，互相引用而非重复。Swagger `/docs` 页面已有完整中文描述，作为字段参考的权威来源。
- **开箱即用体验优化**：`configs/templates.yaml.example` 预置 `demo_block` 示例模板(指向仓库自带 golden 图片)、`configs/models.yaml.example` 预置 `yolov8n` 通用检测模型(含 COCO 常用类名),安装完即可发请求验证(靠自动回退读 `.example`)。
- **快速开始文档重构**：模板匹配(零额外依赖)替代 OCR 成为首个体验步骤；示例改为跨平台 Python 代码(不再依赖 `base64` shell 命令)；新增 pip 备选安装方案；新增 Python 集成示例。
- 使用文档加强 `/v1/ocr` 与其他接口请求格式差异的警示。
- README 使用方法改为 Python 示例 + 模板匹配优先展示。
- 新增 **接口集成指南**（`docs/接口集成指南.md`）：面向平台对接的 Python 客户端类（纯标准库、零依赖）+ 调用示例 + 重试策略 + 完整对接示例。
- `ocr-yolo serve` 启动时**自动检测端口占用**：默认端口 8000 被占时自动尝试 8001~8009，找到空闲端口后提示并使用。
- 启动时打印 `http://localhost:端口/docs` 地址（不再显示 `0.0.0.0`，Windows 浏览器无法访问）。
- 访问根路径 `/` 自动跳转到 `/docs` 接口文档页面（之前返回 404）。

[未发布]: https://gitee.com/xiaozai-van-liu/OcrYoloEngine/compare/v0.4.0...HEAD
[0.4.0]: https://gitee.com/xiaozai-van-liu/OcrYoloEngine/compare/v0.3.0...v0.4.0
[0.3.0]: https://gitee.com/xiaozai-van-liu/OcrYoloEngine/compare/v0.2.1...v0.3.0
[0.2.1]: https://gitee.com/xiaozai-van-liu/OcrYoloEngine/compare/v0.2.0...v0.2.1
[0.2.0]: https://gitee.com/xiaozai-van-liu/OcrYoloEngine/releases/tag/v0.2.0
