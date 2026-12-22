# Bug 修复日志（长期）

> 本文件**长期累积**所有 bug 修复记录:新批次追加在最上方(倒序)。
> 每条记录按「现象 → 根因 → 修法 → 验证」组织;配套流程规则见 CLAUDE.md「Bug 修复策略」。
> 修复批次的方案计划放 `plan/` 目录,本文件只放修复结果记录。

---

## 2026-12-21 稳健性与训练工具链批次（v0.4.0）

> 配套计划:`plan/2026-12-21-稳健性与训练工具链批次.md`。

### 新机器 / CI 上全量依赖装不上:解释器版本没有固定

- **现象**:在 GitHub Actions 上触发冒烟流水线,`uv sync --extra dev --extra ocr --extra yolo` 直接失败:`Distribution paddlepaddle==3.3.1 can't be installed because it doesn't have a source distribution or wheel for the current platform`,提示当前是 CPython 3.14,而 paddlepaddle 3.3.1 只有 cp311 / cp312 / cp313 的包。同一条命令在任何「系统 Python 是 3.14」或「没装 Python、由 uv 下载最新版」的机器上都会失败,包括快速开始里的全量安装;GPU 镜像的基础镜像不带 Python,构建时由 uv 下载,按同样的逻辑也会失败(本机没有 Docker,未实测)。夜间冒烟自 2026-10 下旬起因仓库 60 天无提交被 GitHub 自动停用,所以一直没暴露。
- **根因**:`requires-python = ">=3.11"` 没有上界,仓库里也没有 `.python-version`,uv 于是挑机器上(或可下载的)最新解释器。锁文件是全平台解析,不检查每个 Python 版本有没有对应的预编译包;而 paddlepaddle / torch 没有源码分发,新 Python 发布后要过一段时间才有包。锁文件里的实际覆盖范围:Linux / macOS 分叉是 cp311~cp313(paddlepaddle 3.3.1),Windows 分叉只有 cp311~cp312(paddlepaddle 2.6.2、torch 2.5.1、torchvision 0.20.1)——三个平台都能装的只有 3.11 和 3.12。
- **修法**:新增 `.python-version` 固定为 `3.11`(与 CPU 镜像的 `python:3.11-slim` 一致;uv 的 sync / run / venv 都按它选解释器,机器上没有就自动下载);`docker/Dockerfile.gpu` 显式设置 `UV_PYTHON=3.11`。`requires-python` 不加上界:基础安装(HTTP 服务 + 模板匹配)在 3.14 上是好的,不该因为可选依赖缺包而禁掉。快速开始与 README 同步改为「Python 由 uv 自动下载,不用自己装」。
- **验证**:`tests/unit/test_dependency_declarations.py` 新增 `test_pinned_python_has_wheels_for_every_locked_heavy_dependency`(真实读 `uv.lock` 里 torch / torchvision / paddlepaddle 每个版本的 wheel 文件名,断言固定的版本在所有平台分叉的覆盖范围内)、`test_pinned_python_satisfies_requires_python`、`test_docker_images_use_the_pinned_python`,先红(3 failed)后绿。本机按 3.11 重建环境后全量门禁通过(295 passed, 1 skipped)。GitHub Actions 上复跑:CI 通过;冒烟流水线自动下载 CPython 3.11.18,装上 paddlepaddle 3.3.1 / torch 2.10.0 / ultralytics 8.4.60,**12 passed**。GPU 镜像的改动未实测(无 Docker 环境)。

### GIL 诊断脚本在推理很快的环境里误判

- **现象**:`scripts/probe_gil.py` 在 Linux(paddlepaddle 3.3.1)上报「ocr:单次推理 180 ms;其他线程最长停顿 93 ms,被卡住累计 157 ms → 推理期间会释放 GIL」。被卡住的时间占了推理的 87%,结论却是「会释放」。
- **根因**:判据是「最长一次停顿超过 100 ms」。本机一次 OCR 要 840~1160 ms,单次停顿能到 400~500 ms;Linux 上同一张图只要 180 ms,单次停顿到不了 100 ms。判据依赖推理的绝对耗时,换个更快的环境就失效。
- **修法**:改按占比判断——被卡住的累计时长 ÷ 推理耗时,不低于 50% 判定「大部分时间占着 GIL」,不高于 10% 判定「会释放」,其间为「一部分时间占着」;多轮取占比最高的一轮,输出里同时打印占比。
- **验证**:替代环境实跑,OCR 被卡住 817 / 840 ms(97%)→ 占着;YOLO、模板匹配 0% → 会释放。按新判据,Linux 那组数字(157 / 180 ms,87%)落在「占着」一档;冒烟流水线每次运行都会把这份诊断写进摘要页。

### 排队等同一个模型的请求占住工作线程

- **现象**:服务只有 2 个工作线程时,3 个打到同一个模型的请求(1 个在跑、2 个排队)就能让别的模型的请求无线程可用,一直等到前面的跑完。默认 4 个工作线程时,4 个 OCR 请求就能让模板匹配、YOLO 请求全部卡住。
- **根因**:`InferenceExecutor` 先把任务丢进线程池,任务在工作线程里再去等模型锁——排队的请求各占一个工作线程干等。
- **修法**:并发名额改在**调用线程**里等(它本来就在阻塞等结果),拿到名额才进线程池;名额与过载槽位都在任务真正结束时归还(含超时后还在跑的任务)。同时把「是否串行」推广为「每个模型键最多同时跑几个」(`max_concurrency`),给工作进程池这类识别器用。
- **验证**:`test_waiters_for_busy_model_do_not_occupy_pool_workers`(改动前:别的模型的任务等满 2 秒超时;改动后立刻执行)、`test_max_concurrency_limits_parallel_tasks_per_key`、`test_request_waiting_for_model_turn_times_out_and_returns_slot`。

### 服务关停瞬间还在排队的请求返回 500

- **现象**:服务关停时,正在排队的请求拿到的是 500(`INTERNAL`),日志里是 `CancelledError` 或线程池的 `RuntimeError: cannot schedule new futures after shutdown`;测试里偶发「线程里有未处理异常」的警告。
- **根因**:执行器关停时只是把线程池关了,排队中的请求被取消,异常原样往上抛。
- **修法**:关停时排队的请求统一返回 503(`OVERLOADED`,`retry_after: 1`,消息「服务正在关停」);关停之后才到的请求在入口处直接拒绝,不再去排队等模型轮次(否则会一直等到超时)。
- **验证**:`test_requests_pending_at_shutdown_get_clean_503`(先红:`应为 EngineError,实际 CancelledError()`;后绿,连续多轮无警告)。

### OCR 推理占着 GIL:同进程的其他请求被拖慢,OCR 自己也无法并行

- **现象**:有 OCR 持续在跑时,同一个服务进程里的模板匹配请求(1080p 单模板)中位延迟:Linux 124 → 287 ms,Windows 220 → 441 ms,macOS 95 → 872 ms。OCR 并发请求只能排队,吞吐不随并发数增长。
- **根因**:PaddleOCR 推理期间几乎全程不释放 GIL(Linux + paddlepaddle 3.3.1 实测被卡住 84%~89%,macOS + 2.6.2 实测 97%);这是 paddle 的 Python 绑定决定的。YOLO 与模板匹配是 0%。
- **修法**:新增与具体识别器无关的进程宿主 `recognizers/isolated.py::ProcessIsolatedRecognizer`,新配置 `OYE_OCR_WORKERS`(默认 0 = 进程内,行为不变;N = N 个独立工作进程)。设计与取舍见 ADR 0013:`spawn` 启动、懒启动、图像经管道原样传送、错误契约不变、工作进程失联与超时的处理、不留孤儿、不碰标准输入输出。
- **验证**:
  - 默认套件用真实的 `TemplateRecognizer` 跑在真实子进程里验证全部机制(`tests/unit/test_isolated_recognizer.py` 26 个用例:结果一致、懒启动与复用、并发分进程、空闲时被杀无感重建、推理中途被杀、送达前失联重发、被挂起到点被杀、超时杀进程、关停、父进程被强杀后自行退出、标准输入输出隔离、日志格式等);HTTP 层 `tests/contract/test_isolated_service.py` 5 个用例(响应与进程内逐项相同、错误体一致、没装依赖时不起进程)。
  - 做过一轮变异检查(逐个去掉一处保护逻辑,看对应用例会不会失败,共 11 处):
    - 7 处使对应用例失败:标准输入改指空设备、标准输出的文件描述符改指 stderr、请求送达前失联的重发、关停时结束正在推理的工作进程、超时后结束工作进程、ROI 视图转成连续内存再发送、依赖预检(最后这条原先测不到,给 `stats()` 加了 `spawned` 计数后才测到)。
    - 去掉发送阶段的看门狗时用例直接挂住——证明没有它,被挂起的工作进程会让请求永久阻塞。
    - 3 处去掉后用例仍然通过:`sys.stdout = sys.stderr`、取用空闲工作进程时的存活检查、父进程关闭子进程一端的管道句柄。逐个分析过,都是与其他保护等效的冗余层(比如文件描述符级的重定向已经盖住了 `sys.stdout`),保留,不为它们单独造用例。
  - 真实 PaddleOCR 冒烟(Linux、Windows 在 GitHub Actions,macOS 在替代环境,均通过):`test_ocr_process_isolation_matches_in_process_real`(结果与进程内逐条相同,4 路并发恰好用到 2 个工作进程)、`test_mcp_stdio_with_real_ocr_keeps_stdout_protocol_only`(MCP stdio 的标准输出只有协议消息)。
  - 实测(`scripts/bench_ocr_isolation.py`,真实服务进程;延迟 ms,吞吐 次/秒。Linux 与 Windows 出自同一次流水线运行,macOS 是开发机、测量时不空闲):

    | 环境 | 指标 | 进程内 | 1 个进程 | 2 个进程 | 4 个进程 |
    |---|---|---|---|---|---|
    | Linux(AMD EPYC 9V74 的 4 个核,paddlepaddle 3.3.1) | 模板匹配单独跑 中位 | 124 | 129 | 127 | 129 |
    | | 混合时模板匹配 中位 / P95 | 287 / 319 | 171 / 209 | 231 / 270 | 184 / 224 |
    | | OCR 单路 中位 | 123 | 133 | 126 | 202 |
    | | OCR 4 路并发 吞吐 | 7.93 | 7.96 | 9.35 | 10.91 |
    | | 首个 OCR 请求(秒) | 2.0 | 3.2 | 3.0 | 3.6 |
    | Windows(AMD EPYC 的 4 个核,paddlepaddle 2.6.2) | 模板匹配单独跑 中位 | 220 | 218 | 219 | 223 |
    | | 混合时模板匹配 中位 / P95 | 441 / 516 | 280 / 288 | 283 / 302 | 288 / 303 |
    | | OCR 单路 中位 | 185 | 185 | 185 | 187 |
    | | OCR 4 路并发 吞吐 | 5.70 | 5.70 | 7.19 | 7.58 |
    | | 首个 OCR 请求(秒) | 3.8 | 5.7 | 5.7 | 6.0 |
    | macOS(i7-8700B 6 核 12 线程,paddlepaddle 2.6.2) | 模板匹配单独跑 中位 | 95 | 96 | 96 | 96 |
    | | 混合时模板匹配 中位 / P95 | 872 / 1218 | 111 / 176 | 122 / 145 | 122 / 141 |
    | | OCR 单路 中位 | 856 | 858 | 859 | 853 |
    | | OCR 4 路并发 吞吐 | 1.17 | 1.18 | 2.12 | 3.20 |
    | | 首个 OCR 请求(秒) | 4.5 | 5.4 | 未测 | 未测 |

    「4 个进程」一列:Linux 与 Windows 是每个进程限 1 个推理线程(`OYE_OCR_WORKER_THREADS=1`),macOS 的 paddle 构建不支持线程数配置,是 4 个进程不配线程数。
  - 流水线的机器每次分到的 CPU 型号不同,Linux 一共跑过三轮,方向一致、绝对值不同:混合时模板匹配中位(进程内 → 1 个进程)分别是 287 → 171、336 → 221、356 → 215 ms;OCR 4 路并发吞吐(进程内 → 2 个进程 → 4 进程 × 1 线程)分别是 7.93 → 9.35 → 10.91、4.96 → 7.88 → 9.12、6.60 → 7.62 → 8.28。第二轮进程内的 4.96 低于它自己 2 路并发的 6.55,是那一轮的波动,不作为依据。Windows 两轮六种配置的读数很接近(混合时 441 → 280 与 471 → 282;4 路并发吞吐 5.70 → 7.19 与 5.73 → 7.18)。
  - **局限**:4 核的机器上,2 个工作进程的 OCR 并发吞吐只比进程内高 15%~26%,「4 个进程 × 1 个线程」高 25%~38%(进程内模式下 OCR 本来就用到约 2 个核);核数多、OCR 是单线程的环境收益才大(macOS 上 4 个进程是进程内的 2.7 倍)。混跑时开 2 个进程反而不如 1 个(Linux 三轮都是:231 对 171、302 对 221、306 对 215 ms)——4 个核被两个 OCR 占满了。只开 1 个工作进程时,混跑的 OCR 吞吐会略降(Linux 4.98 → 4.01):之前 OCR 靠占着 GIL 抢走了别的请求的时间,现在是公平分 CPU。隔离后单次 OCR 的耗时不变或略增(三轮:123 → 133、151 → 151、154 → 160 ms)。
  - 内存(Linux):进程内模式服务进程约 1800 MB;隔离后服务进程约 740~775 MB,每个 OCR 工作进程约 1580~1620 MB。macOS(paddlepaddle 2.6.2):进程内约 690 MB;隔离后服务进程约 150~245 MB,每个工作进程 450~690 MB(几次测量差别大,开发机内存吃紧时系统会压缩内存)。Windows 未测内存。
  - 首个 OCR 请求(模型已下载好)在进程内模式下也要加载模型;隔离模式多出启动工作进程的时间,三个平台实测多约 1~2 秒(见上表)。

### OCR 放进工作进程后单次推理反而变慢:加载顺序不同

- **现象**:第一次在 Linux 锁定依赖环境跑基准,`OYE_OCR_WORKERS=1` 时 OCR 单路中位延迟从 134 ms 变成 221 ms。
- **根因**:服务进程为了 Windows 上的 DLL 顺序,一直是先加载 torch 再加载 paddle;这个顺序在 Linux 上顺带让 PaddleOCR 用上了多个核,而工作进程当时只在 Windows 上先加载 torch。逐项实测(每种情形各起一个全新的进程)见 ADR 0013 的表:不先加载 torch 时 PaddleOCR 默认单线程(169~190 ms),先加载则 110~118 ms。另外确认了两件事:PaddleOCR 2.x 的 `cpu_threads` 只在 `enable_mkldnn` 打开时才生效(上一批次「`cpu_threads` 6 / 10 / 12 无差别」的原因);在先加载过 torch 的进程里,这套配置白占 CPU 而不提速。
- **修法**:工作进程不配线程数时,在所有平台上都与服务进程内保持相同的加载顺序。另加 `OYE_OCR_WORKER_THREADS`(默认 0 = 不配置):配了就按给定线程数加载引擎、不预先加载 torch(Windows 除外),加载后用一张带文字的小图自检,当前 paddle 构建不支持(构造时报错或推理时报错)就告警并回退。
- **验证**:修后 `OYE_OCR_WORKERS=1` 的 OCR 单路中位与进程内基本一致(流水线四轮,进程内 / 1 个进程:78 / 77、151 / 151、154 / 160、123 / 133 ms)。`tests/unit/test_ocr_engine_options.py` 5 个用例(默认参数不变、生效、构造时报错回退、推理时报错回退、GPU 上忽略);真实 PaddleOCR 冒烟 `test_ocr_worker_threads_real`(每种配置各起一个全新的进程:Linux 上必须生效,识别结果与不配时一致;macOS 的 2.6.2 走回退)、`test_service_logs_survive_real_ocr_load`(真实 `ocr-yolo serve` 进程,结论能在服务日志里查到)。线程数的实际效果:Linux 上配 2 个线程与不配耗时相同(128 / 133 ms),配 1 个线程单次变慢到 202 ms 但 4 个进程的并发吞吐最高(10.91);Windows 上配置生效但耗时不变(185~187 ms);macOS 回退。

### 处理过一次 OCR 请求后,服务的 INFO 日志全部消失(paddlepaddle 2.6)

- **现象**:Windows 上跑真实模型冒烟时,OCR 工作进程里「线程数配置已生效」这条 INFO 日志怎么都看不到。顺着查下去,在真实服务进程里复现出更严重的问题:依次请求 `/ready`、`/v1/ocr`、`/ready`,访问日志只有第一条——第一次 OCR 请求之后,每个请求一条的访问日志再也不出现。
- **根因**:paddlepaddle 2.6.2(Windows 的锁定版本)的 `paddle.distributed.utils.log_utils.get_logger(log_level, name="root")` 默认取的就是根日志器,`paddle.distributed` 下好几个模块在导入时调用它,最后一次把根日志器的级别设成 WARNING。本项目的日志器都没有单独设级别,跟着根日志器走,INFO 记录从此全被丢弃。paddlepaddle 3.3.1(Linux 的锁定版本)没有这个行为,所以 Linux 上一直没暴露。
- **修法**:`setup_logging` 把级别单独钉在 `ocr_yolo_engine` 命名空间上,不再跟着根日志器走。OCR 工作进程启动时也调用同一个 `setup_logging`,日志格式与服务进程一致。
- **验证**:`test_service_info_logs_survive_third_party_changing_root_level`(在全新的进程里逐行照做 paddle 的操作,先红后绿);真实 paddle 上 `test_service_logs_survive_real_ocr_load[0]`(替代环境 paddlepaddle 2.6.2 先红:访问日志只有 `/ready` 一条;修后三条都在。Windows 与 Linux 流水线通过)。

### Windows 上输出被重定向时,一打印中文就崩溃

- **现象**:第一次在 Windows 上跑默认测试,`training/make_demo_dataset.py` 的 3 个用例失败:`UnicodeEncodeError: 'charmap' codec can't encode characters`。同样的问题存在于 `ocr-yolo --help`、`ocr-yolo serve`(启动提示是中文,服务直接起不来)、`ocr-yolo infer`(结果 JSON 里有中文)和各个诊断脚本。
- **根因**:Windows 上标准输出被重定向(写文件、被别的程序接管、作为服务运行)时,Python 用系统 ANSI 代码页编码:英文系统是 cp1252,写不出中文;中文系统是 GBK,遇到 GBK 以外的字符同样会抛异常。
- **修法**:新增 `console.make_stdout_safe()`,写不出的字符改为 `\uXXXX` 转义输出(不改变原有的输出编码,免得中文 Windows 上按系统代码页读输出的调用方乱码);`ocr-yolo infer` 的 JSON 在编码容不下时整体退回 ASCII 转义写法,仍是合法 JSON、内容不丢。`cli.main`、`scripts/` 与 `training/` 的入口都接入(`training/` 用目录内自带的 `_common.py`,不引用服务代码)。
- **验证**:`tests/unit/test_console_encoding.py` 5 个用例,用 `PYTHONIOENCODING=ascii` 的真实子进程在任何平台上复现(先红:5 个全是 `UnicodeEncodeError`;后绿)。Windows 流水线默认测试通过(344 passed, 4 skipped)。

### 超限的图先完整解码、再被拒绝

- **现象**:一张 137 KB 的单色 PNG(12000×12000)发给服务,返回 `413 IMAGE_TOO_LARGE` 之前先花 872 ms,进程峰值内存 50 → 853 MB。6000×6000 的单色图存成 WebP 只有 1.4 KB、GIF 27 KB、JPEG 2000 0.6 KB,解码分别让内存涨到 271 / 501 / 572 MB。刚超上限的 4097×4096 PNG(16 KB)也要先占 97 MB。
- **根因**:`pipeline_runner` 先 `decode_image_bytes` 再 `enforce_limits`,分辨率上限在解码之后才比较。解码前只有字节上限,而文件大小与解码内存没有固定关系。
- **修法**:新增 `image/probe.py`,只读文件头取出声明的宽高(PNG / JPEG / BMP / GIF / WebP);`decode_image_bytes(data, max_pixels=...)` 先按声明的尺寸校验,超限直接抛 `IMAGE_TOO_LARGE`(`details.pixels` 是声明的像素数),解码之后再按实际尺寸复核一次。`enforce_limits` 没有调用方了,删除。
- **验证**:`tests/unit/test_image_probe.py`(各格式各种编码变体的尺寸与真实解码结果逐一对照;文件头被随机改坏时,放行的文件解出的像素数不超过预检读到的)、`tests/unit/test_input_limits.py`、`tests/contract/test_input_limits_contract.py`。实测同一张 12000×12000 的 PNG:拒绝耗时 0 ms,内存 48 → 48 MB。

### 解码器抛异常、空文件:调用方收到一段纯文本的 500

- **现象**:文件头声明 40000×40000 的 PNG(0.2 KB)、空的上传文件,服务返回 `500 Internal Server Error` 纯文本,没有 `error_code`,也没有 `request_id`。
- **根因**:声明的像素数超过 OpenCV 自己的上限(2^30)时 `cv2.imdecode` 抛 `cv2.error`,空缓冲区同样抛异常;`decode_image_bytes` 只处理了「返回空」这一种失败。另外,任何没被预料到的异常都会原样冒到 ASGI 服务器,由它回一段纯文本。
- **修法**:`decode_image_bytes` 把空内容、`cv2.error` 都转成 `EngineError`(解码器因为尺寸拒绝的归 `IMAGE_TOO_LARGE`,其余归 `INVALID_IMAGE`)。请求上下文中间件兜住所有未预期的异常:完整堆栈写进服务日志,调用方收到统一的 `500 INTERNAL` 错误体(带 `request_id`,不带内部细节)。
- **验证**:契约测试 `test_resolution_beyond_the_decoder_limit_returns_413_not_500`、`test_empty_upload_returns_400`、`test_unexpected_error_returns_unified_500`(实现之前这三种情况得到的都是纯文本 500)。

### 上传的模板图没有分辨率上限

- **现象**:`POST /v1/templates` 上传一张超过 `OYE_MAX_IMAGE_PIXELS` 的图,返回 200,登记成功。
- **根因**:`ManagedTemplateRegistry.save_template` 直接 `cv2.imdecode`,只看「能不能解码」。
- **修法**:注册表接收 `max_image_pixels` 与 `allow_unchecked_formats`(由 `build_context` 从配置传入),`save_template` 改走 `decode_image_bytes`;解不出来时仍是「模板图无法解码」,`details.reason` 说明具体原因。
- **验证**:契约测试 `test_template_upload_with_oversized_resolution_returns_413`(实现之前返回 200)、`test_template_upload_refuses_unchecked_formats_with_the_reason`;单元测试 `test_template_upload_is_limited_like_request_images`、`test_build_context_limits_uploaded_template_resolution`。

### 请求体没有总大小上限

- **现象**:向真实服务分块发送 100 MiB 的 JSON,服务进程内存 62 → 441 MB(0.7 秒);300 MiB 时 62 → 1176 MB(2.4 秒)。全部收完之后才返回 413。声明 `Content-Length: 10 GB` 而不发数据的请求一直挂着。
- **根因**:请求体由框架整个读进内存再交给路由,字节上限在那之后才比较。
- **修法**:新增纯 ASGI 中间件 `service/body_limit.py`。上限由 `OYE_MAX_IMAGE_BYTES` 推出(base64 膨胀 4/3 + 1 MiB,默认约 14.3 MiB)。带 `Content-Length` 且超限的不交给应用;分块传输边收边数,超限即止;`Expect: 100-continue` 的直接答复。答复之前先把请求体读掉丢弃(最多读上限的 8 倍)。
- **为什么要读掉**:客户端带 `Connection: close` 时(Nginx 转发给上游默认如此),不读掉就答复,客户端 8 次里 8 次得到的是连接被重置(`BrokenPipeError`)而不是 413;读掉之后 8 次都收到 413。httptools 与 h11 两种 HTTP 实现结果相同。
- **验证**:`tests/unit/test_body_limit.py`(真实 ASGI 调用:边界、两条路径、答复之后丢弃应用的响应、应用已经开始答复时让它发完)、`tests/contract/test_input_limits_service.py`(真实服务进程 + 真实套接字:分块超限、带长度超限、拒绝之后连接仍可复用、声明 10 GB 不发数据、`Expect: 100-continue`、恰好等于上限的图照常识别、服务日志里没有错误)。实测 300 MiB 的请求体:内存 62 → 78 MB,0.1 秒返回 413。

### 上传的文件、本地路径的文件先整个读进内存再比上限

- **现象**:超过字节上限的上传文件与本地文件,先被完整读进内存,然后才返回 413。
- **根因**:`await file.read()` / `Path.read_bytes()` 之后才调 `enforce_byte_limit`。
- **修法**:`routes.read_upload` 先看分段解析时已经统计好的文件大小,超限不读;拿不到大小时最多读「上限 + 1」字节。`read_path_bytes` 先 `os.path.getsize`,再最多读「上限 + 1」字节(文件大小报得不对的特殊文件也不会被整个读进来)。
- **验证**:`test_oversized_upload_is_rejected_without_reading_it`、`test_oversized_file_is_rejected_without_reading_it`、Linux 专属的 `test_file_whose_reported_size_is_wrong_is_still_not_read_whole`(`/proc` 下的文件大小报 0)。

### 改坏一个字节的 PNG 让解码器占 2 GB 内存

- **现象**:一个 105 字节的 PNG(宽高正常,IDAT 块的长度字段写成 2 GB)交给 `cv2.imdecode`:返回空,但耗时 1 秒,进程峰值内存 28 → 2077 MB。把真实 PNG 随机改坏,每 2 万次里总有几次把内存顶到几百 MB 到 3 GB 以上。分辨率上限、OpenCV 自己的像素上限都不起作用(图像尺寸是正常的)。
- **根因**:OpenCV 4.13 的 PNG 读取器对 IDAT / fdAT / PLTE / tRNS / tEXt 五种块,按块头声明的长度先分配内存、再去读数据(逐种实测:声明 300 MB 就涨 300 MB;其余块类型有它自己的块大小上限,不受影响)。
- **修法**:`probe._png` 逐块核对,任何一个块声明的长度超出文件里剩下的字节数就不交给解码器,返回 `INVALID_IMAGE`。这不会误拒:截断的 PNG 无论截在哪里,OpenCV 本来也解不出来。
- **验证**:`tests/unit/test_decode_memory.py`——每个样本在全新进程里解码,看进程峰值内存。`test_files_that_lie_about_their_inner_sizes_never_reach_the_decoder`(9 个样本,内存涨幅 < 64 MB)、对照用例 `test_the_same_tricks_do_blow_up_an_unguarded_decoder`(同样的样本直接交给 OpenCV,内存涨 200 MB 以上)、`test_random_corruption_cannot_make_the_decoder_grab_memory`(21 种真实小图各随机改坏 400 次)。另用不入库的脚本做过大规模探索:同样的 21 种小图,两轮共 690 万个随机改坏的样本经 `decode_image_bytes` 解码,0 次崩溃,进程峰值内存最多涨 32 MB;对照(同样的改法不加检查直接交给 OpenCV):动画 PNG 在 3000 次以内段错误,普通 PNG 的内存涨到 4100 MB 以上。

### 帧数据损坏的动画 PNG 让服务进程直接退出

- **现象**:随机改坏动画 PNG 的探索中,解码进程不时无声无息地消失,退出码 139(段错误)。最小化之后的触发条件:默认图像不属于动画(动画的第一帧存在 fdAT 块里),且这一帧的像素数据解不出来。确定性的构造办法:把这一帧里某一行的「滤波类型」字节改成非法值,文件结构、各块的长度与校验和都保持正确——`cv2.imdecode` 3 次必现 3 次;随手改坏这个 fdAT 里的一个字节,抽查的 25 个位置里有 7 个会崩。同样的损坏放在别处不会崩:坏的是 IDAT、坏的是第二帧、或者是普通 PNG,结果只是「解不出来」或照常解出第一帧。段错误不是异常,捕获不了——在服务里就是整个进程退出。
- **根因**:OpenCV 读动画帧的代码在帧数据解不出来时访问了已失效的内存。上游有同类问题的记录(opencv/opencv#27744,报告于 4.12.0);本项目锁定的 4.13.0.92 上仍能触发。
- **修法**:`probe.png_without_animation` 在解码之前去掉 acTL / fcTL / fdAT 三种动画块,剩下的是一张普通 PNG(它的默认图像),不再走读动画帧的那段代码。标准的动画 PNG 第一帧就是默认图像,结果与原来逐像素相同;默认图像不属于动画的少数文件,结果从「动画第一帧」变为「默认图像」。
- **验证**:`test_animated_png_that_crashes_the_decoder_is_decoded_as_a_still_image`(真实子进程,原先会崩的样本现在解出默认图像;去掉这步处理,子进程就崩溃、用例失败)、对照用例 `test_the_same_animated_png_does_crash_an_unguarded_decoder`(同一个样本直接交给 OpenCV,进程确实崩溃;它会留下一份系统崩溃报告,所以默认跳过,设 `OYE_DEMONSTRATE_DECODER_CRASH=1` 才运行)、`test_animated_png_is_decoded_as_its_default_image`(解码入口解出的是默认图像而不是动画第一帧)、`test_animated_png_is_reduced_to_its_default_image`(不透明、半透明、随机透明度三种,与 OpenCV 解出的第一帧逐像素相同)、`test_animated_png_with_a_separate_default_image_yields_the_default_image`。

### 0.4 KB 的 TIFF 让解码器占 1 GB:默认不再解码核对不了的格式

- **现象**:一个 0.4 KB 的 TIFF(图像 16×16,瓦片尺寸声明成 16000×16000,几乎不含数据)交给 `cv2.imdecode`:返回空,耗时约 490 ms,进程峰值内存 28 → 1005 MB。设了 `OPENCV_IO_MAX_IMAGE_PIXELS` 也一样。
- **根因**:TIFF 解码器按声明的瓦片尺寸分配缓冲区,与图像尺寸无关。JPEG 2000、AVIF 等格式也各有一批这样的字段,没法在不理解格式的前提下提前核对。
- **修法**:`decode_image_bytes` 默认只解码核对得了的五种格式(PNG / JPEG / BMP / GIF / WebP),其他格式返回 `400 INVALID_IMAGE`「不支持的图片格式」,`details.accepted_formats` 列出接受的格式。新配置 `OYE_ALLOW_UNCHECKED_IMAGE_FORMATS`(默认 `false`)可以放开;放开之后由 OpenCV 自己的像素上限兜底——`ocr-yolo serve` / `mcp` 在加载 OpenCV 之前把 `OPENCV_IO_MAX_IMAGE_PIXELS` 设成与 `OYE_MAX_IMAGE_PIXELS` 相同(已经设了的不覆盖)。**这是行为变更**:此前 TIFF 等格式能识别。取舍见 ADR 0014。
- **验证**:`test_formats_that_cannot_be_checked_are_not_decoded_by_default`、契约测试 `test_formats_that_cannot_be_checked_return_400_by_default` 与 `test_unchecked_formats_can_be_allowed_and_the_decoder_limit_is_reported_as_413`;真实服务进程 `test_serve_caps_the_decoder_for_formats_it_is_told_to_accept`、真实 MCP 进程 `test_mcp_process_caps_the_decoder_like_the_http_service`;`test_other_formats_cannot_hide_behind_an_accepted_signature`(其他格式换上这五种格式的签名,OpenCV 也解不出来)。

### 内存用例在 Linux 与 Windows 上量得不准(只涉及测试,被测代码没有改动)

- **现象**:输入加固的用例本机(macOS)全绿,推到 CI 后 Linux 失败 2 个、Windows 失败 3 个:
  1. Windows 上「随机改坏 8400 个样本,内存不能被顶上去」失败——进程峰值内存涨了 126 MB(上限 64 MB),而最严重的单个样本只涨了 3 MB,像是每个样本都漏一点。
  2. Linux 上两个对照用例(不加检查直接交给解码器,内存应当被顶上去)失败——声明 300 MB 的 PNG 只量出 200 MB,瓦片 8000×8000 的 TIFF 只量出 144 MB,没到用例要求的 200 MB。
  3. Windows 上两个「加载 OpenCV 之前设解码上限」的用例失败——`UnicodeEncodeError`。
- **根因**:
  1. 漏内存的是**量内存的代码自己**。Windows 上读进程内存计数要用 ctypes,原先每次调用都新建一个结构体类;ctypes 把每个结构体类的指针类型永久留在缓存里,每个样本量两次,8400 个样本就是 16800 个留在内存里的类。本机用同样的写法循环 16800 次复现:内存 11 → 106 MB,ctypes 的指针类型缓存 3 → 16803 项。用临时的诊断流水线在 Windows 机器上跑同一串样本、但只在每个变体结束时量一次:**解码本身是平的,50.6 → 53.1 MB**。
  2. 进程的峰值内存只涨不落。Linux 上进程启动、导入各个库时有一个短暂的高点,比稳定之后高出约 100 MB;之后的大块分配要先「填平」这 100 MB 才看得出来,于是少量了 100 MB。同样的问题也让 Linux 上「内存不能被顶上去」的用例迟钝了 100 MB。
  3. 用例在子进程里打印中文,子进程的标准输出按系统默认编码(cp1252)写不出来。
- **修法**:都在 `tests/` 里。①读 Windows 内存计数的函数整个进程只建一次(`decode_runner._windows_memory_reader`)。②Linux 上开始解码之前把峰值清零重新算起(往 `/proc/self/clear_refs` 写 `5`;个别沙箱不让写时退回旧口径),对照用例的判据改为「不加检查时的涨幅超过带检查时允许的上限」。③子进程只打印 ASCII。
- **验证**:三个平台上对照样本的涨幅现在一致——PNG:macOS 300 MB、Linux 300 MB、Windows 299 MB;TIFF:244 / 244 / 243 MB。带检查的入口解码 8400 个改坏的样本,进程内存在 Linux 上 107.2 → 108.0 MB,Windows 上 50.6 → 53.1 MB。同一次诊断里顺带看到:不加检查直接交给解码器,Windows 上 WebP 一类的样本让进程**提交**(预留但没有真正写入)的内存峰值到过 4509 MB,带检查时最高 143 MB。修正后 CI:Linux 540 passed、Windows 536 passed。

### 改了模型配置必须重启;文档里「调一次 reload 就生效」的说法不成立

- **现象**:自己训练的模型登记进 `configs/models.yaml` 之后,请求返回 `MODEL_NOT_FOUND`,重启服务才认。使用文档 3.1 与部署文档写的是「改好 `configs/models.yaml` 里的版本号,然后调一次 `POST /v1/models/{name}/reload` 就生效」。实测:配置里的版本号从 v1 改成 v2 之后调这个接口,`GET /v1/models` 返回的仍是 v1。
- **根因**:模型配置只在装配服务时读一次(`build_context`)。`reload` 是「卸载,再按**内存里**的配置重新加载权重文件」,不碰配置文件。文档写错了。
- **修法**:新增 `POST /v1/models/reload-config`,整份重读配置文件:返回新增 / 有变化 / 删除的模型名;没变的模型保持加载状态;配置写错返回 `422` 并保留原来的配置;确实有变化才清空结果缓存。换配置的那一刻正在处理的请求,权重、类别表、版本号成套取用,不会出现旧权重配新类别表(`ModelRegistry.resolve`、`InferContext.model_version`,取舍见 ADR 0015)。文档改为:改了配置调 `reload-config`,配置没动只换了权重文件调 `{name}/reload`。
- **验证**:`tests/contract/test_models_reload_config.py`(真实装配的服务:新增与更新免重启生效、删除、无变化、3 种写错的配置都返回 422 且旧配置还在、鉴权、缓存只在有变化时清空;另有 2 条用真实的服务进程 + 真实的登记脚本)。`tests/unit/test_model_config_reload.py`(真实的注册表、识别器、管线、执行器与线程:权重加载到一半时换配置、推理到一半时换配置或删掉模型、取模型的前一刻换配置,三种时序下类别名与版本号都出自同一份配置)。`tests/unit/test_registry.py` 新增 7 条。真实训练冒烟(`tests/smoke/test_real_training.py`):服务进程全程不重启,训练脚本登记并通知之后直接用新模型检测。

### 重新加载模型撞上并发的首次加载:之后的请求一直用旧权重

- **现象**:权重文件原地换成新的,调 `POST /v1/models/{name}/reload`,接口返回成功,之后的请求用的却还是旧权重,要再调一次才换过来。条件是调 reload 的那一刻,恰好有一个请求正在首次加载这个模型(加载要几秒,服务刚启动、或模型刚被换出缓存时都会遇到)。
- **根因**:权重在全局锁之外加载(免得几秒的加载挡住其他模型),`unload` 只清缓存。时序是:请求 A 开始加载,读的是旧文件 → 文件被换掉,reload 先 `unload`(缓存本来就是空的),再去取模型,等在同一把加载锁上 → A 加载完,把旧文件的实例放进缓存 → reload 拿到锁,看到缓存里有了,直接返回——拿到的是旧实例,而且它留在了缓存里。
- **修法**:`unload` 把这个模型的配置换成内容相同的另一个对象。加载完成时,如果配置对象已经不是加载开始时的那个,这次加载的结果照常交给发起它的请求,但不放进缓存;等锁的一方只有在缓存里的实例是按当前配置对象加载的,才直接用,否则自己重新加载。
- **验证**:`test_reload_while_a_load_is_in_flight_still_reads_the_weights_again`(真实线程:让一次加载停在半路,换掉「文件」,调 reload,断言 reload 返回的和之后取到的都是新内容)。修复前这条用例失败。

### 模型 / 模板配置写错:启动时一屏调用栈,有的写错干脆不报

- **现象**(用改动前的代码逐个实测):
  - 模型漏了 `path`:`ocr-yolo serve` 启动失败,一屏调用栈,最后一行 `KeyError: 'path'`,不说是哪个模型;模板漏了 `path` 一样。
  - `classes` 写成列表(`classes: [boss, coin]`):`AttributeError: 'list' object has no attribute 'items'`。
  - 模型或模板的配置写成一个字符串:`AttributeError: 'str' object has no attribute 'get'`。
  - `default_classes: person`(忘了方括号):**不报错**,默认提示词变成 `['p', 'e', 'r', 's', 'o', 'n']` 六个单字母,开放词汇检测什么都检不出。
  - 配置文件在 Windows 记事本里存成 ANSI(GBK)、里面又有中文:`UnicodeDecodeError: 'utf-8' codec can't decode byte 0xd3 ...`。
- **根因**:`config_loader` 直接按预期的结构取值(`cfg["path"]`、`.items()`、`[str(c) for c in ...]`),结构不对时抛出来的是 Python 自己的异常;命令行入口也没有接。
- **修法**:两份配置走同一套读取与检查,写错的地方点名报错(`ConfigError`,带上是哪个文件):「模型 game_a 缺少 path(权重文件的路径)」「模型 game_a 的 classes 应该是『类别索引: 类别名』」「模型 w 的 default_classes 应该是列表」「不是 UTF-8 编码,请另存为 UTF-8 再试」等。`ocr-yolo serve` / `infer` / `mcp` 遇到它只打印一句说明和配置文件的位置,以退出码 2 结束(走标准错误,不碰 MCP 的协议通道);`serve` 改为先装配、后打印「浏览器打开……」的提示。运行中重读配置时遇到它,返回 `422` 并保留原来的配置。文件是空的、只有注释、或者没有 `models` / `templates` 这一节,算「什么都没登记」,不算错。
- **验证**:`tests/unit/test_config_loader.py`(模型 12 种、模板 8 种写错的配置各自的报错;空文件的各种写法)。`tests/unit/test_cli.py::test_broken_config_stops_startup_with_one_clear_line`(真实子进程,三个命令 × 模型 / 模板两种配置共 6 组:退出码 2、标准错误里有那句说明和文件名、没有 `Traceback`、标准输出为空)。

### 演示数据集挪个位置就不能训练

- **现象**:`training/make_demo_dataset.py` 生成的 `data.yaml` 第一行是 `path: <生成时的绝对路径>`。把数据集目录挪到别处、或拷到另一台机器(比如拷到有 GPU 的机器上训练),`path` 仍指着原来的位置(训练框架把它当作数据根目录)——原位置没有了就找不到图片,原位置还留着旧数据的话用的就是那边的数据。
- **根因**:脚本把绝对路径写死进了 `data.yaml`,而且没有加引号:路径里有 ` #` 时后半截被 YAML 当成注释丢掉(`path: /data/my #1 set` 读出来是 `/data/my`),有 `: ` 时整个文件解析失败。
- **修法**:不再写 `path`。训练框架的规则是:`data.yaml` 没写 `path` 时,数据根目录就是它所在的目录。写 `data.yaml` 统一走 `_common.write_data_yaml`,需要引号的值自动加引号;`split_dataset.py`、自训练每一轮的数据集用的是同一个函数。
- **验证**:`test_demo_dataset_still_works_after_being_moved`(生成后整个目录改名,体检照样通过)、`test_demo_dataset_data_yaml_matches_layout`;真实训练冒烟用的就是这样生成的数据集。

### 训练框架在运行中自己联网装包,把锁定的环境改掉了

- **现象**:评估一份验证集里有一张坏图的数据集,ultralytics 打印 `requirements: Ultralytics requirement ['pi-heif'] not found, attempting AutoUpdate...`,随后 `Installed 2 packages`:装进了 `pi-heif==1.4.0`,并把 Pillow 换成了 `13.0.0`。环境里的包就这样在一次评估里被改了,没有任何确认。
- **根因**:ultralytics 把 `PIL.Image.open` 换成了自己的版本:图片打不开时,它猜这可能是 HEIC / HEIF 格式,于是调用自己的依赖检查去安装 `pi-heif`(8.4.60 是任何异常都触发,8.4.251 只在「认不出格式」时触发)。安装由环境变量 `YOLO_AUTOINSTALL` 控制,默认开启。
- **修法**:`training/` 下的工具在导入 ultralytics 之前把 `YOLO_AUTOINSTALL` 默认设成 `false`(用户自己设了就听用户的)。关掉之后坏图只是被当成损坏的图丢掉;评估照常给出指标,并提醒「数据集体检发现 N 处错误,指标只算了剩下的图」。
- **验证**:冒烟用例 `test_a_broken_image_does_not_make_the_framework_install_packages`(真实评估一份带坏图的数据集:退出码 0、有提醒、指标照出,评估前后环境里都没有 `pi_heif`)。「体检规则与训练框架逐条对照」的冒烟用例里,框架那一侧放在独立的子进程里并显式关掉自动安装。

### 预标注里夹一张坏图,整批失败

- **现象**:给一个目录的截图做预标注,里面有一张打不开的图(下载了一半、其实不是图片),`auto_label.py` 直接以异常结束,一张标签都没写。自训练给没有标注的图做预测时也一样。
- **根因**:脚本把一批图片路径交给 ultralytics 预测。框架拿到路径列表时逐个用 PIL 打开,其中一张打不开整批就抛异常(关掉自动装包之后,异常是 `ModuleNotFoundError: No module named 'pi_heif'`,更让人摸不着头脑)。
- **修法**:工具自己把图读成数组再交给模型(`_yolo.read_image`:先把文件读成字节再解码,三通道、蓝绿红顺序,与训练时框架读图的方式一致;路径里有中文在 Windows 上也读得出来)。读不出来的图不参与预测,预标注把它们记进 `review.txt`(「读不出来(文件损坏或不是图片)」)和 `report.json`,自训练把它们单独计数、不再重试。
- **验证**:`test_images_are_read_the_way_the_training_framework_reads_them`、`test_unreadable_images_are_reported_as_none_instead_of_raising`(真实文件:中文路径、带透明通道、灰度图;不是图片、空文件、只剩文件头、文件不存在)。冒烟用例 `test_auto_label_output_can_be_turned_into_a_dataset` 在 24 张图里夹一张坏图:24 张照常写出标签,坏图被单独报告。

### mAP 很高的模型,接到服务上一个目标都检不出

- **现象**:演示数据集(40 张图)在锁定的 ultralytics 8.4.60 上练 20 轮,验证集 mAP50 0.995、mAP50-95 0.963,看上去很好。登记到服务之后按默认的置信度门槛 0.25 调用,验证集 18 个目标对上 0 个。
- **根因**:两层。
  1. mAP 衡量的是「把检出按置信度排好序之后的质量」,不看置信度的绝对高低。这个模型排序是对的,但给出的置信度最高只有 0.13,全在服务的默认门槛之下。
  2. 置信度偏低是因为训练全程处在热身阶段。8.4.60 的训练器规定热身至少 100 步(`nw = max(round(warmup_epochs * nb), 100)`);40 张图、每批 16 张,一轮只有 3 步,20 轮共 60 步,学习率一直没升到位。同一个版本练 40 轮(120 步),默认门槛下的召回率是 1.000。
- **修法**:
  1. `ultralytics` 的锁定版本 8.4.60 → 8.4.251。新版本的热身按轮数算(3 轮,这里是 9 步),同样练 20 轮,18 个目标全部检出。同一张图、同一份 `yolov8n.pt`,两个版本检出的框与置信度相同,单次耗时中位数都是 53 ms,服务的检测不受影响。
  2. 评估结果多报一项「召回率@0.25」:按服务默认门槛调用时能找到的目标比例(从训练框架给出的「召回率随置信度变化」的曲线上读出;这个算法后来换掉了,见下面「评估表说的不是服务上的情况」一条)。它明显低于模型自己最合适门槛下的召回率时,直接提醒「模型给出的置信度普遍偏低……多练一些轮数通常就好了」。`train.py` 训练完的指标表、`evaluate.py`、自训练每一轮的对比表都带这一列,`metrics.json` 里也有。
  3. 自训练决定要不要换上新模型时多看一条:这项召回率比原来低出 0.05 以上就不换。
- **验证**:升级单独走了一个 PR,CI 与真实模型冒烟在 Linux(torch 2.10.0)与 Windows(torch 2.5.1)上都装的是 8.4.251,各 18 passed。默认用例:`test_metrics_table_warns_when_the_model_is_good_but_not_confident`、`test_the_threshold_the_tools_report_against_is_the_service_default`(工具里的 0.25 与服务配置的默认值对不上就失败)、`test_new_model_is_rejected_when_the_service_would_find_fewer_targets_with_it`。真实训练冒烟断言 `metrics.json` 里的这项召回率不低于 0.6,并用真实服务按默认门槛对一遍。8.4.60 上的那个模型用新的评估脚本实测:召回率@0.25 一列是 0.000,带提醒。

### 登记的权重文件读不出来:只回一个含糊的 500

- **现象**:用真实的服务进程 + ultralytics 8.4.251 实测。`configs/models.yaml` 里登记的权重路径不存在,或者那个文件根本不是权重(试的是一个 26 字节的文本文件),`/v1/detect` 都返回 `500 INTERNAL`「服务内部错误,请凭 request_id 查服务日志」;真正的原因(`FileNotFoundError`、「is not a loadable checkpoint」)只在服务日志里。刚训练完、登记模型时把路径写错一个字的人,或者服务不在仓库根目录启动(登记脚本写的是相对路径)的人,最容易遇到。
- **根因**:`load_yolo_model` / `load_yolo_world_model` 直接 `YOLO(spec.path)`。文件不存在、文件不完整、文件不是权重,训练框架抛的异常类型各不相同(`FileNotFoundError`、`TypeError`……),还随版本变,一路冒到「没预料到的异常」那个兜底处理。
- **修法**:新增错误码 `MODEL_LOAD_FAILED`(HTTP 500:问题在服务这边的资产,调用方重试没有用)。两个加载函数都经 `recognizers.yolo.read_weights` 读权重:读不出来时不逐个辨认异常类型,统一答复「模型 X 的权重文件不存在:路径」或「模型 X 的权重文件加载失败:路径」,`details.reason` 带训练框架给的原因的第一行;路径是相对路径时提醒「相对路径从服务的启动目录找起」。完整的调用栈由 HTTP 服务在答复这个错误码时记一次日志。加载失败不会被记住:文件放到位之后不用重启,下一次请求照常加载。
- **验证**:`tests/unit/test_model_weights_errors.py` 12 条(真实的文件读取与解析,经 HTTP 的 `/v1/detect` 与 `/v1/models/{name}/reload`;调用方的错误如模型名写错不进错误日志)。真实模型冒烟 `test_missing_or_broken_weights_are_reported_clearly_real`:真实的服务装配 + 真实的 ultralytics,两种文件各返回 `500 MODEL_LOAD_FAILED` 并点名模型与路径;把真正的权重存到登记的位置后,不重启,同一个请求返回 200 并检出 person;`ocr-yolo infer` 遇到同样的问题是两行说明、退出码 1。

### `ocr-yolo infer` 一出错就是一屏调用栈;不能只识别一块、不能给提示词

- **现象**:实测 7 种常见情况——图片不存在、给的不是图片、模型没登记、模板没登记、用了 `yolo` 却没给 `--model`、`--methods` 写错、OCR 依赖没装——标准错误都是 16~44 行的 Python 调用栈,真正的原因在最后一行。另外命令行没有 `--roi`(HTTP 接口有),也没有 `--classes`,开放词汇检测只能用模型登记的默认提示词。
- **根因**:`_cmd_infer` 没有处理业务异常与参数校验异常,任它们冒到解释器。
- **修法**:出错时标准输出留空(接在后面读 JSON 的程序不会读到半截内容),原因写到标准错误:识别失败是 `识别失败(错误码):消息` 加一行 `详情:{...}`,退出码 1;用法有误(`--methods` 写错、参数之间对不上)是 `参数有误:……`,退出码 2;`--roi`、`--conf` 的值写错由 argparse 按用法错误处理(退出码 2)。没预料到的异常照旧给调用栈。新增 `--roi x,y,w,h` 与 `--classes`;识别结束后总会关停推理线程池(原先出错时不关)。
- **验证**:`tests/unit/test_cli_infer.py` 21 条:真实的图片、真实的模板配置、真实的模板匹配跑命令行本身(`--roi` 框住图标时坐标仍是整张图上的坐标,框不住时没有检出),7 种写错各自的说明与退出码,另有一条真的另起进程跑 `python -m ocr_yolo_engine.cli`。

### 托管模板的登记表被改坏:服务启动时一屏调用栈

- **现象**:经接口上传的模板记在 `<托管目录>/registry.yaml` 里。这个文件被手工改坏(少了 `path`、YAML 语法不对、条目不是键值结构)时,`ocr-yolo serve` 启动时是 `KeyError: 'path'` / `AttributeError` 之类的调用栈,不说是哪个文件。
- **根因**:`ManagedTemplateRegistry.load` 直接按预期的结构取值;上一条「模型 / 模板配置写错」只管了 `models.yaml` 与 `templates.yaml`,漏了这一份。
- **修法**:`load` 对读不出来(不是 UTF-8、不是合法的 YAML)和结构不对的情况抛 `ConfigError`,带上登记表的路径;启动命令据此只给一句说明、退出码 2。消息里说明这个文件由服务自己维护(原子写入,正常不会坏),修不好可以删掉重新上传。空文件、只写了 `templates:` 而没有内容都算「还没有托管模板」。
- **验证**:`test_a_damaged_registry_is_reported_as_a_config_mistake`(6 组)、`test_a_registry_that_is_not_utf8_is_reported_too`、`test_an_empty_registry_file_means_no_templates`;`test_damaged_managed_template_registry_stops_startup_with_one_clear_line` 真的另起进程启动服务,断言退出码 2、标准错误里是那一句说明与文件路径、没有调用栈。

### 模板的 `threshold` 写错不报错;参数名拼错被悄悄忽略

- **现象**:用真实装配的服务实测模板配置里 `params.threshold` 的几种写错:写成 `高`、`[0.9]` → 服务照常启动,之后每一次用到这个模板的匹配请求都返回 `500 INTERNAL`;写成 `1.5` → 永远检不出,不报错;写成 `-0.2` → 一张 64×64 的图上报出 16 个「目标」;写成 `true` → 被当成 1.0。参数名拼错(`treshold: 0.9`)被悄悄忽略,模板按默认门槛匹配,看起来像「配置不生效」。
- **根因**:`normalize_template_params` 只校验 `scales`;`threshold` 到匹配时才 `float()` 一下,其他键没人看。
- **修法**:`threshold` 在加载配置时就规范成 0~1 之间的数(加了引号的数字如 `"0.9"` 照旧接受),其余写法报「threshold 必须是 0 到 1 之间的数」;`params` 里出现不认识的键报「不认识的参数 X(可用:threshold、scales)」。静态配置、托管登记表、上传接口共用这一个函数:配置文件写错时服务启动给一句说明,上传接口返回 422。**行为变更**:原先带着多余的键、或 `threshold` 超出范围也能启动的配置,现在启动时会被点名。
- **验证**:`test_threshold_is_normalized_to_a_number`、`test_threshold_out_of_range_or_not_a_number_is_rejected`(9 组)、`test_unknown_params_are_rejected_instead_of_silently_ignored`,以及 `test_load_template_specs_names_what_is_wrong` 新增的 3 组;同一个探测脚本重跑,五种写错都在加载时报 `ConfigError`,`"0.9"` 与 `0.9` 照常匹配。

### 调试标注图上的中文是一串问号

- **现象**:`debug: true` 返回的标注图,文字识别结果是中文时,框旁边写的是 `???????????? 0.98`(每个汉字三个问号)——中文界面的截图正是最需要对着标注图看的场景,结果等于没写。类别名、模板名是中文时一样。
- **根因**:标注用 `cv2.putText`,OpenCV 自带的字体只有 ASCII;UTF-8 的每个字节被当成一个画不出来的字符。
- **修法**:文字里有画不出来的字符时,改写「识别方式#下标」,如 `ocr#3 0.98`,对应 `method_results.ocr.detections[3]`;全是英文字符的照旧写原文。没有引入能画中文的字体:需要 Pillow 或带 freetype 的 OpenCV 再加一个几 MB 的字体文件,只为调试图不值得。
- **验证**:`tests/unit/test_annotate.py` 新增 4 条,其中两条真实画图比对像素:中文那一条画出来与文字写成 `ocr#0` 的完全相同、与一串问号的不同;三条结果混排时,编号按各自识别方式单独数。

### 图片很少时,训练的大部分轮数没有更新权重

- **现象**:10 张图(人工标注刚起步时的规模)从预训练权重开始训练,练 15 轮验证集 mAP50-95 只有 0.421,练 30 轮 0.327,要练到 60 轮才到 0.894。逐轮的验证指标四轮一组、组内完全相同。
- **根因**:训练框架攒够 64 张图的梯度才更新一次权重(参数 `nbs`):每批 16 张,所以每 4 批更新一次。训练集只有 10 张时一轮只有 1 批,4 轮才更新 1 次——练 60 轮,权重只更新 15 次。40 张图(一轮 3 批)同理,一轮更新不到一次。
- **修法**:训练集不足 4 批时,`training/_yolo.py::nominal_batch_size` 把 `nbs` 调小到「一轮的批数 × 每批张数」(10 张图是 16,40 张图是 48),保证每一轮正好更新一次;够 4 批(每批 16 张时是 49 张图起)就不动。训练开始前打印一句「训练集只有 N 张图:改为每攒 M 张图的梯度更新一次权重」。自己用 `--batch` 指定了每批张数的按指定的算;`--batch -1`(让框架自己挑)时不知道一轮有几批,不动。没有再往小调成「每批都更新」:见下面 40 张图的对照,没有稳定的好处。
- **验证**:同样的数据、轮数、随机种子,只改这一项(ultralytics 8.4.251,CPU,分辨率 320;mAP50-95,验证集 / 测试集——测试集 60 张图全程不参与训练):

  | 训练集 | 轮数 | 框架默认 | 每轮更新一次 | 每批都更新 |
  |---|---|---|---|---|
  | 10 张图 | 15 | 0.421 / 0.404 | 0.890 / 0.896 | (同左:一轮只有 1 批) |
  | 10 张图 | 30 | 0.327 / 0.293 | 0.866 / 0.812 | |
  | 10 张图 | 60 | 0.894 / 0.901 | 0.915 / 0.911 | |
  | 40 张图 | 5 | 0.833 / 0.801 | 0.903 / 0.871 | 0.880 / 0.855 |
  | 40 张图 | 10 | 0.940 / 0.884 | 0.954 / 0.928 | 0.860 / 0.791 |
  | 40 张图 | 20 | 0.913 / 0.918 | 0.930 / 0.923 | 0.919 / 0.925 |

  换一个随机种子(1)把其中 5 组再跑一遍,框架默认 → 每轮更新一次:10 张图 15 轮 0.371 / 0.344 → 0.784 / 0.761,30 轮 0.838 / 0.841 → 0.861 / 0.879;40 张图 5 轮 0.833 / 0.825 → 0.878 / 0.882,10 轮 0.846 / 0.849 → 0.944 / 0.921,20 轮 0.940 / 0.938 → 0.964 / 0.935。两个种子合起来 11 组对照:验证集上每轮更新一次的 11 组都更高,测试集上 10 组更高、1 组低 0.003。差距大的是「图少、轮数也少」的几组;练够之后差距变小,而且随种子起伏很大(10 张图 30 轮:种子 0 是 0.327 → 0.866,种子 1 是 0.838 → 0.861)。

  这条规则解决的是 mAP 这一头;「按服务默认门槛调用会不会多报框」(下一条引入的「精确率@0.25」)它管不了。同样这 11 组按验证集的精确率@0.25 比:10 张图的 5 组里 4 组更高(如 30 轮 0.170 → 0.841、0.220 → 0.570)、1 组低 0.018;40 张图的 6 组里 2 组更高、1 组相同、3 组更低(种子 0 的 20 轮 1.000 → 0.450 就在其中,种子 1 的 20 轮两边都是 1.000)。练得不够的模型在默认门槛下多报多少框,本身起伏就很大;决定多报不多报的是练没练够——同样 40 张图练到 40 轮,多报的框就没有了。

  真实图片上也对照了一遍(Ultralytics 的 medical-pills 检测数据集,不入库;10 张训练图,验证集 40 张、
  测试集 112 张,分辨率 320,随机种子 0),框架默认 → 每轮更新一次:15 轮 mAP50-95 0.077 / 0.060 → 0.356 / 0.316,
  按服务默认门槛找到的目标(测试集)11% → 90%;30 轮 0.330 / 0.262 → 0.346 / 0.308,找到的目标 84% → 91%。
  方向与合成数据相同:轮数少的时候差距大。

  默认用例 5 条(`test_tiny_training_sets_update_the_weights_at_least_once_per_epoch` 等;其中一条把 1~300 张图、9 种每批张数逐个按框架自己的算法核对「一轮的批数不少于攒的批数」)。真实训练冒烟核对训练框架实际生效的参数(产物目录的 `args.yaml`):40 张图时 `nbs` 是 48。

### 评估表说的不是服务上的情况:多报一倍框的模型看不出来

- **现象**:40 张图练 20 轮的模型,指标表上 mAP50-95 0.930、精确率 0.860、召回率@0.25 1.000,看不出毛病。登记到服务按默认门槛调用,验证集 10 张图里人工标了 18 个目标,服务返回 40 个框——多出来的 22 个全是错的:几乎每张图上都有两三个占了大半张图的大框(宽 0.55~0.94、高 0.64~1.00,相对图片),置信度最高 0.95,与任何目标的重合(交并比)都不到 0.1。
- **根因**:两层。
  1. 指标表只回答了「按服务默认门槛调用能找到多少目标」,没有回答「报出来的框里有多少是对的」。
  2. 原来的「召回率@0.25」是从训练框架验证时给的曲线上读的,而那条曲线不是服务的口径:框架验证时一个框可以同时报几个类别,服务预测时一个框只报一个。同一个模型、同一批图,框架的精确率曲线在门槛 0.25 处给出 0.226,照服务的方式实际预测再逐个对出来是 0.450(40 个框对 18 个)。
- **修法**:
  1. 评估时照服务的方式把这些图实际预测一遍(`training/_yolo.py::service_view`):重新加载一份权重,一次一张图,分辨率用权重训练时的那个;检出的框和人工标的框逐个对(类别相同且交并比不低于 0.5,一个目标只能对上一次,置信度高的先挑)。指标表由此多一列「精确率@0.25」,「召回率@0.25」也改成这样数出来的;「全部」一行是所有类别合在一起数。
  2. 预测时用很低的门槛(0.01)跑一遍。置信度不低于某个门槛的检出,和直接按那个门槛预测得到的是同一批,所以任意门槛下的情况都能算——由此给出「在这份数据上最均衡的门槛」,以及调到那里之后的精确率与召回率。默认门槛明显不如它时(低出 0.05 以上)直接提醒,并说明调到多少会怎样;建议的门槛太靠边(不低于 0.9 或不高于 0.1)时写明「只适合临时用」。建议值取的是最好那一段的中点,写出来之前先确认取整之后还落在这一段里:实测练得不够的模型,对的框和多报的框置信度都挤在 0.99 以上,中点四舍五入到两位小数是 1.00——照它调用一个框都留不下——这种情况多保留几位(写成 0.992)。
  3. 「新模型比旧模型明显变差的地方」提成一个函数(`clearly_worse`),自训练决定换不换模型、`evaluate.py --compare` 下结论与 `--require-better` 的退出码都用它:mAP50-95 更高,并且没有哪个类别的 mAP50-95、默认门槛下的召回率或精确率低出 0.05 以上,才算更好。此前 `evaluate.py` 只看 mAP50-95。
  4. 自训练一张图都挑不中时的说明,也改成说服务口径下的情况(「按服务默认门槛 0.25 调用,它在验证集上报出来的框只有 17% 是对的」),并且先劝多练、再劝多标:实测挑不中的起点模型,mAP50-95 有 0.890,毛病就是练得不够。
- **验证**:那个 20 轮的模型现在的指标表:精确率@0.25 0.450、召回率@0.25 1.000,带提醒「按默认门槛 0.25 调用,报出来的框只有 45% 是对的……调到 0.97 左右……这个门槛已经很高,说明多报的框置信度也不低,只适合临时用」;再练到 40 轮的模型两项都是 1.000,服务返回 18 个框、全对。真实训练冒烟里,训练结束时记下的这两项,与真实服务进程按默认门槛对同一批图返回的结果逐框数出来的**完全相等**(`test_training_registers_the_model_and_the_running_service_detects_with_it`)。默认用例 14 条:逐框核对的规则(类别与位置都要对、一个目标只对一次、配给重合最多的目标、交并比的界线)、任意门槛下的两个比例、建议门槛(含取整之后必须仍落在那一段里)、读人工标签(多边形取外接框、标签有错的图不算)、指标表的两条提醒、`clearly_worse` 的几种情形。

### 评估、预标注、自训练默认按 640 推理:和服务上的结果对不上

- **现象**:按 `--imgsz 320` 训练的模型(服务上 18 个目标检出 18 个),评估时没写 `--imgsz`:mAP50-95 0.808、召回率@0.25 0.818;写了 `--imgsz 320` 是 0.994 / 1.000。预标注时没写:120 张有真值的图里,真值被标到的比例 0.846、一点都不用改的图 78 张;写了是 1.000、119 张。指标掉了、预标注变差,模型其实没有问题。
- **根因**:训练框架把训练时的分辨率和权重存在一起;服务推理时不指定分辨率,用的就是它(两个版本的框架都核实过:加载之后 `model.overrides["imgsz"]` 是训练分辨率,不传 `imgsz` 预测时实际用的也是它)。训练工具的 `--imgsz` 却一律默认 640,和训练时不一样就要每条命令都记得写。
- **修法**:四个脚本的 `--imgsz` 默认不指定。评估、预标注、自训练用权重训练时的分辨率;训练沿用起点权重的(官方预训练权重是 640),所以在自己的模型上接着练、自训练的每一轮都保持原来的分辨率。显式指定了别的分辨率时,指标表提示「这份权重是按分辨率 320 训练的,服务推理时也用它;精确率到 mAP50-95 这四列是按 640 评估的,和服务上的表现对不上」;照服务的方式数出来的两列不跟着变。
- **验证**:上面两个场景不写 `--imgsz` 现在分别是 0.994 / 1.000、1.000 / 119 张。真实训练冒烟里,除了第一次训练,评估、预标注、自训练、接着练都不再写 `--imgsz`:评估结果与训练结束时记下的相同;自训练那一轮实际生效的分辨率(`args.yaml`)是 320;显式写 `--imgsz 640` 时出现提示,且「精确率@0.25 / 召回率@0.25 / 建议门槛」三项不变。

### 登记时给错了类别表,没有任何提示

- **现象**:`register_model.py --weights best.pt --data 另一份数据集的 data.yaml`(或者手写 `--classes` 时把顺序写反)照常登记成功。之后服务按错的索引给检出起名——敌人报成金币——没有任何地方报错。这正是登记脚本要消灭的那类问题(手抄类别表抄错),只是换了个入口。
- **根因**:登记脚本只拷文件、改配置,类别表给什么就写什么;而训练时的类别表其实就存在权重文件里,没有拿出来对。
- **修法**:登记前读出权重里记着的类别表(`classes_in_weights`),和要登记的对一遍(`class_table_problem`):个数不同、或者同一批名字换了顺序,拒绝登记并把两边的类别表都列出来;只是改了名字(个数相同)不算错,索引才是对应关系。读不出权重里的类别表就不核对、照常登记——登记这一步部署机上往往没装训练框架;先看文件开头是不是检查点的格式,不是的话连训练框架都不去加载。`train.py --register` 用的就是训练那份 `data.yaml`,不需要这一步。
- **验证**:真实权重实测(类别是 0=enemy, 1=coin):`--classes a,b,c` 报「这份权重训练时是 2 个类别(0=enemy, 1=coin),--classes 给的是 3 个(0=a, 1=b, 2=c),对不上」;`--classes coin,enemy` 报「类别的顺序和这份权重训练时的不一样」;两次都没有留下任何文件;`--classes 怪物,金币` 照常登记。真实训练冒烟 `test_registration_refuses_a_class_table_the_weights_were_not_trained_with` 守着这三种情况;默认用例 2 条(比对规则;读不出类别表的三种文件都跳过核对——装没装训练框架结果都一样,既有的登记用例在两种环境里都不受影响)。

### `ocr-yolo infer` 做文字识别时标准输出不是合法 JSON;服务日志里每个文字识别请求多三行调试输出

- **现象**:`ocr-yolo infer 图片 --methods ocr` 的标准输出里,结果 JSON 的前面多出 4 行:一行两千多字符的 `ppocr DEBUG: Namespace(...)` 参数清单,三行各阶段耗时(`dt_boxes num` / `cls num` / `rec_res num`)。`json.loads(标准输出)` 直接报错,`ocr-yolo infer ... | jq` 同样读不了。HTTP 服务里同样的内容打在服务的标准输出上:加载时一行,之后每个文字识别请求三行,不是 JSON,和服务自己的日志混在一起。
- **根因**:PaddleOCR 2.x 默认开着调试输出(`show_log=True`),它的日志处理器写的是标准输出;命令行的结果也打在标准输出上。真实模型的冒烟用例要么在进程内直接调识别器,要么经 HTTP / MCP 调用,没有一条是「真的起一个 `ocr-yolo infer` 进程做文字识别、再解析它的标准输出」,所以一直没发现。(MCP 不受影响:它的标准输出由 SDK 接管,此前已实测并有用例守护。)
- **修法**:
  1. 构造 PaddleOCR 时传 `show_log=False`——默认、带推理线程数、回退到默认配置三条路径都传。
  2. `ocr-yolo infer` 在加载模型与识别期间,把写到标准输出的东西一律改道去标准错误(`console.library_output_to_stderr`),结束后恢复、再输出结果。只关调试输出是不够的:第一次使用时 PaddleOCR 下载模型的提示是 `print` 打的,ultralytics 的日志(下载权重的提示等)也写标准输出。库往标准输出写东西有三种方式,都拦住:`print`(换掉 `sys.stdout`);识别时才建的、写标准输出的日志处理器(它记下的是建它时的 `sys.stdout`,同样靠换名字——PaddleOCR 与 ultralytics 都是这一种);绕过 Python 直接写 1 号文件描述符的(把文件描述符也指向标准错误)。
- **验证**:修复前后各用真实 PaddleOCR 实测一遍(paddleocr 2.10,替代环境):命令行的标准输出从「413 行、其中 4 行是 PaddleOCR 的调试输出、不是合法 JSON」变为「合法 JSON,15 条文字」;HTTP 服务处理两个文字识别请求,标准输出里 PaddleOCR 的调试输出从 7 行变为 0 行,识别结果不变(15 条)。默认用例:`test_only_the_result_goes_to_standard_output` 真的另起一个进程跑命令行,给真实的模板识别器包一层、识别之前用上面三种方式各往标准输出写一行,断言标准输出仍是那一份 JSON、三行都在标准错误里(修复前红:JSON 解析失败);`test_paddleocr_debug_output_is_always_off` 核对四条构造路径都关了调试输出。真实模型冒烟:新增 `test_cli_infer_with_real_ocr_prints_only_the_result`(真实进程 + 真实 PaddleOCR,解析标准输出);`test_service_logs_survive_real_ocr_load` 增加断言——服务进程内、独立工作进程两种部署下,服务的输出里都没有 `ppocr DEBUG`。

### 查模型 / 模板列表时撞上并发的变更:列表接口返回 404

- **现象**:`GET /v1/models` 偶尔返回 `404 MODEL_NOT_FOUND`「模型 game_a 未注册」——查的是列表,却报某个模型不存在。条件是同一时刻有人在调 `POST /v1/models/reload-config`,而新配置里删掉了这个模型;`reload-config` 自己的返回(里面带一份模型列表)在两个人同时重读配置时也会这样。`GET /v1/templates` 有同样的问题(`404 TEMPLATE_NOT_FOUND`),条件是同一时刻有人经接口删除模板——这一条在模板远程管理加进来时就存在。
- **根因**:列表里每一项是「名字 + 版本」,代码先取全部名字、再逐个按名字取版本。两步之间配置换了(或模板被删了),后一步就抛「未注册」。窗口只有几微秒,但模型配置现在可以在运行中更换,自动化流程里「登记新模型」与「查模型列表」同时发生并不稀奇。
- **修法**:`ModelRegistry.list_specs()` / `TemplateStore.list_specs()` 在锁内一次取齐全部规格,三个 HTTP 接口(模型列表、重读配置的返回、模板列表)与 MCP 的两个列表工具都改用它。
- **验证**:`test_listing_models_never_fails_while_the_config_is_being_replaced`、`test_listing_templates_never_fails_while_templates_come_and_go`:真实装配的服务,一个线程不停地换配置(增删模板),另一个线程连续调路由函数几千遍,每次都要拿到完整的列表。修复前在本机各量了 25 轮,最迟第 668 次(模型列表)、第 170 次(重读配置的返回)、第 1065 次(模板列表)调用撞上,用例里循环 3000 / 200 / 3000 次;走 HTTP 时每 100 个请求撞上 4~5 次。把最终的用例放回修复前的代码连跑 5 遍,每遍都失败。两个 `list_specs` 各有一条单元用例。

### 清空缓存的那一刻正在算的请求,把旧结果又写了回去

- **现象**:开着结果缓存(`OYE_RESULT_CACHE_SIZE`)时换模型(`reload-config` / `reload` / `unload`)或换模板(上传、删除),服务会清空缓存,文档也是这样承诺的。但清空的那一刻如果有请求正算到一半,它算完会把结果写进缓存——这份结果是按换之前的资产算的,而缓存已经清过了,不会再有人清它。之后同一张图、同样参数的请求一直拿到这份旧结果(`from_cache: true`),默认不过期。
- **根因**:缓存的键只有图片字节与请求参数。「资产变了 → 清空」只管清空时已经在缓存里的条目,管不到还在路上的。
- **修法**:缓存记一个「清空过几次」的计数(`generation()`)。请求在查缓存时记下它,写入时带上;两者对不上,说明这期间清空过,这次写入不算数。五处清空缓存的接口都是「先换资产、再清空」,所以清空之后才开始的请求用的一定是新资产。缓存关闭时不读这个计数,核心管线仍是零开销。
- **验证**:`test_a_result_computed_before_the_cache_was_cleared_is_not_kept`(真实装配的服务 + 真实的模板识别器:第一次识别刚算完、还没写缓存时重读配置,断言随后同样的请求是 `MISS`、再下一次才 `HIT`;修复前第二次就是 `HIT`)。`tests/unit/test_cache.py` 新增 3 条(带计数的写入、不带计数的写入照旧、关闭态)。

### 训练脚本的用例在 Windows 上失败 66 条(只涉及测试,被测代码没有改动)

- **现象**:本机(macOS)与 Linux 流水线全绿,推到 CI 后 Windows 上失败 66 条,全在训练脚本的用例里:断言「输出里有某句中文」,实际输出是 `\u5df2\u767b\u8bb0…` 这样的转义;另有一条报 `'NoneType' object has no attribute 'count'`。
- **根因**:这些用例把训练脚本当命令运行,按 UTF-8 读它的输出。输出接到管道上时 Python 按系统编码写,Windows 流水线的机器是英文系统(cp1252):脚本按设计把写不出来的中文改成 `\uXXXX` 转义(不崩溃),用例里的中文就对不上了;省略号这类 cp1252 里有的字符被写成单个字节,按 UTF-8 读不了,读输出的线程出错,拿到的输出是 `None`。脚本的行为没有问题。
- **修法**:`tests/fixtures/training_tools.py::run_tool` 给子进程设 `PYTHONIOENCODING=utf-8`(服务命令行的既有用例就是这样做的)。这样改之后,「输出编码写不出中文时脚本不崩」这条路就没有用例走到了——原先是 Windows 流水线顺带走到的——所以补了 10 条:`training/` 下每个能直接运行的脚本在 `PYTHONIOENCODING=ascii` 下 `--help` 正常退出、中文以转义的形式写出来(8 条);体检真实跑一遍同样不崩;再加一条核对「能直接运行的脚本」清单,新加脚本时会提醒。
- **验证**:这种环境在本机可以复现——`PYTHONIOENCODING=cp1252` 跑默认测试全集,修改前 `66 failed`(条数、用例都与 Windows 流水线上相同),修改后全部通过。变异检查:让 `make_stdout_safe` 什么都不做,新增的 10 条里 9 条失败。

### Windows 上输出接到管道或文件时,同一次运行的输出前后两种编码

- **现象**:Windows 上把训练脚本的输出接到管道或文件(PowerShell 的 `| Tee-Object`、`>`,或者别的程序用 `subprocess` 调脚本)时,开头的体检报告是系统编码(中文 Windows 是 GBK),训练框架加载之后的输出——它自己的日志、脚本后面打印的指标表与结论——变成了 UTF-8。按系统编码读输出的一方读到的后一半是乱码。`ocr-yolo infer` 加载 YOLO 权重失败时打到标准错误的那句报错有同样的问题。输出直接显示在终端里时没有这个问题。
- **根因**:ultralytics 在 Windows 上被加载时,发现 `sys.stdout` 不是 UTF-8 就把它改成 UTF-8(`ultralytics/utils/__init__.py::set_logging`,为的是它日志里的表情符号)。终端里 Python 本来就按 UTF-8 写,所以只有输出被接走时才出现。`ocr-yolo infer` 识别期间 `sys.stdout` 这个名字指着标准错误(为了让标准输出只留结果),所以那里被改掉的是标准错误。这与本项目「不改变原有的输出编码」的约定(见上面「Windows 上输出被重定向时,一打印中文就崩溃」)相抵。
- **修法**:导入 ultralytics 的三处——服务的 YOLO、YOLO-World 加载器,训练脚本的统一入口——都包在 `keep_output_encoding()` 里(`console.py`;`training/_common.py` 里有一份同样的,训练目录不引用服务代码):导入完发现编码被改了就改回去,连同「写不出就转义」的处理方式一起。要包住的是 `ultralytics.utils` 的加载,而不只是 `import ultralytics` 这一句:这个包是懒加载的,`import ultralytics` 几乎什么都不做,到第一次取 `ultralytics.YOLO` 时才把自己加载进来——训练脚本的入口因此显式多导入一句 `ultralytics.utils`。服务这一份同一时刻只让一个线程进来:两个模型同时第一次加载时,后进来的会把「被改掉、还没改回去」的编码当成原来的记下,出去时再「改回」成它。改回去之后 ultralytics 自己的日志也按系统编码写,系统编码里没有的字符(英文 Windows 上是进度条用的制表符)写成转义。
- **验证**:是排查上一条(Windows 上 66 条用例失败)时发现的。默认用例 4 条:任何平台上用同一句 `sys.stdout.reconfigure(encoding="utf-8")` 复现(真实的命令行 + 替身包;探针脚本;两个线程同时加载;训练脚本的统一入口),修复前输出是「前一半转义、后一半 UTF-8 字节」。真实模型冒烟 2 条(`test_output_keeps_its_encoding_after_the_framework_is_loaded`、`test_cli_infer_error_after_loading_real_ultralytics_keeps_the_encoding`):只有用例、没有修复的代码在 Windows 流水线上是 `2 failed, 28 passed`——指标表与「识别失败(MODEL_LOAD_FAILED)」都是 UTF-8 字节;Linux 上 ultralytics 不改编码,30 条全过。第一版修复只包住了 `import ultralytics` 这一句,Windows 上是 `1 failed, 29 passed`:命令行那条好了,训练脚本那条照旧——默认用例里的替身包当时在「导入包」时改编码,与真实的包(懒加载)不一样,所以没抓到;替身包随后改成与真实的包同样的结构(`tests/fixtures/standin_ultralytics.py`),默认用例先红后绿。第二版(训练脚本的入口多导入一句 `ultralytics.utils`)推上去之后,流水线上真实模型冒烟 Linux、Windows 都是 `30 passed`,默认测试 Linux `821 passed, 2 skipped`、Windows `817 passed, 6 skipped`。

### 划分数据集:输出目录盖在原始目录上,加 `--force` 之后原始图片和标签被删光

- **现象**:原始图片在 `proj/images`、标签在 `proj/labels`(不少人就是这样整理的),想把划分结果也放在 `proj` 下,于是 `--out proj`。工具报「输出目录里已经有数据了……加 `--force` 覆盖」;加上 `--force` 再跑,`proj/images`、`proj/labels` 里的原始文件全部被删,随后以 `FileNotFoundError` 崩溃。脚本开头写的是「原始目录不会被改动」。
- **根因**:划分结果固定写进 `<输出目录>/images` 和 `<输出目录>/labels`,`--force` 先把这两个目录整个删掉再写。这两个目录恰好就是原始目录时,删的就是原始数据。工具没有检查输出与输入是否重叠。
- **修法**:动任何文件之前先检查:`<输出目录>/images`、`<输出目录>/labels` 与原始的图片目录、标签目录,只要是同一个目录、或者一个在另一个里面,就拒绝并说明原因、给一个放在旁边的目录作例子;加没加 `--force` 都一样。「输出在原始目录里面」也拒绝——下次划分时,这次生成的图会被当成原始截图。
- **验证**:`test_training_split_dataset.py` 新增 2 条(真实的图片与标签,像用户一样运行脚本):盖在原始目录上(不加 / 加 `--force`)都拒绝、提示里不再出现 `--force`、原始文件逐个比对内容一个不少;输出在原始目录里面、原始目录在输出的 `images` 里面都拒绝;放在旁边(`proj/dataset`)照常划分。修复前这两条都是红的。

### 标签里的 `nan` / `inf` 被当成正常的数字

- **现象**:标签行 `0 nan 0.5 0.2 0.2` 通过了体检,被算作一个正常的目标;类别索引写成 `nan`、`inf`、`1e400` 时,体检以 `ValueError: cannot convert float NaN to integer` / `OverflowError` 崩溃(划分数据集之后的自动体检、自训练里读人工标签,走的是同一个函数)。
- **根因**:标签行里的数用 `float()` 读,它认 `nan`、`inf`,装不下的大数(`1e400`)也成了 `inf`。坐标是 `nan` 时「是否超出 0~1」这些比较全都不成立,于是放行;类别索引转整数时抛异常,没有人接。
- **修法**:`parse_label_rows` 读出数字之后先看是不是都有限,不是就报成这一行的错误(带文件名和行号,和别的坏行一样),训练框架会把这样的图整张丢掉,统计里也不算它。
- **验证**:`test_bad_label_row_is_an_error_that_names_the_file_and_line` 新增 6 组(坐标是 `nan` / `inf`,类别索引是 `nan` / `inf` / `1e400`),像用户一样运行 `check_dataset.py`:退出码 1、点名文件与行号。修复前 6 组都是红的。

### 划分数据集:为了验证集「挪一张过去」,结果训练集缺了类别

- **现象**:5 张图、3 个类别(类别 0 出现在两张图里)按 0.2 划分,类别 0 的两张图都进了验证集,训练集里一张都没有——这个类别学不到。另一组 5 张图,验证集分到 3 张、训练集只剩 2 张。只出现在一张图里的类别,那张图有时被分进验证集。
- **根因**:切开之后的调整是「某个类别只落在一边、而它不止一张图时,挪一张过去」,逐个类别做一遍。挪的那张图上往往还有别的类别,挪走之后原来那一边可能就没有那个类别了,而前面处理过的类别不会再回头看;每挪一张,两边的张数就偏一张,没有往回找补;只有一张图的类别不处理,落在哪边算哪边。
- **修法**:`plan_split` 的调整分三步。①训练集里不能缺类别:某个类别的图全在验证集时挪一张回来,所以只有一张图的类别一定在训练集。②验证集里尽量每个类别都有:缺的从训练集挪一张过去,但只挪「挪走之后训练集一个类别都不少」的图;没有这样的图,就和验证集里的某一张对换(训练集不少类别、验证集的类别变多才换)。③张数往比例上找补,同样只挪「挪走之后那一边不少类别」的图。每个类别两边本来就都有的数据集,结果和以前完全一样。
- **验证**:`test_training_split_dataset.py` 新增 2 条、加强 1 条。3000 个随机小数据集(3~8 张图、3 个类别)逐个核对:不止一张图的类别训练集里一定有;验证集超出比例时里面没有可挪走的图;验证集缺的类别数与**穷举所有分法**得到的最少值相等。换回旧实现,3 条都是红的。实测对照(同样的 2 万个随机小数据集,数「不止一张图却在某一边缺席」的类别):旧实现训练集缺 672 个、验证集缺 93 个;现在训练集缺 0 个、验证集缺 203 个——203 正是穷举得到的下限(这些数据集里,要让验证集有它就得让训练集没有别的类别)。更大一些的随机数据集(50~300 张、2~12 个类别,3000 个):旧实现有 26 个「只有一张图的类别」被分进验证集、验证集张数合计偏离比例 1356 张;现在是 0 和 0。
- **行为变更**:需要调整的数据集(有类别在某一边缺席的),同一个种子划分出来的结果和以前不同;上面那 3000 个较大的数据集里有 72% 结果不变。

### 登记模型:同一个版本号换了权重、单行写法的条目被追加成两份,等五处

- **现象**:①`--version v1` 登记过之后,换一份权重再用 `--version v1` 登记:`models_store/game-v1.pt` 被新权重盖掉,工具报「已更新」并提示让服务重新读取配置——服务读完发现路径、版本号都没变,继续用内存里的旧权重。回退过的情况(配置里是 v1、`models_store` 里还留着 v2)下,自动取到的 v2 也会把留着的那份盖掉。②配置里手写的 `game: {path: ..., version: v1}`(一行)认不出来,在文件末尾又追加了一份 `game:`,同一个名字出现两次。③`--version 2026/01` 以 `FileNotFoundError` 崩溃。④名字叫 `null`、`123`、`on` 的模型登记不上,报的是「改完之后重新读取,这个模型的条目与预期不一致」。⑤`--notify` 指到的地址返回的不是预期的格式(一个列表、`null`)时,以 `AttributeError` 崩溃。另外:已有条目没写 `version` 时报「现在的版本号是 'None'」;新条目被追加到「介绍下一节的注释」后面。
- **根因**:①没有检查目标文件是否已经存在;服务按「路径 + 版本号」判断模型换没换(ADR 0015),同版本换权重在它看来没有变化。②找已有条目用的是「名字后面只有冒号」的写法,名字后面直接跟着值的认不出来;改完之后的核对用的是普通的 YAML 读法,同一个键出现两次时悄悄只认后一个,核对也就过了。③版本号直接拼进文件名,没有校验。④条目的名字没有加引号,YAML 把它们读成空值、数字、布尔。⑤默认返回的是一个对象。
- **修法**:①一个版本号对应一份权重:目标文件已经在、内容又不一样时(逐字节比较),用 `--version` 指定的拒绝登记并说明原因,自动取号的继续往后取并在结果里说明跳过了哪些;同一份权重重复登记不算错。②名字后面跟着什么都认;读配置(改之前、改之后)换成「同一个键写两次就报错」的读法——文件里本来就有重复名字时先让用户改掉,改完之后出现重复则不落盘。③版本号按模型名的规矩校验(字母、数字、下划线、短横线、点)。④名字和类别名一样,需要引号时自动加。⑤返回的不是「带 models 列表的对象」时按通知失败处理(登记已完成、退出码 2)。没写 `version` 的已有条目从 v1 开始;追加时空行与顶格的注释留在新条目后面。
- **验证**:`test_training_register_model.py` 新增 19 条(真实的配置文件与权重文件,像用户一样运行脚本,结果用服务自己的配置加载代码读回来):同版本不同权重被拒绝、旧权重与配置都没动;自动取号跳过留着的 v2、登记成 v3;三种不合适的版本号;六个会被 YAML 误读的名字(`null`、`123`、`on`、`1.10`、`007`、`True`)登记、读回、再登记(就地更新、条目只有一份);四种单行写法的已有条目就地替换;文件里名字写了两次时拒绝;追加位置;通知返回四种意外内容(真实的本地 HTTP 服务)。修复前其中 18 条是红的(「返回的不是 JSON」那一条原来就按通知失败处理)。

### `ocr-yolo infer`:C 扩展攒着的输出落在结果 JSON 后面

- **现象**:识别过程中有 C 扩展用 `printf` / `puts` 往标准输出写了东西,`ocr-yolo infer ... > out.json` 的文件里,结果 JSON 后面多出那几行——接在后面解析的程序报 `JSONDecodeError: Extra data`。输出接终端时看不到这个问题。
- **根因**:`library_output_to_stderr` 把 `sys.stdout` 这个名字和 1 号文件描述符都指向标准错误,拦住了 `print`、日志处理器、直接写文件描述符这三种写法。但 C 运行库的标准输出自己还有一层缓冲:输出接着管道或文件时,`printf` 的内容先攒着,不满不写。识别结束把 1 号文件描述符恢复之后,这些内容还在缓冲区里,等进程退出才写出去——写到的是已经恢复的标准输出。
- **修法**:改道之前、恢复之前各让 C 运行库冲一次缓冲(`fflush(NULL)`,POSIX 上取进程自己的 C 库,Windows 上取 `ucrtbase`)。前一次让「之前攒下的」留在标准输出,后一次让「这期间攒下的」去标准错误。够得着的是进程共用的那份 C 运行库;自带一份运行库的扩展、关掉了与 C 同步的 C++ 流够不着(写在函数说明里)。
- **验证**:`test_only_the_result_goes_to_standard_output`(真实的命令行 + 真实的模板识别器,包一层在识别前往标准输出写几行)增加第四种写法:真实的 C 运行库 `puts`。`test_console_encoding.py` 新增 1 条:改道之前写的留在标准输出、改道期间写的去标准错误、顺序不乱。修复前两条都是红的(前一条正是 `Extra data`)。Windows 上的结果以流水线为准。

### 模型 / 模板配置:同名写两次悄悄只留后一个;`on`、`1.10`、`007` 被 YAML 改写

- **现象**:①`models.yaml` 里同一个模型名写了两次(多半是复制一段忘了改名),服务照常启动,只认后一个,前一个就这样没了,没有任何提示。②模板取名 `on` / `off`(开关的两个状态),登记成了 `True` / `False`,请求里按 `on` 找报 `TEMPLATE_NOT_FOUND`;类别名同理,检出的 `label` 是 `"True"`。③`version: 1.10` 读成 `1.1`,`007` 这样的名字读成 `7`,类别索引 `010` 按八进制读成 8。④`~:`(空名字)登记成一个叫 `None` 的模型;`version:` 留空版本号是 `"None"`;类别索引 `0.7` 当成 0、`true` 当成 1;没写名字的类别叫 `"None"`。⑤`version: 2026-02-30`(按日期起的版本号,偏偏没有这一天)让读配置直接抛 `ValueError: day is out of range for month`,启动时是一屏调用栈。
- **根因**:配置用 `yaml.safe_load` 读。YAML 规定同一张表里键不能重复,PyYAML 却不报错、后者覆盖前者;没加引号的 `on`、`1.10`、`007`、`~` 按 YAML 的规则是布尔、小数、八进制数、空值,代码再用 `str()` 把它们变回文字,变回来的已经不是写的那样了。日期和整数,PyYAML 光看样子就认,转的时候才发现转不出来。
- **修法**:`config_loader.py` 换了读法,原则是「写的是什么,读到的就是什么」(ADR 0017)。①表里的键按写的原样取文字,同一张表里同一个键写两次报错,点名是哪个键、哪两行(`<<: *别名` 这种合并写法照常可用)。②版本号、类别名、`default_classes` 从「原来的写法」里取,不经过 YAML 对数字、布尔的解读;`version` 留空等于没写。③类别索引只认不小于 0 的整数(ASCII 数字);名字不能为空;类别名、提示词必须是一段文字。④样子像日期、整数却转不出来的写法当成文字;明说了类型、内容却对不上的(`!!bool maybe`)也一样。⑤被 `*别名` 引用多次的节点只转一次、各处共用,不成倍展开;绕回自己的引用报错。模板参数(`threshold`、`scales`)和 `path` 仍按 YAML 的规则读,行为不变。模板管理接口自己维护的登记表是程序写的(该加引号的都加了),读法不变。
- **验证**:`test_config_loader.py` 新增 47 条(真实的配置文件):13 个会被 YAML 改写的名字,作为模型名、模板名原样读回;版本号 `1.10`、类别名 `on` / `off` / `007` / `null`、索引 `010`;`version` 三种留空写法;五种「写了两次」(模型名、`1` 与 `'1'`、字段、类别索引、模板名)报错并点名行号;合并写法照常;十三种以前被悄悄接受的写错(空名字、非整数索引、没写名字的类别等);加了引号的 `'~'` 是名字;`2026-02-30`、`2026-13-01`、`0x_` 当版本号、类别名、提示词原样读回,当模板参数时点名报错;`!!bool maybe` 等四种对不上的类型标记;绕回自己的引用报错;别名套 18 层(展开是 26 万项)的文件,读它用的函数调用次数不到一万(展开的话五十万以上)。把加载器换回修复前的版本,其中 43 条是红的。训练工具登记的六个特殊名字(`null`、`123`、`on` 等)由登记模型的用例经服务的加载代码读回。
- **行为变更**:以前靠 YAML 的改写「碰巧能用」的配置会变:名字写成 `on` 的条目以前叫 `True`,现在叫 `on`;`version: 1.10` 以前是 `1.1`,现在是 `1.10`(响应里的 `model_version` / `template_versions` 跟着变);同名写两次、空名字、非整数的类别索引,以前能启动,现在启动时报错并说明在哪。

### 文字识别开多个工作进程:全新环境里同时到的头两个请求,一个失败

- **现象**:`OYE_OCR_WORKERS=2`,机器上还没下载过 PaddleOCR 的模型(新机器、没挂模型卷的新容器),两个文字识别请求同时到:一个成功(43.5 秒,含下载模型),另一个 18.3 秒后返回 `500 INTERNAL`「ocr 工作进程启动失败:FileNotFoundError: … ch_PP-OCRv4_det_infer.tar.tmp」。
- **根因**:两个请求各拉起一个工作进程,两个进程同时发现模型不在、同时去下载。PaddleOCR 下载模型的做法是先写一个固定名字的临时文件(`….tar.tmp`),写完再挪成正式的名字;后挪的那个发现临时文件已经被对方挪走了。与本项目的代码无关也能复现:两个进程同时首次构造 `PaddleOCR(...)`,一个退出码 0,另一个退出码 1、同样的报错。
- **修法**:还没有任何工作进程就绪过时,一次只拉起一个(`ProcessIsolatedRecognizer._start_worker`);第一个就绪说明文件已经在了,之后的照常同时启动。第一个没起来不影响下一个接着试。代价是冷启动时第二个工作进程要等第一个就绪后才开始加载(模型已经在本地时,多等几秒)。
- **验证**:默认用例 3 条(`test_isolated_recognizer.py`,真实的工作进程;识别器工厂照 PaddleOCR 的做法写文件——固定名字的临时文件、写完再挪):两个请求同时到都成功;三个工作进程里只有第一个单独加载,后两个的加载时间重叠;第一个启动失败后下一次照常。修复前前两条是红的,报错与真实 PaddleOCR 上的一样(`工作进程启动失败:FileNotFoundError`)。真实模型冒烟 1 条(`test_two_ocr_workers_starting_cold_together_real`:真实服务进程、真实下载,家目录指到空目录):本机替代环境里换回修复前的代码是红的(两个请求的状态码 `[500, 200]`),修复后通过;直接调识别器量到的是修复前一个成功、一个 `INTERNAL`,修复后两个都成功(37.8 秒、42.6 秒),两个工作进程都在。

### 文字识别的模型加载不了:只回一个含糊的 500

- **现象**:第一次用文字识别要联网下载模型。下载不下来(离线、网络不通)、模型目录写不了时,请求得到 `500 INTERNAL`「服务内部错误,请凭 request_id 查服务日志」;开了工作进程时是 `500 INTERNAL`「ocr 工作进程启动失败:NotADirectoryError …」。调用方看不出是模型没到位,更不知道该怎么办。
- **根因**:构造 PaddleOCR 引擎时抛的异常没有人接,落到了统一的兜底。目标检测的权重读不出来早先已经改成 `MODEL_LOAD_FAILED`,文字识别这边没有照做。
- **修法**:`OcrRecognizer._ensure_engine` 把构造引擎时的异常统一答复成 `MODEL_LOAD_FAILED`,`details` 是 `{"method": "ocr", "reason": 一句话原因}`,消息说明模型下到哪、离线环境怎么办;原始异常挂在 `__cause__` 上,服务照旧把完整的调用栈记一次日志。失败不记下来,原因消除之后下一次请求照常加载。工作进程里出的同一个错原样传回服务进程,两种模式的答复相同。「一句话原因」提成公共函数 `errors.brief_reason`,读 YOLO 权重的地方同用。
- **验证**:默认用例 3 条(`test_ocr_engine_options.py`;默认环境没有 paddleocr,用替身顶替第三方的引擎类,它失败时抛的是真实 PaddleOCR 2.10 下载失败的原话):识别器层的错误码与原因、原因消除后重新加载、经 HTTP 的答复与日志里的调用栈。真实模型冒烟 2 条(`test_ocr_models_that_cannot_be_loaded_real`,服务进程内 / 工作进程各一条;真实服务进程,家目录下的 `.paddleocr` 是个文件,PaddleOCR 连模型目录都建不出来):答复是 `MODEL_LOAD_FAILED`;把文件拿掉、把模型拷到位之后不重启,下一个请求识别成功。本机替代环境里换回修改前的代码两条都是红的(答复分别是上面「现象」里的两句)。

### `.env` 带 BOM:第一行的配置项被悄悄忽略(第一行是密钥时,鉴权没开)

- **现象**:给「配置项写错」补 `.env` 的情形时顺手试了几种 Windows 上常见的存法。带 BOM 的 UTF-8(旧版记事本存 UTF-8 时必加;Windows PowerShell 5 的 `Out-File -Encoding utf8` 也加):文件内容是 `OYE_API_KEYS=["k1"]` 加 `OYE_MAX_WORKERS=7` 两行,读出来 `api_keys` 是空的、`max_workers` 是 7——第一行没被读到,服务在没有鉴权的情况下启动,没有任何提示。这是 v0.3.0 就有的问题。
- **根因**:pydantic-settings 默认按 `utf8` 读 `.env`,BOM 不会被去掉,成了第一行名字的一部分(`\ufeffOYE_API_KEYS`);不认识的名字按配置是忽略的(`extra="ignore"`)。
- **修法**:`Settings` 的 `env_file_encoding` 设为 `utf-8-sig`(带不带 BOM 都认)。
- **验证**:`test_dotenv_file_saved_with_a_byte_order_mark_is_read_in_full`(带 BOM 的两行文件,两项都读到、鉴权开启;修复前 `assert [] == ['k1']`)、`test_dotenv_file_without_a_byte_order_mark_still_reads`(不带 BOM、带中文注释的照常)。

### 配置项(环境变量)写错:一屏调用栈,还可能把密钥带进启动日志

- **现象**:给预加载做真实运行时,`OYE_PRELOAD_MODELS=game_a`(列表没写成 JSON)让 `ocr-yolo serve` 打印 48 行调用栈、退出码 1,最后一行是 `SettingsError: error parsing value for field "preload_models" from source "EnvSettingsSource"`——要自己从字段名反推是哪个环境变量,也没说该怎么写。`OYE_MAX_WORKERS=abc` 这类是 24 行。三个命令(`serve` / `infer` / `mcp`)都一样。顺着查下去还有一处更要紧的:pydantic 的报错会带出写的内容——`OYE_API_KEYS='"sk-…"'`(写成了一个字符串、不是列表)时输出里有 `input_value='sk-…'`,`OYE_API_KEY_NAMES='{"sk-…": 5}'` 时有 `api_key_names.sk-…`,密钥原文就这样进了启动日志(用修改前的代码实测,两种各 1 行)。
- **根因**:配置项由 pydantic-settings 读取,读不出来时抛它自己的异常,命令行入口没有接。此前只接了配置**文件**(`models.yaml` / `templates.yaml`)写错的情形。
- **修法**:`cli.main()` 在分发命令之前先读一遍配置项(`settings.bad_settings_report()`),读不出来就在标准错误上说明、返回 2。说明只用 pydantic 给的「哪一项、哪一种错、约束是多少」,不用它带的输入值,字典的键也不写:
  - 列表 / 字典没写成 JSON:`OYE_PRELOAD_MODELS(环境变量)的值不是合法的 JSON:列表要写成 ["a", "b"] 这样`;写在 `.env` 里的会说「(.env 文件)」。
  - 类型、范围、可选值不对:`OYE_MAX_WORKERS 要填整数`、`OYE_MAX_WORKERS 不能小于 1`、`OYE_DEVICE 只能是 auto、cpu、cuda 之一`、`OYE_API_KEYS 里的每一项都要填字符串`;这类错误看不出值是从哪读来的,另起一行提示「配置项写在环境变量里,或者启动目录下的 .env 文件里」。几处写错一次列全。
  - `.env` 不是 UTF-8 编码(旧版记事本存出来的 GBK、Windows PowerShell 的 `>` 写出来的 UTF-16):`启动目录下的 .env 文件不是 UTF-8 编码,读不出来(另存为 UTF-8 即可)`。这一条是第一版漏掉的:解码错误和「不是 JSON」那个异常是同一个基类,第一版把它说成了「有一个列表或字典类型的配置项不是合法的 JSON」,用 GBK 的文件真实运行时才发现。认不出来的错误现在原样抛出,不猜。
  - pydantic-settings 的那个异常类在各版本里导出的位置不一样(声明的最低版本 2.2 在 `sources` 里,锁定的 2.14 在顶层;两个版本的安装包都看过),所以按它们共同的基类 `ValueError` 接,不导入它。
- **验证**:默认用例 21 条(`test_cli.py`):10 种写错各自的第一行说明;4 种含密钥的写法,输出里都没有密钥原文;几处写错全部列出;写在 `.env` 里的指明来源;`.env` 是 GBK / UTF-16 的两种;真实运行三个命令各一次(退出码 2、没有调用栈、标准输出为空——`mcp` 的标准输出是协议通道)。修复前全红(抛出的是 `SettingsError` / `ValidationError` / `UnicodeDecodeError`)。

### 开放词汇检测的文字编码器加载不了:只回一个含糊的 500,预加载时是几十行调用栈

- **现象**:给部署文档写「开放词汇模型的文字编码器从哪来」时,拿真实服务试了不能联网的机器(把服务进程的代理指到一个不通的端口):编码器文件(`ViT-B-32.pt`,约 350 MB,第一次用时下载)不在位时,`/v1/detect/open` 返回 `500 INTERNAL`「服务内部错误,请凭 request_id 查服务日志」;启动时预加载点了这个模型,`ocr-yolo serve` 打印 79 行调用栈、退出码 1。和文字识别的模型加载不了(本批次已修)是同一类问题。另外,文件该放在哪并不显然:目录由 ultralytics 自己的设置 `weights_dir` 决定,操作的人未必知道。
- **根因**:下载那一步抛的是 `urllib.error.URLError`,识别器没有接,一路成了「未预期的异常」;预加载只把 `EngineError` 转成一两行说明,别的异常原样抛出。
- **修法**:`recognizers/yolo_world.py::apply_prompts` 里,设提示词那一步出错、而编码器没建出来(内层模型上没有它)时,抛 `MODEL_LOAD_FAILED`:消息说明第一次使用要联网下载、离线怎么办,并写出文件该放的目录;`details` 是 `{"method": "yolo_world", "reason": 原因, "dir": 目录}`。目录取自 ultralytics 的设置(`weights_dir` 下的 `clip`),问不到就不写。失败不记住,原因消除后下一个请求照常加载。编码器已经在了、是别的地方出错的,不说成「模型加载失败」,原样抛出。
- **验证**:
  - 默认用例 4 条(替身照 ultralytics 的两层结构,抛的是真实运行里的原话):建不出来时是 `MODEL_LOAD_FAILED` 且带原因;原因消除后再请求成功、编码器只建一次;编码器在了之后的错误原样抛出、编码器照样留着;预加载报出「模型 world 加载不了(MODEL_LOAD_FAILED)」与原因。修复前 3 条是红的(抛出的是 `URLError`)。
  - 真实服务冒烟 1 条(`test_yolo_world_text_encoder_that_cannot_be_loaded_real`):服务进程的权重目录经 ultralytics 自己的设置指到一个空目录、代理指到不通的端口。预加载:退出码 2、没有调用栈、说明里有目录与原因;不预加载:`500 MODEL_LOAD_FAILED`,`details.dir` 就是那个空目录下的 `clip`;把编码器文件拷到 `details.dir` 之后,同一个服务进程的下一个请求 200 并检出 person。换回修改前的识别器,这条在第一步就失败(退出码 1,输出是调用栈)。
  - 权重目录的两种默认位置都实测过:ultralytics 装在一个 git 仓库的目录树里时(克隆仓库 + `uv sync` 就是这样),设置文件第一次创建时写下的是「仓库根目录/weights」(绝对路径,与从哪启动无关);不在 git 仓库里时写下的是相对路径 `weights`,按每个进程的启动目录解析。

### 开放词汇检测:升级 ultralytics 之后,每换一组提示词要 3 秒

- **现象**:为「启动时预加载」做实测时发现,开放词汇模型(yolov8s-worldv2,CPU)换一组提示词的那个请求要 3.1 秒,之后同一组提示词是 0.15 秒。ADR 0007 记的是「`set_classes` 每次约 200 毫秒」。提示词是每个请求自己带的,来回换是这个接口的常态。
- **根因**:本批次把 ultralytics 从 8.4.60 升到了 8.4.251(为的是训练那边的热身问题),升级时只核对了 `yolov8n` 的检出与耗时,没有核对开放词汇模型换提示词这条路。新版本公开的 `YOLOWorld.set_classes` 变了两处:内层 `set_classes` 的 `cache_clip_model` 默认值从 `True` 改成了 `False`——每次都从磁盘重新加载文字编码器(约 350 MB 的 CLIP);设完之后把 predictor 重置,下次推理时重建。这个退化没有随任何版本发布(v0.3.0 用的是 8.4.60)。
- **修法**:识别器不再调公开的 `set_classes`,改为照它的三步自己做(`recognizers/yolo_world.py::apply_prompts`):设提示词直接调内层模型并要求用留着的编码器、改类别名、重置 predictor。编码器加载一次,留在模型实例上(模型被卸载、被挤出内存时跟着释放),不留在内层模型上;换完提示词回收一次垃圾。内层接口对不上(将来的版本改了)时退回公开接口——慢,但结果一样。实测过程中排除掉的三种做法:
  1. **只改提示词、不重置 predictor**(8.4.60 的做法):快(设提示词 0.06 秒、推理 0.14 秒),但**检出的是上一组提示词的结果,而且不报错**——新版本的 predictor 用的是重建那一刻拷贝的模型。
  2. **让内层模型自己留着编码器**(只把开关打开):predictor 重建时拷贝内层模型,编码器挂在上面就被一起拷贝,每次推理多 0.25 秒(0.22 → 0.47 秒)。所以用之前挂上去、用完摘下来。
  3. **不回收垃圾**:重置 predictor 留下的是成环的垃圾,每次几十 MB,要等回收器跑到才释放;连续换 80 次,内存在 1034~1475 MB 之间来回。换完回收一次(60 毫秒),内存稳定在 1025~1026 MB。
- **验证**(真实模型 yolov8s-worldv2,Intel i7-8700B,CPU,机器负载 2~5;每种情况各起一个新进程,三组提示词轮着换 80 次):

  | | 每换一次提示词(含随后的那次推理) | 进程内存 |
  |---|---|---|
  | 8.4.60,公开接口(升级前) | 0.25 秒 | 稳定在 1019 MB |
  | 8.4.251,公开接口(修复前) | 3.13 秒 | 473~604 MB |
  | 8.4.251,修复后 | 0.38 秒 | 稳定在 1025~1026 MB |

  也就是回到了升级前的水平:快了 8 倍,内存与升级前相同(比修复前多约 0.5 GB,那是留在内存里的文字编码器)。比升级前多出来的 0.13 秒,是新版本要求的 predictor 重建(推理 0.14 → 0.22 秒)和那次垃圾回收(0.06 秒)。经真实服务(HTTP)量:换提示词的请求 3.06~3.77 秒 → 0.34~0.38 秒(各 3 轮),头一个请求、重复请求不变。8.4.60 的安装包取自 PyPI,哈希与旧锁文件里登记的一致。
  - 默认用例 7 条(`test_yolo_world_prompts.py`;默认环境没有 ultralytics,替身照 8.4.251 的两层结构写,只模仿上面试出来的三件事):来回换提示词只建一次编码器;每次推理生效的是这次请求的提示词;重建 predictor 时编码器不在内层模型上;默认提示词与请求带的提示词共用一个编码器;相同提示词不动模型;模型卸载后编码器跟着释放;内层接口对不上时退回公开接口。修复前其中 3 条是红的(编码器建了 4 次、3 次;没有留着的编码器)。
  - 真实模型冒烟 1 条(`test_yolo_world_prompt_switch_reuses_the_text_encoder_real`):四个请求换三组提示词,数文字编码器建了几次(原函数照常执行,只多记一笔),并与另一个全新的模型对象走公开接口的检出逐项比对(标签、置信度、框)。修复前:四个请求 3.01 / 3.04 / 3.08 / 3.17 秒,「文字编码器建了 4 次」;修复后 3.05 / 0.33 / 0.35 / 0.36 秒,通过。以后升级 ultralytics 时内层接口变了、悄悄退回慢的做法,这条会红。

### 两个 Docker 镜像构建不出来;能构建之后发现镜像有 27.7 GB

- **现象**:本机没有 Docker,镜像此前从没有在流水线上构建过。新增镜像构建的流水线后,第一次运行两个镜像都在安装依赖这一步失败:`error: Failed to download and build clip @ git+https://github.com/ultralytics/CLIP.git@…`、`Git executable not found`。装上 git 之后能构建了,`docker image ls` 报告的大小是 CPU 镜像 27.7 GB、GPU 镜像 33.1 GB。
- **根因**:①`yolo` 依赖里的 `clip` 从 git 仓库安装(它没有发布到 PyPI),两个镜像都没装 git——从 v0.3.0 加入 YOLO-World(提交 `1767f85`)起,镜像就构建不出来。②uv 的下载缓存留在镜像里,每个包存了两份(缓存一份,虚拟环境里一份)。
- **修法**:①两个 Dockerfile 的 `apt-get install` 加上 `git`。②设 `UV_NO_CACHE=1`,安装时不留缓存。两条守门用例(`test_docker_assets.py`:锁文件里有 git 源的依赖,镜像就得装 git;安装时不留缓存)——换回修复前的 Dockerfile 两条都是红的。新增 `.github/workflows/docker.yml` 与 `scripts/docker_smoke.sh`:构建两个镜像,起容器,在容器里用自带的 Python 发真实请求——模板匹配(示例模板在示例图上的位置)、文字识别(真实游戏截图上的赛道名)、目标检测(自带的 `yolov8n` 找到画面里的人物)、开放词汇检测的文本编码器能导入;再换一个容器,确认文字识别的模型留在卷里、不用重新下载。
- **验证**:流水线(GitHub Actions,`ubuntu-latest`)。镜像大小(`docker image ls` 报告的数):CPU 27.7 → 14.4 GB,GPU 33.1 → 19.8 GB。容器里的 Python 环境 8.4 GB,最大的是 NVIDIA 的 CUDA 库 4378 MB、torch 1759 MB、paddle 721 MB、triton 641 MB。两个镜像的构建各 10~12 分钟;容器内的四项识别全部通过。GPU 镜像在显卡上的推理没有验证(流水线的机器没有显卡,GPU 镜像是按 CPU 跑的)。
- **留下的问题**:CPU 镜像里也有那 4.4 GB 的 CUDA 库——锁定的 torch 在 Linux 上是带 CUDA 的构建。要去掉它得给依赖声明加一个「Linux 上用 CPU 版 torch」的选项,另行处理。
- **后续(已处理,计划 #49,ADR 0019)**:新增依赖组 `yolo-cpu`(清单与 `yolo` 相同,Linux 上 torch / torchvision 取 PyTorch 官方的 CPU 构建,版本号相同),`Dockerfile.cpu` 改用它。流水线实测(两次):CPU 镜像 `docker image ls` 报告 14.4 → 4 GB,镜像里全部文件的总和 2.9 GB,Python 环境 8.4 → 2.4 GB(最大的是 torch 742 MB、paddle 721 MB),构建 135 秒 / 140 秒;镜像里 `torch 2.10.0+cpu`、没有 NVIDIA 的运行库,容器内的识别全部通过。GPU 镜像不变(19.8 GB,文件的总和 12 GB,`torch 2.10.0+cu128`)。流水线的 Docker 是 29.4、存储驱动 `overlayfs`,`docker image ls` 报告的数比文件的总和大。真实模型冒烟全集在 Linux 的两种构建上各 37 条通过。锁文件只多出两个条目;按新旧锁文件导出四种现有安装组合的依赖清单,逐行相同。

### 容器里第一次文字识别返回 504(不是缺陷,记录在案)

- **现象**:镜像验证脚本第一版在文字识别这一步失败:`POST /v1/ocr` 返回 `504`。
- **根因**:文字识别的模型在第一次使用时下载(三个文件共约 17 MB)。流水线的机器到模型下载站约 300 KB/s(容器日志:4780 KB 的检测模型下了 16 秒),30 秒时第二个文件还没下完,超过了请求超时(`OYE_REQUEST_TIMEOUT_S`,默认 30 秒)。超时之后下载在后台继续,下载完之后的请求照常成功——实测第一次文字识别从发出到成功共 53~60 秒,中间一次 504。服务的行为与设计一致。
- **修法**:验证脚本遇到 504 等 10 秒再试(最多等 15 分钟)。部署文档 3.4 写明这个现象,以及用卷留住模型的做法(`-v ocr-models:/root/.paddleocr`,验证脚本的第二个容器核对了这一点)。

### 锁文件里留着永远不成立的条件:改一下版本号,`uv lock` 改写三百多行(只涉及锁文件的写法,装出来的东西没有变)

- **现象**:准备发布时把项目版本号从 0.3.0 改成 0.4.0,`uv lock` 除了版本号那一行,还改写了锁文件 300 多行。
- **根因**:加入互斥的依赖组 `yolo-cpu` 那一次(计划 #49),`uv lock` 是在原有锁文件上接着生成的,留下了两类多余的写法:①一批依赖的条件后面多了一截「或者 `yolo` 与 `yolo-cpu` 同时选中」——这两个依赖组互斥,这一截永远不成立;②只给 Windows 用的 `paddlepaddle 2.6.2` 多列了 8 个其他平台的安装包。`uv lock --check` 认为这样的锁文件有效,所以当时没有察觉;uv 下一次真的重新解析时会把它们去掉,于是改一个不相干的地方就带出一大片改动。
- **修法**:让 uv 重新解析一遍,把得到的锁文件单独提交(版本号不动);之后发布时锁文件就只改版本号那一行。
- **验证**:新旧两份锁文件解析后比较——条目与版本号完全相同,没有哪个安装包的哈希变了,`paddlepaddle 2.6.2` 的安装包从 10 个回到 2 个(都是 Windows 的)。按新旧锁文件导出 13 种安装组合的依赖清单(不带依赖组、`dev`、`ocr`、`yolo`、`yolo-cpu`、`mcp` 以及它们的组合,含各平台的条件),逐行相同。从新的锁文件出发改版本号再锁一次,只改了版本号那一行。流水线(在新的锁文件上):默认测试 Linux 962 个通过、Windows 958 个通过;两个镜像构建并在容器里跑通识别(CPU 镜像仍是 `torch 2.10.0+cpu`、4 GB);真实模型冒烟在 Linux 的两种 torch 构建与 Windows 上各 37 条通过。
- **怎么察觉**:改完依赖声明并 `uv lock` 之后,临时改一下项目版本号再 `uv lock` 一次;锁文件要是不止改了版本号那一行,就说明里面留着多余的写法,把这次的结果(版本号改回去)提交。

### 核实后不成立

- **MCP stdio 模式下 PaddleOCR 的日志污染协议通道**(计划第 5 项):用真实的 `ocr-yolo mcp` 进程 + 真实 PaddleOCR 实测,`OYE_OCR_WORKERS` 为 0 和 1 时标准输出上都没有协议以外的内容(MCP SDK 接管了标准输出,PaddleOCR 的日志落在 stderr)。不需要改代码;新增的两个真实模型冒烟用例与一个默认用例(`test_mcp_stdio_process.py`)把这一点守住,Linux 与 Windows 流水线都通过。

### 明确不改

- **`OYE_OCR_WORKERS` 默认开启**:只用 OCR、请求不并发的部署没有收益,却要多付一个进程的内存(Linux 上约 1.6 GB)和首个请求的启动时间。保持默认关闭,由部署者按负载决定;判断依据与实测数字见部署文档 6.2。
- **给 YOLO / 模板匹配也做进程隔离**:两者推理期间会释放 GIL(实测其他线程被卡住 0 ms),没有收益。
- **在服务进程内提供 OCR 线程数配置**:服务进程先加载了 torch(Windows 上的 DLL 顺序要求),实测这种情况下线程数配置白占 CPU 不提速;只在工作进程里提供。
- **工作进程推理中途退出时自动重试**:推理可能已经产生副作用,也可能正是这张图让它崩的;本次请求返回 `INTERNAL`,下一个请求用新进程。只有「请求还没送达就失联」才换一个重发。
- **改掉服务进程「先加载 torch」的顺序**:它在 Linux 上让 PaddleOCR 多用了核,属于意外得来的好处,但改顺序有 Windows 上 DLL 加载失败的已知风险(2026-07-24 批次),不动。
- **引入 Pillow 在解码前读尺寸**:多一个基础依赖;而且两套解析器对同一个文件的理解不一致的地方,恰恰就是漏洞。五种格式的文件头自己读,与 OpenCV 的真实解码结果逐一对照。
- **给 TIFF / JPEG 2000 / AVIF 等写结构核对**:格式复杂,「按声明的数字分配内存」的字段很多,写不全;截图场景用不到这些格式。默认不解码,需要的部署自己放开并承担风险。
- **把图片解码放进独立进程并限制内存**:能兜住一切格式,但要常驻解码进程、每张图跨进程传一次,三个平台限制内存的机制各不相同。对截图识别来说代价与收益不相称。
- **上限以内的图解码所占的内存**:4096×4096 的 PNG 解码这一步约 100 MB,属于正常开销;由 `OYE_MAX_IMAGE_PIXELS`、并发数与容器内存上限共同约束(部署文档 7.1)。
- **请求体发得极慢的连接**:服务自己不设请求体读取超时,由反向代理处理(部署文档 7.1 给了 Nginx 的写法)。
- **被请求体上限拒绝的请求不计入 `/metrics`**:`/metrics` 的请求计数是按识别方式统计的,还没进入识别流程就被拒绝的请求(401、422、上传超限)本来就都不在里面;这些请求在访问日志里有记录。
- **服务进程里 ultralytics 的运行时自动装包**:只在训练工具里关掉。服务把图片以数组的形式交给模型,不经过会触发它的那条路径(打开图片文件);模型格式缺依赖时的自动安装(比如加载 ONNX 格式的权重)是既有行为,手头没有能复现的条件,不在没有实测的情况下改服务的行为。确实不想让服务进程装任何东西的部署,自己设环境变量 `YOLO_AUTOINSTALL=false` 即可。
- **监视模型配置文件、变了就自动重读**:会读到写了一半的文件,多一个后台线程,什么时候生效说不准。改完配置调一次 `reload-config`,登记脚本带 `--notify` 时替你调(ADR 0015)。
- **通过接口上传模型权重**:权重是几 MB 到几百 MB 的文件,要另一套存储、校验与清理;目前训练与服务在同一台机器或共享磁盘上,配置文件是唯一的事实来源(ADR 0015)。
- **训练用的 `data.yaml` 里的类别名不按「写的原样」读**:服务的两份配置改成了按原样读(ADR 0017),`data.yaml` 不跟着改。它主要是给训练框架读的,训练框架按 YAML 的规则读(没加引号的 `on` 是布尔),权重里记下的类别名也是那样读出来的;工具要是按原样读,就会和权重里的对不上。工具自己写 `data.yaml` 时(划分、自训练、演示数据)该加引号的都加了。
- **托管模板登记表的读法**:它由服务自己写(`yaml.safe_dump`,该加引号的都加了),读回来与写进去的一致,不需要「按原样读」。
- **`ocr-yolo infer` 参数里几处宽松的地方**:`--methods ocr,ocr`(同一种方式写两次)照单全收、只做文字识别时带上的 `--model` 被忽略、`--roi` 接受全角数字和 `1_0` 这种写法(Python 的 `int()` 认)。都不会得出错误的结果,规则与 HTTP 接口的请求校验一致,不为它们单独加校验。
- **同一个版本号、同一个路径,只是权重文件换了,`reload-config` 不重新加载**:这是 ADR 0015 的既定规则(这种情况调 `POST /v1/models/{name}/reload`)。登记脚本现在不让同一个版本号换权重,正常流程走不到这里。
- **预加载默认开启**:默认是第一次用到才加载——服务一两秒就能连上,不用的识别方式不占内存。默认预加载会让只用模板匹配的部署白付文字识别引擎的内存与启动时间;要预加载哪些也只有部署的人知道。保持默认关闭(ADR 0018)。
- **`ocr-yolo mcp` 也预加载**:MCP 服务由 AI 客户端按需拉起,客户端等它完成握手是有时限的;预加载会把几秒到几十秒(全新的机器要下载)压在握手之前。保持第一次调用时加载。
- **给 `/ready` 或 `/v1/models` 加「已加载」字段**:预加载在打开端口之前完成、做不成就不启动,端口通了就等于点了名的模型都在内存里,不需要再有一个地方查;之后被挤出内存或卸载的模型下次用到时自动加载,调用方也不必关心。`/ready` 的语义不动(早先批次已记)。
- **不同进程同时第一次下载同一份模型**(并行跑多个 `ocr-yolo infer`、多个副本挂同一个模型卷同时首次启动):下载的那一方(PaddleOCR、ultralytics)写文件时没有互斥,同时下载会互相踩。服务进程内已经处理(文字识别的工作进程第一个单独启动);跨进程要用各平台各不相同的文件锁,在网络文件系统上还不可靠。绕开的办法简单:先跑一次把模型下好,或者让一个副本先启动(带预加载)。
- **文字编码器不在多个开放词汇模型之间共用**:每个加载着的开放词汇模型各留一份(约 0.5 GB)。共用可以省内存,但编码器就得放在识别器上、跟着进程走,模型卸载时不释放;登记多个开放词汇模型的部署少见,先按「跟着模型走」做。

---

## 2026-12-21 性能优化批次（v0.4.0）

> 配套计划:`plan/2026-12-21-性能优化批次.md`,取舍见 `docs/设计与决策.md` ADR 0011 / 0012。
> 本批次以实测驱动:先量出热点再改,每一项都有前后数字。除「输入通道」「GPU 取数」两条是缺陷外,
> 其余是性能问题;默认结果口径不变(模板匹配的输出与改造前逐位相同,有对照测试守护)。
>
> 实测环境:Intel i7-8700B(6 核 12 线程)、macOS、opencv 4.13(带 IPP)。场景为真实游戏截图
> `tests/fixtures/game_menu.png` 等比放大,模板从场景上现裁。复现:`scripts/bench_template.py`
> (内置改造前的算法作对照)、`scripts/bench_http.py`(真实 uvicorn + 真实 HTTP 客户端)。
> 并行相关的数字各轮之间有约 ±15% 的波动(受机器负载与温度影响),下表取同一轮的结果。

### 模板匹配只用一个核:尺度、模板全串行

- **现象**:1080p 截图匹配单个模板要 217 ms,3 个模板 684 ms;匹配期间只有一个 CPU 核在忙,其余闲置。
- **根因**:`TemplateRecognizer.infer` 对「模板 × 5 个尺度」两层循环串行调用 `cv2.matchTemplate`。该函数内部是单线程的(实测墙钟时间 = CPU 时间),但执行期间会释放 GIL——5 个尺度丢进 5 个线程,197 ms 降到 66 ms。
- **修法**:把每个(模板, 尺度)拆成一个任务,交给模块级匹配线程池并行;调用线程自己也参与消化任务,线程池被其他请求占满时不空等,最差退回串行。并行度默认取 `min(8, CPU 核数)`,新增 `OYE_TEMPLATE_WORKERS`(`0` 自动 / `1` 关闭并行)。小于 256×256 的图不并行(调度开销不划算);大图按内存预算自动降并行度;帮手线程占用**全局**内存额度(768 MB;单任务按每像素 28 字节估算,实测小模板约 5~7、模板超过场景四分之一时约 24~26),并行带来的额外内存不随并发请求数放大。匹配核仍是 `cv2.matchTemplate(TM_SQDIFF)`,得分口径不变。
- **验证**:`test_parallel_and_sequential_results_are_identical`(并行与串行逐位相同)、`test_results_identical_to_plain_opencv_reference`(与改造前的原始算法逐位相同)、`test_run_jobs_keeps_order_and_propagates_errors`、`test_corrupt_template_error_surfaces_from_parallel_matching`、内存额度 4 个用例(`test_helper_threads_are_bounded_by_global_memory_budget`、`test_helper_budget_is_shared_across_concurrent_requests`、`test_helper_budget_released_when_job_fails`、`test_recognizer_charges_scene_memory_and_survives_exhausted_budget`)。实测(毫秒,中位数):

  | 场景 | 用例 | 改造前 | 现:关闭并行 | 现:默认并行 | 提速 |
  |---|---|---|---|---|---|
  | 1920x1080 | 阈值 0.97,1 模板 | 216.7 | 189.2 | 56.0 | 3.9x |
  | 1920x1080 | 阈值 0.97,3 模板 | 684.0 | 607.9 | 171.5 | 4.0x |
  | 1920x1080 | 未配阈值,1 模板 | 327.6 | 208.6 | 66.5 | 4.9x |
  | 1920x1080 | 未配阈值,3 模板 | 1059.0 | 620.2 | 163.3 | 6.5x |
  | 1080x2400 | 阈值 0.97,1 模板 | 336.7 | 301.4 | 93.8 | 3.6x |
  | 1080x2400 | 阈值 0.97,3 模板 | 935.9 | 833.6 | 258.7 | 3.6x |
  | 1080x2400 | 未配阈值,3 模板 | 1367.2 | 859.0 | 212.2 | 6.4x |
  | 1280x720 | 阈值 0.97,1 模板 | 97.0 | 88.7 | 21.1 | 4.6x |
  | 1280x720 | 阈值 0.97,3 模板 | 297.1 | 264.9 | 67.9 | 4.4x |

  多轮实测的范围:1080p 单模板 3.2~3.9 倍,3 模板 4.0~5.1 倍。**需要如实说明的局限**:并行是把闲着的核用起来,总 CPU 用量没有减少(「关闭并行」一列才是 CPU 用量的真实降幅,严格阈值下只有约 1.1 倍)。所以很多请求同时到来、CPU 已经跑满时,吞吐提升有限——见下方 HTTP 并发数字。

### 候选提取对整张得分图扫三遍

- **现象**:模板没配阈值(走 0.5 下限)时,同一张图比配了严格阈值慢 100 ms 以上(单模板 328 ms 对 217 ms)。
- **根因**:每个尺度的后处理是 `1 - diff / max_diff`(整图浮点运算)→ `np.where`(整图比较)→ 花式索引取分,三遍全图扫描并把全部候选物化出来;宽松阈值下每个尺度约 160 万个候选,这一步每尺度就要 25 ms。
- **修法**:新增 `select_candidates`——把阈值换算成平方差上限,对平方差图只做一遍比较;候选没超上限时直接取,超过每尺度 200 个的上限时,先在等距抽样上估一个分位数把范围缩到几千个,再精确选出最小的 200 个;最后只对选中的候选用**与原实现相同的 float32 表达式**复核 `得分 >= 阈值`,保证判定口径逐位不变。每尺度的后处理从 25 ms 降到 0.4~1.6 ms。
- **验证**:`tests/unit/test_template_candidates.py` 7 个用例,在真实截图的平方差图上与直白参考实现(整图换算得分 → 阈值 → 稳定排序取前 K)逐元素对照:`test_under_limit_matches_reference_on_real_ssd_map`(严格阈值)、`test_topk_matches_reference_on_real_ssd_map`(宽松阈值,几十万候选)、`test_boundary_candidates_follow_exact_score_predicate`(阈值恰好卡在真实得分上)等。上表「未配阈值」各行的「关闭并行」一列即这一项的纯收益(328 → 209 ms、1059 → 620 ms)。

### 候选超过上限时,并列得分的取舍不确定

- **现象**:平坦模板(纯色块等)会在大片区域打出完全相同的得分,候选数超过每尺度 200 个的上限时,留下哪 200 个没有明确规则。
- **根因**:原实现用 `np.argpartition` 取前 200,并列元素的取舍依赖 numpy 的内部实现,换个版本结果可能不同。
- **修法**:`_smallest_k` 对并列元素按行优先位置(先上后下、先左后右)取前者,结果完全确定。
- **验证**:`test_ties_resolved_by_position`(纯色场景全图并列,取行优先的前 200 个);`test_candidate_count_is_bounded_per_scale` 保持绿(上限语义不变)。

### NMS 是纯 Python 双重循环

- **现象**:候选上千(多尺度 × 每尺度 200)时,去重本身就要几十到两百多毫秒(实测 1000 个候选:密集成簇时 21 ms,稀疏分布时 221 ms)。
- **根因**:`non_max_suppression` 逐对调用 Python 函数算 IoU,复杂度 O(n·k)。
- **修法**:框数达到 32 个时改用 numpy 向量化的贪心 NMS(每保留一个框,一次算出它与其后所有框的 IoU);运算顺序与原实现一致(同为 float64、同样的稳定排序),输出逐位相同。少于 32 个框时仍走原循环(小输入下更省)。同样的 1000 个候选降到 3.8 ms / 23 ms。
- **验证**:`test_nms_vectorized_matches_pairwise_reference`(801 个框,含并列得分、密集重叠簇、零面积框,4 种 IoU 阈值下与逐对参考实现逐元素相同)。

### 缓存命中时仍然整图解码

- **现象**:开启结果缓存后,1080p PNG 的命中请求仍要 28~40 ms。
- **根因**:`run_recognition` 先把图片解码(1080p PNG 约 23 ms),再算缓存键查缓存。而缓存键只取决于原始压缩字节和请求参数,命中时解码结果完全用不上。
- **修法**:顺序改为「读字节 → 字节上限校验 → 查缓存 → **未命中才解码** → 像素上限校验」。只有成功的识别结果才会写入缓存,所以命中就意味着同样的字节此前已通过全部校验;坏图、超限图照常被拒且不进缓存。缓存关闭时仍然连缓存键都不算。
- **验证**:`test_cache_hit_skips_image_decoding`、`test_cache_hit_skips_image_decoding_for_path_input`(用直通计数器观测真实的 `decode_image_bytes` 调用次数)、`test_undecodable_and_oversized_inputs_rejected_with_cache_enabled`、`test_cache_disabled_computes_no_key`。HTTP 实测命中耗时:base64 35.2 → 15.3 ms,本地路径 27.7 → 5.6 ms,文件上传 40.3 → 11.2 ms。

### 上传接口把文件白白 base64 编码一遍

- **现象**:`/v1/recognize/upload` 每次都把上传的文件整体做一次 base64 编码,而编码出的字符串从来不会被解码使用;路由里还提前把图解码了(缓存命中也逃不掉)。
- **根因**:路由为了满足 `RecognizeRequest` 的 schema,硬造了一个 `ImageInput(base64=...)`。
- **修法**:上传的原始字节直接传给管线(`run_recognition(..., raw_bytes=...)`),`ImageInput` 用固定占位;解码统一由管线在缓存未命中后进行。副作用是好事:同一张图不论用上传还是 JSON base64 发来,现在共用同一条缓存。
- **验证**:`test_upload_shares_cache_with_json_request`、`test_upload_undecodable_file_returns_400`、`test_raw_bytes_input_shares_cache_entry_with_base64`、`test_raw_bytes_over_byte_limit_rejected`。

### ROI 请求先整图转色再裁剪

- **现象**:带 ROI 的请求仍对整张图做一次 BGR→RGB 转换,然后才裁出一小块。
- **修法**:先裁 ROI 再转色(裁出的像素逐位相同,且是连续内存)。
- **验证**:`test_roi_crop_is_converted_alone_and_pixel_exact`。

### YOLO / OCR 模型看到的是红蓝对调的图

- **现象**:同一张真实截图(`tests/fixtures/game_race.jpg`),ultralytics 自己读文件能检出 4 个目标,经服务管线只检出 1 个,且框上沿偏了 23 像素;PaddleOCR 读出的文字相同,但置信度与框位置都有偏差(框差 1~3 像素)。
- **根因**:管线内部以 RGB 流转,识别器原样把 RGB 数组递给第三方库。但 ultralytics 对 ndarray 输入按 **BGR** 处理(`predictor.preprocess` 里 `im[..., ::-1]  # BGR to RGB`),PaddleOCR 2.x 同样是 OpenCV 的 BGR 口径(它们自己读文件得到的就是 BGR)。于是模型看到的是红蓝通道对调的图。冒烟测试和 `scripts/gen_expected.py` 是绕过管线、直接把 `cv2.imread` 的 BGR 图喂给 YOLO 识别器的,所以一直没暴露。
- **修法**:管线的 RGB 约定不变,新增 `recognizers.base.rgb_to_bgr`,YOLO / YOLO-World / OCR 三个识别器在调库前转回 BGR(1080p 一次转换约 0.3 ms)。冒烟测试与 `gen_expected.py` 里直接喂 BGR 的地方改为按识别器契约喂 RGB。
- **验证**:默认套件 `tests/unit/test_recognizer_inputs.py` 4 个用例(用最小替身观察「识别器递给模型的数组」——默认环境装不了 torch / paddle,测试里已注明原因);冒烟套件新增 `test_yolo_pipeline_matches_native_file_prediction`、`test_ocr_pipeline_matches_native_file_prediction`,用真实模型断言「服务管线结果 == 库自己读文件的结果」(个数、类别、置信度误差 < 1e-4、框误差 < 0.5 像素),**修复前实测为红、修复后为绿**。12 个冒烟用例在全量依赖环境全过。
- **说明**:本机(x86 macOS)装不了项目锁定的 torch / paddlepaddle 版本,冒烟是在替代环境跑的(torch 2.2.2、ultralytics 8.4、paddlepaddle 2.6.2、paddleocr 2.10);结论依据的是库的输入约定,与版本关系不大,但建议在基准环境再跑一次 `uv run pytest -m smoke`。

### GPU 上 YOLO 取结果会抛 TypeError

- **现象**(按 torch 的既定行为推断,本机无 GPU 未实测):模型跑在 GPU 上时,`np.asarray(boxes.xyxy)` 会抛 `TypeError: can't convert cuda:0 device type tensor to numpy`,YOLO / YOLO-World 请求全部 500。
- **根因**:ultralytics 的结果张量留在模型所在设备上,CUDA 张量不能直接转 numpy。
- **修法**:新增 `recognizers.yolo.boxes_to_numpy`,先 `boxes.cpu().numpy()` 再取 `xyxy / conf / cls`;CPU 上行为等价。
- **验证**:`test_yolo_feeds_bgr_and_reads_boxes_from_device`、`test_yolo_world_feeds_bgr_and_reads_boxes_from_device`(替身张量在未 `.cpu()` 时转 numpy 会报错,模拟 CUDA 张量的行为);CPU 真实模型冒烟全过。GPU 实机验证仍在 `docs/开发说明.md` 的手动测试清单里。

### 端到端实测(HTTP,1080p PNG 1.49 MB,阈值 0.97)

同一份脚本(`scripts/bench_http.py`)在机器空闲时先后跑在改造前(master)与改造后的代码上,检出结果完全相同(`[1.0, [1193, 632, 1366, 835]]`)。改造后一列测于「修正 YOLO/OCR 输入通道顺序与结果取数」那次提交;其后的提交只给并行加了全局内存额度并调整估算系数,1080p 下不改变并行度。在最终提交上复跑(当时机器有其他负载)单请求延迟一致(105.8 / 220.5 / 101.5 ms),并发吞吐受背景负载影响,为 8.0 → 12.0 与 9.1 → 22.4 请求/秒:

| 请求 | 改造前 | 改造后 |
|---|---|---|
| `/v1/match` base64,1 模板(默认五档) | 262.0 ms | 107.1 ms |
| `/v1/match` base64,3 模板 | 729.9 ms | 206.4 ms |
| `/v1/match` 本地路径,1 模板 | 263.0 ms | 96.9 ms |
| `/v1/recognize/upload`,1 模板 | 260.6 ms | 113.6 ms |
| `/v1/match` base64 + ROI 400x300 | 50.3 ms | 42.8 ms |
| `/v1/match` base64,1 模板配 `scales: [1.0]` | 261.3 ms(旧代码不认该参数) | 81.6 ms |
| 4 路并发,默认五档 | 10.2 请求/秒,P50 361 ms,P95 549 ms | 13.8 请求/秒,P50 284 ms,P95 393 ms |
| 4 路并发,模板配 `scales: [1.0]` | 11.6 请求/秒,P50 326 ms | 34.2 请求/秒,P50 111 ms,P95 147 ms |
| 缓存命中 base64 / 本地路径 / 上传 | 35.2 / 27.7 / 40.3 ms | 15.3 / 5.6 / 11.2 ms |

改造后单模板请求里,识别本身约 60 ms,其余主要是 PNG 解码(约 23 ms)与传输、base64、JSON(约 15 ms),这部分是固定开销。

### 明确不改

- **自研「共享场景频谱」匹配核**:完整实现并实测过,串行快 1.4 倍,但多线程一起跑被内存带宽卡死(1080p 并行 5 路 95 ms,不如「原核 + 并行」的 68 ms;4K 慢 1.5 倍),代码量与数值风险更大而收益为负,已删除。数据见计划文档第四节。
- **金字塔 / 降采样搜索**:无损剪枝在阈值 0.97 时粗层仍幸存 7%~60%,剪不动;有损版本会漏检。
- **单尺度下把场景切成横条并行**:重叠区让总计算量变成 1.4~1.9 倍,只在「单尺度 + CPU 空闲」时有收益,且无法保证与整图匹配逐位相同。
- **OCR 调参**:真实 PaddleOCR 实测,`cpu_threads` 6 / 10 / 12 无稳定差别;关方向分类器只快 2%~8%;`rec_batch_num=16` 快约 10% 但识别出的文字会变;`enable_mkldnn` 在替代环境的 paddle 构建上直接报错。不改默认值。OCR 最有效的提速手段是调用方带 ROI(实测 857 → 120 ms、3612 → 308 ms),已写入使用文档与部署文档。
- **OCR 推理期间一直占着 GIL(发现,未改,建议单独立项)**:用真实 PaddleOCR 2.10 + paddlepaddle 2.6.2(CPU,替代环境)实测,一次约 1.1 秒的 OCR 推理里,同进程其他线程被卡住累计 1124 ms、单次最长停顿 575 ms——推理几乎全程不释放 GIL。后果:①OCR 在跑时,同进程的其他请求都跟着停,模板匹配请求(1080p 单模板)从中位 94 ms 变成 550 ms、最慢 1240 ms;②开两个独立的 OCR 引擎放在两个线程里并发,两次推理合计 2030 ms,与串行没有差别,所以「线程内引擎池」对 OCR 无效。对照:YOLO(torch)与 OpenCV 模板匹配在推理期间会释放 GIL,其他线程最长停顿只有 2~4 ms。这是 paddle 的 Python 绑定决定的,不是本项目代码的问题;根治办法是把 OCR 放进独立进程,属于架构变更(进程生命周期、模型多份占内存、图像跨进程传输、Windows 下的 spawn 行为都要设计),本批次不做。**当前可用的缓解**:OCR 量大或与其他识别方式混跑时多实例部署,把 OCR 流量路由到专用实例(见部署文档 6.1)。新增 `scripts/probe_gil.py` 可在任意环境复现这组数字。**补充(同日,GitHub Actions 的 Linux 锁定依赖环境)**:paddlepaddle 3.3.1 同样如此——单次推理 180 ms,其他线程被卡住累计 157 ms(87%);YOLO 与模板匹配被卡住 0 ms。Linux 上 OCR 本身快得多,所以单次拖累的绝对时长比本机小,但「OCR 在跑时其他请求跟着停」「同进程内 OCR 无法并行」两点不变。进程隔离转入下一批次实施(见上方「稳健性与训练工具链批次」)。
- **`base64` 换更快的严格解码实现**:可省约 3 ms,但畸形输入的接受范围可能变化,不值得。
- **解码前按文件头预检分辨率**:能挡住「字节数不大但解码后极大」的图,属于安全加固而非性能优化,需逐格式解析文件头;本批次只记录不改,建议单独立项。(已转入下一批次实施。)
- **期望值文件不重新生成**:修正输入通道后,`tests/fixtures/*.expected.json` 里 YOLO / OCR 的期望值仍在容差内(冒烟全过)。本机不是基准环境,不在这里重生成;建议在基准环境跑 `scripts/gen_expected.py` 复核一次。**补充(同日)**:在 GitHub Actions 的 Linux 锁定依赖环境(paddlepaddle 3.3.1 / torch 2.10.0 / ultralytics 8.4.60)跑冒烟,12 个全过——现有期望值在基准环境的容差内,无需重生成。

---

## 2026-08-20 依赖声明平台化防御批次

> 配套计划:`plan/2026-08-20-依赖声明平台化防御计划.md`。本批次修复"声明依赖 vs 各平台实际可用组合"的冲突,并给关键约束加回归守门。此前记在「明确不改」的 torch pin 漂移问题,本批已正式解决(下方旧条目保留作历史)。

### uv sync 会摧毁本地已验证环境

- **现象**:`uv sync --extra dev`(check.sh 第一步)会删除 76 个包(整个 torch/paddle/clip 栈);全量 extras sync 会把 torch 2.10.0→2.5.1、torchvision 0.25.0→0.20.1、paddlepaddle 3.3.1→2.6.2、albumentations 2.0.8→1.4.24 强行降级——而 Linux 上这四个新版本组合经 10 个真实冒烟验证可用。
- **根因**:torch/torchvision 上界(shm.dll)与 paddlepaddle/albumentations 上界(OneDNN/导入链)都是 **Windows 实测结论**,却写成了全平台约束;且 uv 的 universal 解析在分支约束不互斥时会归一成单版本,单纯加 marker 不分叉。
- **修法**:① Windows pin 用 `sys_platform == 'win32'` 限定,非 win32 分支下界与 win32 上界**刻意互斥**(torch `>=2.6,<2.11` vs `>=2.5,<2.6` 等)迫使 uv 按平台分叉,两个分支各自钉到**实测组合**;② clip git 引用钉 40 位 commit;③ check.sh 的 sync 加 `--inexact`(只保证 dev 依赖就位,不删环境里多装的 extras 栈;CI 干净环境下与 exact 等价)。
- **验证**:新增守门测试 `tests/unit/test_dependency_declarations.py` 5 个(marker 限定、非 win32 分支存在、uv.lock 真实分叉出双版本、clip 钉 commit、check.sh --inexact);`uv.lock` 分叉为 Windows(2.5.1/0.20.1/2.6.2/1.4.24,与改造前完全一致)与 Linux(2.10.0/0.25.0/3.3.1/2.0.8,与本机实测环境一致)两套;本机全量 extras `uv sync --dry-run` 从"删 76 包+降 4 包"缩到 3 个无关紧要变化;默认 214 个测试 + 真实冒烟 10 个全绿。

---

## 2026-08-20 YOLO-World 开放词汇检测批次（顺带修复）

> 配套计划:`plan/2026-08-18-YOLO-World开放词汇检测批次.md`。本节只记批次内顺带发现并修复的 bug 与「明确不改」项,新功能本身见 `CHANGELOG.md`。

### runtime 跨平台测试在 Linux 上崩于 WindowsPath

- **现象**:Linux 开发机上 `uv run pytest tests/unit/test_runtime.py` 中 `test_prepare_package_dll_directory_prepends_path_once` 失败,报 `NotImplementedError: cannot instantiate 'WindowsPath' on your system`;Windows 机器上全绿,属环境差异性失败。
- **根因**:该测试用 monkeypatch 把 `os.name` 改为 `"nt"` 模拟 Windows,而 `runtime.prepare_package_dll_directory` 内部用 `pathlib.Path` 拼 DLL 路径;Python 3.12 的 `Path.__new__` 按 `os.name` 动态选平台类,于是在 Linux 上试图实例化 `WindowsPath` 而崩溃。
- **修法**:`runtime.py` 改用 `os.path.join`/`os.path.isdir` 拼接与判断路径(行为等价),不再受 pathlib 平台类选择影响。
- **验证**:`tests/unit/test_runtime.py` 4 个用例在 Linux 全绿;逻辑与 Windows 实际行为无差(仍以 `os.name`/`os.add_dll_directory` 为准)。

### 版本号三处硬编码漂移

- **现象**:`pyproject.toml` 为 0.2.1,而 `ocr_yolo_engine.__version__` 硬编码 0.2.0、`service/app.py` 的 FastAPI version 硬编码 0.2.1,三处已经不一致。
- **根因**:版本号多点硬编码,发版时靠人肉同步,必然漂移。
- **修法**:`__init__.__version__` 改读 `importlib.metadata.version("ocr-yolo-engine")`(单点来源 pyproject),`app.py` 复用 `__version__`;测试改为断言与 pyproject 一致。
- **验证**:`test_package_imports_and_exposes_version`、`test_app_reports_pyproject_version` 全绿;README 徽章与正文版本随发版脚注同步。

### 明确不改

- **Docker 镜像不带 mcp extra**:MCP 是 stdio 模式(Agent 在本机拉起子进程),容器跑的是 HTTP 服务,装了也用不上,徒增体积;`docs/部署文档.md` 已注明。若将来 MCP 支持网络传输再评估。
- **torch pin 与本机 venv 漂移**:`pyproject.toml` 声明 `torch>=2.5,<2.6`(Windows shm.dll 实测结论),而本 Linux 开发机 venv 实际为 torch 2.10.0 + ultralytics 8.4.60(超前可用)。跨平台差异化 pin 属独立议题,本批次不动 torch 区间;本机严禁裸 `uv sync`(exact 模式会把 torch 降级并清掉运行时安装的 clip),改 pyproject 后用 `uv lock` + `uv pip install` 增量维护。

---

## 2026-07-24 OCR/YOLO 运行时依赖修复批次

> 配套计划:`plan/2026-07-24-OCR-YOLO运行时依赖修复计划.md`。

### 先 OCR 后 YOLO 仍触发 torch DLL 失败

- **现象**:`/v1/ocr` 已返回 `200`,但同一服务进程随后调用包含 YOLO 的 `/v1/recognize` 时仍返回 `500`;堆栈落在 `ultralytics -> torch` 首次导入,报 `torch\lib\shm.dll` 或其依赖加载失败。
- **根因**:上一轮只解决了 YOLO 先加载时的 DLL 搜索路径问题;当 PaddleOCR 先初始化并加载底层 DLL 后,再在推理工作线程里首次导入 `torch`,Windows 进程内 DLL 解析顺序仍会冲突。
- **修法**:新增 `runtime.preload_package_if_available`,在包存在时先准备包内 DLL 路径并在主线程主动导入一次;`create_app()` 与 `build_context()` 均预加载 `torch`,覆盖 HTTP 服务和 `ocr-yolo infer --methods ocr,yolo` 两条入口;smoke 测试中直接 import OCR/YOLO 重依赖前也复用同一预加载保护。
- **验证**:新增 `test_preload_package_imports_existing_package_once`、`test_preload_package_skips_missing_package`、`test_build_context_preloads_torch_runtime`;最小真实脚本验证“先 OCR 推理后导入 `ultralytics`”通过;普通 `ocr-yolo serve --host 0.0.0.0 --port 18100` 启动后按顺序调用 `/v1/ocr`、`/v1/detect`、`/v1/recognize`(`methods=["ocr","yolo"]`)均返回 `200`;真实冒烟 `pytest -m smoke -q` 8 个全绿。

### OCR 安装依赖后仍在服务里返回 500

- **现象**:全量依赖安装后,普通 `ocr-yolo serve --host 0.0.0.0 --port 18100` 启动服务,调用 `/v1/ocr` 仍可能在 `paddleocr -> albumentations -> torch` 导入链路中报 `torch\lib\shm.dll` 加载失败;显式预导入 `torch` 后又暴露 `paddlepaddle 3.3.1` 的 OneDNN `Filter` 运行时错误。
- **根因**:`paddleocr 2.10.0` 与新解析到的 `paddlepaddle 3.x` 不兼容;同时 `albumentations 2.x` 在导入期会拉起 `torch`,让 OCR 路径也踩到 Windows 下 `torch` DLL 搜索问题。
- **修法**:`ocr` extra 新增 `albumentations<2`,并把 `paddlepaddle` 约束为 `>=2.6,<3`;当前环境解析为 `albumentations 1.4.24` 与 `paddlepaddle 2.6.2`。
- **验证**:不预导入 `torch` 的最小 `OcrRecognizer.infer` 真实推理通过;普通服务启动后 `/v1/ocr` HTTP 实测返回 `200`。

### YOLO 在服务工作线程里加载 torch DLL 失败

- **现象**:独立进程 `import ultralytics` 正常,但普通服务中调用 `/v1/detect` 时,`ultralytics -> torch` 在推理工作线程里仍可能报 `torch\lib\shm.dll` 或其依赖加载失败。
- **根因**:Windows 下 PyTorch DLL 依赖对进程级搜索路径敏感;等到工作线程内首次导入 `torch` 时再由 PyTorch 自己补路径不稳定,而服务启动前把 `torch/lib` 放入 `PATH` 可稳定复现通过。
- **修法**:新增 `runtime.prepare_package_dll_directory`,在 Windows 下把包内 DLL 目录加入 `os.add_dll_directory` 并前置到 `PATH`;`create_app()` 在推理工作线程创建前准备 `torch/lib`,OCR/YOLO 懒加载入口也做兜底调用。
- **验证**:新增 `tests/unit/test_runtime.py` 覆盖 DLL 路径前置、去重和句柄保留;普通服务启动后 `/v1/detect` HTTP 实测返回 `200`,真实 `yolov8n` 在 `tests/fixtures/game_race.jpg` 中检出 `person`。

---

## 2026-07-23 全量依赖安装修复批次

> 配套计划:`plan/2026-07-23-全量依赖安装修复计划.md`。

### 全量 OCR/YOLO extra 安装后仍无法导入

- **现象**:本地 `.venv` 同时缺少 `paddleocr` 与 `ultralytics`;安装 `uv sync --extra dev --extra ocr --extra yolo` 后,`paddleocr` 导入先因缺 `setuptools` 失败,继续补齐后又因 `torch 2.10.0` 在当前 Windows 环境加载 `shm.dll` 失败,导致 OCR/YOLO 仍不可用。
- **根因**:OCR extra 未显式声明 `paddlepaddle` 运行时需要的 `setuptools`;YOLO extra 未约束 PyTorch 版本组合,新解析到的 `torch 2.10.0` / `torchvision 0.25.0` 在当前 Windows 机器不可用。
- **修法**:`ocr` extra 新增 `setuptools>=70`;`yolo` extra 固定为已验证可导入的 `torch>=2.5,<2.6` 与 `torchvision>=0.20,<0.21`;同步 `uv.lock` 并重装本地环境。
- **验证**:`.venv\Scripts\python.exe` 真实导入 `torch`、`torchvision`、`paddle`、`paddleocr`、`ultralytics` 通过,版本分别为 `2.5.1`、`0.20.1`、`3.3.1`、`2.10.0`、`8.4.60`。

---

## 2026-07-23 可选依赖错误契约修复批次

> 配套计划:`plan/2026-07-23-可选依赖错误契约修复计划.md`。

### OCR 未安装可选依赖时裸 500

- **现象**:只安装基础依赖后启动服务,调用 `/v1/ocr` 首次懒加载 OCR 引擎时抛 `ModuleNotFoundError: No module named 'paddleocr'`,最终由 ASGI 输出裸 `500 Internal Server Error` 堆栈。
- **根因**:`OcrRecognizer._ensure_engine` 直接 `from paddleocr import PaddleOCR`,没有把可选依赖缺失转换成项目统一错误契约。
- **修法**:新增 `DEPENDENCY_NOT_INSTALLED` 错误码(503);OCR 懒加载捕获 `ModuleNotFoundError`,返回明确的安装提示 `uv sync --extra ocr`。
- **验证**:新增单测 `test_ocr_missing_optional_dependency_returns_engine_error`;当前缺 OCR 依赖环境中真实调用 `/v1/ocr` 返回 `503 DEPENDENCY_NOT_INSTALLED`,响应体含 `request_id/error_code/message/details`。

### YOLO 未安装可选依赖时缺少统一提示

- **现象**:只安装基础依赖后调用 YOLO 模型加载路径时,缺少 `ultralytics` 会裸抛导入异常,调用方只能看到内部堆栈。
- **根因**:`load_yolo_model` 直接导入 `ultralytics.YOLO`,没有把可选依赖缺失转换成业务错误。
- **修法**:YOLO 懒加载捕获 `ModuleNotFoundError`,统一返回 `DEPENDENCY_NOT_INSTALLED`,并在 details 中给出 `uv sync --extra yolo`。
- **验证**:新增单测 `test_yolo_missing_optional_dependency_returns_engine_error`;`tests/unit/test_errors.py::test_status_mapping` 增补错误码 HTTP 映射。

---

## 2026-06-18 工程收口修复批次

> 配套计划:`plan/2026-06-18-工程收口修复计划.md`。

### 结果缓存忽略顺序敏感参数

- **现象**:开启结果缓存后,同一张图用 `merge=priority` 分别请求 `methods=["template","ocr"]` 与 `methods=["ocr","template"]`,可能复用同一个缓存条目;多模板请求也存在响应顺序被缓存键吞掉的风险。
- **根因**:`compute_cache_key` 为提高复用率把 `methods` 与 `templates` 排序,但 `priority` 短路依赖 methods 顺序,模板匹配响应也按 templates 顺序生成。
- **修法**:缓存键保留调用方传入的 `methods` / `templates` 原始顺序,仍继续忽略只影响读写策略的 `cache` 字段。
- **验证**:新增单测 `test_cache_key_keeps_order_sensitive_params`,断言 methods 顺序与 templates 顺序变化都会生成不同缓存键。

### Docker 开箱 demo 资产未进入镜像

- **现象**:示例模板 `demo_block` 指向 `tests/fixtures/golden_patch.png`,但 Docker 镜像只复制 `src` 与 `configs`,容器内使用默认 `.example` 配置时找不到模板图。
- **根因**:`docker/.dockerignore` 放在 `docker/` 子目录,而文档中的 `docker build -f docker/Dockerfile.cpu .` 使用仓库根目录作为上下文,实际不会读取该文件;Dockerfile 也没有复制 demo fixture。
- **修法**:新增根目录 `.dockerignore`,默认排除测试目录与大资产,仅放行 `golden_patch.png` / `golden_scene.png`;CPU/GPU Dockerfile 显式复制这两个小体积 demo 图。
- **验证**:新增单测 `test_root_dockerignore_keeps_context_small_but_allows_demo_fixtures`、`test_dockerfiles_copy_demo_template_assets` 守住构建上下文与 Dockerfile 复制规则。

### 鉴权与校验错误未走统一错误契约

- **现象**:API Key 缺失/错误返回 FastAPI 默认 `{"detail":...}`;请求体 422 校验失败也不是项目文档承诺的 `{request_id,error_code,message,details}` 结构。
- **根因**:鉴权逻辑直接抛 `HTTPException`;应用只注册了 `EngineError` 处理器,没有接管 `RequestValidationError`。
- **修法**:新增 `UNAUTHORIZED` 与 `VALIDATION_ERROR` 错误码;鉴权失败抛 `EngineError`;FastAPI 请求校验失败统一转成 `422 VALIDATION_ERROR`。
- **验证**:更新契约测试 `test_auth_rejects_without_key_and_accepts_with_key`、`test_detect_requires_model_422`,断言 401/422 都带统一错误码和真实 `X-Request-ID`。

### 运行配置缺少边界约束

- **现象**:环境变量可把 `max_workers`、`request_timeout_s`、`max_image_bytes` 等关键运行参数设为 0 或负数,错误会延迟到线程池/请求处理阶段才暴露。
- **根因**:`Settings` 只声明裸类型,未给 Pydantic 字段加范围约束。
- **修法**:为置信度、缓存容量/TTL、并发、排队、超时、输入大小等字段补充 `Field` 约束。
- **验证**:新增参数化单测 `test_invalid_runtime_limits_rejected`,覆盖 9 类非法配置。

### upload 字段不完整

- **现象**:`POST /v1/recognize/upload` 文档写着功能等同 `/v1/recognize`,但表单只支持 `methods/model/templates/conf_threshold`,缺少 `roi/debug/cache/merge`。
- **根因**:upload 路由手工构造 `RecognizeRequest` 时没有透传这些可选字段。
- **修法**:upload 表单新增 `roi`(JSON 字符串)、`debug`、`cache`、`merge`,并统一走 `RecognizeRequest` 校验。
- **验证**:新增契约测试 `test_upload_supports_recognize_options`,真实 multipart 上传图片并断言 ROI 回映射、debug 标注图、`merge=concat` 与 `cache=off` 生效。

### Windows 路径白名单大小写误拒

- **现象**:Windows 上 `allowed_path_roots` 与实际路径大小写不一致时,合法路径可能被误判为不在白名单内。
- **根因**:路径白名单比较只做 `realpath + startswith`,没有按平台大小写规则归一化。
- **修法**:比较前对真实路径与白名单根目录统一执行 `os.path.normcase(os.path.realpath(...))`。
- **验证**:新增 Windows 条件单测 `test_load_from_path_windows_whitelist_is_case_insensitive`。

---

## 2026-06-18 接口边界修复批次

> 配套计划:`plan/2026-06-18-接口边界修复计划.md`。

### upload 字节上限仍晚于解码

- **现象**:`POST /v1/recognize/upload` 上传超过 `OYE_MAX_IMAGE_BYTES` 的非法图片字节时返回 `400 INVALID_IMAGE`,说明请求先进了图片解码逻辑,没有像 base64/path 路径一样先做字节上限校验。
- **根因**:upload 路由为避免重复解码,在路由内先 `decode_image_bytes(data)`,但没有在解码前调用 `enforce_byte_limit`;后续管线的 `enforce_limits` 已经太晚。
- **修法**:upload 路由读取 multipart 文件后,按当前 `ctx.settings.max_image_bytes` 先调用 `enforce_byte_limit`,通过后才解码并把预加载图传给管线。
- **验证**:新增契约测试 `test_upload_oversized_bytes_rejected_before_decode`(真实 multipart 上传 1024 字节随机数据 + `max_image_bytes=64`,断言 `413 IMAGE_TOO_LARGE` 而非 400)。

### 单方式接口错误要求 methods 字段

- **现象**:`/v1/detect` 明明只做 YOLO,仍要求请求体传 `methods:["yolo"]`;`/v1/match` 明明只做模板匹配,仍要求 `methods:["template"]`。省略 `methods` 会在进入路由前返回 422。
- **根因**:两个单方式路由直接把请求体声明为 `RecognizeRequest`,而 `RecognizeRequest.methods` 是必填字段;路由里再改 `body.methods` 已经发生在 Pydantic 校验之后。
- **修法**:新增 `DetectRequest` 与 `MatchRequest` 单方式请求模型,分别只要求 `image + model`、`image + templates`,路由内部转换成固定 methods 的 `RecognizeRequest`;旧客户端额外传 `methods` 仍被兼容忽略。
- **验证**:新增契约测试 `test_match_single_method_body_does_not_require_methods`、`test_detect_single_method_body_does_not_require_methods`;前者真实模板匹配成功,后者省略 methods 后进入模型注册表校验并返回 `404 MODEL_NOT_FOUND`。

---

## 2026-06-10 训练教程批次

> 配套计划:`plan/2026-06-10-yolo训练教程.md`。

### train.py 默认 device="0" 在无 GPU 机器必崩

- **现象**:`training/train.py` 不带 `--device` 时默认 `"0"`(GPU 0),纯 CPU 机器上 ultralytics 直接报错退出,新手按旧 README 命令第一步就失败。
- **根因**:骨架期写死 GPU 默认值,从未在无 GPU 环境真实跑过。
- **修法**:默认改 `None`(ultralytics 自动选择:有 GPU 用 GPU,否则 CPU);训练完打印最优权重路径与接入服务三步提示。
- **验证**:CPU 环境真实训练跑通(demo 数据集 40 轮 2.2 分钟,mAP50 两类均 0.995),自训模型经真实服务 `/v1/detect` 检出目标,坐标与真值偏差 <0.005。

---

## 2026-06-10 代码校验修复批次（v0.2.1）

> 配套计划:`plan/2026-06-10-代码校验修复计划.md`;对 `src/` 全量代码校验后的集中修复。

### 批次一(P0)— 2026-06-10

#### #1 错误响应 request_id 恒为 "-"

- **现象**:任何 4xx/5xx 错误响应的 `request_id` 都是占位符 `"-"`(真实请求复现),无法用它关联日志排查。
- **根因**:`routes._run` 在同步路由里 `bind_request_id`,同步路由由 FastAPI 放到线程池执行,线程内对 contextvar 的修改不会传回事件循环上下文;`app.py` 的 EngineError 异常处理器(async)取到的是默认值 `"-"`。
- **修法**:request_id 的生成与绑定上移到 async HTTP 中间件(`service/app.py` `_bind_request_id`),请求一进来就绑定;contextvar 沿"中间件 → 路由线程"方向复制传播,成功路径与异常处理器都能取到。`routes._run` 不再自行绑定。
- **验证**:新增契约测试 `test_error_response_carries_real_request_id`(非法 base64 → 400,断言 request_id 为 32 位 uuid hex)。125 测试全绿。

#### #2 upload 接口非法参数返回裸 500

- **现象**:`POST /v1/recognize/upload` 传 `methods=bogus`(或 yolo 缺 model)返回 `500 Internal Server Error` 纯文本,违反统一错误契约。
- **根因**:路由内手工构造 `RecognizeRequest`,pydantic `ValidationError` 不在 FastAPI 自动校验链路上,无人接住直接炸 500。
- **修法**:`routes.recognize_upload` 捕获 `ValidationError` 转抛 `RequestValidationError`,与 JSON 接口同走 422 契约。
- **验证**:新增契约测试 `test_upload_invalid_methods_returns_422_not_500`、`test_upload_yolo_without_model_returns_422`(真实 PNG 上传)。125 测试全绿。

### 批次二(P1)— 2026-06-10

#### #3 paddleocr 依赖无上界(前向必崩)

- **现象**:`pyproject.toml` 中 `paddleocr>=2.7`;PaddleOCR 3.x 移除了 `use_gpu`/`use_angle_cls` 构造参数且改了 `.ocr()` 返回结构,新环境装到 3.x 时 `recognizers/ocr.py` 直接崩。
- **根因**:依赖未设上界,代码按 2.x API 编写。
- **修法**:pin `paddleocr>=2.7,<3`(附注释说明原因),`uv lock` 同步。
- **验证**:锁文件仅约束行变化(当前解析仍为 2.10);默认套件全绿。

#### #4 指标只记成功,失败永不计数

- **现象**:`/metrics` 的 `oye_requests_total` 永远只有 `status="ok"`;超时/过载/识别器异常都不进指标——监控最需要的恰恰是这些。
- **根因**:`pipeline_runner._run_single_method` 里 `metrics.record(ok=True)` 写死,异常路径直接向上抛,`ok` 参数是死代码。
- **修法**:try/except 包住 `executor.submit`,失败记 `ok=False` 再抛。
- **验证**:新增契约测试 `test_metrics_records_error_status`(真实请求未知模板 → 404,`/metrics` 出现 `status="error"`)。

#### #5 先解码后限额(解压炸弹)

- **现象**:几十 KB 的恶意 PNG 可解码成数 GB 数组,内存先被吃掉,之后才被 `enforce_limits` 拒绝。
- **根因**:`_load_bytes_and_image` 先 `cv2.imdecode`,字节/像素上限校验在解码之后。
- **修法**:新增 `preprocessing.enforce_byte_limit`,base64 与 path 两条加载路径都在解码前先校验字节上限(`load_from_path` 增加 `max_bytes` 参数);像素上限保持解码后(cv2 无法预读尺寸)。
- **验证**:新增契约测试 `test_oversized_bytes_rejected_before_decode`(1KB 随机非图片字节 + max_image_bytes=64 → 413 IMAGE_TOO_LARGE,而非解码失败的 400)。

#### #6 模板匹配候选框爆炸

- **现象**:模板未配 `params.threshold` 时回落到全局默认置信度 0.25;归一化平方差得分普遍偏高(随机内容也约 0.8),全图逐像素命中 → 百万级候选 × O(n²) NMS,单请求可打挂服务。
- **根因**:阈值语义错配(把"检测置信度门槛"直接当模板匹配相似度阈值)+ 候选数无上限。
- **修法**:`template.py` 两道防线——(a) 未显式配置阈值时取 `max(请求值, 0.5)` 下限(显式配置不受限);(b) 每尺度候选按得分 top-K(200)截断,封顶 NMS 开销。
- **验证**:新增单测 `test_fallback_threshold_has_floor`(灰 200 场景得分 0.385:旧实现全图命中,新实现空结果)、`test_candidate_count_is_bounded_per_scale`(灰 100 场景约 2 万候选 → 结果 ≤200 且耗时 <5s)。真实图像数据。

#### #7 超时僵尸任务提前归还槽位

- **现象**:推理超时返回 504 后,工作线程仍在跑(Python 线程无法中断)且持有模型锁,但并发槽位已归还 → 新请求继续涌入排队,背压保护失真。
- **根因**:`executor.submit` 在 `finally` 里释放信号量,与任务实际生命周期脱钩。
- **修法**:槽位释放挂到 `future.add_done_callback`(任务真正结束/被取消才归还);`pool.submit` 本身失败时兜底释放。
- **验证**:新增单测 `test_timeout_zombie_keeps_slot_until_task_ends`(真实线程:超时后立刻再提交必须 503;任务结束后提交恢复成功)。

### 批次三(P2 性能 + P3 清理)— 2026-06-10

#### #8 缓存键改 hash 原始压缩字节

- **现象**:开启结果缓存时,每个请求都对解码后 BGR 数组(4K 图约 48MB)算 sha256,固定开销大。
- **修法**:`compute_cache_key` 改收原始压缩字节(`raw_bytes` 调用方本就在手),语义等价(同字节必同图);同图不同编码不再共享条目,仅少一次命中机会,正确性不受影响。
- **验证**:`test_cache.py` 4 个键测试改为字节口径;契约缓存测试(HIT/MISS/失效)全部保持绿。

#### #9 registry 持全局锁加载模型

- **现象**:加载 YOLO 权重可达数秒,期间全局 RLock 把所有模型(含已缓存)的取用全部阻塞。
- **修法**:per-name 加载锁 + 双重检查;全局锁只护缓存字典,加载在锁外进行(仅同名串行)。
- **验证**:新增单测 `test_slow_load_does_not_block_cached_get`(真实线程:慢加载 0.3s 期间取缓存模型须 <0.15s)、`test_concurrent_get_same_model_loads_once`(4 线程并发取同名,loader 只跑一次)。

#### #10 模板匹配被模型锁无谓串行

- **现象**:executor 按 `model_key="template"` 加锁,纯 OpenCV 计算被全局串行,白白损失吞吐(OCR/YOLO 串行是合理的——引擎非线程安全)。
- **修法**:`Recognizer` 基类新增 `requires_serial_inference`(默认 True),`TemplateRecognizer` 置 False;`executor.submit` 增加 `serialize` 参数,False 时跳过模型锁。三个识别器顺带正式继承 `Recognizer` 抽象。
- **验证**:新增单测 `test_non_serialized_tasks_run_concurrently`(Barrier 证明同 key 两任务真并发)。

#### #11 upload 接口重复解码

- **现象**:上传路径同一张图解码两次(路由校验一次 + 管线再一次)外加 base64 编解码往返。
- **修法**:`run_recognition` 增加 `preloaded=(原始字节, BGR 图)` 参数,upload 路由解码一次后直接传给管线复用。
- **验证**:新增契约测试 `test_upload_template_match_end_to_end`(真实场景 PNG 上传,检出目标坐标正确)守护重构。

#### #12 模板灰度图每请求重复转换

- **修法**:`TemplateStore.get_gray` 按名缓存灰度图,识别器直接取用。
- **验证**:新增单测 `test_get_gray_caches_and_matches_color`(同对象缓存 + 内容与彩色转灰度一致)。

#### P3 清理

| 项 | 修法 | 验证 |
|---|---|---|
| `warmup` 死配置 | 从 `settings.py`、`.env.example` 删除(从未被使用) | 移除对应断言,文档同步阶段清理使用文档 |
| API Key 计时侧信道 | `secrets.compare_digest` 常数时间比较 | 既有鉴权测试保持绿 |
| executor 不随服务关停 | FastAPI lifespan 在 shutdown 时调 `executor.shutdown()` | 既有套件全绿 |
| JSON 日志无时间戳 | 增加 ISO8601 UTC `time` 字段 | 新增 `test_json_formatter_includes_utc_timestamp` |
| `recognizers: dict[Method, object]` | 改 `dict[Method, Recognizer]`,删除管线 2 处 type: ignore | mypy strict 全绿 |
| `_find_free_port` 端口耗尽静默返回 | 返回 None,serve 明确报错退出 | 新增 2 个真实 socket 单测 |

#### 附带修复:cv2 返回值类型注解(环境相关)

- **现象**:`scripts/check.sh` 的 `uv sync --extra dev`(纯 dev 环境)下 mypy 报 4 处 `no-any-return`;全量环境(装了 ocr/yolo extras)下不报——不同 opencv 发行包的类型存根对返回值标注不一(Any vs ndarray)。
- **修法**:4 处 `cv2.imdecode/imread/cvtColor` 调用点加显式 `np.ndarray` 局部变量注解,两种环境下 mypy 均通过。
- **验证**:两种依赖环境 mypy 全绿。

#### 明确不改(已评估)

- `/ready` 语义:AppContext 启动时装配,失败则服务起不来,当前已基本成立,暂不动。
- 同步路由 + 阻塞等待的双线程占用:架构取舍,默认线程量充足,不在本轮范围。

### 真实复杂游戏画面验证 — 2026-06-10

应用户要求,用网上的真实游戏截图(开源游戏 SuperTuxKart,Wikimedia Commons,1366x768 竞速 HUD + 1065x594 主菜单)对修复后的服务做了端到端人工验证:**真实 `ocr-yolo serve` 起服务 + HTTP 请求 + path 白名单传图 + 示例配置回退**,同时覆盖了「需手动测试」清单里的 serve 项。图片在 /tmp,不入库。

| 验证项 | 结果 |
|---|---|
| 模板匹配(从菜单截图裁真实地球按钮 96x112,threshold=0.8) | ✅ 精确命中:center=(710,404) 与裁剪位置完全一致,conf=1.000,110ms |
| 模板匹配(同模板不配 threshold,走 0.5 下限回退) | ✅ 防爆炸生效:仅 4 个结果、~100ms 返回(修复前此场景会全图逐像素命中) |
| OCR 竞速 HUD | ✅ 计时器 `00:01.53`、圈数 `1/3`、赛道名 `'Cocoa River'`/`by Ozoneone` 全对(conf 0.96~1.00),4.5s(首次含引擎加载) |
| OCR 主菜单 | ✅ 11 段:窗口标题、FPS 调试栏、`Story Mode`/`Singleplayer`/`Splitscreen Multiplayer`/`Online` 菜单标签全对;⚠️ 漏检 `Addons` 标签(小字+低对比) |
| YOLO(通用 yolov8n) | ✅ 检出赛道旁站立角色 person conf=0.74 位置正确;卡通画面整体检出稀疏——符合预期,游戏目标应训练专用模型 |
| ROI 回映射 | ✅ 只识别右上角 266x160 区域,计时器坐标正确映射回全图 (1254,38) |
| merge=dedup + debug 标注图 | ✅ OCR+模板合并 15 条;标注图框位正确 |

**真实发现(使用注意,非缺陷)**:模板带较多深色平坦背景时,归一化平方差打分偏高——地球按钮在 0.8 阈值下出现 3 个 conf≈0.96 的假阳性(匹配到画面其他暗区);真命中为 1.000,拉开 0.97 阈值即可区分。**建议写进使用习惯:游戏 UI 模板尽量紧贴图标裁剪、少含背景,深色/低对比模板把 threshold 提到 0.95+**(已在使用文档·模板匹配注意事项补充)。

**后续(同日)**:应用户要求,两张游戏截图已收进 `tests/fixtures/`(`game_menu.png`、`game_race.jpg`,CC BY-SA 4.0 署名见 fixtures README)做固定回归:默认套件 `tests/unit/test_game_golden.py`(按钮模板精确找回 + 防爆炸保护有界),冒烟套件新增真实 OCR HUD/菜单标签、真实 YOLO 角色检出 3 个用例,期望值固化在 `game_menu.expected.json`/`game_race.expected.json`(坐标带容差)。测试总量 143→148 全绿。

