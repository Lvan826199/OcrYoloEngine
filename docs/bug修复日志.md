# Bug 修复日志（长期）

> 本文件**长期累积**所有 bug 修复记录:新批次追加在最上方(倒序)。
> 每条记录按「现象 → 根因 → 修法 → 验证」组织;配套流程规则见 CLAUDE.md「Bug 修复策略」。
> 修复批次的方案计划放 `plan/` 目录,本文件只放修复结果记录。

---

## 2026-12-21 稳健性与训练工具链批次（v0.3.0 之后，未发布）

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

---

## 2026-12-21 性能优化批次（v0.3.0 之后，未发布）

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

