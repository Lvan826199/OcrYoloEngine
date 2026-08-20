# YOLO-World 开放词汇检测批次（2026-08-18）

> 目标：新增第四种识别方法 `yolo_world`——传一组文字提示词（如 `["kart", "person"]`）即可零训练检测，
> 消掉「先标注再训练」的使用门槛。与 MCP 批次（同日另一份计划）串行执行，本批先做。
> 完成后与 MCP 批次一起发布 v0.3.0。

## 1. 问题清单与位置

现有 YOLO 通路是**封闭词汇**假设，接入 YOLO-World 的缺口：

| # | 缺口 | 位置 |
|---|------|------|
| 1 | `Method` 枚举无 `yolo_world` | `src/ocr_yolo_engine/schemas.py:9` |
| 2 | 请求 schema 无提示词字段、`_method_requirements` 无对应校验 | `schemas.py:35-66` |
| 3 | `InferContext` 无提示词字段 | `recognizers/base.py:24-30` |
| 4 | `ModelSpec` 无模型种类标记，registry 单一 `loader_fn` 无法分发 YOLO/YOLO-World 两种加载方式 | `models/registry.py:14-19`、`service/deps.py:39` |
| 5 | `config_loader` 把 `classes` 键强转 int，字符串提示词无处安放 | `config_loader.py:44` |
| 6 | `pipeline_runner` 两处硬编码 `method == "yolo"`（executor 锁键、model_version 回填） | `pipeline_runner.py:164、182` |
| 7 | 缓存键未含提示词，同图不同提示词会串缓存 | `cache.py:109-119` |
| 8 | `ultralytics>=8.1` 下限不足以保证 `YOLOWorld`/`set_classes` 稳定 | `pyproject.toml` yolo extra |
| 9 | **并发风险**：`set_classes` 是模型实例原地状态变更，并发不同提示词会静默串 label | `recognizers/`（新实现需防护） |

## 2. 设计决策

1. **新增 `Method = "yolo_world"` 且 `ModelSpec` 加 `kind` 字段（两者都要）**：
   - Method 层解决 API 语义：`method_results` 可同时含 yolo 与 yolo_world，`merge=priority` 天然支持「专用模型优先、开放词汇兜底」；指标、错误契约、缓存键自动区分。
   - `kind: Literal["yolo","yolo_world"]`（缺省 `"yolo"`，旧配置零改动兼容）解决 registry 单一 loader 分发。
2. **请求字段 `classes: list[str]`**；配置侧 `ModelSpec.default_classes: list[str]`。
   优先级：请求 `classes` > spec `default_classes` > 抛 `VALIDATION_ERROR`（识别器内判定）。
   **列表保序**（下标即 label 映射），缓存键不排序。
3. **pipeline_runner 泛化**：`Recognizer` 基类加 `uses_model_registry: bool = False` 类属性
   （与既有 `requires_serial_inference` 同构），两处 `== "yolo"` 改判该属性。
4. **并发安全（记 ADR 0007）**：`model_key` 用模型名 + `serialize=True`；
   `set_classes` 与 `predict` 必须在同一 `_infer` 闭包（同一把模型锁）内；
   提示词 memo 挂模型实例属性上（reload 换实例自然失效）。**绝不因 set_classes 耗时放宽锁**。
5. **依赖**：`ultralytics>=8.1` → `>=8.3`；**不动 torch pin**（`torch>=2.5,<2.6` 是
   2026-07-24 运行时依赖批次针对 Windows shm.dll 的实测结论）。
   若预研发现 `set_classes` 需额外运行时包（CLIP/ftfy），显式补进 yolo extra（对齐 ocr extra 补 setuptools 的先例）。
6. **权重不入库**：`configs/models.yaml.example` 登记 `yolov8s-world`
   （`path: yolov8s-worldv2.pt`、`kind: yolo_world`、`default_classes`），首次使用自动下载。
7. **新接口 `POST /v1/detect/open`**：`OpenDetectRequest{image, model, classes(min_length=1), conf_threshold?, roi?, debug?, cache?}`，
   仿 `DetectRequest.to_recognize_request()` 模式；`/v1/recognize/upload` 表单补 `classes`（逗号分隔）。

## 3. 修法与批次划分（TDD，每步先红后绿）

- **A0 预研**（无测试）：`uv pip freeze` 备份到 scratchpad；`uv sync --dry-run` 观察解析
  （本机 venv ultralytics 8.4.60 / torch 2.10 超前于声明，防降级打乱环境）；
  真实跑 `YOLOWorld("yolov8s-worldv2.pt").set_classes([...])` + `game_race.jpg` predict，
  产出：set_classes 耗时、是否触发额外下载、哪些提示词稳定检出（决定 fixture 期望）。
- **A1** schemas：`Method` 加成员、`RecognizeRequest.classes`、`_method_requirements` 加分支
  （测试 `tests/unit/test_schemas.py`）。
- **A2** base：`InferContext.classes`、`Recognizer.uses_model_registry`（`test_recognizer_base.py`）。
- **A3** 配置：`ModelSpec.kind`/`default_classes` + yaml 解析 + 旧配置兼容守门 + 非法 kind 明确报错
  （`test_config_loader.py`，真实临时 yaml 文件）。
- **A4** loader 分发：新增 `load_yolo_world_model` + `load_model_for_spec(spec)` 分发器，
  `deps.py` 的 `loader_fn` 换成分发器；**`load_yolo_model` 保持原样导出**
  （conftest/smoke/gen_expected 均直接引用）。缺依赖错误契约精确断言
  `details == {"method": "yolo_world", "package": "ultralytics", "install": "uv sync --extra yolo"}`
  （`test_optional_dependency_errors.py` 沿用 `_block_import` 手法）。
- **A5** `recognizers/yolo_world.py`：`YoloWorldRecognizer`
  （infer：取 spec → `resolve_class_prompts` → `set_classes` → `predict` → label 取 `prompts[cls_idx]`，
  `source="yolo_world"`）；单测只测纯逻辑 `resolve_class_prompts` 三路径 + 类属性
  （真实推理归 smoke，与 `YoloRecognizer` 先例一致）。
- **A6** `pipeline_runner` 两处泛化 + `compute_cache_key` params 加 `classes`（保序）
  （`test_cache.py`、`test_pipeline_runner.py`）。
- **A7** 路由 `/v1/detect/open` + upload `classes` 表单 + deps 注册
  `"yolo_world": YoloWorldRecognizer(registry)`（契约测试：缺 classes 422、未知 model 404、upload 表单）。
- **A8** 冒烟 + fixture：扩 `scripts/gen_expected.py` 加 `--yolo-world/--classes`；
  真实运行生成 `game_race.expected.json` 的 `yolo_world` 期望（人工审容差，YOLO 起步 ±40）；
  `tests/fixtures/README.md` 补 `yolo_world` 分组规范；
  smoke 加 2 个用例（基本推理 + 双线程不同 classes 并发用例），8 → 10 个。
- **A9** 收尾：`bash scripts/check.sh` 全绿 → 文档同步（见 §5）→ 提交。

## 4. 风险与回退

| 风险 | 缓解 | 回退点 |
|------|------|--------|
| ultralytics >=8.3 影响现有 8 个冒烟 | 改前先建 smoke 基线；偏差属模型行为变化则按规范重新 gen_expected 并在提交说明 | 单独回滚下限；YOLO-World 拆独立 extra |
| torch 降级打乱本机环境（venv 2.10 vs 声明 <2.6） | A0 先 freeze 备份 + dry-run 再决定是否真 sync | uv pip 手工恢复；本批不真 sync（8.4.60 已含 YOLOWorld） |
| set_classes 并发竞态静默串 label（最危险） | 模型名锁 + set_classes/predict 同闭包；smoke 并发用例守门 | 宁可 name#hash(prompts) 拆 registry 条目，绝不放宽锁 |
| 覆盖率 85% 门禁 | `YoloWorldRecognizer.infer` 控制在 30 行内 | 优先补测试，不降阈值 |
| torch pin 与本机 venv 漂移属独立议题 | 本批不解决，记入修复日志「明确不改」 | — |

## 5. 文档同步清单（收尾逐项核对）

- `docs/设计与决策.md`：ADR 0007（开放词汇模型的有状态提示词注入与并发安全）；§5.4「三种识别器」→ 四种。
- `docs/开发说明.md`：进度表新增本批次；约定速查补「开放词汇模型必须模型级串行」。
- `docs/使用文档.md`：接口一览加 `/v1/detect/open`；models.yaml 说明补 `kind`/`default_classes`；调用示例。
- `docs/接口集成指南.md`：开放词汇检测示例。
- `docs/快速开始.md`：「不训练也能检测你说的东西」体验。
- `docs/bug修复日志.md`：「明确不改」补 torch pin 与本机 venv 漂移。
- `CHANGELOG.md`、`README.md`（路线图 + 测试计数）、`CLAUDE.md` 项目状态、`tests/fixtures/README.md`。

## 6. 验证

1. 每步 `uv run pytest <对应文件> -q` 红→绿；收尾 `bash scripts/check.sh` 全绿。
2. `uv run pytest -m smoke -q`：8 → 10，确认新用例真跑非 skip。
3. 手工：`ocr-yolo serve` + curl `/v1/detect/open`——label 来自传入 classes 而非 COCO 名；
   同图换 classes 结果不同（验证缓存键）；`/metrics` 中 yolo_world 分开计数；`/docs` 中文说明完整。
