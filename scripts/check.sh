#!/usr/bin/env bash
# 全量质量门禁:依赖同步 + lint + 格式 + 类型 + 测试。
# CI 与本地共用的"单一事实来源";任一步失败即非零退出(报错必修)。
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"

echo "==> uv sync (dev, inexact)"
# --inexact:只保证 dev 依赖就位,不删除环境里多装的 OCR/YOLO 等 extras 栈
# (exact 模式会把本地全量依赖环境清掉;CI 从干净环境开始,两种模式等价)。
uv sync --extra dev --inexact

# training/ 与 scripts/ 不是包、不进 mypy 与覆盖率,但同样按一套规则检查与格式化
echo "==> ruff check"
uv run ruff check src tests training scripts

echo "==> ruff format --check"
uv run ruff format --check src tests training scripts

echo "==> mypy"
uv run mypy

echo "==> pytest(默认跳过 smoke,覆盖率门禁 85%)"
uv run pytest -q --cov=ocr_yolo_engine --cov-fail-under=85

echo "✅ 全部门禁通过"
