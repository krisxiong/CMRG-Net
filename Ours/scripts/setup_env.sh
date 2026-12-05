#!/usr/bin/env bash
# 一键建环境（Linux 服务器）。安装完成后请运行 Others/pipeline/verify_setup.py。
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BASE_PYTHON="${BASE_PYTHON:-python3.11}"
VENV_DIR="${CMRG_VENV_DIR:-$PROJECT_ROOT/.venv-cmrg}"

if ! command -v "$BASE_PYTHON" >/dev/null 2>&1; then
  echo "Python 3.11 not found. Install it or set BASE_PYTHON." >&2
  exit 2
fi

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  "$BASE_PYTHON" -m venv "$VENV_DIR"
fi
PYTHON="$VENV_DIR/bin/python"
"$PYTHON" -m pip install --upgrade pip setuptools wheel

# 默认 cu128：RTX PRO 6000 Blackwell（sm_120）必须使用 cu128 构建。
# 其它显卡可覆盖： TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126 bash setup_env.sh
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
"$PYTHON" -m pip install --index-url "$TORCH_INDEX_URL" 'torch==2.11.0' 'torchvision==0.26.0'

"$PYTHON" -m pip install -r "$PROJECT_ROOT/env/requirements-ours-cu128.txt"
echo "主环境已安装：$VENV_DIR"
echo "激活： source $VENV_DIR/bin/activate"
echo "放射组学请另建 rad311（见 docs/MIGRATION_zh.md 1.2 节）。"
