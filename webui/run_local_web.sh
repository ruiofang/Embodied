#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="$ROOT_DIR/.venv/bin/python"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "未找到虚拟环境 Python: $PYTHON_BIN"
  exit 1
fi

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HUGGINGFACE_HUB_BASE_URL="${HUGGINGFACE_HUB_BASE_URL:-https://hf-mirror.com}"
export MODEL_PATH="${MODEL_PATH:-$ROOT_DIR/models/LocateAnything-3B}"
export DEVICE="${DEVICE:-cuda}"
export LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-1}"

exec "$PYTHON_BIN" -m uvicorn webui.local_web:app --app-dir "$ROOT_DIR" --host 0.0.0.0 --port 7860
