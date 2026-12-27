#!/usr/bin/env bash
set -euo pipefail

PIPELINE_DIR="$(cd "$(dirname "$0")" && pwd)"
INDEXTTS_DIR="${INDEXTTS_DIR:-$HOME/mlx-indextts}"
MODEL_DIR="${INDEXTTS_MODEL:-$INDEXTTS_DIR/models/IndexTTS-2.5-mlx}"
HOST="${INDEXTTS_HOST:-127.0.0.1}"
PORT="${INDEXTTS_PORT:-7860}"
DEFAULT_REF="${INDEXTTS_DEFAULT_REF:-}"

echo "[start_indextts] repo=$INDEXTTS_DIR"
echo "[start_indextts] model=$MODEL_DIR"
echo "[start_indextts] url=http://$HOST:$PORT"

if [[ ! -d "$INDEXTTS_DIR" ]]; then
  echo "[error] 未找到 mlx-indextts 目录: $INDEXTTS_DIR" >&2
  exit 1
fi
if [[ ! -e "$MODEL_DIR" ]]; then
  echo "[error] 未找到 IndexTTS-2.5 MLX 模型目录: $MODEL_DIR" >&2
  exit 1
fi

ARGS=(
  --host "$HOST"
  --port "$PORT"
  --indextts-dir "$INDEXTTS_DIR"
  --model-dir "$MODEL_DIR"
)
if [[ -n "$DEFAULT_REF" ]]; then
  ARGS+=(--default-voice-ref "$DEFAULT_REF")
fi

exec python3 "$PIPELINE_DIR/indextts_http_server.py" "${ARGS[@]}"
