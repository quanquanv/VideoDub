#!/usr/bin/env bash
set -euo pipefail

PIPELINE_DIR="$(cd "$(dirname "$0")" && pwd)"
HOST="${STUDIO_HOST:-127.0.0.1}"
PORT="${STUDIO_PORT:-8765}"
URL="http://$HOST:$PORT"

echo "========================================="
echo "  VideoDub Studio (Local Web Workbench)"
echo "  URL: $URL"
echo "  Tip: Start/Stop IndexTTS inside the UI"
echo "========================================="

# Open browser shortly after server starts (macOS)
if command -v open >/dev/null 2>&1; then
  (sleep 1.2 && open "$URL") >/dev/null 2>&1 &
fi

exec python3 "$PIPELINE_DIR/studio_server.py" --host "$HOST" --port "$PORT"
