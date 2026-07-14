#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
MODEL_PYTHON="${AGENT_MODEL_PYTHON:-/data/shixun/Anaconda3/envs/agent/bin/python}"
SESSION_INPUT="${1:-}"

if [[ ! -x "$MODEL_PYTHON" ]]; then
  echo "[ERROR] Python environment not found: $MODEL_PYTHON" >&2
  exit 1
fi

if [[ -n "$SESSION_INPUT" && -d "$SESSION_INPUT" ]]; then
  SESSION_DIR="$(cd "$SESSION_INPUT" && pwd)"
elif [[ -n "$SESSION_INPUT" ]]; then
  SESSION_DIR="$(find "$PROJECT_ROOT/outputs/B2/web_evidence" -type d -path "*/sessions/$SESSION_INPUT" 2>/dev/null | sort | tail -1)"
else
  SESSION_DIR="$(find "$PROJECT_ROOT/outputs/B2/web_evidence" -type d -path "*/sessions/chat_*" 2>/dev/null | sort | tail -1)"
fi

if [[ -z "${SESSION_DIR:-}" || ! -d "$SESSION_DIR" ]]; then
  echo "[ERROR] Web session not found. Pass a session directory or chat_* session id." >&2
  exit 2
fi

cd "$PROJECT_ROOT/code"
"$MODEL_PYTHON" collect_web_b2_b3_evidence.py \
  --session_dir "$SESSION_DIR" \
  --tools_config ../configs/tools.yaml \
  --outdir "$SESSION_DIR/evidence_summary"
