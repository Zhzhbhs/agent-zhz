#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
MODEL_PYTHON="${AGENT_MODEL_PYTHON:-/data/shixun/Anaconda3/envs/agent/bin/python}"
GPU_INDEX="${1:-${CUDA_VISIBLE_DEVICES:-0}}"
PORT="${2:-7860}"
HOST="${3:-0.0.0.0}"
OUTPUT_BASE="${AGENT_WEB_EVIDENCE_OUTPUT_BASE:-$PROJECT_ROOT/outputs/B2/web_evidence}"
MODEL_CONFIG="${AGENT_WEB_EVIDENCE_MODEL_CONFIG:-$PROJECT_ROOT/configs/model.yaml}"
PROVIDER="${AGENT_WEB_EVIDENCE_PROVIDER:-mock}"

if [[ ! -x "$MODEL_PYTHON" ]]; then
  echo "[ERROR] Python environment not found: $MODEL_PYTHON" >&2
  exit 1
fi
if [[ "$OUTPUT_BASE" != /* ]]; then
  OUTPUT_BASE="$PROJECT_ROOT/$OUTPUT_BASE"
fi
RUN_ID="run_$(date -u +%Y%m%d_%H%M%S)_$$"
OUTDIR="$OUTPUT_BASE/$RUN_ID"
mkdir -p "$OUTPUT_BASE"
printf '%s\n' "$OUTDIR" > "$OUTPUT_BASE/LATEST_RUN.txt"

export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
export AGENT_NETWORK_SEARCH_PROVIDER="$PROVIDER"

echo "============================================================"
echo " B2/B3 Web Evidence Demo"
echo "============================================================"
echo "Address:       http://$HOST:$PORT"
echo "GPU:           $GPU_INDEX"
echo "Provider:      $PROVIDER"
echo "Evidence root: $OUTDIR"
echo "Tasks:         $PROJECT_ROOT/data/web_demo_9_skills_tasks.json"
echo "Memory:        disabled for this isolated evidence run"
echo
echo "After completing the prompts, stop with Ctrl+C and run:"
echo "  bash scripts/collect_web_b2_b3_evidence.sh <session-directory>"
echo

exec "$MODEL_PYTHON" "$PROJECT_ROOT/code/agent_web.py" \
  --project_root "$PROJECT_ROOT" \
  --static_root "$PROJECT_ROOT/web" \
  --outdir "$OUTDIR" \
  --tools_config "$PROJECT_ROOT/configs/tools.yaml" \
  --memory_config "$PROJECT_ROOT/configs/memory.yaml" \
  --model_config "$MODEL_CONFIG" \
  --system_prompt_path "$PROJECT_ROOT/prompts/acceptance_unified_agent.txt" \
  --llm_mode prompt_json \
  --toolset advanced_tools \
  --save_memory none \
  --no_long_term_memory \
  --timezone Asia/Shanghai \
  --host "$HOST" \
  --port "$PORT"
