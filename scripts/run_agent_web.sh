#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
MODEL_PYTHON="${AGENT_MODEL_PYTHON:-/data/shixun/Anaconda3/envs/agent/bin/python}"
GPU_INDEX="${1:-${CUDA_VISIBLE_DEVICES:-0}}"
PORT="${2:-7860}"
HOST="${3:-0.0.0.0}"

if [[ -f "$PROJECT_ROOT/.agent_search_env" ]]; then
  set -a
  source "$PROJECT_ROOT/.agent_search_env"
  set +a
fi

export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
export AGENT_NETWORK_SEARCH_PROVIDER="${AGENT_NETWORK_SEARCH_PROVIDER:-serpapi}"
export AGENT_TIMEZONE="${AGENT_TIMEZONE:-Asia/Shanghai}"

if [[ "$AGENT_NETWORK_SEARCH_PROVIDER" == "serpapi" && -z "${SERPAPI_API_KEY:-}" ]]; then
  echo "[ERROR] SERPAPI_API_KEY is not set. Check $PROJECT_ROOT/.agent_search_env" >&2
  exit 1
fi

echo "============================================================"
echo " Agent Web UI"
echo "============================================================"
echo "GPU:      $GPU_INDEX"
echo "Address:  http://$HOST:$PORT"
echo "Model:    Qwen3.5-4B + search DPO adapter"
echo "Evidence: $PROJECT_ROOT/outputs/B1/web_chat"
echo "History:  $PROJECT_ROOT/outputs/B1/web_chat/sessions"
echo "Memory:   persistent cross-session recall enabled"
echo "Stop:     Ctrl+C"
echo

exec "$MODEL_PYTHON" "$PROJECT_ROOT/code/agent_web.py" \
  --project_root "$PROJECT_ROOT" \
  --static_root "$PROJECT_ROOT/web" \
  --outdir "$PROJECT_ROOT/outputs/B1/web_chat" \
  --tools_config "$PROJECT_ROOT/configs/tools.yaml" \
  --memory_config "$PROJECT_ROOT/configs/memory.yaml" \
  --model_config "$PROJECT_ROOT/configs/model_dpo.yaml" \
  --system_prompt_path "$PROJECT_ROOT/prompts/acceptance_unified_agent.txt" \
  --llm_mode prompt_json \
  --toolset advanced_tools \
  --save_memory conversation \
  --long_term_memory \
  --auto_recall_memory \
  --timezone "$AGENT_TIMEZONE" \
  --host "$HOST" \
  --port "$PORT"
