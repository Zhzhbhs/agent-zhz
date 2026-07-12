#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
UTILITY_PYTHON="${AGENT_UTILITY_PYTHON:-$PROJECT_ROOT/.venv-agent/bin/python}"
MODEL_PYTHON="${AGENT_MODEL_PYTHON:-/data/shixun/Anaconda3/envs/agent/bin/python}"
GPU_INDEX="${1:-${CUDA_VISIBLE_DEVICES:-0}}"

if [[ -f "$PROJECT_ROOT/.agent_search_env" ]]; then
  set -a
  source "$PROJECT_ROOT/.agent_search_env"
  set +a
fi

export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
export AGENT_NETWORK_SEARCH_PROVIDER="${AGENT_NETWORK_SEARCH_PROVIDER:-serpapi}"
export AGENT_TIMEZONE="${AGENT_TIMEZONE:-Asia/Shanghai}"

for required in \
  "$UTILITY_PYTHON" \
  "$MODEL_PYTHON" \
  "$PROJECT_ROOT/configs/model_dpo.yaml" \
  "$PROJECT_ROOT/outputs/search_tool_dpo_serpapi_150_lora/adapter_model.safetensors"; do
  if [[ ! -e "$required" ]]; then
    echo "[ERROR] Required acceptance asset is missing: $required" >&2
    exit 1
  fi
done

if [[ "$AGENT_NETWORK_SEARCH_PROVIDER" == "serpapi" && -z "${SERPAPI_API_KEY:-}" ]]; then
  echo "[ERROR] SERPAPI_API_KEY is not set. Check $PROJECT_ROOT/.agent_search_env" >&2
  exit 1
fi

SESSION_ID="chat_$(date +%Y%m%d_%H%M%S)"
DEMO_ROOT="$PROJECT_ROOT/outputs/acceptance_demo"
SESSION_ROOT="$DEMO_ROOT/sessions/$SESSION_ID"
SKILL_ROOT="$SESSION_ROOT/00_skill_catalog"
CHAT_ROOT="$SESSION_ROOT/01_chat"
mkdir -p "$SKILL_ROOT" "$CHAT_ROOT"
ln -sfn "sessions/$SESSION_ID" "$DEMO_ROOT/latest"

echo "============================================================"
echo " Agent acceptance: one-command interactive demo"
echo "============================================================"
echo "Project:  $PROJECT_ROOT"
echo "GPU:      $CUDA_VISIBLE_DEVICES"
echo "Model:    Qwen3.5-4B + search DPO adapter"
echo "Provider: $AGENT_NETWORK_SEARCH_PROVIDER"
echo "Timezone: $AGENT_TIMEZONE"
echo "Output:   $SESSION_ROOT"
echo

"$UTILITY_PYTHON" "$PROJECT_ROOT/code/b3_tool_layer.py" \
  --tools_config "$PROJECT_ROOT/configs/tools.yaml" \
  --toolset advanced_tools \
  --export_schema \
  --outdir "$SKILL_ROOT"

echo
echo "Available Skills"
"$UTILITY_PYTHON" -c 'import json,sys; data=json.load(open(sys.argv[1],encoding="utf-8")); [print("  {:02d}. {}: {}".format(i,x["function"]["name"],x["function"].get("description",""))) for i,x in enumerate(data,1)]' "$SKILL_ROOT/tools_schema.json"

echo
echo "Commands: /memory shows recalled memory; /exit ends the demo."
echo "Suggested order: calculator -> local file -> table -> web search -> memory."
echo

"$MODEL_PYTHON" "$PROJECT_ROOT/code/agent_chat.py" \
  --llm_mode prompt_json \
  --tools_config "$PROJECT_ROOT/configs/tools.yaml" \
  --memory_config "$PROJECT_ROOT/configs/memory.yaml" \
  --model_config "$PROJECT_ROOT/configs/model_dpo.yaml" \
  --system_prompt_path "$PROJECT_ROOT/prompts/acceptance_unified_agent.txt" \
  --toolset advanced_tools \
  --conversation_id "$SESSION_ID" \
  --session_id "$SESSION_ID" \
  --timezone "$AGENT_TIMEZONE" \
  --max_turns 5 \
  --outdir "$CHAT_ROOT"

echo
echo "============================================================"
echo " Demo finished"
echo "============================================================"
echo "Latest demo: $DEMO_ROOT/latest"
echo "Skill list:  $DEMO_ROOT/latest/00_skill_catalog/tools_schema.json"
echo "Chat turns:  $DEMO_ROOT/latest/01_chat/turn_XXX"
echo
echo "Per-turn evidence: agent_trace.html, llm_calls/, tool_messages.json,"
echo "messages.json, selected_memory.json, trace.json, final_answer.md"
echo
find "$CHAT_ROOT" -maxdepth 2 -type f \( -name final_answer.md -o -name agent_trace.html -o -name tool_messages.json \) -print | sort
