#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
OUTPUT_ROOT="$PROJECT_ROOT/outputs"
PYTHON_BIN="${AGENT_UTILITY_PYTHON:-/data/shixun/Anaconda3/envs/agent/bin/python}"
RUN_ID="${1:-run_$(date -u +%Y%m%d_%H%M%S)}"

if [[ ! "$RUN_ID" =~ ^[A-Za-z0-9_.-]+$ ]]; then
  echo "[ERROR] run id may contain only letters, numbers, dot, underscore, and hyphen" >&2
  exit 2
fi
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="$(command -v python3)"
fi

for module in B1 B2 B3 B4 B5; do
  mkdir -p "$OUTPUT_ROOT/$module/$RUN_ID"
  printf '%s\n' "$OUTPUT_ROOT/$module/$RUN_ID" > "$OUTPUT_ROOT/$module/LATEST_RUN.txt"
done

B1="$OUTPUT_ROOT/B1/$RUN_ID"
B2="$OUTPUT_ROOT/B2/$RUN_ID"
B3="$OUTPUT_ROOT/B3/$RUN_ID"
B4="$OUTPUT_ROOT/B4/$RUN_ID"
B5="$OUTPUT_ROOT/B5/$RUN_ID"

echo "============================================================"
echo " B1-B5 canonical evidence run"
echo "============================================================"
echo "Run id:  $RUN_ID"
echo "Python:  $PYTHON_BIN"
echo "Root:    $OUTPUT_ROOT"
echo

cd "$PROJECT_ROOT/code"

echo "[B1] basic fixture, multi-turn, batch, and checkpoint resume"
"$PYTHON_BIN" b1_agent_runtime.py \
  --input ../data/b1_fixtures/b1_fixture_input.json \
  --outdir "$B1/basic_fixture"
"$PYTHON_BIN" b1_agent_runtime.py \
  --input ../data/b1_advanced/runtime_multi_turn.json \
  --tools_config ../configs/tools.yaml \
  --memory_config ../configs/memory.yaml \
  --model_config ../configs/model.yaml \
  --llm_mode mock \
  --outdir "$B1/multi_turn"
"$PYTHON_BIN" b1_agent_runtime.py \
  --batch_input ../data/b1_advanced/batch_runtime_inputs.json \
  --tools_config ../configs/tools.yaml \
  --memory_config ../configs/memory.yaml \
  --model_config ../configs/model.yaml \
  --llm_mode mock \
  --outdir "$B1/batch"
"$PYTHON_BIN" run_b1_checkpoint_evidence.py \
  --tools_config ../configs/tools.yaml \
  --memory_config ../configs/memory.yaml \
  --model_config ../configs/model.yaml \
  --outdir "$B1/checkpoint_resume"

echo "[B2] five basic skills, negative cases, and advanced skills"
basic_skills=(calculator file_reader local_file_search table_analyzer format_converter)
basic_inputs=(
  tool_input_calculator.json
  tool_input_file_reader.json
  tool_input_file_search.json
  tool_input_table_analyzer.json
  tool_input_format_converter.json
)
error_inputs=(
  tool_input_calculator_error.json
  tool_input_file_reader_error.json
  tool_input_file_search_error.json
  tool_input_table_analyzer_error.json
  tool_input_format_converter_error.json
)
for index in "${!basic_skills[@]}"; do
  skill="${basic_skills[$index]}"
  "$PYTHON_BIN" b2_run_skill.py --skill "$skill" \
    --input "../data/tool_inputs/${basic_inputs[$index]}" --outdir "$B2/basic"
  "$PYTHON_BIN" b2_run_skill.py --skill "$skill" \
    --input "../data/tool_inputs/${error_inputs[$index]}" --outdir "$B2/error_cases"
done
"$PYTHON_BIN" b2_run_skill.py --skill read_and_convert \
  --input ../data/tool_inputs/tool_input_read_and_convert.json --outdir "$B2/advanced"
"$PYTHON_BIN" b2_run_skill.py --skill analyze_and_convert \
  --input ../data/tool_inputs/tool_input_analyze_and_convert.json --outdir "$B2/advanced"
"$PYTHON_BIN" b2_run_skill.py --skill code_executor \
  --input ../data/tool_inputs/tool_input_code_executor.json --outdir "$B2/advanced"

echo "[B3] schema, ToolMessage, validation, retry/cache/statistics"
"$PYTHON_BIN" b3_tool_layer.py --tools_config ../configs/tools.yaml --toolset basic_tools \
  --export_schema --outdir "$B3/basic"
"$PYTHON_BIN" b3_tool_layer.py --tools_config ../configs/tools.yaml --toolset basic_tools \
  --tool_calls ../data/messages/ai_message_with_tool_calls.json --execute --outdir "$B3/basic"
"$PYTHON_BIN" b3_tool_layer.py --tools_config ../configs/tools.yaml --toolset basic_tools \
  --tool_calls ../data/messages/b3_tool_call_missing_required.json --execute --outdir "$B3/error_cases"
"$PYTHON_BIN" b3_tool_layer.py --tools_config ../configs/tools.yaml --toolset basic_tools \
  --tool_calls ../data/messages/b3_tool_call_unknown_tool.json --execute --outdir "$B3/error_cases"

echo "[B4] standard AIMessage and Plan-and-Execute"
"$PYTHON_BIN" b4_local_agent_llm.py --model_config ../configs/model.yaml \
  --messages ../data/messages/messages_no_tool.json \
  --tools_schema ../data/messages/tools_schema_basic.json \
  --mode mock --outdir "$B4/basic/no_tool"
"$PYTHON_BIN" b4_local_agent_llm.py --model_config ../configs/model.yaml \
  --messages ../data/messages/messages_with_tool.json \
  --tools_schema ../data/messages/tools_schema_basic.json \
  --mode mock --outdir "$B4/basic/with_tool"
"$PYTHON_BIN" b1_agent_runtime.py --input ../data/plan_execute_runtime_input.json \
  --tools_config ../configs/tools.yaml --memory_config ../configs/memory.yaml \
  --model_config ../configs/model.yaml --routing_config ../configs/routing.yaml \
  --llm_mode mock --outdir "$B4/plan_execute"

echo "[B5] basic lookup"
"$PYTHON_BIN" b5_memory.py --config ../configs/memory.yaml \
  --use_global_memory true --auto_recall true --recall_top_k 3 \
  --query "Agent 系统如何调用工具？" --outdir "$B5/basic"

echo "[ADVANCED] module-specific evidence and index"
"$PYTHON_BIN" advanced_features.py \
  --tools_config ../configs/tools.yaml \
  --memory_config ../configs/memory.yaml \
  --model_config ../configs/model.yaml \
  --toolset advanced_tools \
  --evidence_root "$OUTPUT_ROOT" \
  --run_id "$RUN_ID"

echo
echo "[DONE] Canonical evidence directories"
for module in B1 B2 B3 B4 B5; do
  echo "  $module: $OUTPUT_ROOT/$module/$RUN_ID"
done
echo "[DONE] Index: $OUTPUT_ROOT/advanced_requirements_report_${RUN_ID}.md"
