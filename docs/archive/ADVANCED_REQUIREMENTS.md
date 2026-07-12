# B Direction Advanced Requirements

This project copy implements and demonstrates the advanced requirements in
`/data/shixun/zhz/agent`.

## One-command advanced demo

Run from the code directory:

```bash
cd /data/shixun/zhz/agent/code
../.venv-agent/bin/python advanced_features.py \
  --tools_config ../configs/tools.yaml \
  --memory_config ../configs/memory.yaml \
  --model_config ../configs/model.yaml \
  --toolset advanced_tools \
  --outdir ../outputs/ZHZ_advanced_requirements
```

Main report:

```bash
cat /data/shixun/zhz/agent/outputs/ZHZ_advanced_requirements/advanced_requirements_report.md
```

## Coverage

- B1: multi-turn input, repeated tool-call loop, checkpoint resume, batch task execution, history compression, and prompt-template switching.
- B2: enhanced local search, optional network search, sandboxed code execution, composite skills, error codes, and resource limits.
- B3: Python-function auto schema, retry/cache wrapper, call statistics, and schema-description comparison.
- B4: multiple tool calls / ToolMessages, Plan-and-Execute demo, model-profile and tool-binding comparison report.
- B5: keyword top-k memory search, deterministic vector top-k memory search, memory compression/update, and bad-memory risk analysis.

## Important output files

- `b3_auto_schema_from_python.json`
- `b3_tool_call_stats.json`
- `b3_schema_description_comparison.json`
- `b4_plan_execute_report.json`
- `b4_model_and_tool_binding_comparison.json`
- `real_tool_calling_comparison.json` (from a real Qwen model run)
- `b5_keyword_search.json`
- `b5_vector_search.json`
- `b5_memory_update_result.json`
- `b5_bad_memory_effect_analysis.json`

## Real-model tool binding and schema comparison

Run with the shared model environment and an available GPU:

```bash
cd /data/shixun/zhz/agent/code
CUDA_VISIBLE_DEVICES=0 /data/shixun/Anaconda3/envs/agent/bin/python evaluate_tool_calling.py \
  --model_config ../configs/model.yaml \
  --tools_config ../configs/tools.yaml \
  --toolset basic_tools \
  --include_name_only \
  --outdir ../outputs/real_tool_calling_compare
```

This executes a five-case batch for prompt-injected full descriptions, native
Qwen tools binding, and prompt-injected name-only descriptions. The JSON
report records parse success, tool-selection accuracy, and measured input and
output token counts instead of using only a keyword-overlap proxy.

## Extra B2 advanced skill smoke tests

```bash
cd /data/shixun/zhz/agent/code
../.venv-agent/bin/python b2_run_skill.py --skill read_and_convert \
  --input ../data/tool_inputs/tool_input_read_and_convert.json \
  --outdir ../outputs/ZHZ_B2_advanced_verify

../.venv-agent/bin/python b2_run_skill.py --skill analyze_and_convert \
  --input ../data/tool_inputs/tool_input_analyze_and_convert.json \
  --outdir ../outputs/ZHZ_B2_advanced_verify

../.venv-agent/bin/python b2_run_skill.py --skill code_executor \
  --input ../data/tool_inputs/tool_input_code_executor.json \
  --outdir ../outputs/ZHZ_B2_advanced_verify

../.venv-agent/bin/python b2_run_skill.py --skill network_search \
  --input ../data/tool_inputs/tool_input_network_search.json \
  --outdir ../outputs/ZHZ_B2_advanced_verify
```
