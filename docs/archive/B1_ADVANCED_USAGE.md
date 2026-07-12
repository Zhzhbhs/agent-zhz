# B1 Advanced Runtime Usage

This guide records the B1 runtime commands and the reserved interfaces for
other teammates' B3/B4/B5 modules.

## 1. Single B1 Integrated Run

```bash
cd /data/shixun/zhz/agent/code
../.venv-agent/bin/python b1_agent_runtime.py \
  --input ../data/runtime_input.json \
  --tools_config ../configs/tools.yaml \
  --memory_config ../configs/memory.yaml \
  --model_config ../configs/model.yaml \
  --llm_mode mock \
  --outdir ../outputs/B1_runtime_mock
```

Use `--llm_mode prompt_json` for the real local model after the torch /
transformers environment is ready.

## 2. Multi-Turn, Prompt Template, and History Summary

Input example:

```text
../data/b1_advanced/runtime_multi_turn.json
```

Run:

```bash
../.venv-agent/bin/python b1_agent_runtime.py \
  --input ../data/b1_advanced/runtime_multi_turn.json \
  --tools_config ../configs/tools.yaml \
  --memory_config ../configs/memory.yaml \
  --model_config ../configs/model.yaml \
  --llm_mode mock \
  --outdir ../outputs/B1_advanced_multi_turn
```

This input demonstrates:

- `conversation_turns`: multiple user turns in one conversation.
- `prompt_template_paths`: extra system-prompt templates.
- `history_summary_max_chars`: deterministic history compression.
- `checkpoint.json`: resumable runtime state.

The checkpoint records both the active user turn and a pending B4-to-B3
boundary. If a process stops after B4 has produced `tool_calls`, resume
continues with B3 tool execution instead of appending the user message or
calling B4 again.

Resume command:

```bash
../.venv-agent/bin/python b1_agent_runtime.py \
  --input ../data/b1_advanced/runtime_multi_turn.json \
  --tools_config ../configs/tools.yaml \
  --memory_config ../configs/memory.yaml \
  --model_config ../configs/model.yaml \
  --llm_mode mock \
  --outdir ../outputs/B1_advanced_resume \
  --resume ../outputs/B1_advanced_multi_turn/checkpoint.json
```

## 3. Batch Task Execution

Input example:

```text
../data/b1_advanced/batch_runtime_inputs.json
```

Run:

```bash
../.venv-agent/bin/python b1_agent_runtime.py \
  --batch_input ../data/b1_advanced/batch_runtime_inputs.json \
  --tools_config ../configs/tools.yaml \
  --memory_config ../configs/memory.yaml \
  --model_config ../configs/model.yaml \
  --llm_mode mock \
  --outdir ../outputs/B1_advanced_batch
```

Each task writes an independent `task_XXX_<conversation_id>/` directory. The
batch summary is saved as `batch_report.json`.

## 4. Interfaces Reserved for B3/B4/B5

B1 calls B3/B4/B5 only through these public functions:

```python
from b3_tool_layer import get_tools_schema, execute_tool_calls
from b4_local_agent_llm import generate_ai_message
from b5_20236493_adapter import load_memory, save_memory  # delegates to b5_memory.py
```

Expected contracts:

- `get_tools_schema(tools_config, toolset, outdir) -> list[dict]`
- `execute_tool_calls(tool_calls, tools_config, toolset, outdir) -> list[ToolMessage]`
- `generate_ai_message(model_config, messages, tools_schema, mode, outdir, stem) -> {"status": ..., "ai_message": ...}`
- `load_memory(memory_config, selected_memory_ids, use_global_memory, query, outdir) -> selected_memory`
- `save_memory(memory_config, conversation_id, save_type, messages_path, trace_path, answer_path, outdir) -> saved_memory`
- `load_memory` also accepts optional `auto_recall`, `recall_top_k`, and
  `exclude_conversation_id` parameters for cross-session retrieval.
- `save_long_term_memory(memory_config, session_id, turns, outdir)` maintains a
  compact, searchable session memory used by later processes.

B1 does not directly execute B2 skills and does not directly perform real model
inference. B3 owns tool execution, B4 owns model decision, and B5 owns memory
retrieval/saving.
