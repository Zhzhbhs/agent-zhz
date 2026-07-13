# B4 Reflection-Enhanced Decision

The runtime now supports a bounded self-correction path while preserving the
B1/B2/B3/B4/B5 module boundaries:

```text
AIMessage -> B3/B2 tool execution -> failure_event
          -> B4 structured reflection -> temporary prompt injection
          -> B4 repaired AIMessage -> normal agent loop
```

Implemented failure types include `PARSE_ERROR`, `TOOL_SCHEMA_ERROR`,
`TOOL_EXEC_ERROR`, and `PREMATURE_ANSWER`. B3 still owns validation and tool
execution. B4 only analyzes the failure and makes the next decision. Reflection
messages are temporary and are not appended to the persisted conversation or B5
long-term memory.

Runtime input options:

```json
{
  "reflection_enabled": true,
  "max_reflection_retries": 1
}
```

Run the deterministic demonstration:

```bash
cd /data/shixun/zhz/agent
/data/shixun/Anaconda3/envs/agent/bin/python code/b1_agent_runtime.py \
  --input data/reflection_runtime_input.json \
  --tools_config configs/tools.yaml \
  --memory_config configs/memory.yaml \
  --model_config configs/model.yaml \
  --llm_mode mock \
  --outdir outputs/B4_llm/reflection_case
```

The output includes `trace.json` with `failure_event` and `reflection` records,
plus prefixed `raw_reflection_output.txt`, `reflection.json`, model output, and
repaired `ai_message.json` artifacts under `llm_calls/`.

Run the focused regression tests:

```bash
/data/shixun/Anaconda3/envs/agent/bin/python -m unittest discover -s tests -v
```
