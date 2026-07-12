# Agent Showcase Usage

This folder contains three presentation-friendly entry points.

## 1. Interactive chat

Fast mock mode:

```bash
cd /data/shixun/zhz/agent/code
../.venv-agent/bin/python agent_chat.py --llm_mode mock --outdir ../outputs/chat_demo
```

Real local model mode after installing the LLM dependencies in the active environment:

```bash
cd /data/shixun/zhz/agent/code
../.venv-agent/bin/python agent_chat.py \
  --llm_mode prompt_json \
  --outdir ../outputs/chat_demo_real
```

Each turn writes:

- `final_answer.md`
- `messages.json`
- `trace.json`
- `agent_trace.html`

## 2. Five-case showcase

Fast mock smoke test:

```bash
cd /data/shixun/zhz/agent/code
../.venv-agent/bin/python run_showcase.py \
  --llm_mode mock \
  --outdir ../outputs/showcase_mock
```

Acceptance demo with the real local model after installing the LLM dependencies:

```bash
cd /data/shixun/zhz/agent/code
../.venv-agent/bin/python run_showcase.py \
  --llm_mode prompt_json \
  --outdir ../outputs/showcase_real
```

Open these outputs:

- `showcase_report.md`
- `showcase_report.html`
- `case_*/agent_trace.html`

The showcase first tries the real Agent path. If the local model emits an
invalid JSON decision or skips an expected tool, the script marks
`Fallback: yes` and writes a deterministic B3/B2 tool-execution trace for that
case. This keeps the acceptance demo stable while still showing the full
message/tool artifacts.

## 3. Generate HTML for any previous Agent run

```bash
cd /data/shixun/zhz/agent/code
../.venv-agent/bin/python trace_report.py \
  --outdir ../outputs/ZHZ_full_demo_prompt_json
```

The generated file is:

```text
../outputs/ZHZ_full_demo_prompt_json/agent_trace.html
```

## 4. Network search

`network_search` is available in `advanced_tools`. Offline mock search works without API keys:

```bash
cd /data/shixun/zhz/agent/code
AGENT_NETWORK_SEARCH_PROVIDER=mock ../.venv-agent/bin/python agent_chat.py \
  --llm_mode mock \
  --toolset advanced_tools \
  --outdir ../outputs/chat_network_mock
```

For real provider setup, see `NETWORK_SEARCH_SETUP.md`. Real model inference can use `/data/shixun/Anaconda3/envs/agent/bin/python`, which already has torch/transformers/accelerate.
