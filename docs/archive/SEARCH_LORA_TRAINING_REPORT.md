# Search Evidence LoRA Training Report

## 1. Motivation

This extension follows the spirit of Kimi K2 Section 3 Post-Training in a small, course-project scale:

- Agentic data synthesis: generate tool-use tasks with explicit rubrics.
- Real environment feedback: execute `network_search`, `local_file_search`, and no-search decisions through the real B2/B3 tool layer.
- Quality filtering: keep only trajectories that pass citation, grounding, tool-selection, and safety rewards.
- SFT export: convert accepted trajectories into OpenAI-style tool-call SFT records.
- LoRA fine-tuning: train a Qwen3.5-4B adapter on search-evidence tool-use behavior.

This is not a frontier-scale RL system. It is a compact post-training lab that demonstrates the same engineering pattern: task factory -> rollout -> verifier -> filtered SFT -> LoRA adapter.

## 2. Data Generation

Output directory:

```text
/data/shixun/zhz/agent/outputs/search_post_training_lab_serpapi_150
```

Results:

```text
task_count: 154
network_search tasks: 150
local/no-search tasks: 4
pass_count: 135 / 154
average_reward: 0.9227
accepted trajectories: 135
rejected trajectories: 19
```

The 19 rejected trajectories were SerpApi timeout cases. They were not used for training.

SerpApi/cache status after the run:

```text
planned_search_calls: 150
cache_hits after run: 131
uncached_network_calls remaining: 19
```

The accepted trajectories were augmented into multiple SFT views per evidence pack:

```text
exported_openai_record_count: 532
train_record_count: 479
eval_record_count: 53
```

Important files:

```text
outputs/search_post_training_lab_serpapi_150/sft/search_sft_openai_messages.jsonl
outputs/search_post_training_lab_serpapi_150/sft/search_sft_openai_train.jsonl
outputs/search_post_training_lab_serpapi_150/sft/search_sft_openai_eval.jsonl
outputs/search_post_training_lab_serpapi_150/evaluation/search_reward_summary.json
outputs/search_post_training_lab_serpapi_150/search_post_training_report.md
```

## 3. Training

Training environment:

```text
python: /data/shixun/Anaconda3/envs/agent/bin/python
base model: /data/shixun/models/qwen/Qwen3.5-4B
adapter output: /data/shixun/zhz/agent/outputs/search_tool_lora_serpapi_150_lora
```

LoRA configuration:

```text
r: 16
alpha: 32
dropout: 0.05
target_modules: q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj
epochs: 1
batch_size: 1
gradient_accumulation_steps: 8
max_seq_length: 2048
learning_rate: 2e-5
```

Training result:

```text
steps: 60
train_loss: 1.449
eval_loss: 1.081
eval_mean_token_accuracy: 0.7439
train_runtime_seconds: 1105
```

Adapter files:

```text
outputs/search_tool_lora_serpapi_150_lora/adapter_model.safetensors
outputs/search_tool_lora_serpapi_150_lora/adapter_config.json
outputs/search_tool_lora_serpapi_150_lora/tokenizer.json
```

The final adapter size is about 85 MB.

## 4. Project Integration

B4 now supports an optional LoRA adapter path in model config:

```yaml
model:
  lora_adapter_path: /data/shixun/zhz/agent/outputs/search_tool_lora_serpapi_150_lora
```

The original base config is preserved:

```text
configs/model.yaml
```

The LoRA-enabled config is:

```text
configs/model_lora.yaml
```

Smoke verification:

```text
outputs/B4_lora_smoke/ai_message.json
outputs/B4_lora_smoke/raw_model_output.json
```

The LoRA model loaded successfully through B4 and generated a valid tool-call AIMessage.

## 5. Demo Commands

Run LoRA-enabled B4 smoke:

```bash
cd /data/shixun/zhz/agent/code
export CUDA_VISIBLE_DEVICES=0
/data/shixun/Anaconda3/envs/agent/bin/python b4_local_agent_llm.py \
  --model_config ../configs/model_lora.yaml \
  --messages ../data/messages/messages_no_tool.json \
  --tools_schema ../data/messages/tools_schema_basic.json \
  --mode prompt_json \
  --outdir ../outputs/B4_lora_smoke
```

Run cache-only plan check:

```bash
cd /data/shixun/zhz/agent/code
../.venv-agent/bin/python run_search_post_training_lab.py \
  --provider serpapi \
  --top_k 2 \
  --task_bank_size 150 \
  --outdir ../outputs/search_post_training_lab_serpapi_150_cache_plan_after \
  --plan_only
```

## 6. Notes

- The project used real SerpApi searches, but only accepted verified trajectories for training.
- The API key remains in `/data/shixun/zhz/agent/.agent_search_env` and is not written into code or logs.
- Multi-GPU model-parallel smoke hit a TRL cross-device loss issue. Since Qwen3.5-4B LoRA fits on one RTX 3090, final training used one GPU for stability.
- The extension is intentionally sized for course-project verification: it shows a real post-training pipeline and a trained adapter, while staying within the limited search quota.
