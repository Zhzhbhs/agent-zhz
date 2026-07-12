# Search Evidence Mini RLVR + DPO Report

## 1. What Was Added

This stage extends the search-evidence post-training lab from reward-filtered SFT to preference optimization.

The workflow is:

```text
search task factory
-> real/cache-backed tool rollout
-> reward verifier
-> chosen/rejected preference pairs
-> SFT LoRA adapter
-> DPO training from the SFT adapter
-> B4 local model adapter loading
```

This is still a course-scale mini RLVR/DPO system, not large-scale online reinforcement learning. The important part is that the reward verifier is used to create preference supervision, and DPO then optimizes the model toward verified search-grounded answers and away from lower-quality alternatives.

## 2. Data

Preference dataset:

```text
/data/shixun/zhz/agent/outputs/search_post_training_lab_serpapi_150/sft/search_preference_pairs.jsonl
```

The preference pairs were generated from the same cached/verified search evidence packs used by the SFT lab. No extra SerpApi calls were needed for DPO.

Dataset split:

```text
train_record_count: 478
eval_record_count: 54
eval_ratio: 0.1
seed: 42
```

## 3. Training

Training script:

```text
/data/shixun/zhz/agent/code/train_search_dpo.py
```

Base model:

```text
/data/shixun/models/qwen/Qwen3.5-4B
```

Initial adapter:

```text
/data/shixun/zhz/agent/outputs/search_tool_lora_serpapi_150_lora
```

DPO adapter output:

```text
/data/shixun/zhz/agent/outputs/search_tool_dpo_serpapi_150_lora
```

Main training settings:

```text
epochs: 1
steps: 60
batch_size: 1
gradient_accumulation_steps: 8
max_length: 1536
learning_rate: 1e-6
beta: 0.1
gpu: single RTX 3090
```

The project server has multiple RTX 3090 GPUs available, but the stable DPO path used one GPU because TRL multi-device placement produced a cross-device loss issue during smoke testing. Qwen3.5-4B LoRA/DPO fits on one 3090, so this was the safest completion path.

## 4. Result

Final DPO metrics from the completed one-epoch run:

```text
global_step: 60
train_loss: 0.2405
final_step_loss: 0.0138
eval_loss: 0.0167
eval_rewards/chosen: 0.9568
eval_rewards/rejected: -3.2445
eval_rewards/accuracies: 1.0
eval_rewards/margins: 4.2013
eval_mean_token_accuracy: 0.7582
```

Adapter files:

```text
outputs/search_tool_dpo_serpapi_150_lora/adapter_model.safetensors
outputs/search_tool_dpo_serpapi_150_lora/adapter_config.json
outputs/search_tool_dpo_serpapi_150_lora/checkpoint-60/trainer_state.json
```

The final adapter size is about 85 MB.

## 5. Project Integration

B4 local inference supports optional LoRA adapters through:

```yaml
model:
  lora_adapter_path: /data/shixun/zhz/agent/outputs/search_tool_dpo_serpapi_150_lora
```

DPO-enabled config:

```text
/data/shixun/zhz/agent/configs/model_dpo.yaml
```

The original base config and the SFT-only LoRA config are preserved:

```text
/data/shixun/zhz/agent/configs/model.yaml
/data/shixun/zhz/agent/configs/model_lora.yaml
```

## 6. Demo Commands

Run DPO training plan only:

```bash
cd /data/shixun/zhz/agent/code
export TMPDIR=/data/shixun/zhz/tmp
export HF_HOME=/data/shixun/zhz/hf_home
export CUDA_VISIBLE_DEVICES=0
/data/shixun/Anaconda3/envs/agent/bin/python train_search_dpo.py \
  --dataset ../outputs/search_post_training_lab_serpapi_150/sft/search_preference_pairs.jsonl \
  --initial_adapter_path ../outputs/search_tool_lora_serpapi_150_lora \
  --outdir ../outputs/search_tool_dpo_serpapi_150_plan \
  --epochs 1 \
  --batch_size 1 \
  --gradient_accumulation_steps 8 \
  --max_length 1536
```

Run DPO-enabled B4 smoke:

```bash
cd /data/shixun/zhz/agent/code
export CUDA_VISIBLE_DEVICES=0
/data/shixun/Anaconda3/envs/agent/bin/python b4_local_agent_llm.py \
  --model_config ../configs/model_dpo.yaml \
  --messages ../data/messages/messages_no_tool.json \
  --tools_schema ../data/messages/tools_schema_basic.json \
  --mode prompt_json \
  --outdir ../outputs/B4_dpo_smoke
```

## 7. How To Explain It In Acceptance

Strictly speaking, the project now has:

```text
reward-filtered SFT + mini RLVR-style verifier + DPO preference optimization
```

It should not be described as full online RL. A precise and strong description is:

```text
We implemented a mini agentic post-training pipeline inspired by Kimi K2. The verifier scores real tool-use trajectories, filters high-quality SFT data, constructs chosen/rejected preference pairs, and then trains a DPO adapter on Qwen3.5-4B for search-evidence tool use.
```
