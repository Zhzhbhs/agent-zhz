# B2/B3 Mini Agentic Post-Training Lab

For the exact implemented/analogue/not-reproduced boundary against Kimi K2
Section 3, see `KIMI_K2_POST_TRAINING_MAPPING.md`.

这个升级把 B2 Skill 层和 B3 Tool Calling 层组织成一个可验收、可复现的小型 post-training 数据闭环。

## 目标

- 自动生成多类型工具任务：计算、文件读取、检索、表格分析、格式转换、复合 Skill、安全代码执行、多工具规划。
- 使用 B3 的真实 `execute_tool_calls` 执行轨迹，不绕过已有工具层。
- 对每条轨迹做 reward 验证：工具选择、参数匹配、执行状态、答案落地性、安全性。
- 导出 SFT 数据和 preference pairs，为后续 LoRA/SFT 或 DPO/RL 实验准备数据。

## 运行

在新服务器项目目录运行：

```bash
cd /data/shixun/zhz/agent/code
../.venv-agent/bin/python run_post_training_lab.py \
  --tools_config ../configs/tools.yaml \
  --toolset advanced_tools \
  --candidates_per_task 2 \
  --outdir ../outputs/post_training_lab
```

默认每个任务生成一条正确轨迹和一条真实执行的反事实错误轨迹。Verifier 因此会
产生高低分分布，preference pair 优先使用同一任务的真实低分轨迹，而不是固定的
模板化 rejected answer。

输出目录：

```text
outputs/post_training_lab/
  generated_tasks.jsonl
  schema/tools_schema.json
  rollouts/trajectories.jsonl
  evaluation/reward_records.jsonl
  sft/tool_sft_project_messages.jsonl
  sft/tool_sft_openai_messages.jsonl
  sft/tool_preference_pairs.jsonl
  post_training_report.md
  post_training_report.html
  post_training_summary.json
```

## 可选 LoRA 训练入口

默认只检查数据集并写训练计划，不会启动 GPU 训练：

```bash
cd /data/shixun/zhz/agent/code
../.venv-agent/bin/python train_tool_lora.py \
  --dataset ../outputs/post_training_lab/sft/tool_sft_openai_messages.jsonl \
  --model_path /data/shixun/models/qwen/Qwen3.5-4B \
  --outdir ../outputs/tool_lora_sft
```

如果环境中已经安装 `torch/transformers/datasets/peft/trl/accelerate`，并确认要开始训练，再加 `--run`：

```bash
accelerate launch code/train_tool_lora.py \
  --dataset outputs/post_training_lab/sft/tool_sft_openai_messages.jsonl \
  --model_path /data/shixun/models/qwen/Qwen3.5-4B \
  --outdir outputs/tool_lora_sft \
  --run
```

## 验收亮点

- B2 不只是“能运行一个 Skill”，而是被组织成可生成训练样本的工具能力池。
- B3 不只是“能解析工具调用”，而是能执行、留痕、验证、产出可训练轨迹。
- Reward 验证类似 post-training 中的 verifier/rubric 思路，可以解释为什么某条样本进入 SFT 数据集。
- SFT 数据同时提供项目原生消息格式和 OpenAI-style tool call 格式，便于继续对接训练框架。
