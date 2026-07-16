# EvoAlign Agent——基于监督微调与强化学习的工具增强智能体系统

本项目是 2026 实训 B 方向的团队项目：以本地 Qwen3.5-4B 为推理核心，打通 B1–B5 Agent 全链路、9 个 Skill、工具调用、失败反思、Plan-and-Execute、长期记忆、可视化网页，以及从工具轨迹构造数据到 LoRA SFT、mini RLVR verifier 和 DPO 的小型训练闭环。

仓库只保存可复现的源码、配置、样例、文档和测试。基础模型、LoRA/DPO 权重、真实 API Key、运行记忆与大体积输出不提交，详见 [MODEL_ARTIFACTS.md](MODEL_ARTIFACTS.md)。

## 1. 项目概述

### 1.1 项目目标

系统面向需要“模型判断—调用工具—利用结果作答—保存记忆”的本地 Agent 场景，重点解决：

- Skill 与 Tool Calling 的统一注册、schema 生成、执行、重试、缓存与审计；
- 多轮本地模型推理、失败反思、任务规划和实体感知路由；
- 对话级、全局和跨会话长期记忆；
- 工具轨迹生成、reward 验证、SFT 数据导出、LoRA SFT 与 DPO 训练；
- 将团队各模块整合为可操作、可回看轨迹的网页。

### 1.2 当前完成情况

| 类型 | 完成情况 |
|---|---|
| 基础要求 | 已实现 B1 Agent Runtime、B2 Skill、B3 Tool Calling、B4 本地模型、B5 记忆模块 |
| 进阶要求 | checkpoint/批处理、复合 Skill、自动 schema/缓存/重试、反思、Plan-and-Execute、实体路由、向量检索与冲突处理 |
| 训练能力 | reward-filtered SFT 数据闭环、Qwen3.5-4B LoRA SFT、mini RLVR-style verifier、DPO 偏好优化 |
| 展示能力 | 终端 Demo、9 Skill 隔离网页、完整 Agent 网页、轨迹 HTML、跨会话历史与自动记忆召回 |
| 当前限制 | 权重和运行产物需外部准备；真实网络搜索需要 SerpApi；训练脚本主要面向 Linux/CUDA |

## 2. 整体流程与模块结构

### 2.1 模块边界

| 模块 / 阶段 | 入口文件 | 主要职责 | 输入 | 输出 |
|---|---|---|---|---|
| B1 Agent Runtime | `code/b1_agent_runtime.py` | 多轮消息、checkpoint、工具循环、反思调度 | 用户输入、模型/工具/记忆配置 | 最终回答、消息、trace、checkpoint |
| B2 Skill | `code/b2_run_skill.py`、`skills/` | 9 个原子/复合能力与统一结果格式 | JSON 参数、文件、表格、查询 | SkillResult、生成文件、运行日志 |
| B3 Tool Calling | `code/b3_tool_layer.py` | 自动 schema、调用解析、执行、缓存、重试和统计 | AI tool calls、`configs/tools.yaml` | ToolMessage、schema、审计记录 |
| B4 模型与规划 | `code/b4_local_agent_llm.py`、`code/b4_plan_execute.py` | 本地 Qwen 推理、反思、规划/重规划 | 消息、工具 schema、模型配置 | AIMessage、计划、执行轨迹 |
| B5 记忆 | `code/b5_memory.py` | 保存、检索、更新、长期摘要与冲突处理 | 对话记录、记忆配置 | 记忆文档、索引、召回结果 |
| Post-Training | `code/run_*post_training_lab.py` | 任务构造、rollout、reward、SFT/偏好数据导出 | 工具池、搜索证据、阈值配置 | JSONL 数据、指标、报告 |
| SFT / DPO | `code/train_tool_lora.py`、`code/train_search_dpo.py` | LoRA SFT 与偏好优化 | 模型、SFT/偏好数据 | adapter、trainer state、指标 |
| Web 集成 | `code/agent_web.py`、`web/` | 多会话网页、工具展示、轨迹和跨会话记忆 | 浏览器请求、模型/记忆配置 | 网页回答、会话记录、artifact |

### 2.2 系统架构

```mermaid
flowchart LR
    U[用户 / Web UI] --> R[B1 Agent Runtime]
    R --> M[B4 本地 Qwen3.5-4B]
    M -->|tool_calls| T[B3 Tool Layer]
    T --> S[B2 Skills]
    S --> T --> R
    R <--> MEM[B5 Memory]
    R --> O[Trace / Messages / Reports]

    S --> F[任务与轨迹工厂]
    F --> V[Reward Verifier]
    V --> D[SFT 与 Preference 数据]
    D --> L[LoRA SFT]
    L --> P[DPO]
    P --> M
```

### 2.3 一次完整任务流程

1. 用户从命令行或网页提交任务；
2. Runtime 载入系统提示、历史消息和自动召回的长期记忆；
3. 本地模型生成文本或标准化 tool calls；
4. B3 根据配置生成 schema，校验参数并调用 B2 Skill；
5. 工具结果以 ToolMessage 回到模型；失败时可进入反思、修复或重规划；
6. 最终回答、消息、工具日志、HTML 轨迹和记忆写入 `outputs/` 与 `memory/`；
7. Post-Training 流程可复用真实工具执行轨迹，经过 verifier 形成 SFT 和 chosen/rejected 数据，再训练 LoRA/DPO adapter。

## 3. 模型、数据集与外部资源

### 3.1 模型说明

| 项目 | 内容 |
|---|---|
| 基础模型 | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) |
| 服务器路径 | `/data/shixun/models/qwen/Qwen3.5-4B` |
| SFT adapter | `outputs/search_tool_lora_serpapi_150_lora/`，不在 Git 中 |
| DPO adapter | `outputs/search_tool_dpo_serpapi_150_lora/`，不在 Git 中 |
| GPU | 推理和训练建议 CUDA GPU；已在单张 RTX 3090 上完成稳定训练 |
| 联网 | mock/缓存流程不需要；真实 SerpApi 搜索需要联网和 API Key |

可用 Hugging Face CLI 下载基础模型，并修改 `configs/model*.yaml`：

```bash
huggingface-cli download Qwen/Qwen3.5-4B \
  --local-dir models/Qwen3.5-4B
```

### 3.2 数据与样例

| 数据或文件 | 用途 | 来源 | 项目内路径 |
|---|---|---|---|
| 9 Skill 样例 | 网页逐项验收 | 项目自带 | `data/skill_demo/`、`data/web_demo_9_skills_tasks.json` |
| Tool Calling 样例 | 正常、缺参、未知工具和异常调用 | 项目自带 | `data/messages/`、`data/tool_inputs/` |
| Runtime / Memory 样例 | 多轮、checkpoint、记忆保存/召回 | 项目自带 | `data/b1_advanced/`、`data/memory_inputs/` |
| Search SFT 数据 | 由任务工厂、rollout 和 verifier 构造 | 运行脚本生成 | 默认写入 `outputs/search_post_training_lab*/sft/` |
| DPO preference pairs | verified chosen/rejected 轨迹 | 运行脚本生成 | `search_preference_pairs.jsonl` |

## 4. 环境安装

### 4.1 运行环境

| 项目 | 要求 |
|---|---|
| Python | 3.10 |
| 操作系统 | 主要验证环境为 Linux |
| CUDA | 服务器验证为 CUDA 11.8；训练建议单卡 RTX 3090 或同等级 GPU |
| 主要依赖 | PyYAML、PyTorch、Transformers、Accelerate、SentencePiece、Safetensors、Requests |

### 4.2 安装步骤

```bash
git clone https://github.com/Zhzhbhs/agent-zhz.git
cd agent-zhz

python3.10 -m venv .venv-agent
source .venv-agent/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

真实搜索需要从模板创建本地密钥文件；不要提交真实 Key：

```bash
cp .agent_search_env.example .agent_search_env
# 编辑 .agent_search_env，设置 SERPAPI_API_KEY
```

常见问题：

- `configs/model*.yaml` 中的模型或 adapter 路径必须改成当前机器路径；
- 没有 GPU 时可运行单元测试、mock Skill 和数据构造流程，但本地 4B 模型推理较慢；
- DPO 多设备放置曾出现跨设备 loss 问题，当前推荐单卡训练；
- `outputs/`、`memory/`、`.agent_search_env` 已被 Git 忽略。

## 5. 输入与配置

### 5.1 主要配置

| 配置文件 | 作用 | 常改字段 |
|---|---|---|
| `configs/tools.yaml` | Skill 注册、超时、重试、缓存和 toolset | module、function、timeout、retry |
| `configs/model.yaml` | 基础模型推理 | model/tokenizer 路径、device_map |
| `configs/model_lora.yaml` | SFT adapter 推理 | `lora_adapter_path` |
| `configs/model_dpo.yaml` | DPO adapter 推理 | `lora_adapter_path`、tool calling |
| `configs/memory.yaml` | 记忆目录、预算、自动召回与长期摘要 | root_dir、top_k、min_score、max_chars |
| `configs/routing.yaml` | 实体路由和 Plan-and-Execute | 路由阈值、规划相关设置 |

### 5.2 主要输入

| 输入 | 用途 | 场景 |
|---|---|---|
| `data/tool_inputs/tool_input_calculator.json` | 单 Skill 基础演示 | B2 |
| `data/messages/messages_with_tool.json` | 标准工具调用 | B3 |
| `data/reflection_runtime_input.json` | 失败反思和修复 | B4 |
| `data/plan_execute_runtime_input.json` | 规划、执行和重规划 | B4 |
| `data/memory_inputs/` | 保存、召回和长期记忆 | B5 |
| `data/web_demo_9_skills_tasks.json` | 网页 9 Skill 验收问题 | Web |

## 6. 完整流程 Demo

### 6.1 可复现样例

| Demo | 输入 | 目的 |
|---|---|---|
| 单 Skill | calculator JSON | 验证 B2 统一结果与日志 |
| Tool schema | `configs/tools.yaml` | 验证 B3 自动 schema |
| Post-Training mock | 自动任务库 | 无网络生成轨迹、reward、SFT 和偏好数据 |
| 9 Skill 网页 | `data/skill_demo/` | 可视化验证 9 个 Skill |
| 完整 Agent 网页 | 用户自然语言 | 本地模型、工具、轨迹和跨会话记忆 |

### 6.2 运行命令

不加载模型的最小 B2/B3 演示：

```bash
python code/b2_run_skill.py \
  --skill calculator \
  --input data/tool_inputs/tool_input_calculator.json \
  --outdir outputs/demo_b2

python code/b3_tool_layer.py \
  --tools_config configs/tools.yaml \
  --toolset advanced_tools \
  --export_schema \
  --outdir outputs/demo_b3
```

无网络 post-training 数据闭环：

```bash
cd code
python run_post_training_lab.py \
  --tools_config ../configs/tools.yaml \
  --toolset advanced_tools \
  --candidates_per_task 2 \
  --outdir ../outputs/post_training_lab

python run_search_post_training_lab.py \
  --provider mock \
  --top_k 2 \
  --outdir ../outputs/search_post_training_lab_mock
cd ..
```

9 Skill 网页与完整 Agent 网页：

```bash
bash scripts/run_b2_b3_web_demo.sh 0 7860
# 或：需要 Qwen3.5-4B、DPO adapter 和 SerpApi
bash scripts/run_agent_web.sh 0 7860
```

浏览器访问 `http://127.0.0.1:7860`；服务器远程运行时改为服务器地址。

### 6.3 关键参数

| 参数 | 说明 |
|---|---|
| `--toolset` | 选择 basic/advanced 工具集合 |
| `--outdir` | 本次运行的隔离输出目录 |
| `--provider` | `mock`、缓存或真实搜索提供方 |
| `--allow_network --max_network_calls N` | 显式授权并限制真实搜索调用 |
| `--run` | SFT/DPO 脚本只有加此参数才真正启动训练 |
| `--long_term_memory` | 网页保存并跨会话召回长期记忆 |

### 6.4 成功判断

- 命令退出码为 0，且输出目录生成 schema、trace、report 或数据集；
- 网页左侧显示会话列表和 9 个 Skill，回答下方显示实际调用的 Skill；
- 每轮目录包含 `messages.json`、`tool_messages.json`、`trace.json`、`agent_trace.html` 和 `final_answer.md`；
- 再次启动网页后仍能列出历史会话，并能从 `memory/long_term/` 自动召回相关内容。

## 7. 输出与结果

| 输出 | 阶段 | 格式 | 说明 |
|---|---|---|---|
| `outputs/B*/<run_id>/` | B1–B5 验收 | JSON/JSONL/HTML/Markdown | 各模块可审计证据 |
| `outputs/.../rollouts/` | Post-Training | JSON/JSONL | 工具执行轨迹 |
| `outputs/.../evaluation/` | Verifier | JSON/JSONL | reward 明细和汇总 |
| `outputs/.../sft/` | 数据导出 | JSONL | 项目/OpenAI 消息与 preference pairs |
| `outputs/search_tool_*_lora/` | 训练 | adapter/JSON | SFT 或 DPO 权重和 trainer state |
| `memory/` | 记忆 | Markdown/JSON/JSONL | 对话、长期记忆和索引 |

仓库不提交这些运行产物。训练结果、指标与权重校验值见 `docs/archive/` 和 [MODEL_ARTIFACTS.md](MODEL_ARTIFACTS.md)。

## 8. 协作实现

团队通过统一的 JSON/AIMessage/ToolMessage/SkillResult 数据边界降低联调成本；`configs/*.yaml` 管理模型、工具、路由和记忆，`data/` 保存最小样例，`outputs/B1`–`outputs/B5` 统一验收证据。各模块可独立演示，也由 Runtime、Web 和 Post-Training 流程组合成完整系统。GitHub 变更通过独立功能分支和 Pull Request 管理，备份分支不参与日常同步。

## 9. 已知问题与改进方向

| 问题 | 当前原因 | 改进方向 |
|---|---|---|
| 模型与 adapter 未随仓库分发 | 权重体积大 | 提供自动下载/校验脚本或模型制品仓库 |
| 真实搜索依赖第三方服务 | 需要网络和配额 | 增加更多本地索引、缓存和可替换 provider |
| 当前是课程规模 mini RLVR + DPO | verifier 和数据规模有限 | 扩展任务覆盖、在线采样和独立评测集 |
| Web 服务缺少生产级鉴权 | 当前定位为本地/验收 Demo | 增加登录、权限、限流和持久化数据库 |
| Linux/CUDA 路径较多 | 服务器环境优先 | 增加跨平台配置、容器和自动环境探测 |
