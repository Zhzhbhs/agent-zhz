# Agent 项目详细总结

本文档基于当前仓库代码、配置、脚本、前端、数据样例、输出产物和归档报告整理，作为 `README.md` 与 `PROJECT_USAGE.md` 之外的技术总览。它面向项目答辩、验收讲解和后续维护。

## 1. 项目定位

本项目是一个本地 Agent 框架，实现了 2026 实训 B 方向中 B1-B5 的完整链路：

- B1：Agent 执行循环、消息流、工具轮次、断点恢复、批量运行和运行轨迹。
- B2：本地 Skill 能力，包括计算、文件读取、文档检索、表格分析、格式转换、复合工具、受限代码执行和联网搜索。
- B3：工具层，将 Skill 暴露为 OpenAI 风格 tool schema，负责参数校验、执行、重试、幂等缓存、结构化 ToolMessage 和日志。
- B4：本地 LLM 适配层，支持 mock、prompt JSON 和 native tools 三种生成模式，支持 transformers 基座模型和 LoRA adapter。
- B5：记忆系统，支持显式记忆、全局记忆、跨会话长期记忆、自动召回和记忆索引。

项目的日常入口是：

- `README.md`：极简入口，指向统一使用说明。
- `PROJECT_USAGE.md`：现场验收和日常启动说明。
- `PROJECT_SUMMARY.md`：当前这份技术总结。

## 2. 总体架构

项目的核心执行链路如下：

```text
用户输入
  -> B1 Agent Runtime
  -> B5 记忆加载和系统提示注入
  -> B3 导出工具 schema
  -> B4 本地模型生成 AIMessage
  -> 若有 tool_calls，进入 B3 工具执行
  -> ToolMessage 回填给 B4
  -> 生成最终回答
  -> 保存 messages / trace / final_answer / memory
```

同步后的新版本还加入了一个有边界的 B4 reflection 自修复链路：

```text
AIMessage -> B3/B2 工具执行或 B1 检测失败
          -> failure_event
          -> B4 生成结构化 reflection
          -> 临时注入 reflection prompt
          -> B4 重新生成 repaired AIMessage
          -> 回到正常 Agent 循环
```

该机制用于处理 `PARSE_ERROR`、`TOOL_SCHEMA_ERROR`、`TOOL_EXEC_ERROR` 和 `PREMATURE_ANSWER` 等失败，但不改变 B1/B2/B3/B4/B5 的职责边界：B3 仍负责校验和工具执行，B4 只分析失败并给出下一步决策。

网页模式在此基础上增加会话管理、历史记录、前端展示和证据链接：

```text
web/index.html + web/app.js
  -> code/agent_web.py HTTP API
  -> code/b1_agent_runtime.py
  -> outputs/web_chat/sessions/chat_*/turns/turn_*/
```

训练链路分为两条：

- 通用工具 post-training：生成工具任务、teacher rollouts、reward 验证、SFT 和 preference 数据。
- 搜索证据 post-training：生成网络搜索任务、配额保护、搜索轨迹、引用/grounding reward、SFT 和 DPO 数据。

## 3. 目录结构

主要目录如下：

```text
code/                 核心 Python 代码
skills/               B2 Skill 实现
configs/              模型、工具、记忆配置
prompts/              系统提示词
web/                  纯静态前端页面
scripts/              一键启动、验收、清理脚本
data/                 示例输入、文档、表格、工具测试数据
memory/               运行时记忆和长期记忆
outputs/              运行产物、训练数据、adapter 和报告
docs/archive/         历史说明、审计报告和专项技术报告
models/               本地模型或模型占位文件
```

其中 `docs/archive/` 保留了旧版专项文档，例如 Web 聊天说明、长期记忆说明、post-training 实验、搜索 LoRA/DPO 训练报告、Codex 审计报告等。日常使用不需要逐个打开这些文档，但它们是技术细节和验收证据的重要来源。

## 4. B1：Agent Runtime

核心文件是 `code/b1_agent_runtime.py`。

主要职责：

- 校验 runtime input。
- 加载系统提示词、历史消息和记忆上下文。
- 调用 B4 生成 AIMessage。
- 如果 AIMessage 包含 `tool_calls`，调用 B3 执行工具。
- 将 ToolMessage 追加回消息列表，继续下一轮 LLM 调用。
- 在没有工具调用时得到最终回答。
- 保存完整产物：`messages.json`、`tool_messages.json`、`trace.json`、`final_answer.md`、checkpoint 和日志。
- 支持 fixture 模式、integrated 模式、批量任务和断点恢复。
- 支持 bounded reflection retry：当解析失败、工具失败或提前回答时，可在预算内触发 B4 reflection 修复。

运行时关键文件：

- `runtime_input.json`：包含 `conversation_id`、`user_input`、`system_prompt_path`、`toolset`、`max_turns`、记忆相关设置。
- `trace.json`：记录每轮 AIMessage、工具调用、ToolMessage、状态、错误和最终结果路径。
- `checkpoint.json`：记录可恢复状态，尤其是 B4 生成后、B3 执行前的边界。

B1 的重要设计点是“工具调用前后都保存状态”。如果进程在模型生成后、工具执行前中断，可以从 checkpoint 继续，不会重复追加用户消息。

新增 reflection 相关 runtime input 字段：

```json
{
  "reflection_enabled": true,
  "max_reflection_retries": 1
}
```

B1 会检测主要失败并形成 `failure_event`：

- `PARSE_ERROR`：LLM 输出无法解析为有效 AIMessage。
- `TOOL_SCHEMA_ERROR`：未知工具、schema 参数错误等。
- `TOOL_EXEC_ERROR`：工具执行失败，例如文件不存在。
- `PREMATURE_ANSWER`：用户明确要求读文件、搜索或分析，但模型没有调用工具就直接回答。

触发反思后，`trace.json` 会记录 `reflection_enabled`、`max_reflection_retries`、`reflection_count` 和 `reflections`。reflection 消息只临时注入下一次 B4 调用，不会写入持久对话，也不会进入 B5 长期记忆。

## 5. B2：Skills

Skill 文件位于 `skills/`。当前高级工具集 `advanced_tools` 一共暴露 9 个 Skill：

| Skill | 文件 | 功能 |
|---|---|---|
| `calculator` | `skills/calculator.py` | 安全算术表达式计算，基于 AST 白名单。 |
| `file_reader` | `skills/file_reader.py` | 从 `data/` 目录读取 UTF-8 txt/md 文件。 |
| `local_file_search` | `skills/local_file_search.py` | 在本地文档中做 TF-IDF 风格检索。 |
| `table_analyzer` | `skills/table_analyzer.py` | 分析 CSV/TSV，输出行列、预览和数值统计。 |
| `format_converter` | `skills/format_converter.py` | 转 Markdown 列表或 JSON，并写入输出文件。 |
| `read_and_convert` | `skills/composite_skills.py` | 复合工具：读取文件后转换格式。 |
| `analyze_and_convert` | `skills/composite_skills.py` | 复合工具：分析表格后转换报告格式。 |
| `code_executor` | `skills/code_executor.py` | 受限 Python 沙箱执行，限制导入、函数、属性、内存、时间和输出。 |
| `network_search` | `skills/network_search.py` | 联网搜索，支持 mock、DuckDuckGo、Baidu HTML、Google CSE、Serper、SerpApi。 |

Skill 设计强调安全边界：

- 文件类工具通过 `data_root` 限制路径，防止越界访问。
- 表格和文件读取有大小限制。
- 代码执行器禁止危险 import、危险函数、私有/dunder 属性，并设置资源限制。
- 网络搜索有 provider 白名单、超时、top_k 上限、本地缓存和环境变量控制。

## 6. B3：工具层

核心文件是 `code/b3_tool_layer.py`。

B3 将 `configs/tools.yaml` 中的工具定义转换成 OpenAI 风格 schema：

```json
{
  "type": "function",
  "function": {
    "name": "calculator",
    "description": "...",
    "parameters": { "...": "..." }
  }
}
```

执行工具时，B3 会做以下工作：

- 校验工具是否属于当前 toolset。
- 标准化 tool call。
- 删除可选参数中的 `null`。
- 按 schema 校验 required、类型、枚举、长度、数值范围、数组限制等。
- 动态 import Skill 模块并调用函数。
- 自动传入 `data_root` 和 `output_dir`。
- 对配置了 retry 的工具进行重试。
- 生成结构化 SkillResult。
- 包装成 ToolMessage。
- 写入 `tool_messages.json`、`tool_call_log.jsonl` 和 `b3_idempotency.json`。

ToolMessage 的 `content` 是一个 JSON 字符串，内部包含：

- `skill_name`
- `status`
- `args`
- `output`
- `error`
- `latency_ms`
- `attempt_count`

这让最终回答和内部证据都能追溯到真实工具输出。

## 7. B4：本地 LLM 适配层

核心文件是 `code/b4_local_agent_llm.py`。

B4 支持三种模式：

- `mock`：不加载模型，用规则生成 AIMessage，用于测试和无 GPU 场景。
- `prompt_json`：将工具 schema 注入 prompt，要求模型输出固定 JSON。
- `native_tools`：使用 tokenizer 原生 chat template 的 tools 参数，并解析原生工具调用标记。

B4 输出统一为项目 AIMessage：

```json
{
  "role": "assistant",
  "content": "...",
  "tool_calls": [
    {
      "id": "call_001",
      "name": "network_search",
      "args": { "query": "...", "top_k": 3 }
    }
  ]
}
```

重要能力：

- 读取 `configs/model*.yaml` 加载本地 transformers 模型。
- 支持 `lora_adapter_path`，通过 PEFT 加载 LoRA/DPO adapter。
- 支持 `torch_dtype`、`device_map`、`max_memory`。
- 对模型输出做 JSON 解析、尾部 markdown/backtick 容错、tool_calls 片段修复。
- 如果工具调用和最终回答同时出现，会清空 speculative answer，强制先执行工具。
- 对网络搜索有可选 deterministic route，用于稳定验收或模型退化兜底。
- 对相对时间问题注入当前日期，并修复网络查询中年份丢失的问题。
- 支持 reflection 模块：对失败事件生成结构化根因、修复策略和下一步动作，并可强制执行修复动作。

B4 reflection 的核心函数包括：

- `build_reflection_prompt()`：把消息、工具 schema、失败 AIMessage 和 failure_event 组织成反思输入。
- `reflect_on_failure()`：调用本地模型或 mock fallback 生成结构化 reflection。
- `inject_reflection_message()`：把 reflection 作为临时系统提示注入，不修改原始 messages。
- `generate_with_reflection()`：先反思，再生成 repaired AIMessage，并在必要时用 reflection 的 `next_action` 强制约束下一步。

reflection 输出 schema 位于 `prompts/reflection_prompt.txt`，核心字段如下：

```json
{
  "failure_type": "...",
  "root_cause": "...",
  "repair_strategy": "...",
  "next_action": {
    "type": "call_tool | final_answer | ask_user | stop",
    "preferred_tool": null,
    "required_args_hint": {},
    "avoid_repeating": []
  },
  "constraints": []
}
```

相关专项文档是 `docs/B4_REFLECTION.md`，回归测试是 `tests/test_reflection.py`。

当前配置中：

- `configs/model.yaml`：Qwen3.5-4B 基座。
- `configs/model_lora.yaml`：Qwen3.5-4B + Search SFT LoRA。
- `configs/model_dpo.yaml`：Qwen3.5-4B + Search DPO LoRA。
- `configs/model_qwen3_1_7b*.yaml`：Qwen3-1.7B 相关配置。

注意：当前工作环境中，`PROJECT_USAGE.md` 里的 `/data/shixun/...` 路径不一定存在；正式服务器上应按该文档路径运行。当前仓库内还存在 `models/tiny-gpt2` 和 `models/Qwen3.5-4B.tar.gz`。

## 8. B5：记忆系统

核心文件：

- `code/b5_memory.py`
- `code/b5_20236493_adapter.py`

记忆目录：

```text
memory/
  conversations/
  long_term/
  memory_index.json
```

主要能力：

- 显式选择记忆 ID。
- 加载全局记忆。
- 根据当前 query 自动召回相关记忆。
- 对召回内容做长度预算控制和相关片段裁剪。
- 对长期记忆做跨会话 compact 保存。
- 更新 `memory_index.json`，记录 memory_id、类型、摘要、关键词、路径、会话 ID、时间等元数据。

自动召回是轻量实现：使用中英文 token/字符切分、词项匹配、关键词和 recency 权重进行排序，而不是依赖外部 embedding 服务。配置在 `configs/memory.yaml`：

- `max_memory_chars: 6000`
- `auto_recall.top_k: 4`
- `auto_recall.min_score: 0.08`
- `long_term.max_turns: 30`
- `long_term.summary_max_chars: 1200`

网页每轮成功回答后会把用户输入、最终回答、工具名称追加到长期记忆中，新的会话可以自动召回旧会话内容。

## 9. Web 可视化界面

后端文件：`code/agent_web.py`。

前端文件：

- `web/index.html`
- `web/app.js`
- `web/styles.css`

启动脚本：

```bash
bash scripts/run_agent_web.sh 0 7860
```

后端提供的主要 API：

- `GET /api/config`：返回模型、adapter、provider、时区、工具数量等配置。
- `GET /api/skills`：返回全部 tool schema。
- `GET /api/sessions`：列出历史会话。
- `POST /api/sessions`：新建会话。
- `GET /api/sessions/{id}`：读取会话。
- `POST /api/sessions/{id}/messages`：发送消息并运行 Agent。
- `GET /artifacts/{session_id}/...`：打开内部证据文件。

网页功能：

- 左侧历史会话。
- 新建会话。
- 聊天主界面。
- “查看全部 Skills”弹窗。
- 模型卡片和运行状态。
- 每轮回答下方显示调用过的工具。
- “查看 Agent 内部证据”链接到轨迹、消息、工具结果、记忆召回和 trace。
- 如果发生 reflection 修复，前端会显示“失败反思与修复”面板，包括失败类型、错误信息、根因、修复策略、下一步动作和是否被强制执行。

网页输出保存在：

```text
outputs/web_chat/
  system/tools_schema.json
  sessions/chat_*/
    session.json
    turns/turn_*/
      runtime_input.json
      runtime_system_prompt.txt
      messages.json
      tool_messages.json
      selected_memory.json
      trace.json
      final_answer.md
      agent_trace.html
      llm_calls/
```

reflection 相关产物也保存在 `llm_calls/` 下，例如：

```text
raw_reflection_output.txt
reflection.json
raw_model_output.json
ai_message.json
```

## 10. Prompt 设计

主要提示词位于 `prompts/`：

- `acceptance_unified_agent.txt`：验收和 Web 默认提示词，强调工具选择、搜索证据、日期处理和不能编造工具输出。
- `local_tool_agent.txt`：本地工具 Agent 的基础提示词。
- `search_evidence_agent.txt`：搜索证据 Agent，强调联网搜索、引用和证据边界。
- `strict_summary_agent.txt`：简洁中文要点模板。
- `reflection_prompt.txt`：B4 reflection 专用提示词，只分析失败原因并输出短 JSON，不回答用户、不调用工具、不编造工具结果。

Web 后端会在每轮运行时额外注入当前日期和时区：

```text
Runtime temporal context (authoritative):
- Current date: ...
- Current time zone: Asia/Shanghai
- Resolve relative terms such as today, current, this year, 今天, 当前, and 今年 from this date.
```

这对“今天”“最新”“今年”等问题尤其重要。

## 11. Post-Training 与微调

项目包含两类 post-training 实验。

### 11.1 通用工具 post-training

入口：`code/run_post_training_lab.py`

相关模块：

- `code/post_training/tool_data_factory.py`
- `code/post_training/rollout_runner.py`
- `code/post_training/reward_verifier.py`
- `code/post_training/sft_exporter.py`

流程：

```text
生成工具任务
  -> deterministic teacher rollout
  -> reward verifier 打分
  -> 导出 SFT 数据和 preference pairs
  -> 写 Markdown/HTML 报告
```

当前已有产物：

```text
outputs/post_training_lab_full/
  post_training_summary.json
  post_training_report.md
  post_training_report.html
  sft/tool_sft_project_messages.jsonl
  sft/tool_sft_openai_messages.jsonl
  sft/tool_preference_pairs.jsonl
```

当前 `post_training_lab_full` 摘要：

- 状态：`success`
- 任务数：10
- 轨迹数：20
- 通过数：10
- SFT selected：10
- rejected：10

### 11.2 搜索证据 post-training

入口：`code/run_search_post_training_lab.py`

相关模块：

- `code/post_training/search_data_factory.py`
- `code/post_training/search_rollout_runner.py`
- `code/post_training/search_reward_verifier.py`
- `code/post_training/search_sft_exporter.py`

流程：

```text
生成搜索任务
  -> 估算真实网络调用数量
  -> 配额保护
  -> 执行 network_search / local_file_search / no-search 轨迹
  -> 检查引用、grounding、provider、top_k、cache policy
  -> 导出 SFT train/eval 和 preference pairs
```

当前已有 mock 产物：

```text
outputs/search_post_training_lab_full_mock/
  search_post_training_summary.json
  search_post_training_report.md
  search_post_training_report.html
  network_usage_plan.json
  sft/search_sft_project_messages.jsonl
  sft/search_sft_openai_messages.jsonl
  sft/search_sft_openai_train.jsonl
  sft/search_sft_openai_eval.jsonl
  sft/search_preference_pairs.jsonl
```

当前 `search_post_training_lab_full_mock` 摘要：

- 状态：`success`
- provider：`mock`
- 任务数：156
- 轨迹数：156
- 通过数：156
- 平均 reward：1.0
- 导出 OpenAI 格式记录：612
- train/eval：551 / 61
- 真实网络调用：0

### 11.3 SFT 和 DPO 训练入口

SFT 入口：

```bash
python code/train_tool_lora.py --dataset ... --model_path ... --outdir ... --run
```

DPO 入口：

```bash
python code/train_search_dpo.py --dataset ... --model_path ... --initial_adapter_path ... --outdir ... --run
```

两者默认会先校验数据集并写 training plan；只有加 `--run` 才真正训练。

已有 adapter 产物包括：

```text
outputs/qwen3_1_7b_search_dpo_lora/
outputs/tiny_search_dpo_lora/
outputs/search_tool_dpo_mock_lora/
```

正式文档中还提到应保护以下目录：

```text
outputs/search_post_training_lab_serpapi_150/
outputs/search_tool_lora_serpapi_150_lora/
outputs/search_tool_dpo_serpapi_150_lora/
outputs/network_search_cache/
outputs/paper_reproduction_evidence/
```

这些目录在正式验收服务器上应包含 SerpApi 真实搜索数据、SFT/偏好数据、LoRA/DPO adapter、搜索缓存和论文方法复现证据。当前工作区是否存在这些目录取决于同步状态。

新增 `MODEL_ARTIFACTS.md` 明确说明：仓库只保存核心源码、配置、样例、文档和测试，不提交基础模型、LoRA/DPO 权重、运行输出、长期记忆或真实 API Key。正式服务器依赖的外部产物包括：

```text
基础模型：/data/shixun/models/qwen/Qwen3.5-4B
Search LoRA：outputs/search_tool_lora_serpapi_150_lora/adapter_model.safetensors
Search DPO：outputs/search_tool_dpo_serpapi_150_lora/adapter_model.safetensors
```

`MODEL_ARTIFACTS.md` 还记录了 Search LoRA 和 Search DPO adapter 的 SHA-256，用于验收时核对权重一致性。联网搜索环境变量模板位于 `.agent_search_env.example`，真实密钥只能放在未跟踪的 `.agent_search_env` 中。

## 12. 启动与验收

最常用网页启动：

```bash
cd /data/shixun/zhz/agent
bash scripts/run_agent_web.sh 0 7860
```

脚本做了这些事：

- 读取 `.agent_search_env`。
- 设置 `CUDA_VISIBLE_DEVICES`。
- 默认设置 `AGENT_NETWORK_SEARCH_PROVIDER=serpapi`。
- 检查 `SERPAPI_API_KEY`。
- 使用模型 Python 启动 `code/agent_web.py`。
- 默认加载 `configs/model_dpo.yaml`、`configs/tools.yaml`、`configs/memory.yaml`、`prompts/acceptance_unified_agent.txt`。

终端验收入口：

```bash
bash scripts/run_acceptance_demo.sh 0
```

它会：

- 检查 Python、模型配置和 DPO adapter 是否存在。
- 导出 Skill schema。
- 打印全部可用 Skills。
- 启动 `code/agent_chat.py` 进行最多 5 轮交互。
- 输出每轮证据文件路径。

新增 reflection deterministic demo：

```bash
python code/b1_agent_runtime.py \
  --input data/reflection_runtime_input.json \
  --tools_config configs/tools.yaml \
  --memory_config configs/memory.yaml \
  --model_config configs/model.yaml \
  --llm_mode mock \
  --outdir outputs/B4_llm/reflection_case
```

它会产生带 `failure_event` 和 `reflection` 的 `trace.json`，并在 `llm_calls/` 中保存反思与修复后的 AIMessage 产物。

推荐验收顺序：

1. 启动 Web。
2. 展示历史记录、模型卡片、长期记忆状态。
3. 展示 9 个 Skills。
4. 演示 calculator、file_reader、table_analyzer、network_search。
5. 演示一个复合 Skill。
6. 打开某轮内部证据。
7. 新建会话，展示跨会话长期记忆召回。

## 13. 清理脚本

演示输出清理：

```bash
bash scripts/cleanup_acceptance_demo.sh --dry-run
bash scripts/cleanup_acceptance_demo.sh
```

长期记忆清理：

```bash
bash scripts/cleanup_chat_memory.sh --dry-run
bash scripts/cleanup_chat_memory.sh
```

注意：

- 演示输出和长期记忆是两套数据。
- 删除 `outputs/web_chat` 会清空网页历史。
- 删除长期记忆会影响跨会话召回演示。
- 不要手工删除训练数据、adapter 和搜索缓存目录。

## 14. 当前工作区状态与注意事项

当前工作区相对正式文档有几个环境差异：

- 文档中的正式路径是 `/data/shixun/zhz/agent`，当前工作区是 `/home/codexgpu/Project/agent-zhz`。
- 文档中的 Qwen3.5-4B 路径 `/data/shixun/models/qwen/Qwen3.5-4B` 在当前环境未必存在。
- 当前仓库包含 `models/tiny-gpt2`，可用于轻量链路验证。
- 当前已创建 `.venv-agent`，并已安装训练依赖，包括 `torch-2.6.0+cu124`、`transformers`、`datasets`、`peft`、`trl`、`accelerate` 等。
- `/home/codexgpu/wheelhouse/py310-torch260-cu124` 中有本地 torch wheel，可避免在线下载大包。

当前代码层面值得注意的改动：

- `code/b4_local_agent_llm.py` 中 mock 路由增强了 calculator 表达式抽取。
- `network_search` 工具名已加入搜索意图关键词，便于“必须使用 network_search”这类验收句稳定路由。
- transformers 加载参数使用 `torch_dtype=dtype`。
- JSON 解析对模型输出尾部多余引号/反引号有一定容错。
- 已同步远端新增的 reflection 机制、`MODEL_ARTIFACTS.md`、`.agent_search_env.example`、`docs/B4_REFLECTION.md`、`prompts/reflection_prompt.txt`、`tests/test_reflection.py` 和 Web reflection 展示。

## 15. 项目亮点

项目比较完整的地方包括：

- 有清晰的 B1-B5 分层，模块边界明确。
- Tool schema 和工具执行不是手写死流程，而是从 `configs/tools.yaml` 动态生成和校验。
- 每轮运行都有完整内部证据，便于验收和调试。
- Skill 覆盖基础工具、复合工具、受限代码执行和真实联网搜索。
- B3 有结构化错误码、重试、幂等缓存和日志。
- B4 同时支持 prompt JSON 和 native tools，可比较不同工具调用方式。
- B5 有跨会话长期记忆，网页历史和长期记忆分离。
- Post-training 部分有完整的任务生成、teacher rollout、reward verifier、SFT 导出、preference pairs 和训练入口。
- Web UI 是实际可用的对话工作台，不只是静态展示页。
- Reflection 自修复链路让 Agent 能在有限次数内从解析失败、工具错误或提前回答中恢复，并且把修复过程暴露给前端和 trace。

## 16. 风险与边界

需要明确说明的边界：

- 当前记忆召回是轻量关键词/词项排序，不是生产级向量数据库。
- `mock` provider 和 `models/tiny-gpt2` 只能验证工程链路，不能代表最终 Qwen3.5-4B + Search DPO 效果。
- 搜索结果如果来自 cache，说明工具仍然运行了，但没有消耗新的 SerpApi 配额。
- 真实联网搜索依赖 `.agent_search_env` 中的 API Key。
- Qwen3.5-4B + DPO 在 12GB GPU 上可能显存紧张，需要正式服务器环境和合适 device_map/量化/显存配置。
- 训练报告中提到的 Kimi K2 对应关系是课程规模复现，不是完整 K2 原规模复现。
- Reflection 是 bounded self-correction，不是无限自我迭代；默认只重试 1 次，主要用于提高稳定性和可解释性。
- Reflection 消息刻意不进入持久对话和长期记忆，避免把失败分析污染用户会话历史。

## 17. 一句话总结

这是一个围绕本地 Qwen Agent 构建的完整课程级 Agent 系统：它把工具调用、工具执行、证据追踪、网页交互、长期记忆和搜索增强 post-training 串成一条可运行、可验收、可扩展的工程链路。
