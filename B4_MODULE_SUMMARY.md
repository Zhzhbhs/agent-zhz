# B4 模块总结：本地 LLM 决策与失败修正

本文档根据 `B4_summary_writing_guide.md`、当前项目代码、配置、prompt、测试和已有输出产物整理，只总结当前仓库中已经实现或有文件支撑的 B4 内容。本文档是新的 B4 专项总结，不修改 `PROJECT_SUMMARY.md`、`B4_FUNCTIONS.md` 等已有总结。

## 1. B4 模块定位

B4 是整个 Agent 系统中的本地 LLM 决策模块。它接收 B1 Runtime 维护的 `messages`，以及 B3 Tool Layer 导出的 `tools_schema`，调用本地部署的大语言模型或 mock 规则生成器，输出标准 AIMessage。这个 AIMessage 要么是最终自然语言回答，要么包含 `tool_calls`，指示 B1 将工具调用交给 B3/B2 执行。

B4 的模块边界比较清晰：

- B4 负责“决策”：判断是否需要工具、选择工具、生成工具参数、读取 ToolMessage 后生成最终回答。
- B3/B2 负责“执行”：校验工具调用、运行 Skill、返回 ToolMessage。
- B1 负责“循环”：维护 messages、追加用户消息和工具结果、保存 trace、处理中断恢复和 reflection retry。
- B5 负责“记忆”：读取、召回、注入和保存记忆内容。

核心代码文件是 `code/b4_local_agent_llm.py`。B1 通过 `code/b1_agent_runtime.py` 中的 `generate_ai_message()` 和 `generate_with_reflection()` 代理调用 B4。模型配置来自 `configs/model.yaml`、`configs/model_dpo.yaml` 等文件。

## 2. 基础 LLM 决策能力

### 2.1 模型配置与本地推理

B4 支持从 YAML 模型配置读取本地模型路径、tokenizer 路径、LoRA adapter、dtype、device_map 和生成参数。相关配置示例见 `configs/model.yaml`：

```yaml
model:
  backend: transformers
  model_name_or_path: /data/shixun/models/qwen/Qwen3.5-4B
  tokenizer_name_or_path: /data/shixun/models/qwen/Qwen3.5-4B
  local_files_only: true
  trust_remote_code: true
  torch_dtype: bfloat16
  device_map: auto

generation:
  max_new_tokens: 1024
  do_sample: false
```

真实模型加载与推理主要由 `_load_model_bundle()`、`_prompt_json_generate()` 和 `_native_tools_generate()` 完成。`_load_model_bundle()` 使用 transformers 加载本地模型，并支持通过 PEFT 加载 `lora_adapter_path`。模型和 tokenizer 会缓存到 `_MODEL_CACHE` 中，避免同一进程反复加载。

B4 不依赖外部 API；只要本地模型和依赖可用，就能在本地完成 Agent 决策。已有输出样例 `outputs/qwen3_generate_smoke/raw_model_output.json` 展示了 B4 在 `prompt_json` 模式下保存模型原始输出、解析结果、token usage 和模型路径等信息。

### 2.2 messages 输入处理

B4 的输入不是单独的用户问题，而是由 B1 维护的完整 `messages`。这些消息可能包含：

- SystemMessage：系统提示词、工具约束、记忆上下文、运行日期等。
- UserMessage：当前用户请求。
- AIMessage：模型上一轮决策。
- ToolMessage：B3/B2 执行工具后返回的结果。

`generate_ai_message()` 会先调用 `validate_messages()` 对输入消息做格式校验，然后根据当前模式生成下一条 AIMessage。B4 不负责维护完整对话循环；它只基于当前 messages 做“一步决策”。

### 2.3 tools_schema 注入与工具选择

B4 使用 B3 生成的 `tools_schema` 作为工具可用性的约束。`tools_schema` 描述了工具名、功能、参数、必填字段和 JSON 类型。B4 在 `prompt_json` 模式中通过 `_build_prompt_messages()` 将完整工具 schema 注入 system prompt，并要求模型只能输出以下两种结构之一：

```json
{"content":"final answer text","tool_calls":[]}
```

或：

```json
{"content":"","tool_calls":[{"id":"call_001","name":"file_reader","args":{"path":"docs/agent_intro.txt","max_chars":2000}}]}
```

这个设计将“工具定义”和“工具决策”解耦：B3 负责描述工具和校验参数，B4 负责根据 schema 做决策，但不直接执行工具。

### 2.4 标准 AIMessage 输出

B4 的关键产物是标准 AIMessage。项目内部 AIMessage 至少包含：

```json
{
  "role": "assistant",
  "content": "",
  "tool_calls": [
    {
      "id": "call_001",
      "name": "file_reader",
      "args": {
        "path": "docs/agent_intro.txt",
        "max_chars": 2000
      }
    }
  ]
}
```

如果不需要工具，`content` 是最终回答，`tool_calls` 为空。如果需要工具，`content` 通常为空，`tool_calls` 包含工具名和参数。B1 只需要检查 `tool_calls` 是否为空，就能决定是结束本轮回答，还是进入 B3/B2 工具执行流程。

B4 对模型输出有标准化解析流程：`_parse_model_output()` 尝试读取 JSON，容忍少量 markdown fence、尾部反引号或局部 tool_calls 片段；`_candidate_to_message()` 再将解析结果校验为 AIMessage。如果模型同时输出工具调用和猜测答案，B4 会清空 speculative answer，强制先执行工具。

### 2.5 运行记录与可追踪性

当 B1 传入 `artifact_dir` 时，B4 会保存：

- `raw_model_output.json`：模型原始输出、解析候选、状态、错误、route、usage、模型路径和 adapter 路径。
- `ai_message.json`：标准化后的 AIMessage。
- `llm_run_log.jsonl`：每次 B4 调用的简要日志。

这些产物让调试过程可以区分问题来源：是模型原始输出不符合格式、B4 解析失败、工具 schema 不匹配，还是 B3/B2 工具执行失败。

## 3. 工具调用与 Agent Loop 协作

### 3.1 no-tool 场景

当用户问题不需要外部工具时，B4 会输出 `content` 非空、`tool_calls` 为空的 AIMessage。B1 收到后直接把 `content` 写入 `final_answer.md`，并结束当前用户轮次。

### 3.2 tool-call 场景

当 B4 判断当前问题需要读取文件、计算、搜索或分析表格时，它不会直接编造答案，而是输出带 `tool_calls` 的 AIMessage。例如用户要求读取 `docs/agent_intro.txt` 时，B4 应生成 `file_reader` 调用；用户要求计算表达式时，应生成 `calculator` 调用。

B1 接收到 `tool_calls` 后，会将它们交给 B3 的 `execute_tool_calls()`；B3 校验参数并调用 B2 Skill，最终把结果封装为 ToolMessage 再追加到 messages。

### 3.3 ToolMessage 后的二次决策

工具结果返回后，B1 会把 ToolMessage 追加到 messages，再次调用 B4。B4 此时可以看到真实工具结果，并基于 ToolMessage 生成最终回答，或者继续发起下一步工具调用。

在 `prompt_json` 模式中，`_build_prompt_messages()` 会额外提醒模型：如果最新 ToolMessage 已包含结果，应使用 schema A 输出最终回答，并将 `tool_calls` 设为 `[]`，不要重复调用已经完成的工具。

### 3.4 与 B1/B3/B2 的边界

B4 只表达工具调用意图，不执行工具；B3/B2 执行工具并返回结构化 ToolMessage；B1 负责循环、状态保存和重试。这个边界使 B4 的输出只要稳定符合 AIMessage 格式，就可以被不同运行模式复用。

## 4. 官方进阶能力

### 4.1 多 tool_calls

当前 AIMessage schema、`_candidate_to_message()` 和 B3 `execute_tool_calls()` 都支持 `tool_calls` 是列表，因此 B4 具备表达多个 tool call 的结构基础。B3 也可以按列表逐个执行工具。

不过当前验收 prompt 和 mock 路径主要强调“小而稳定”的单工具调用闭环，实际演示以单工具调用为主。可以总结为：当前版本支持多 tool_calls 的数据结构和执行接口，但主要验收路径仍是单工具闭环。

### 4.2 多 ToolMessage

B1 的 messages 可以包含多个 ToolMessage，B4 会基于完整 messages 继续生成下一步 AIMessage。B3 每轮也返回 ToolMessage 列表。因此接口层支持单轮或多轮积累多个工具结果。

当前项目更强调每次决策后的工具闭环和证据追踪，而不是复杂并行多工具规划。

### 4.3 Plan-and-Execute

当前版本没有实现独立的 Plan-and-Execute 输出结构，也没有发现 `plan`、`steps`、`planner` 等专门产物。B4 主要通过 tool call / ToolMessage / final answer 的循环完成任务。

因此本方向应写为后续扩展，而不是已完成能力。

### 4.4 多模型切换

当前 B4 每次调用根据传入的 `model_config` 加载对应模型。项目提供了多个模型配置，例如 `configs/model.yaml`、`configs/model_dpo.yaml`、`configs/model_qwen3_1_7b.yaml`、`configs/model_qwen3_1_7b_dpo.yaml`。

这说明项目支持“通过配置切换模型”，但当前 B4 内部没有实现根据任务类型自动选择不同模型的路由器。正式总结中应表述为：支持配置级模型切换，多模型自动调度是后续方向。

### 4.5 tools_schema 注入与 native tools 比较

B4 已实现两种工具调用绑定方式：

- `prompt_json`：将 tools_schema 和严格 JSON 输出要求注入 prompt，模型输出标准 JSON。
- `native_tools`：使用 tokenizer 的 `apply_chat_template(..., tools=tools_schema)`，并解析模型输出中的原生工具调用标记。

相关代码在 `_prompt_json_generate()`、`_native_tools_generate()` 和 `_parse_native_tools_output()` 中。项目还保留了 `code/evaluate_tool_calling.py` 和归档审计报告，用于比较不同工具绑定方式和模型的工具调用表现。

## 5. Reflection-Enhanced B4：失败反思与修正

### 5.1 解决的问题

本地 LLM 在工具调用场景中可能出现几类问题：输出格式不是合法 JSON、工具名不存在、参数不符合 schema、文件路径错误、工具执行失败，或者用户明确要求使用工具时模型过早直接回答。

Reflection-Enhanced B4 的目标是在这些失败发生后，不直接结束流程，而是把失败信息转化为结构化 `failure_event`，再由 B4 生成 `reflection` 指导下一轮修正决策。

相关文件：

- `code/b1_agent_runtime.py`：检测失败、维护 retry 预算、调用 B4 reflection。
- `code/b4_local_agent_llm.py`：生成 reflection、注入 reflection、重新生成 AIMessage。
- `prompts/reflection_prompt.txt`：reflection 模块提示词。
- `docs/B4_REFLECTION.md`：专项说明。
- `tests/test_reflection.py`：回归测试。

### 5.2 基本流程

当前实现流程如下：

```text
第一次 B4 决策
    -> AIMessage
    -> B3/B2 执行工具或 B1 检查格式/提前回答
    -> 失败事件 failure_event
    -> B4 生成 reflection
    -> 临时注入 reflection 到 messages
    -> B4 生成修正后的 AIMessage
    -> 回到正常 B1/B3/B2 循环
```

`reflection_enabled` 和 `max_reflection_retries` 由 runtime input 控制，默认启用，默认最多重试 1 次。示例输入位于 `data/reflection_runtime_input.json`。

### 5.3 failure_event

`failure_event` 是 B1 对失败的结构化描述。当前主要支持：

- `PARSE_ERROR`：B4 输出无法解析为标准 AIMessage。
- `TOOL_SCHEMA_ERROR`：工具名或参数 schema 错误。
- `TOOL_EXEC_ERROR`：工具执行失败，例如文件不存在。
- `PREMATURE_ANSWER`：用户请求需要工具，但模型没有调用工具就直接回答。

在 B1 中，`detect_tool_failure()` 负责从 ToolMessage 中识别工具失败；`detect_premature_answer()` 负责检测提前回答。B1 会把 `failure_event` 传给 B4 的 `generate_with_reflection()`。

### 5.4 reflection

reflection 不回答用户问题，只分析失败原因并提出下一步修正策略。输出结构由 `prompts/reflection_prompt.txt` 约束：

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

B4 中的 `reflect_on_failure()` 会读取该 prompt，构造包含 messages、tools_schema、last_ai_message 和 failure_event 的反思输入。如果是 mock 模式，或真实模型反思输出解析失败，则使用 `_fallback_reflection()` 生成规则版 reflection。

### 5.5 修正后的 AIMessage

B4 通过 `inject_reflection_message()` 把 reflection 临时注入 system message，然后再次调用 `generate_ai_message()`。注入是临时的，使用深拷贝，不修改原始 messages，也不会进入 B5 长期记忆。

如果模型在 reflection 后仍没有按要求调用工具，但 reflection 中的 `next_action` 指向了合法工具且必填参数完整，`generate_with_reflection()` 会用 `_decision_from_reflection()` 强制生成修复工具调用，并标记 `reflection_enforced=true`。

`tests/test_reflection.py` 中的 `test_mock_reflection_repairs_missing_file_with_search` 验证了一个典型场景：`file_reader` 读取缺失文件失败后，reflection 将下一步修正为 `local_file_search`。

### 5.6 输出与前端展示

reflection 相关信息会进入 B1 的 `trace.json`：

- `reflection_enabled`
- `max_reflection_retries`
- `reflection_count`
- `reflections`
- 每个 turn 中的 `failure_event`、`reflection`、`reflection_enforced`

B4 在 `llm_calls/` 下还可以保存：

- `raw_reflection_output.txt`
- `reflection.json`
- 修正后的 `raw_model_output.json`
- 修正后的 `ai_message.json`

Web 端 `code/agent_web.py` 和 `web/app.js` 已支持提取并展示 reflection 摘要，前端会显示“失败反思与修复”面板，包括失败类型、根因、修复策略、下一步动作和是否被强制执行。

## 6. Entity-Aware Retrieval Routing：当前状态

`B4_summary_writing_guide.md` 中提出了 Entity-Aware Retrieval Routing，即遇到陌生论文、模型、规则、产品或冷门概念时，在用户没有显式要求搜索的情况下主动触发小预算检索。

但根据当前仓库代码和产物检查，尚未发现以下实现文件或输出：

- `entity_route_plan.json`
- `retrieval_context.json`
- `need_retrieval`
- `route_plan`
- 专门的 entity router 函数
- B1 中围绕陌生实体检索的注入流程

当前已实现的搜索相关能力主要有两类：

1. 显式关键词/时效性关键词触发的确定性搜索路由：`_looks_like_network_search_request()` 和 `_route_network_search_request()`。
2. 当 `deterministic_network_routes=false` 时，由模型根据 prompt 和 tools_schema 自行决定是否输出 `network_search`。

因此，本项目当前不应将 Entity-Aware Retrieval Routing 写成已完成能力。更准确的总结是：B4 已具备显式网络搜索路由和模型自主工具选择能力，陌生实体主动检索路由是后续扩展方向。

## 7. 评测与日志

### 7.1 基础 B4 可观测指标

当前 B4 运行产物支持观察这些指标：

- 模型输出是否能解析为 JSON：可从 `raw_model_output.json.status` 和 `error` 判断。
- AIMessage 是否符合 schema：由 `validate_ai_message()` 和 `_candidate_to_message()` 保证。
- 工具名是否存在于 schema：B3 执行时会校验，错误进入 ToolMessage。
- 必填参数是否完整：B3 schema 校验负责。
- 工具调用是否成功：看 `tool_messages.json` 和 `tool_call_log.jsonl`。
- 最终回答是否成功：看 B1 的 `trace.json.status` 和 `final_answer.md`。

### 7.2 Reflection 指标

当前代码和测试支撑的 reflection 指标包括：

- reflection 是否能解析：`safe_json_loads()` 和 `_normalize_reflection()`。
- reflection 是否触发修复：`trace.json.reflection_count`。
- 修复是否被强制执行：`reflection_enforced`。
- 工具失败恢复是否成功：可通过修复后的 AIMessage 和后续 ToolMessage 判断。

`tests/test_reflection.py` 提供了 6 个聚焦测试，覆盖 fenced JSON 解析、工具 schema 失败检测、提前回答检测、前端 reflection 摘要、临时注入非破坏性，以及缺失文件后的搜索修复。

### 7.3 Entity Routing 指标

由于当前没有实现 Entity-Aware Retrieval Routing，也没有 `entity_route_plan.json` 或 `retrieval_context.json` 产物，因此 route precision、route recall、unnecessary_search_rate 等指标不属于当前已完成内容。

### 7.4 日志文件

与 B4 直接相关的日志和产物包括：

```text
raw_model_output.json
ai_message.json
llm_run_log.jsonl
raw_reflection_output.txt
reflection.json
trace.json
tool_messages.json
final_answer.md
```

这些文件共同提供从模型原始输出、标准 AIMessage、工具执行、失败检测、reflection 修复到最终回答的可追踪链路。

## 8. 总结亮点

B4 当前已经从简单的“本地模型调用脚本”扩展为 Agent 系统中的决策中枢：

- 它能读取本地模型配置，加载 transformers 模型和 LoRA/DPO adapter。
- 它能接收 B1 维护的完整 messages，并基于 B3 tools_schema 生成标准 AIMessage。
- 它能在 no-tool、tool-call 和 ToolMessage 后二次决策三类场景中参与 Agent Loop。
- 它同时支持 `prompt_json` 和 `native_tools` 两种工具绑定方式。
- 它保存 raw output、AIMessage、usage 和日志，便于验收和调试。
- 它通过 Reflection-Enhanced B4 支持失败后的结构化反思和有限次数修正。

同时，项目也清楚保留了边界：Plan-and-Execute、多模型自动路由、陌生实体主动检索路由尚未作为当前实现完成，适合作为后续增强方向。
