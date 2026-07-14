# B4 总结撰写指南：按方向整理已实现内容

> 用途：把本文件交给本地代码智能体，让它在阅读当前项目代码与输出文件后，按照统一结构撰写 B4 模块总结。  
> 注意：本文件不是实现任务清单，而是**总结写作结构**。不要要求代码智能体继续实现功能；它的任务是基于已经实现的代码、配置、prompt、输出日志，整理 B4 的工作内容与亮点。

---

## 0. 总结原则

撰写 B4 总结时遵守以下原则：

1. **只总结项目中已经实现或已经有文件支撑的内容**。  
   不要把讨论过但未实现的功能写成已完成。

2. **每个结论尽量绑定代码文件、配置文件、prompt 文件或输出文件**。  
   例如：`b4_local_agent_llm.py`、`model.yaml`、`ai_message.json`、`reflection.json`、`entity_route_plan.json` 等。

3. **区分“基础功能”和“进阶拓展”**。  
   基础功能说明 B4 能作为 Agent LLM 决策模块正常运行；进阶拓展说明 B4 在决策稳定性、主动检索、失败修正等方面做了增强。

4. **不要写成纯代码说明**。  
   总结应回答：这个方向解决了什么问题、B4 做了什么、和 B1/B3/B2 如何配合、最终产出了什么。

5. **不要过度宣传**。  
   如果某个方向只是完成了 MVP、demo、接口或局部实验，要明确写成“实现了初步版本 / 支持演示 / 具备接口”。

---

## 1. B4 模块定位总结

这一节用于总起，说明 B4 在整个 Agent 系统中的角色。

建议写法：

```text
B4 是 Agent 系统中的本地 LLM 决策模块。它接收 B1 Runtime 构造的 messages 和 B3 Tool Layer 生成的 tools_schema，调用本地部署的大语言模型，生成标准 AIMessage。AIMessage 可以是最终自然语言回答，也可以包含 tool_calls，用于指示 B1 将工具调用交给 B3/B2 执行。
```

需要强调模块边界：

```text
B4 负责“决策”，不直接执行工具；
B3/B2 负责“执行工具”；
B1 负责“维护循环、追加消息、保存运行过程”；
B5 负责“记忆读取与保存”。
```

可检查的文件：

```text
agent/code/b4_local_agent_llm.py
agent/configs/model.yaml
agent/data/messages/*.json
agent/outputs/B4*/
```

---

## 2. 方向一：基础 LLM 决策能力

这一节总结 B4 的基础任务完成情况。

### 2.1 模型配置与本地推理

总结要点：

```text
- B4 支持读取 model.yaml；
- 根据配置加载本地模型；
- 使用本地 LLM 完成一次推理；
- 支持通过命令行或被 B1 调用的方式接收输入。
```

可以写成：

```text
在基础功能上，B4 首先完成了本地模型调用链路。模块通过 model.yaml 读取模型路径和生成参数，并在运行时加载本地 LLM。这样 B4 不依赖外部 API，可以在本地环境中完成 Agent 决策生成。
```

需要代码智能体确认：

```text
- model.yaml 中的模型路径；
- b4_local_agent_llm.py 中加载模型和生成文本的函数；
- 输出目录中是否保存 raw_model_output。
```

### 2.2 messages 输入处理

总结要点：

```text
- B4 接收 B1 构造的 messages；
- messages 中可能包含 SystemMessage、HumanMessage、AIMessage、ToolMessage；
- B4 基于当前 messages 生成下一条 AIMessage；
- B4 不负责维护完整对话循环。
```

建议写法：

```text
B4 的输入不是单独的用户问题，而是由 B1 维护的完整 messages。这样 B4 可以看到系统提示词、用户输入、历史 AIMessage 以及工具返回的 ToolMessage，从而在工具调用前后做出不同决策。
```

### 2.3 tools_schema 注入与工具选择

总结要点：

```text
- B4 接收 B3 生成的 tools_schema；
- tools_schema 描述工具名、功能、参数和必填字段；
- B4 根据 tools_schema 决定是否调用工具以及调用哪个工具；
- B4 不直接执行工具。
```

建议写法：

```text
B4 使用 B3 提供的 tools_schema 作为工具可用性的约束。模型只能从 schema 中选择工具，并需要生成符合参数要求的 tool_calls。该设计将“工具说明生成”和“工具调用决策”解耦，使 B4 专注于 LLM 决策。
```

### 2.4 标准 AIMessage 输出

总结要点：

```text
- B4 将模型原始输出解析为标准 AIMessage；
- AIMessage 至少包含 role、content、tool_calls；
- 如果不需要工具，content 为最终回答，tool_calls 为空；
- 如果需要工具，content 可为空，tool_calls 包含工具名和参数。
```

建议写法：

```text
B4 的关键输出是标准 AIMessage。通过统一的 AIMessage 格式，B1 可以稳定判断下一步是输出最终答案，还是进入工具调用回路。
```

可展示格式：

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

### 2.5 运行记录与可追踪性

总结要点：

```text
- 保存 raw_model_output；
- 保存解析后的 ai_message；
- 便于比较模型原始输出和标准化输出；
- 便于调试工具调用错误。
```

建议写法：

```text
为了便于调试和验收，B4 保存了模型原始输出和解析后的 AIMessage。这样可以检查问题究竟来自模型生成、JSON 解析，还是工具调用链路。
```

---

## 3. 方向二：工具调用决策与 Agent Loop 协作

这一节说明 B4 如何和 B1/B3/B2 配合形成工具调用闭环。

### 3.1 no-tool 场景

说明：

```text
当用户问题不需要外部工具时，B4 直接生成最终回答。
```

总结可写：

```text
对于普通问答类任务，B4 会输出 content 非空、tool_calls 为空的 AIMessage。B1 接收到该结果后可以直接将 content 作为 final_answer。
```

### 3.2 tool-call 场景

说明：

```text
当用户问题需要读取文件、计算、搜索或分析表格时，B4 生成 tool_calls。
```

总结可写：

```text
当 B4 判断当前问题需要外部信息或工具计算时，它不会直接编造答案，而是生成包含 tool_calls 的 AIMessage。B1 识别 tool_calls 后，将调用请求交给 B3，再由 B3 调用 B2 中的具体 Skill。
```

### 3.3 ToolMessage 后的二次决策

说明：

```text
工具结果返回后，B1 把 ToolMessage 追加到 messages，再次调用 B4。
```

总结可写：

```text
B4 不只负责第一次工具选择，也负责读取 ToolMessage 后的后续决策。当工具返回结果后，B4 可以基于新的 messages 生成最终回答，或者继续发起下一步工具调用。
```

### 3.4 与 B1/B3 的边界

建议写法：

```text
该设计保持了模块边界清晰：B4 只生成工具调用意图，B3/B2 执行工具，B1 维护循环状态和消息追加。因此 B4 的输出只需要稳定符合 AIMessage 格式，就可以被其他模块复用。
```

---

## 4. 方向三：官方进阶能力

本节只总结已经实现的官方进阶内容。如果没有实现，不要写成已完成，可以写为“预留接口”或“不作为当前实现重点”。

可选方向包括：

```text
- 单轮多个 tool_calls；
- 单轮接收多个 ToolMessage；
- Plan-and-Execute；
- 多模型切换；
- prompt 注入 tools_schema 与模型内置 tool calling 的比较。
```

### 4.1 多 tool_calls

如果已实现，写：

```text
B4 支持在一个 AIMessage 中生成多个 tool_calls，使多个相互独立的工具请求可以在同一轮决策中表达。这为后续 B1/B3 并行或批量执行工具提供了基础。
```

如果未实现，写：

```text
当前版本以单工具调用闭环为主，多 tool_calls 作为后续扩展方向保留。
```

### 4.2 Plan-and-Execute

如果已实现，写：

```text
B4 在复杂任务中支持先生成计划，再根据计划选择工具或生成回答。相比一步式 tool_call，Plan-and-Execute 更适合多步骤任务。
```

如果只是 prompt 或接口层支持，写：

```text
当前版本已在 prompt / 输出结构中预留 Plan-and-Execute 的接口，但主要演示仍以工具调用闭环为主。
```

### 4.3 多模型切换

如果已实现，写：

```text
B4 可以根据任务类型选择不同本地模型，例如默认回答模型、规划模型或工具调用模型。
```

如果未实现，写：

```text
当前版本使用单一本地模型完成 B4 决策，多模型切换作为后续扩展方向。
```

---

## 5. 方向四：Reflection-Enhanced B4，失败反思与修正

这一节总结“根据失败结果生成反思并改进下一轮决策”的进阶亮点。

### 5.1 解决的问题

建议写法：

```text
本地 LLM 在工具调用场景中可能出现工具名错误、参数缺失、文件路径错误、输出格式不合法或过早回答等问题。Reflection-Enhanced B4 的目标是在失败发生后，不直接结束流程，而是把失败信息转化为结构化 reflection，指导下一轮 B4 决策。
```

### 5.2 基本流程

```text
第一次 B4 决策
    ↓
AIMessage
    ↓
B3/B2 执行工具或 B1 检查格式
    ↓
失败事件 failure_event
    ↓
B4 生成 reflection
    ↓
将 reflection 注入下一轮 messages
    ↓
B4 生成修正后的 AIMessage
```

### 5.3 failure_event

总结要点：

```text
failure_event 用结构化方式描述失败原因，例如 TOOL_EXEC_ERROR、TOOL_SCHEMA_ERROR、PARSE_ERROR、PREMATURE_ANSWER。
```

可展示：

```json
{
  "failed": true,
  "failure_type": "TOOL_EXEC_ERROR",
  "message": "file_reader failed because the file does not exist.",
  "evidence": {
    "tool_name": "file_reader",
    "args": {
      "path": "docs/intro.txt"
    },
    "tool_error": {
      "error_type": "FILE_NOT_FOUND",
      "error_message": "docs/intro.txt not found"
    }
  },
  "retry_count": 1
}
```

### 5.4 reflection

总结要点：

```text
reflection 不回答用户问题，只分析失败原因，并给出下一步修正策略。
```

可展示：

```json
{
  "failure_type": "TOOL_EXEC_ERROR",
  "root_cause": "The selected file path does not exist.",
  "repair_strategy": "Search for the correct file path before reading it.",
  "next_action": {
    "type": "call_tool",
    "preferred_tool": "local_file_search",
    "avoid_repeating": [
      {
        "tool_name": "file_reader",
        "args": {
          "path": "docs/intro.txt"
        }
      }
    ]
  },
  "constraints": [
    "Do not invent file contents.",
    "Use only tools listed in tools_schema."
  ]
}
```

### 5.5 总结句

可以写：

```text
通过引入 reflection，B4 从一次性 LLM 调用器扩展为具备失败反馈利用能力的决策模块。该机制不需要训练模型，而是通过结构化失败信息和反思提示词，让模型在下一轮避免重复错误。
```

---

## 6. 方向五：Entity-Aware Retrieval Routing，陌生实体主动检索路由

这一节总结“陌生词 / 专有名词主动检索路由”的进阶亮点。

### 6.1 解决的问题

建议写法：

```text
原有系统主要依赖显式关键词或模型主动生成 tool_calls 来触发搜索。但用户问题中经常包含陌生论文、模型、库、规则、产品或冷门概念，即使用户没有说“搜索一下”，直接回答也可能产生幻觉。Entity-Aware Retrieval Routing 的目标是在正式回答前识别这些知识密集型实体，并在必要时触发小预算检索。
```

### 6.2 基本流程

```text
user_input + memory_context + tools_schema
    ↓
B4 entity router
    ↓
entity_route_plan.json
    ↓
如果 need_retrieval=true
    ↓
B1 调用 B3/B2 搜索
    ↓
retrieval_context.json
    ↓
注入 messages
    ↓
B4 正式生成 AIMessage
```

### 6.3 触发条件

总结要点：

```text
不是看到专有名词就搜索，而是综合判断：
- 是否为回答关键实体；
- 当前上下文是否已有解释；
- 是否属于论文、模型、库、规则、组织、产品、人物、近期或冷门概念；
- 是否有事实更新风险或歧义；
- 是否超过触发阈值。
```

### 6.4 route_plan

可展示：

```json
{
  "need_retrieval": true,
  "reason": "The query contains a long-tail paper/method not defined in memory.",
  "terms": [
    {
      "term": "Self-RAG",
      "type": "paper",
      "importance": 0.95,
      "unfamiliarity": 0.85,
      "temporal_risk": 0.30,
      "ambiguity": 0.20,
      "search_score": 0.82,
      "query": "Self-RAG retrieval on demand critique generated passages"
    }
  ],
  "budget": {
    "max_terms": 2,
    "max_results_per_term": 3,
    "max_context_chars": 1800
  }
}
```

### 6.5 retrieval_context

总结要点：

```text
搜索结果不会原样全部塞进 prompt，而是压缩为 retrieval_context，并控制最大长度。
```

建议写法：

```text
B1 将检索结果整理为结构化 retrieval_context，其中包含触发实体、检索 query、来源片段和使用约束。B4 在最终生成时只把这些片段作为辅助证据使用；如果片段不足或冲突，需要说明不确定性。
```

### 6.6 控制策略

需要强调：

```text
- max_terms_per_turn 限制每轮最多检索实体数；
- max_results_per_query 限制每个 query 的结果数量；
- max_context_chars 限制注入上下文长度；
- skip_if_memory_hit 避免重复搜索项目内部已知概念；
- 检索失败不阻塞主流程；
- 不默认写入长期 memory。
```

### 6.7 总结句

可以写：

```text
Entity-Aware Retrieval Routing 使 B4 从被动工具调用生成器扩展为主动知识路由器。它能够在用户没有显式要求搜索时，识别回答所需的陌生实体并触发受控检索，从而降低长尾知识和近期信息场景下的幻觉风险。
```

---

## 7. 方向六：评测与日志

这一节总结 B4 如何证明自己有效。

### 7.1 基础 B4 指标

可总结：

```text
- valid_json_rate：模型输出能否解析为合法 JSON；
- ai_message_valid_rate：解析结果是否符合 AIMessage schema；
- tool_name_accuracy：工具名是否存在于 tools_schema；
- required_args_complete_rate：必填参数是否完整；
- tool_call_success_rate：工具调用是否能被 B3/B2 正常执行；
- final_answer_success_rate：最终回答是否满足用户需求。
```

### 7.2 Reflection 指标

```text
- reflection_parse_success_rate；
- reflection_repair_success_rate；
- repeated_error_rate；
- failed_tool_call_recovery_rate。
```

### 7.3 Entity Routing 指标

```text
- route_precision：触发检索的问题中，确实需要检索的比例；
- route_recall：应该检索的问题中，被成功触发的比例；
- unnecessary_search_rate：不必要搜索比例；
- avg_context_chars：平均注入上下文长度；
- answer_success_rate：最终回答正确率或人工判定成功率。
```

### 7.4 日志文件

总结中可以列出：

```text
raw_model_output.txt
ai_message.json
failure_event.json
reflection.json
entity_route_plan.json
retrieval_context.json
routing_log.jsonl
runtime_log.jsonl
```

建议写法：

```text
B4 的运行过程以 JSON 和 JSONL 文件保存，便于从模型原始输出、标准 AIMessage、失败反思、检索路由等多个层面回溯决策过程。这使 B4 不只是能运行，也具备可调试、可评测和可展示的工程属性。
```

---

## 8. 推荐最终总结结构

代码智能体生成 B4 总结时，建议按以下结构输出：

```text
1. B4 模块定位
   - 在 Agent 系统中的职责
   - 与 B1/B3/B2/B5 的边界

2. 基础 LLM 决策能力
   - 模型配置与本地推理
   - messages 输入
   - tools_schema 注入
   - 标准 AIMessage 输出
   - 运行记录保存

3. 工具调用与 Agent Loop 协作
   - no-tool 场景
   - tool-call 场景
   - ToolMessage 后二次决策
   - 与 B1/B3/B2 的协作

4. 官方进阶能力
   - 多 tool_calls / 多 ToolMessage
   - Plan-and-Execute
   - 多模型切换
   - tools_schema 注入方式比较
   - 只写已实现内容，未实现写为后续方向

5. Reflection-Enhanced B4
   - 解决什么失败问题
   - failure_event
   - reflection
   - 修正后的 AIMessage
   - 输出文件和演示 case

6. Entity-Aware Retrieval Routing
   - 为什么需要陌生实体路由
   - entity_route_plan
   - retrieval_context
   - 搜索预算与保护机制
   - 输出文件和演示 case

7. 评测与日志
   - 基础工具调用指标
   - reflection 修复指标
   - entity routing 路由指标
   - 可追踪日志文件

8. 总结亮点
   - B4 从本地 LLM 调用模块，扩展为 Agent 决策中枢
   - 支持工具调用决策
   - 支持失败反馈修正
   - 支持主动知识路由
```

---

## 9. 可直接使用的总结开头

```text
B4 是本项目 Agent 系统中的 LLM 决策模块，负责接收 B1 构造的 messages 和 B3 生成的 tools_schema，调用本地部署的大语言模型，输出标准 AIMessage。基础版本中，B4 完成了模型配置读取、本地推理、工具说明注入、原始输出解析和运行记录保存；在 Agent Loop 中，它通过 tool_calls 指示 B1 调用 B3/B2 工具，并在 ToolMessage 返回后继续生成最终回答。

在进阶功能上，B4 进一步围绕“决策稳定性”和“知识可靠性”进行了扩展。一方面，Reflection-Enhanced B4 将工具失败、格式错误等问题结构化为 failure_event，并生成 reflection 指导下一轮修正决策；另一方面，Entity-Aware Retrieval Routing 在正式回答前识别陌生论文、模型、规则等知识密集型实体，按预算触发检索并注入 retrieval_context，从而降低长尾知识场景下的幻觉风险。
```

---

## 10. 可直接使用的总结结尾

```text
总体来看，B4 不只是一个简单的本地模型调用脚本，而是 Agent 系统中的决策中枢。它将 messages、tools_schema、ToolMessage、reflection 和 retrieval_context 组织到统一的决策流程中，使系统具备“判断是否需要工具”“根据工具结果继续回答”“失败后自我修正”“遇到陌生实体主动补充知识”的能力。通过标准化 AIMessage 和完整日志输出，B4 也为后续评测、调试和模块扩展提供了基础。
```

---

## 11. 给本地代码智能体的执行提示词

可以直接复制下面这段给本地代码智能体：

```text
请阅读当前项目中与 B4 相关的代码、配置、prompt 和 outputs，不要修改代码。请按照以下方向撰写 B4 模块总结：

1. B4 模块定位；
2. 基础 LLM 决策能力；
3. 工具调用与 Agent Loop 协作；
4. 官方进阶能力；
5. Reflection-Enhanced B4；
6. Entity-Aware Retrieval Routing；
7. 评测与日志；
8. 总结亮点。

要求：
- 只写项目中已经实现或已有文件支撑的内容；
- 每个方向尽量指出相关代码文件、配置文件、prompt 文件或输出文件；
- 不要把讨论过但未实现的功能写成已完成；
- 对未实现但保留接口的功能，明确写为“后续扩展”；
- 总结应适合放入实训报告或 poster 说明中。
```
