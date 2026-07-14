# B4 Plan-and-Execute 与实体感知检索路由

本版本把原先 `advanced_features.py` 中的一次性规划演示扩展为可由 B1 Runtime 调用的完整执行模式，并在普通 B4 决策和 Plan-and-Execute 规划前加入可选的实体感知检索预检。

## 功能边界

- `code/b4_plan_execute.py`：Planner、Executor、Replanner、Finalizer、计划校验和状态推进。
- `code/b1_agent_runtime.py`：选择运行模式、维护执行循环、调用 B3/B2、保存过程产物。
- `code/entity_retrieval_routing.py`：阈值与预算过滤、检索上下文压缩、注入和日志。
- `code/b4_local_agent_llm.py`：增加 `route_entities`、`plan`、`execute_step`、`replan`、`finalize` 命令模式。
- `code/eval_entity_routing.py`：六个固定样例的路由评测。

实体路由不会替代原有关键词搜索或模型 tool-call 路由。润色、翻译、显式搜索、项目内部术语和常见编程词会跳过实体检索；搜索失败只记录日志，不阻塞主流程。检索结果不会写入长期记忆。

## 完整 Plan-and-Execute 演示

在项目根目录运行：

```bash
python code/b1_agent_runtime.py \
  --input data/plan_execute_runtime_input.json \
  --tools_config configs/tools.yaml \
  --memory_config configs/memory.yaml \
  --model_config configs/model.yaml \
  --routing_config configs/routing.yaml \
  --llm_mode mock \
  --outdir outputs/B4/plan_execute/file_summary
```

把输入中的 `agent_mode` 设为 `plan_execute` 即启用该模式。可配置字段：

```json
{
  "agent_mode": "plan_execute",
  "entity_retrieval_enabled": true,
  "max_turns": 8,
  "max_replans": 2,
  "max_plan_steps": 5
}
```

主要输出：

```text
plan.json
plan_state.json
step_001/current_step.json
step_001/ai_message.json
step_001/tool_messages.json
replan_001/failure_event.json
replan_001/new_plan.json
ai_message_final.json
final_answer.md
plan_execute_trace.jsonl
```

当 `file_reader` 因路径不存在而失败时，Replanner 会保留失败证据，加入 `local_file_search` 和恢复读取步骤，并让后续总结依赖恢复后的结果，避免重复完全相同的失败调用。

## 单独运行 B4 阶段

生成计划：

```bash
python code/b4_local_agent_llm.py \
  --model_config configs/model.yaml \
  --messages data/messages/messages_no_tool.json \
  --tools_schema data/messages/tools_schema_basic.json \
  --mode plan \
  --llm_mode mock \
  --goal "阅读 docs/agent_intro.txt 并总结三条要点" \
  --outdir outputs/B4/plan_execute/plan_only
```

`--mode` 还支持 `execute_step`、`replan` 和 `finalize`。后三者使用 `--plan`、`--plan_state`、`--current_step`、`--failure_event` 传入相应 JSON 文件。

## 实体感知检索路由

单独生成路由计划：

```bash
python code/b4_local_agent_llm.py \
  --model_config configs/model.yaml \
  --messages data/messages/messages_entity_route_case.json \
  --tools_schema data/messages/tools_schema_basic.json \
  --mode route_entities \
  --llm_mode mock \
  --routing_config configs/routing.yaml \
  --outdir outputs/B4/entity_routing/single
```

B1 集成运行时会保存：

```text
entity_routing/turn_001/raw_entity_route_output.txt
entity_routing/turn_001/entity_route_plan.json
entity_routing/turn_001/entity_retrieval_results.json
entity_routing/turn_001/retrieval_context.json
entity_routing/turn_001/routing_log.jsonl
```

路由预算在 `configs/routing.yaml` 中配置。`max_terms_per_turn`、`max_results_per_query` 和 `max_context_chars` 均在代码中再次强制执行。

## 评测与测试

```bash
python code/eval_entity_routing.py \
  --cases data/routing_cases/entity_route_cases.jsonl \
  --routing_config configs/routing.yaml \
  --outdir outputs/B4/entity_routing/demo

python -m unittest discover -s tests -v
```

评测报告包含 `route_precision`、`route_recall` 和 `unnecessary_search_rate`。单元测试同时覆盖原有 Reflection 行为、结构化计划校验、真实 B3/B2 文件执行、失败重规划、路由跳过规则、上下文预算和检索失败降级。
