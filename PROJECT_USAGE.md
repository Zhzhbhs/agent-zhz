# Agent 项目统一使用、验收与证据说明

本文档是 `/data/shixun/zhz/agent` 的统一入口，覆盖网页演示、B1–B5 基础/进阶任务、证据位置、终端补充演示和说明文档之外的扩展能力。

审计依据：

- `B方向_Agent智能体_说明文档.docx`：B1–B5 基础要求；
- `2026实训B方向.pptx`：B1–B5 基础要求和进阶要求。

当前结论：B1–B5 基础要求均有独立入口和结构化输出；进阶要求均有实现及终端证据入口。B5 的向量检索使用轻量 hash-vector，文本压缩使用确定性摘要规则，适合课程验收，不等同于生产级 embedding 服务或学习型摘要模型。

## 1. 登录、环境与证据目录规范

```bash
ssh shixun@219.216.64.100
cd /data/shixun/zhz/agent
```

项目统一使用复数目录 `outputs/`。从本次更新开始，模块证据按以下目录保存：

```text
outputs/
  B1/    # Runtime、messages、trace、checkpoint、网页会话
  B2/    # Skill 正常/异常结果、资源限制、复合 Skill
  B3/    # tools_schema、ToolMessage、调用日志、重试/缓存/统计
  B4/    # AIMessage、模型原始输出、Plan-and-Execute、模型/绑定对比
  B5/    # memory 选择/保存、关键词/向量检索、更新/冲突、错误记忆分析
```

每次运行统一证据脚本后，`outputs/B1/LATEST_RUN.txt` 到 `outputs/B5/LATEST_RUN.txt` 会分别指向该模块最新的一次证据目录。旧的 `outputs/B1_runtime`、`outputs/B2_skills`、`outputs/web_chat` 等历史目录不会自动删除，但不再作为新证据的默认位置。

## 2. 最常用：网页端展示项目功能

使用第 0 张 GPU、7860 端口启动：

```bash
bash scripts/run_agent_web.sh 0 7860
```

浏览器打开：

```text
http://219.216.64.100:7860
```

如果端口不能直接访问，在本地电脑建立 SSH 隧道：

```bash
ssh -L 7860:127.0.0.1:7860 shixun@219.216.64.100
```

服务器端改为只监听本机：

```bash
bash scripts/run_agent_web.sh 0 7860 127.0.0.1
```

然后打开 `http://127.0.0.1:7860`。首次启动会加载 Qwen3.5-4B 和 Search DPO adapter；结束服务时在启动终端按 `Ctrl+C`。

### 2.1 网页界面看什么

- 左侧“新建对话”：创建新会话；历史记录可继续旧会话。
- 左下模型卡片：应显示 `Qwen3.5-4B + Search DPO`。
- “查看全部 Skills”：展示当前 9 个工具的说明和参数。
- 每轮回答下方“内部证据”：可打开 HTML 轨迹、消息、工具结果、记忆召回和最终答案。
- 新会话会自动召回相关长期记忆，不要求沿用旧会话 ID。

页面仍是旧版本时按 `Ctrl+F5` 强制刷新。

### 2.2 网页展示后，证据具体在哪里

网页默认把会话写入：

```text
outputs/B1/web_chat/
  system/tools_schema.json
  sessions/chat_*/
    session.json
    turns/turn_*/
      agent_trace.html
      runtime_input.json
      runtime_system_prompt.txt
      checkpoint.json
      messages.json
      tools_schema.json
      tool_schema_report.json
      tool_messages.json
      tool_call_log.jsonl
      llm_calls/
      selected_memory.json
      saved_memory.json              # 本轮要求保存且成功时存在
      trace.json
      final_answer.md
```

网页“内部证据”与文件的对应关系：

| 网页链接 | 主要模块 | 用途 |
|---|---|---|
| `agent_trace.html` | B1 | 最适合现场展示，按时间线查看 LLM、工具、记忆和最终回答 |
| `messages.json`、`trace.json`、`checkpoint.json` | B1 | 完整消息序列、循环状态、轮次和断点状态 |
| `tool_messages.json`、`tool_call_log.jsonl` | B2/B3 | SkillResult、ToolMessage、错误码、耗时、重试和缓存字段 |
| `tools_schema.json`、`tool_schema_report.json` | B3 | 工具名称、描述、输入/输出参数和校验结果 |
| `llm_calls/*` | B4 | 模型原始输出、标准 AIMessage、解析状态和 token/usage 字段 |
| `selected_memory.json`、`saved_memory.json` | B5 | 本轮召回、截断、保存结果和 memory_id |
| `final_answer.md` | B1/B4 | 最终回答 |

在终端定位最新网页回合：

```bash
find outputs/B1/web_chat/sessions -type d -path '*/turns/turn_*' | sort | tail -1
```

将命令输出保存为 `TURN_DIR` 后查看：

```bash
TURN_DIR=$(find outputs/B1/web_chat/sessions -type d -path '*/turns/turn_*' | sort | tail -1)
ls -lah "$TURN_DIR"
sed -n '1,220p' "$TURN_DIR/trace.json"
sed -n '1,220p' "$TURN_DIR/tool_call_log.jsonl"
```

主网页是一次完整 B1 编排，因此所有回合原始文件集中在 `outputs/B1/web_chat`。B2–B5 的独立验收证据统一由第 4 节命令写入各自的 `outputs/Bn` 目录。

## 3. 九个 Skill 的网页现场演示

依次复制下列问题。回答后检查工具名称，再打开“内部证据”。

1. `calculator`

   ```text
   请必须使用 calculator 计算 (128+72)*5/4，并告诉我计算结果。
   ```

2. `file_reader`

   ```text
   请必须使用 file_reader 读取 docs/agent_intro.txt，并总结其中三个要点。
   ```

3. `local_file_search`

   ```text
   请必须使用 local_file_search，在 docs 目录中搜索“工具调用和记忆”，返回最相关的 3 个本地文件及摘要。
   ```

4. `table_analyzer`

   ```text
   请必须使用 table_analyzer 分析 tables/results.csv，告诉我行数、列数、列名，并给出数值列统计。
   ```

5. `format_converter`

   ```text
   请必须使用 format_converter，把“模型负责推理；工具负责执行；记忆负责保存上下文”转换成 Markdown 列表，并生成文件 skill_summary.md。
   ```

6. `read_and_convert`

   ```text
   请必须使用 read_and_convert，读取 docs/agent_intro.txt 并转换成 JSON 格式。
   ```

7. `analyze_and_convert`

   ```text
   请必须使用 analyze_and_convert，分析 tables/results.csv，并把完整分析报告转换成 Markdown。
   ```

8. `code_executor`

   ```text
   请必须使用 code_executor 执行一段 Python：计算并打印前 10 个斐波那契数，最后解释输出。
   ```

9. `network_search`

   ```text
   请必须使用 network_search 搜索今天北京的天气，列出前 3 条来源的标题和网址，并注明检索日期。不要依靠模型记忆回答。
   ```

`network_search` 的 `cache_hit=true` 表示复用此前真实检索缓存，不表示工具没有运行。不要在源码、文档、日志或截图中展示 `SERPAPI_API_KEY`。

## 4. 一条命令生成 B1–B5 规范证据

下面的命令不加载真实模型，使用 fixture/mock 快速验证基础接口、进阶控制流和证据目录：

```bash
bash scripts/run_module_evidence.sh
```

也可指定可复现的运行编号：

```bash
bash scripts/run_module_evidence.sh acceptance_20260714
```

主要输出：

```text
outputs/B1/<run_id>/
  basic_fixture/ multi_turn/ batch/ checkpoint_resume/ advanced/
outputs/B2/<run_id>/
  basic/ error_cases/ advanced/
outputs/B3/<run_id>/
  basic/ error_cases/ advanced/
outputs/B4/<run_id>/
  basic/ plan_execute/ advanced/
outputs/B5/<run_id>/
  basic/ advanced/
outputs/advanced_requirements_report_<run_id>.md
outputs/advanced_requirements_summary_<run_id>.json
```

这条命令会在 B5 的课程演示记忆 `advanced_update_demo` 上执行幂等更新，用于留下“重复跳过、补充追加、冲突替换”的比较证据；不会修改模型、训练数据或其他用户记忆。

## 5. B1–B5 要求审计与终端补充演示

### 5.1 B1：Agent 运行与消息管理

基础要求已实现：用户输入、B5 记忆注入、四类消息、B3 schema、B4 AIMessage、`LLM -> Tool -> LLM`、多次 tool loop 和 `max_turns`。

进阶要求已实现：

- `conversation_turns` 多轮输入和多次 tool_calls；
- B4 到 B3 边界的 `checkpoint.json` 断点续跑；
- `--batch_input` 批量任务；
- `_summarize_messages` 历史压缩；
- 每轮 `system_prompt_path` / `prompt_template_paths` 切换或叠加。

网页可以展示普通多轮对话，但“进程中断后恢复”和批处理不适合仅靠网页稳定制造，必须用终端：

```bash
python3 code/run_b1_checkpoint_evidence.py \
  --tools_config configs/tools.yaml \
  --memory_config configs/memory.yaml \
  --model_config configs/model.yaml \
  --outdir outputs/B1/checkpoint_manual
```

证据：`interrupted_checkpoint_snapshot.json`、`checkpoint_resume_evidence.json`、`trace.json`。

批处理：

```bash
python3 code/b1_agent_runtime.py \
  --batch_input data/b1_advanced/batch_runtime_inputs.json \
  --tools_config configs/tools.yaml \
  --memory_config configs/memory.yaml \
  --model_config configs/model.yaml \
  --llm_mode mock \
  --outdir outputs/B1/batch_manual
```

### 5.2 B2：Skill 工具函数

基础 5 个 Skill 均实现明确参数、结构化返回、JSON 序列化、独立 CLI、正常/异常样例和运行日志。进阶部分实现了 TF-IDF 本地检索、受限代码执行、两个复合 Skill、结构化错误码及运行时/路径/表达式等资源限制。

网页适合展示正常能力；错误分类、危险代码拒绝和资源上限建议用终端：

```bash
python3 code/b2_run_skill.py --skill calculator \
  --input data/tool_inputs/tool_input_calculator_error.json \
  --outdir outputs/B2/error_manual

python3 code/b2_run_skill.py --skill code_executor \
  --input data/tool_inputs/test_code_danger.json \
  --outdir outputs/B2/error_manual
```

证据：`*_result.json` 和 `skill_run_log.jsonl` 中的 `status`、`error.code`、`latency_ms`、`limits`。

B2/B3 九工具隔离网页演示：

```bash
bash scripts/run_b2_b3_web_demo.sh 0 7860
```

该专用网页证据写入 `outputs/B2/web_evidence/run_*`。完成提示词后停止服务，再汇总：

```bash
bash scripts/collect_web_b2_b3_evidence.sh
```

### 5.3 B3：说明生成与工具调用

基础要求已实现：读取 `tools.yaml`、按 toolset 生成 OpenAI-style schema、名称/必填项/类型校验、动态调用 B2、生成 ToolMessage、保存 schema 和 JSONL 日志。

进阶要求已实现：

- 从 Python 函数签名和类型注解自动生成 schema；
- 可恢复错误的有限重试与退避；
- 相同 name/args 的幂等缓存；
- 调用次数、失败率、平均耗时统计；
- 确定性 schema 描述对比，以及真实模型批量准确率对比入口。

自动 schema、重试、缓存和批量统计不是普通网页回合一定会触发，必须补充终端证据：

```bash
bash scripts/run_b3_advanced_evidence.sh 0
cat outputs/B3/advanced_evidence/LATEST_RUN.txt
```

真实 Qwen 工具绑定和 schema 描述对比（需要 GPU）：

```bash
CUDA_VISIBLE_DEVICES=0 /data/shixun/Anaconda3/envs/agent/bin/python \
  code/evaluate_tool_calling.py \
  --model_config configs/model.yaml \
  --tools_config configs/tools.yaml \
  --toolset basic_tools \
  --include_name_only \
  --outdir outputs/B3/real_schema_comparison
```

### 5.4 B4：Agent LLM 决策

基础要求已实现：读取 `model.yaml`、任务开始时接收 tools_schema、接收 messages、输出标准 AIMessage，并保存原始模型输出和解析状态。

进阶要求已实现：

- 单轮多个 tool_calls 与多个 ToolMessages；
- Plan-and-Execute 的 plan / execute_step / replan / finalize 状态机；
- 通过不同 model config 切换本地模型；
- Qwen native tools 与 prompt-json schema 注入两种绑定；
- `evaluate_tool_calling.py` 统计批量准确率和真实 token 使用量。

普通网页使用 ReAct 式循环，不会自动进入 Plan-and-Execute，因此需终端补充：

```bash
python3 code/b1_agent_runtime.py \
  --input data/plan_execute_runtime_input.json \
  --tools_config configs/tools.yaml \
  --memory_config configs/memory.yaml \
  --model_config configs/model.yaml \
  --routing_config configs/routing.yaml \
  --llm_mode mock \
  --outdir outputs/B4/plan_execute_manual
```

真实模型演示把 `--llm_mode` 改为 `prompt_json`，并使用模型环境 Python。证据重点看 `plan.json`、`plan_state.json`、`plan_events.jsonl`、`step_*/`、`trace.json` 和 `final_answer.md`。

反思修复和实体检索路由属于文档外扩展，分别见：

实体路由的模型输出若无法解析，会自动回退启发式路由并写入 `entity_route_warning.json`，不会阻断原有 B1 基础 Agent Loop。

```bash
python3 -m unittest tests.test_reflection -v
python3 -m unittest tests.test_b4_plan_entity_routing -v
```

### 5.5 B5：记忆文档存储与查找

基础要求已实现：读取 `memory.yaml`、显式 ID/全局记忆选择、长度限制、`selected_memory.json`、索引元信息、对话/全局记忆保存。

进阶要求已实现：

- 关键词 top-k 和自动召回排序；
- 确定性长文本压缩；
- 轻量 hash-vector + cosine top-k；
- 指定文档更新时记录旧内容、新内容、重复、补充与冲突替换；
- 错误 memory 的冲突风险分析。

网页可以看到本轮召回和保存，但 vector 检索、冲突更新和错误记忆对比不是普通网页入口，需查看：

```bash
bash scripts/run_module_evidence.sh b5_review
cat outputs/B5/b5_review/advanced/b5_memory_update_result.json
cat outputs/B5/b5_review/advanced/b5_vector_search.json
cat outputs/B5/b5_review/advanced/b5_bad_memory_effect_analysis.json
```

真实长期记忆仍保存在：

```text
memory/global/
memory/conversations/
memory/long_term/
memory/memory_index.json
memory/memory_graph.json
```

`outputs/B5` 是验收证据，`memory/` 是 Agent 后续对话实际读取的持久状态，两者不要混淆。

## 6. 说明文档之外已经实现的其他任务

除 PPTX/DOCX 明确要求外，项目还实现了：

1. GPT 风格网页、会话历史、内部证据链接和 HTML 轨迹报告；
2. 9 个高级 Skill，其中包括 SerpApi 网络检索、受限 Python 和复合工具；
3. 跨会话长期记忆、自动召回、recency 权重和 memory graph；
4. 工具失败/过早回答后的 reflection、修复策略注入和有限重试；
5. entity-aware retrieval routing：先识别实体与时效性，再决定是否联网检索；
6. 搜索任务数据生成、rubric/verifier、rollout、SFT 数据和偏好数据；
7. Qwen3.5-4B LoRA 与 DPO adapter 训练、评估和推理证据；
8. 模型/工具绑定/描述批量评测、token 统计；
9. 安全清理脚本，区分网页历史、验收输出和长期记忆。

训练与论文方法复现证据：

```text
outputs/search_post_training_lab_serpapi_150/
outputs/search_tool_lora_serpapi_150_lora/
outputs/search_tool_dpo_serpapi_150_lora/
outputs/network_search_cache/
outputs/paper_reproduction_evidence/
```

这些是训练数据、adapter、搜索缓存和论文方法证据，不要使用普通清理命令或手工删除。

## 7. 推荐验收顺序

1. `bash scripts/run_module_evidence.sh acceptance_<date>`，先生成 B1–B5 结构化证据。
2. `bash scripts/run_agent_web.sh 0 7860`，展示模型卡片、9 个 Skill 和长期记忆。
3. 网页依次演示计算器、文件读取、表格分析、复合 Skill、网络搜索。
4. 打开一轮“内部证据”的 `agent_trace.html`、`tool_call_log.jsonl`、`llm_calls` 和 `selected_memory.json`。
5. 新建会话询问旧会话内容，展示跨会话长期记忆。
6. 终端展示 B1 checkpoint、B3 retry/cache、B4 Plan-and-Execute、B5 vector/update；这些不要求勉强从普通网页触发。
7. 如验收要求真实模型，再运行 B4/full demo 的 `prompt_json`，mock 仅用于快速控制流验证。

终端交互演示：

```bash
bash scripts/run_acceptance_demo.sh 0
```

证据写入 `outputs/B1/acceptance_demo`；输入 `/memory` 查看召回，输入 `/exit` 退出。

## 8. 清理命令

先预览，再清理 B1 网页历史和终端验收输出：

```bash
bash scripts/cleanup_acceptance_demo.sh --dry-run
bash scripts/cleanup_acceptance_demo.sh
```

它会处理新的 `outputs/B1/web_chat`、`outputs/B1/acceptance_demo` 和旧版兼容目录，不会删除 `outputs/B1` 下其他模块证据，也不会删除长期记忆或训练产物。

B2/B3 隔离证据：

```bash
bash scripts/clean_b2_b3_evidence.sh --dry-run
bash scripts/clean_b2_b3_evidence.sh --delete
```

长期记忆单独清理：

```bash
bash scripts/cleanup_chat_memory.sh --dry-run
bash scripts/cleanup_chat_memory.sh
```

验收前若要保留“跨会话记忆”演示，不要执行长期记忆清理。

## 9. 常见问题

### SERPAPI_API_KEY 未设置

确认根目录存在 `.agent_search_env`。不要把 Key 写入 Markdown、源码、训练数据或截图。

### 网络搜索没有发生

先确认工具名为 `network_search`，再看 `tool_messages.json`。`provider=serpapi` 且 `cache_hit=true` 是合法的真实缓存复用。

### 如何确认用了训练后模型

查看网页左下模型卡片或访问 `/api/config`。配置应指向：

```text
基础模型：/data/shixun/models/qwen/Qwen3.5-4B
DPO adapter：outputs/search_tool_dpo_serpapi_150_lora
模型配置：configs/model_dpo.yaml
```

### 端口被占用

```bash
bash scripts/run_agent_web.sh 0 7861
```

### 某项证据在网页里看不到

先判断它是否属于批处理、故意中断、批量统计、模型对比、Plan-and-Execute、向量检索或冲突更新。这些功能本来就不是普通网页回合的稳定入口，应使用第 5 节对应的终端命令，并到 `outputs/B1`–`outputs/B5` 查看。

## 10. 技术参考

实现细节、训练报告、旧版使用说明保存在 `docs/archive/`。当前运行命令、证据路径和验收顺序以本文档为准。
