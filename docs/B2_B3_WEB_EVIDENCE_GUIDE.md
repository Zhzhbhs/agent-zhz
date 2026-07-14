# B2/B3 网页演示与证据生成指南

本文用于现场验收：在网页端依次演示 9 个 Skill，并生成可检查的 B2、B3 基础功能证据；网页无法稳定覆盖的 B3 进阶项目，由一键脚本补齐。

## 1. 最终交付由两组证据组成

第一组是网页会话证据，证明：

- B2 五个基础 Skill 均能独立执行并返回 JSON 可序列化结果；
- 增强本地检索、复合 Skill、受限代码执行等 B2 进阶能力；
- B3 能读取工具配置、生成 schema、接收并执行 tool call、生成 ToolMessage 和运行日志；
- 真实 Qwen 模型完成 `LLM -> Tool -> LLM` 闭环。

第二组是 B3 一键进阶证据，证明：

- 从 Python 函数签名自动生成 schema；
- 可恢复错误的有限重试；
- 相同工具名和参数的结果缓存；
- 批量调用次数、失败率、平均耗时统计；
- 不同 schema 描述对真实模型工具选择准确率的影响。

## 2. 启动专用网页验收实例

登录服务器：

```bash
ssh shixun@219.216.64.100
cd /data/shixun/zhz/agent
```

如果希望每次都从完全空白的证据目录开始，可以先执行：

```bash
bash scripts/clean_b2_b3_evidence.sh
```

该命令只清理本流程的两个默认输出根目录，不会删除源代码、配置、任务数据、说明文档、memory 或其他 `outputs` 内容。网页服务仍在运行时脚本会拒绝清理。

使用第 0 张 GPU 和 7860 端口启动：

```bash
bash scripts/run_b2_b3_web_demo.sh 0 7860 0.0.0.0
```

该脚本与普通网页启动方式相比有三个特点：

- 每次创建独立的 `outputs/B2/web_evidence/run_*` 目录；
- 使用真实 Qwen `prompt_json` 模式和 `advanced_tools`；
- 关闭对话记忆和长期记忆写入，不污染正式 memory。

默认 `network_search` 使用 `mock`，保证现场稳定且不消耗搜索额度。如需真实 SerpApi，可运行：

```bash
AGENT_WEB_EVIDENCE_PROVIDER=serpapi bash scripts/run_b2_b3_web_demo.sh 0 7860 0.0.0.0
```

如果实验室网络不能直接访问端口，在本机建立隧道：

```bash
ssh -L 7860:127.0.0.1:7860 shixun@219.216.64.100
```

服务器端监听地址改为 `127.0.0.1`，然后本机打开 `http://127.0.0.1:7860`。

## 3. 网页端演示 9 个 Skill

打开网页后新建一个会话。任务文件为：

```text
data/web_demo_9_skills_tasks.json
```

必须按顺序逐条发送，每一条完成后再发送下一条。网页回答下方应显示对应工具名。

| 顺序 | Skill | 现场任务摘要 | 主要证明内容 |
|---:|---|---|---|
| 1 | `calculator` | 计算 `(128+72)*5/4` | 安全表达式计算、结构化结果 |
| 2 | `file_reader` | 读取 `docs/agent_intro.txt` | 本地文件读取、截断字段 |
| 3 | `local_file_search` | 在 docs 搜索 tool calling | TF-IDF 风格排序、路径、片段、分数 |
| 4 | `table_analyzer` | 分析 `tables/results.csv` | CSV 行列、预览、统计摘要 |
| 5 | `format_converter` | 两行文本转 JSON 文件 | 格式转换和业务文件生成 |
| 6 | `read_and_convert` | 读取后转 Markdown | `file_reader -> format_converter` 复合 Skill |
| 7 | `analyze_and_convert` | 表格分析后转报告 | `table_analyzer -> format_converter` 复合 Skill |
| 8 | `code_executor` | 执行 `math.sqrt(81)` | 隔离执行、stdout、时间/内存限制 |
| 9 | `network_search` | mock 搜索 OpenAI | 第 9 个高级工具及受控外部能力 |

完整可复制提示词和预期结果以 JSON 任务文件为准，避免现场手输参数出错。

### 可选的两个负例

9 个成功任务结束后，可以继续运行任务文件中的两个 `optional_negative_tasks`：

- 危险代码负例：证明 B2 沙箱拒绝和结构化错误码；
- `google_cse` 缺少凭据负例：证明 B3 有界重试，日志中预期出现 `attempt_count: 2`。

负例失败是预期结果。检查的是 `tool_call_log.jsonl` 是否记录错误类型、错误码和尝试次数，不是要求最终回答失败。

## 4. 网页每轮自动生成的证据

每轮目录位于：

```text
outputs/B2/web_evidence/run_*/sessions/chat_*/turns/turn_*/
```

重点文件：

| 文件 | 证明内容 |
|---|---|
| `tools_schema.json` | 工具名、描述、输入参数和返回参数 |
| `tool_schema_report.json` | toolset 和工具数量 |
| `llm_calls/*_ai_message.json` | 模型生成的 AIMessage/tool_calls |
| `llm_calls/*_raw_model_output.json` | 真实模型原始输出和解析状态 |
| `tool_messages.json` | B3 执行 B2 后生成的 ToolMessage |
| `tool_call_log.jsonl` | 参数、状态、错误码、耗时、重试和缓存字段 |
| `messages.json` | 完整 System/Human/AI/Tool 消息序列 |
| `trace.json` | `LLM -> Tool -> LLM` 运行轨迹 |
| `agent_trace.html` | 适合现场打开的可视化轨迹 |
| `b3_idempotency.json` | 当前轮成功调用的指纹和可复用结果 |
| `final_answer.md` | 最终回答 |

## 5. 网页结束后生成汇总报告

完成任务后在启动网页的终端按 `Ctrl+C`。找到页面左侧会话对应的 `chat_*` 目录，然后运行：

```bash
bash scripts/collect_web_b2_b3_evidence.sh /data/shixun/zhz/agent/outputs/B2/web_evidence/run_xxx/sessions/chat_xxx
```

也可以不传参数，让脚本自动选择最新会话：

```bash
bash scripts/collect_web_b2_b3_evidence.sh
```

生成：

```text
chat_*/evidence_summary/WEB_B2_B3_EVIDENCE_REPORT.md
chat_*/evidence_summary/web_b2_b3_evidence_summary.json
```

报告会检查 9 个 Skill 是否都被调用且成功，并标出网页没有证明的项目。

## 6. 一键补齐 B3 进阶证据

网页无法稳定一次性证明自动 schema、缓存命中、批量统计和真实模型 schema 对比，因此必须再运行：

```bash
cd /data/shixun/zhz/agent
bash scripts/run_b3_advanced_evidence.sh 0
```

默认使用第 0 张 GPU，并运行真实 Qwen3.5-4B 对比。约一分钟完成。输出目录会打印在终端，同时记录在：

```text
outputs/B3/advanced_evidence/LATEST_RUN.txt
```

主要证据：

| 文件 | 对应 B3 进阶要求 |
|---|---|
| `b3_auto_schema_from_python.json` | Python 函数自动生成 schema |
| `b3_retry_evidence.json` | 有限重试，预期两次尝试 |
| `b3_tool_cache.json` | 相同 name/args 缓存 |
| `b3_tool_call_stats.json` | 调用次数、失败率、平均耗时、分工具统计 |
| `b3_schema_description_comparison.json` | 快速确定性描述对比 |
| `real_tool_calling_comparison/real_tool_calling_comparison.json` | 真实模型三种 schema/tool-binding 对比 |
| `B3_ADVANCED_EVIDENCE_REPORT.md` | 汇总验收结论 |
| `evidence_manifest.json` | 全部证据文件大小和 SHA-256 |

无 GPU 时可以只生成确定性证据：

```bash
bash scripts/run_b3_advanced_evidence.sh 0 outputs/B3/advanced_evidence skip-real-model
```

此模式不能证明真实模型准确率对比，最终验收仍建议运行完整模式。

## 7. B2/B3 要求与证据映射

| 验收项 | 网页证据 | 补充证据 |
|---|---|---|
| B2 五个基础 Skill | 9 Skill 任务中的前五项 | 网页汇总报告 |
| B2 正常/异常输入 | 成功任务和可选危险代码负例 | 原始 `tool_call_log.jsonl` |
| B2 被 B3 正确加载执行 | `tools_schema.json`、`tool_messages.json` | 网页汇总报告 |
| B2 增强检索 | `local_file_search` 任务 | ToolMessage 中的分数/片段 |
| B2 复合 Skill | 两个复合任务 | ToolMessage 中的 `steps` |
| B2 代码沙箱/资源限制 | `code_executor` 成功与负例 | ToolMessage 中的 `limits` 和错误码 |
| B3 schema 生成 | 每轮 `tools_schema.json` | `configured_schema/` |
| B3 参数和工具名校验 | 网页日志可见 | `b3_validation_evidence.json` |
| B3 ToolMessage/日志 | 每轮自动生成 | 网页汇总报告 |
| B3 Python 自动 schema | 网页不生成 | `b3_auto_schema_from_python.json` |
| B3 有限重试 | 可选网页负例 | `b3_retry_evidence.json` |
| B3 调用缓存 | 网页不保证命中 | `b3_tool_cache.json`、统计文件 |
| B3 批量统计 | 网页不生成聚合统计 | `b3_tool_call_stats.json` |
| B3 schema 准确率比较 | 网页不生成 | 真实模型比较 JSON |

## 8. 推荐现场展示顺序

1. 运行清理脚本，确保旧证据不会与本次演示混在一起。
2. 启动专用网页实例，展示 `advanced_tools` 的 9 个 schema。
3. 依次完成前五个基础 Skill。
4. 完成两个复合 Skill、代码执行和网络搜索。
5. 打开一个 `agent_trace.html`，解释 AIMessage、ToolMessage 和闭环。
6. 打开 `tool_call_log.jsonl`，说明参数、耗时、错误码、重试和缓存字段。
7. 运行网页汇总脚本，展示 9 Skill 覆盖报告。
8. 运行 B3 一键进阶证据脚本。
9. 最后打开 `B3_ADVANCED_EVIDENCE_REPORT.md` 和真实模型比较 JSON；展示完成并确认不再需要证据后，再运行清理脚本。

这样既有可视化网页演示，也有可重复、可核对的文件证据。

## 9. 演示结束后一键删除本流程生成文件

清理前先在网页启动终端按 `Ctrl+C` 停止服务。如果证据需要提交或留档，应先复制以下两个目录；删除操作不可恢复。

先预览将被清理的目录、大小和文件数，不执行删除：

```bash
cd /data/shixun/zhz/agent
bash scripts/clean_b2_b3_evidence.sh --dry-run
```

确认后，一键删除：

```bash
bash scripts/clean_b2_b3_evidence.sh
```

清理脚本采用固定白名单，只删除：

```text
outputs/B2/web_evidence
outputs/B3/advanced_evidence
```

网页逐轮证据、网页汇总报告、B3 补充证据以及两个 `LATEST_RUN.txt` 都位于上述目录内，因此会一起删除。脚本不会删除 `outputs` 目录本身，也不会删除其他实验结果。

如果执行 B3 脚本时把第二个参数改成了其他自定义输出目录，该自定义目录不在清理白名单内，需要人工核对后单独处理。现场演示建议始终使用本文中的默认命令。
