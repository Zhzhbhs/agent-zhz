# Agent 9 Skill 与 B1–B5 简明验收手册

按本文档从上到下操作即可。网页负责展示正常功能；终端只补充网页不容易稳定展示的 checkpoint、重试/缓存、Plan-and-Execute 和记忆冲突等证据。

## 1. 本次演示使用哪些文件

所有演示输入都放在同一个目录：

```text
/data/shixun/zhz/agent/data/skill_demo/
```

| 完整路径 | 用途 |
|---|---|
| `/data/shixun/zhz/agent/data/skill_demo/project_intro.txt` | 演示读取文件、读取后转换格式 |
| `/data/shixun/zhz/agent/data/skill_demo/memory_notes.md` | 演示在本地目录中搜索“长期记忆” |
| `/data/shixun/zhz/agent/data/skill_demo/tool_notes.md` | 作为本地搜索的对照文件 |
| `/data/shixun/zhz/agent/data/skill_demo/student_scores.csv` | 演示表格分析、分析后转换格式 |

验收前可以先在服务器确认文件内容：

```bash
cd /data/shixun/zhz/agent
cat /data/shixun/zhz/agent/data/skill_demo/project_intro.txt
cat /data/shixun/zhz/agent/data/skill_demo/student_scores.csv
```

## 2. 启动网页

在服务器执行：

```bash
cd /data/shixun/zhz/agent
bash scripts/run_b2_b3_web_demo.sh 0 7860
```

浏览器打开：

```text
http://219.216.64.100:7860
```

网页左下角应显示“9 个 Skills”。点击后确认有以下工具：

```text
calculator              file_reader
local_file_search       table_analyzer
format_converter        read_and_convert
analyze_and_convert     code_executor
network_search
```

点击“新建对话”，下面 9 条问题在同一个会话里一次发送一条。每次等待回答结束，并确认回答下方出现对应的 `⌘ Skill名称`。

网页运行结果统一保存在：

```text
/data/shixun/zhz/agent/outputs/B2/web_evidence/<run_id>/sessions/<chat_id>/turns/
```

第 1～9 条问题分别对应 `turn_001`～`turn_009`。

## 3. 依次展示 9 个 Skill

### 3.1 calculator：普通计算

网页输入：

```text
帮我算一下，买 3 本 28 元的书和 2 支 6 元的笔，一共要多少钱？
```

网页直接看到：`calculator` 被调用，结果为 96。

**这是 calculator 计算结果的证据文件：**

```text
/data/shixun/zhz/agent/outputs/B2/web_evidence/<run_id>/sessions/<chat_id>/turns/turn_001/tool_messages.json
```

### 3.2 file_reader：读取指定文件

要读取的源文件：

```text
/data/shixun/zhz/agent/data/skill_demo/project_intro.txt
```

网页输入：

```text
请读一下服务器上的 /data/shixun/zhz/agent/data/skill_demo/project_intro.txt，然后用三句话介绍这个项目。
```

网页直接看到：Agent 根据文件中的“项目名称、服务对象、主要功能”生成介绍。

**这是 file_reader 确实读取了指定文件的证据：**

```text
/data/shixun/zhz/agent/outputs/B2/web_evidence/<run_id>/sessions/<chat_id>/turns/turn_002/tool_messages.json
```

### 3.3 local_file_search：在本地目录搜索文件

要搜索的目录：

```text
/data/shixun/zhz/agent/data/skill_demo/
```

网页输入：

```text
请在服务器的 /data/shixun/zhz/agent/data/skill_demo 目录里找一找哪些文件提到了“长期记忆”，把最相关的文件和内容告诉我。
```

网页直接看到：搜索结果包含 `project_intro.txt` 或 `memory_notes.md`，并显示相关内容片段。

**这是 local_file_search 搜索结果和相关度分数的证据：**

```text
/data/shixun/zhz/agent/outputs/B2/web_evidence/<run_id>/sessions/<chat_id>/turns/turn_003/tool_messages.json
```

### 3.4 table_analyzer：分析简单成绩表

要分析的源文件：

```text
/data/shixun/zhz/agent/data/skill_demo/student_scores.csv
```

网页输入：

```text
请帮我看看 /data/shixun/zhz/agent/data/skill_demo/student_scores.csv，一共有多少名学生？再告诉我各科的平均分和最高分。
```

网页直接看到：学生人数、语文/数学/英语的平均分和最高分。用户不需要了解 `max_rows_preview`、`describe` 等内部参数。

**这是 table_analyzer 表格统计结果的证据：**

```text
/data/shixun/zhz/agent/outputs/B2/web_evidence/<run_id>/sessions/<chat_id>/turns/turn_004/tool_messages.json
```

### 3.5 format_converter：把文字保存为 JSON

网页输入：

```text
请把下面的信息整理成 JSON 文件，文件名叫 student_profile.json：
姓名：小林
班级：智能体一班
任务：Agent 验收
```

网页直接看到：整理后的 JSON 内容。

**这是 format_converter 调用结果的证据：**

```text
/data/shixun/zhz/agent/outputs/B2/web_evidence/<run_id>/sessions/<chat_id>/turns/turn_005/tool_messages.json
```

**这是 format_converter 实际生成的文件：**

```text
/data/shixun/zhz/agent/outputs/B2/web_evidence/<run_id>/sessions/<chat_id>/turns/turn_005/student_profile.json
```

### 3.6 read_and_convert：读取文件后转换格式

要读取的源文件：

```text
/data/shixun/zhz/agent/data/skill_demo/project_intro.txt
```

网页输入：

```text
请读取 /data/shixun/zhz/agent/data/skill_demo/project_intro.txt，并把内容整理成 Markdown 清单。
```

网页会直接显示读取和转换后的内容，因此不需要再生成额外的“功能说明文档”。

**这是 read_and_convert 复合 Skill 的执行证据，里面能看到 `file_reader → format_converter` 两个步骤：**

```text
/data/shixun/zhz/agent/outputs/B2/web_evidence/<run_id>/sessions/<chat_id>/turns/turn_006/tool_messages.json
```

**这是转换后实际生成的 Markdown 文件：**

```text
/data/shixun/zhz/agent/outputs/B2/web_evidence/<run_id>/sessions/<chat_id>/turns/turn_006/converted.md
```

### 3.7 analyze_and_convert：分析表格后转换格式

要分析的源文件：

```text
/data/shixun/zhz/agent/data/skill_demo/student_scores.csv
```

网页输入：

```text
请分析 /data/shixun/zhz/agent/data/skill_demo/student_scores.csv，并把分析结果整理成一份 Markdown 报告。
```

网页会直接显示表格分析和 Markdown 报告，因此不需要额外编写证明文档。

**这是 analyze_and_convert 复合 Skill 的执行证据，里面能看到 `table_analyzer → format_converter` 两个步骤：**

```text
/data/shixun/zhz/agent/outputs/B2/web_evidence/<run_id>/sessions/<chat_id>/turns/turn_007/tool_messages.json
```

**这是转换后实际生成的 Markdown 报告：**

```text
/data/shixun/zhz/agent/outputs/B2/web_evidence/<run_id>/sessions/<chat_id>/turns/turn_007/converted.md
```

### 3.8 code_executor：运行一段简单 Python

网页输入：

```text
请运行一小段 Python，输出 1 到 10 的平方，并把运行结果告诉我。
```

网页直接看到：Python 标准输出以及安全沙箱执行结果，不需要额外生成文件。

**这是 code_executor 执行代码、stdout 和资源限制的证据：**

```text
/data/shixun/zhz/agent/outputs/B2/web_evidence/<run_id>/sessions/<chat_id>/turns/turn_008/tool_messages.json
```

### 3.9 network_search：搜索公开信息

网页输入：

```text
请搜索一下 OpenAI，给我两条结果的标题和链接。
```

9 Skill 隔离验收网页使用 mock 搜索，保证现场不受网络波动影响；完整 Agent 网页可以使用 SerpApi 真实搜索。

**这是 network_search 查询、搜索来源和结果列表的证据：**

```text
/data/shixun/zhz/agent/outputs/B2/web_evidence/<run_id>/sessions/<chat_id>/turns/turn_009/tool_messages.json
```

## 4. 运行完 9 个 Skill 后，怎样找到确切路径

先在启动网页的终端按 `Ctrl+C`，再执行：

```bash
cd /data/shixun/zhz/agent
RUN_ROOT=$(cat /data/shixun/zhz/agent/outputs/B2/web_evidence/LATEST_RUN.txt)
SESSION_DIR=$(cat "$RUN_ROOT/LATEST_SESSION.txt")
echo "$SESSION_DIR"
```

`echo` 会打印本次会话的服务器绝对路径，例如：

```text
/data/shixun/zhz/agent/outputs/B2/web_evidence/run_20260714_083000/sessions/chat_abcd1234
```

一次列出 9 个 Skill 的结果证据：

```bash
for n in 001 002 003 004 005 006 007 008 009; do
  echo "===== turn_$n ====="
  realpath "$SESSION_DIR/turns/turn_$n/tool_messages.json"
done
```

查看任意一项，例如文件读取和格式转换：

```bash
cat "$SESSION_DIR/turns/turn_002/tool_messages.json"
cat "$SESSION_DIR/turns/turn_005/tool_messages.json"
cat "$SESSION_DIR/turns/turn_005/student_profile.json"
```

每个 `turn_*` 目录还会自动包含以下公共证据，不需要另外生成：

| 文件 | 代表的证据 |
|---|---|
| `agent_trace.html` | 本轮完整的“模型判断 → 调用 Skill → 使用结果回答”过程 |
| `messages.json` | System、Human、AI、Tool 四类消息 |
| `tool_messages.json` | 本轮 Skill 的真实结构化返回值 |
| `tool_call_log.jsonl` | Skill 名称、输入参数、状态、耗时、重试和缓存 |
| `llm_calls/` | 本地模型原始输出和标准 AIMessage |
| `final_answer.md` | 网页最终回答 |

## 5. 只有这些功能需要终端补充证据

9 个 Skill 的正常能力、两个复合 Skill 和普通 `LLM → Tool → LLM` 循环，在网页上已经能直接看到，不需要再为它们生成额外说明文档。

以下功能不适合在普通网页中故意触发，因此运行一次统一脚本：

```bash
cd /data/shixun/zhz/agent
RUN_ID=terminal_$(date +%Y%m%d_%H%M%S)
bash scripts/run_module_evidence.sh "$RUN_ID"
echo "$RUN_ID"
```

**B1：中断后从 checkpoint 恢复的证据：**

```text
/data/shixun/zhz/agent/outputs/B1/<RUN_ID>/checkpoint_resume/checkpoint_resume_evidence.json
```

**B1：批量执行任务的证据：**

```text
/data/shixun/zhz/agent/outputs/B1/<RUN_ID>/batch/batch_report.json
```

**B2：错误码和资源限制的补充证据：**

```text
/data/shixun/zhz/agent/outputs/B2/<RUN_ID>/error_cases/skill_run_log.jsonl
/data/shixun/zhz/agent/outputs/B2/<RUN_ID>/advanced/skill_run_log.jsonl
```

**B3：自动 schema、幂等缓存、重试和调用统计的证据：**

```text
/data/shixun/zhz/agent/outputs/B3/<RUN_ID>/advanced/b3_auto_schema_from_python.json
/data/shixun/zhz/agent/outputs/B3/<RUN_ID>/advanced/b3_tool_call_stats.json
```

**B4：Plan-and-Execute 规划、执行和重规划的证据：**

```text
/data/shixun/zhz/agent/outputs/B4/<RUN_ID>/plan_execute/plan.json
/data/shixun/zhz/agent/outputs/B4/<RUN_ID>/plan_execute/plan_state.json
/data/shixun/zhz/agent/outputs/B4/<RUN_ID>/plan_execute/plan_execute_trace.jsonl
```

**B5：向量检索、记忆更新和冲突处理的证据：**

```text
/data/shixun/zhz/agent/outputs/B5/<RUN_ID>/advanced/b5_vector_search.json
/data/shixun/zhz/agent/outputs/B5/<RUN_ID>/advanced/b5_memory_update_result.json
/data/shixun/zhz/agent/outputs/B5/<RUN_ID>/advanced/b5_bad_memory_effect_analysis.json
```

将 `<RUN_ID>` 换成刚才 `echo "$RUN_ID"` 打印的值即可。

## 6. 训练资产禁止删除

下面四个目录保存 SFT/DPO 数据、训练 checkpoint、adapter 和复现报告，不是临时验收输出：

```text
/data/shixun/zhz/agent/outputs/search_post_training_lab_serpapi_150/
/data/shixun/zhz/agent/outputs/search_tool_lora_serpapi_150_lora/
/data/shixun/zhz/agent/outputs/search_tool_dpo_serpapi_150_lora/
/data/shixun/zhz/agent/outputs/paper_reproduction_evidence/
```

任何清理操作都不要删除以上目录。

如果只清理网页验收记录，使用项目提供的定向清理脚本：

```bash
bash scripts/cleanup_acceptance_demo.sh --dry-run
bash scripts/clean_b2_b3_evidence.sh --dry-run
```

确认预览内容只包含 B1/B2/B3 验收目录后，再执行实际清理。
