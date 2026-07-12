# 现场验收：一键交互与证据定位

需要 GPT 风格的可视化对话框和左侧历史记录时，运行 `bash scripts/run_agent_web.sh 0 7860`，详细说明见 `WEB_CHAT.md`。

## 1. 一键启动

```bash
cd /data/shixun/zhz/agent
bash scripts/run_acceptance_demo.sh 0
```

参数 `0` 是 GPU 编号。脚本自动加载 Qwen3.5-4B、搜索 DPO adapter、九个高级 Skill、SerpApi、长期记忆和统一提示词。

## 2. 建议现场问题

```text
请使用 calculator 计算 23*17+9。
请读取本地文件 docs/agent_intro.txt，并总结三个要点。
请分析本地表格 tables/results.csv，给出行列数量和数值统计。
请联网搜索 Python 当前最新稳定版本，并引用来源标题和 URL。
/memory
/exit
```

## 3. 固定输出位置

每次演示写入：

```text
outputs/acceptance_demo/sessions/chat_YYYYMMDD_HHMMSS/
```

最新一次始终位于：

```text
outputs/acceptance_demo/latest/
```

关键结构：

```text
latest/
  00_skill_catalog/tools_schema.json
  01_chat/turn_001/
    agent_trace.html
    llm_calls/*raw_model_output.json
    tool_messages.json
    messages.json
    selected_memory.json
    trace.json
    final_answer.md
```

- B1：`messages.json`、`trace.json`；
- B2/B3：`tools_schema.json`、`tool_messages.json`、`tool_call_log.jsonl`；
- B4：`llm_calls/*raw_model_output.json`，其中记录 Qwen 基座和 DPO adapter；
- B5：`selected_memory.json`、`saved_memory.json`；
- 全链路：`agent_trace.html`。

## 4. 一键清理练习演示

预览：

```bash
bash scripts/cleanup_acceptance_demo.sh --dry-run
```

正式清理：

```bash
bash scripts/cleanup_acceptance_demo.sh
```

该脚本只清理 `outputs/acceptance_demo/` 和临时格式转换输出，不会修改任何长期记忆、对话记忆或记忆索引。它不会删除：

```text
outputs/search_post_training_lab_serpapi_150
outputs/search_tool_lora_serpapi_150_lora
outputs/search_tool_dpo_serpapi_150_lora
outputs/network_search_cache
outputs/paper_reproduction_evidence
```

## 5. 单独清理聊天记忆

输出清理和记忆清理彼此独立。先预览普通聊天记忆与长期记忆：

```bash
bash scripts/cleanup_chat_memory.sh --dry-run
```

确认后删除：

```bash
bash scripts/cleanup_chat_memory.sh
```

该脚本对普通聊天和验收聊天一视同仁，会删除运行时聊天产生的 compact long-term memory、详细 conversation memory 及相应索引项；它保留课程预置的 global memory 和 B5 固定验收样例，避免基础任务失效。
