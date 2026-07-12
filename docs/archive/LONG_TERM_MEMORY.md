# 跨会话长期记忆

## 现在的行为

`agent_chat.py` 默认开启长期记忆。每次启动会生成独立的 `session_id`，每个成功
回合会同时执行两类保存：

1. 保存完整的 conversation memory，保留 messages、trace 和最终回答；
2. 更新一份紧凑的 long-term memory，保留用户问题、最终回答、工具名称、关键词
   和会话摘要。

当进程退出并重新启动后，B5 会根据新问题，从旧的 `long_term` 和
`conversation` 记忆中检索最相关的 top-k 文档，并将相关片段注入 B1 的 system
context。因此无需手工填写旧 `memory_id`。

## 推荐启动命令

```bash
cd /data/shixun/zhz/agent/code
CUDA_VISIBLE_DEVICES=0 /data/shixun/Anaconda3/envs/agent/bin/python agent_chat.py \
  --llm_mode native_tools \
  --memory_config ../configs/memory.yaml \
  --outdir ../outputs/my_chat
```

退出后再次执行同一命令会创建新的 session，但仍可自动召回旧 session。

如需显式续接同一个 session，可指定稳定 ID：

```bash
... agent_chat.py --session_id project_alpha --llm_mode native_tools
```

## 文件位置

- `memory/conversations/*.md`：完整回合记录。
- `memory/long_term/*.md`：适合检索和注入的长期摘要。
- `memory/long_term/*.json`：可重复更新的结构化会话记录。
- `memory/memory_index.json`：统一索引、关键词、时间和来源信息。
- 每次 B1 运行的 `selected_memory.json`：记录显式和自动召回了哪些记忆及分数。

## 控制开关

- `--no_auto_recall_memory`：禁止新会话自动检索旧记忆。
- `--memory_top_k N`：设置自动召回数量。
- `--no_long_term_memory`：禁止写入长期记忆。
- `--session_memory_window N`：当前交互进程中显式保留最近 N 个完整回合。
- `configs/memory.yaml`：控制总字符预算、单文档字符预算、记忆类型、最低相关分和
  时间新鲜度权重。

长期记忆会持久化用户输入和回答。如果内容敏感，应关闭长期记忆或定期清理对应
session 的文档及索引项。

