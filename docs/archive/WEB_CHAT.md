# Agent Web 对话界面

## 启动

```bash
cd /data/shixun/zhz/agent
bash scripts/run_agent_web.sh 0 7860
```

- 第一个参数是 GPU 编号；
- 第二个参数是端口；
- 默认监听 `0.0.0.0`，页面地址通常为 `http://219.216.64.100:7860`；
- `Ctrl+C` 停止服务。

如果实验室网络未开放 7860 端口，可在本机创建 SSH 隧道：

```bash
ssh -L 7860:127.0.0.1:7860 shixun@219.216.64.100
```

随后打开 `http://127.0.0.1:7860`。此时服务器可改为只监听本地：

```bash
bash scripts/run_agent_web.sh 0 7860 127.0.0.1
```

## 界面功能

- 左侧历史记录：新建、切换和恢复历史会话；
- 中间消息流：普通问答、工具状态和错误状态；
- 快捷任务：联网搜索、文件读取、表格分析、计算器；
- Skills 面板：展示 `advanced_tools` 的九个工具；
- 内部证据：每轮可直接打开可视化轨迹、完整消息、工具结果、Trace 和记忆召回；
- 长期记忆：新会话仍可由 B5 自动召回旧会话的相关内容；
- 动态日期：按 `Asia/Shanghai` 注入当前日期，处理“今天/今年/latest”等问题。

## 文件位置

```text
outputs/web_chat/
  system/
    tools_schema.json
  sessions/
    chat_YYYYMMDD_HHMMSS_xxxxxx/
      session.json
      turns/
        turn_001/
          agent_trace.html
          messages.json
          tool_messages.json
          selected_memory.json
          trace.json
          final_answer.md
```

## 清理

只删除 Web/终端演示输出，不删除记忆：

```bash
bash scripts/cleanup_acceptance_demo.sh
```

单独删除运行时聊天记忆：

```bash
bash scripts/cleanup_chat_memory.sh
```
