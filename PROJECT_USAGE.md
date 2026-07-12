# Agent 项目统一使用说明

本文档是项目的统一使用入口，适合日常测试和现场验收。项目根目录为：

```text
/data/shixun/zhz/agent
```

当前网页演示使用 Qwen3.5-4B 基座模型、Search DPO LoRA、SerpApi、9 个高级 Skill 和跨会话长期记忆。

## 1. 最常用：启动可视化对话界面

登录服务器并进入项目：

```bash
ssh shixun@219.216.64.100
cd /data/shixun/zhz/agent
```

使用第 0 张 GPU、7860 端口启动：

```bash
bash scripts/run_agent_web.sh 0 7860
```

启动成功后，在浏览器打开：

```text
http://219.216.64.100:7860
```

脚本的三个可选参数依次为 GPU 编号、端口和监听地址。例如：

```bash
bash scripts/run_agent_web.sh 1 7861 0.0.0.0
```

首次启动需要加载模型，请等待终端出现服务启动信息。结束服务时，在启动它的终端按 `Ctrl+C`。

### 端口无法直接访问时

在自己的电脑上新开终端，建立 SSH 隧道：

```bash
ssh -L 7860:127.0.0.1:7860 shixun@219.216.64.100
```

服务器端改为只监听本机：

```bash
cd /data/shixun/zhz/agent
bash scripts/run_agent_web.sh 0 7860 127.0.0.1
```

然后在自己电脑的浏览器打开 `http://127.0.0.1:7860`。

## 2. 网页界面说明

- 左侧“新建对话”：创建新会话。
- 左侧历史记录：打开旧会话并继续提问。
- 左下角模型卡片：应显示 `Qwen3.5-4B + Search DPO`。
- “查看全部 Skills”：展示当前注册的 9 个工具及参数。
- 每轮回答下方“内部证据”：打开工具消息、执行轨迹、记忆召回和最终答案文件。
- 模型生成期间可以编辑下一条消息，但需等待本轮完成后再发送。
- 新会话会根据问题自动召回相关长期记忆，不需要沿用旧会话 ID。

如果页面看起来仍是旧版本，先按 `Ctrl+F5` 强制刷新。

## 3. 九个 Skill 的现场演示例子

建议逐条复制下面的“用户输入”到网页。为了让验收过程稳定，例子明确指定了要调用的 Skill。回答后检查消息下方的工具名称，再打开“内部证据”。

### 3.1 calculator：安全计算器

用户输入：

```text
请必须使用 calculator 计算 (128+72)*5/4，并告诉我计算结果。
```

预期：调用 `calculator`，结果为 `250`。

### 3.2 file_reader：读取本地文件

用户输入：

```text
请必须使用 file_reader 读取 docs/agent_intro.txt，并总结其中三个要点。
```

预期：读取 `data/docs/agent_intro.txt`，回答 Agent 的模型、工具、记忆和执行循环等内容。

### 3.3 local_file_search：本地文档检索

用户输入：

```text
请必须使用 local_file_search，在 docs 目录中搜索“工具调用和记忆”，返回最相关的 3 个本地文件及摘要。
```

预期：调用本地 TF-IDF 风格检索，返回 `data/docs` 下的路径、片段和相关度。

### 3.4 table_analyzer：表格分析

用户输入：

```text
请必须使用 table_analyzer 分析 tables/results.csv，告诉我行数、列数、列名，并给出数值列统计。
```

预期：读取 `data/tables/results.csv`，输出表格预览与统计结果。

### 3.5 format_converter：格式转换

用户输入：

```text
请必须使用 format_converter，把“模型负责推理；工具负责执行；记忆负责保存上下文”转换成 Markdown 列表，并生成文件 skill_summary.md。
```

预期：生成 Markdown 内容和文件；文件链接可从本轮“内部证据”中查看。

### 3.6 read_and_convert：读取并转换的复合 Skill

用户输入：

```text
请必须使用 read_and_convert，读取 docs/agent_intro.txt 并转换成 JSON 格式。
```

预期：一次复合调用完成 `file_reader -> format_converter` 两个步骤。

### 3.7 analyze_and_convert：分析并转换的复合 Skill

用户输入：

```text
请必须使用 analyze_and_convert，分析 tables/results.csv，并把完整分析报告转换成 Markdown。
```

预期：一次复合调用完成 `table_analyzer -> format_converter`，并返回报告文件。

### 3.8 code_executor：受限 Python 执行

用户输入：

```text
请必须使用 code_executor 执行一段 Python：计算并打印前 10 个斐波那契数，最后解释输出。
```

预期：在受限沙箱内执行短代码，工具结果包含 `stdout`、返回码和执行时间。不要演示读取系统敏感文件、联网或危险代码。

### 3.9 network_search：真实网络搜索

用户输入：

```text
请必须使用 network_search 搜索今天北京的天气，列出前 3 条来源的标题和网址，并注明检索日期。不要依靠模型记忆回答。
```

预期：调用 `network_search`，Provider 为 `serpapi`；结果包含标题、URL、摘要、`network_used` 或 `cache_hit`。搜索结果可能命中本地缓存，以节约 SerpApi 配额。

## 4. 推荐的现场验收顺序

1. 执行 `bash scripts/run_agent_web.sh 0 7860`，展示一键启动。
2. 打开网页，指出左侧历史记录、左下模型卡片和长期记忆状态。
3. 点击“查看全部 Skills”，展示 9 个工具。
4. 依次演示计算器、文件读取、表格分析、联网搜索。
5. 选择一个复合 Skill，说明 B2 的 Skill 组合能力。
6. 打开某轮“内部证据”，展示 B1 消息、B2/B3 工具执行、B4 模型输出和 B5 记忆召回。
7. 新建会话，询问旧会话中提供过的信息，展示跨会话长期记忆。

如果老师更喜欢终端交互，可运行：

```bash
cd /data/shixun/zhz/agent
bash scripts/run_acceptance_demo.sh 0
```

终端输入 `/memory` 查看记忆召回，输入 `/exit` 退出。该脚本最多运行 5 轮。

## 5. 输出、网页历史和长期记忆

网页数据结构：

```text
outputs/web_chat/
  system/tools_schema.json
  sessions/chat_*/
    session.json
    turns/turn_*/
      agent_trace.html
      messages.json
      tool_messages.json
      selected_memory.json
      trace.json
      final_answer.md
```

网页左侧历史记录来自 `outputs/web_chat/sessions`。删除这个目录会让网页历史消失。

跨会话长期记忆保存在：

```text
memory/conversations/
memory/long_term/
memory/memory_index.json
```

因此，网页历史和长期记忆是两套不同数据：网页历史被删除后，相关长期记忆仍可能被新会话召回。

## 6. 清理命令

### 6.1 先预览将删除的演示输出

```bash
cd /data/shixun/zhz/agent
bash scripts/cleanup_acceptance_demo.sh --dry-run
```

### 6.2 清理终端演示输出和网页历史

```bash
bash scripts/cleanup_acceptance_demo.sh
```

该命令会删除 `outputs/acceptance_demo`、`outputs/web_chat` 和临时格式转换文件，因此网页历史会消失；它不会删除长期记忆，也不会删除训练数据和模型。

### 6.3 单独清理运行时长期记忆

先预览：

```bash
bash scripts/cleanup_chat_memory.sh --dry-run
```

确认后执行：

```bash
bash scripts/cleanup_chat_memory.sh
```

长期记忆清理与输出清理是两个独立操作。验收前若要保留“跨会话记忆”演示，请不要运行长期记忆清理脚本。

## 7. 训练数据和模型：不要删除

普通清理脚本会保护以下关键目录：

```text
outputs/search_post_training_lab_serpapi_150/
outputs/search_tool_lora_serpapi_150_lora/
outputs/search_tool_dpo_serpapi_150_lora/
outputs/network_search_cache/
outputs/paper_reproduction_evidence/
```

其中包括 150 条搜索任务的数据生成结果、SFT/偏好数据、LoRA/DPO adapter、搜索缓存和论文方法复现证据。不要手工删除这些目录。

网页实际加载配置为：

```text
基础模型：/data/shixun/models/qwen/Qwen3.5-4B
DPO adapter：outputs/search_tool_dpo_serpapi_150_lora
模型配置：configs/model_dpo.yaml
```

## 8. 常见问题

### 8.1 提示 SERPAPI_API_KEY 未设置

确认项目根目录存在 `.agent_search_env`，其中设置了 `SERPAPI_API_KEY`。不要把 API Key 写入 Markdown、源码、训练数据或截图。

### 8.2 网络搜索没有发生

查看回答下方工具名称是否为 `network_search`，再打开 `tool_messages.json`。结果中的 `provider` 应为 `serpapi`；`cache_hit=true` 表示使用了此前真实搜索留下的缓存，不代表搜索工具没有运行。

### 8.3 左侧历史会话不能输入或模型卡片不见了

先按 `Ctrl+F5`。如仍未恢复，回到服务器终端按 `Ctrl+C`，重新运行网页启动命令，再强制刷新浏览器。

### 8.4 端口已被占用

换一个端口启动，例如：

```bash
bash scripts/run_agent_web.sh 0 7861
```

然后访问 `http://219.216.64.100:7861`。

### 8.5 如何确认用了训练后的模型

查看网页左下角模型卡片，或访问 `/api/config`。应显示 `Qwen3.5-4B + Search DPO` 以及 DPO adapter 路径。

## 9. 技术参考资料

为避免根目录文档过多，旧的分散说明、审计报告和训练报告统一保存在 `docs/archive/`。它们用于查看实现细节和论文对应关系；日常启动与验收以本文档为准。
