# B4 本地 LLM 适配层函数说明

本文档说明 `code/b4_local_agent_llm.py` 中每个常量和函数的职责。B4 的核心任务是把 B1 传入的 `messages + tools_schema + model_config` 转换成统一的项目 AIMessage：

```json
{
  "role": "assistant",
  "content": "...",
  "tool_calls": []
}
```

B4 支持三条生成路径：

- `mock`：规则生成，不加载真实模型。
- `prompt_json`：把工具 schema 注入 prompt，让模型输出 JSON。
- `native_tools`：使用 tokenizer 原生 tools/chat-template 能力。

同步后的版本还支持 reflection 自修复：当 B1 检测到解析失败、工具失败或提前回答时，B4 可以先生成结构化反思，再临时注入 prompt 重新决策。

## 1. 顶层常量

### `PARSE_ERROR_CONTENT`

当模型输出无法解析成有效 AIMessage 时，B4 返回的兜底中文错误文本：

```text
模型输出解析失败，无法生成有效工具调用或最终回答。
```

### `_MODEL_CACHE`

进程内模型缓存。key 由模型路径、tokenizer 路径、adapter 路径、dtype、device_map、max_memory 等组成，value 是 `(tokenizer, model)`。

作用是避免同一服务进程内每轮对话重复加载大模型。

### `FAILURE_TYPES`

reflection 可识别的失败类型集合：

- `PARSE_ERROR`
- `TOOL_SCHEMA_ERROR`
- `TOOL_EXEC_ERROR`
- `EMPTY_TOOL_RESULT`
- `FINAL_VERIFY_ERROR`
- `LOOP_STUCK`
- `PREMATURE_ANSWER`

当前 B1 主要使用 `PARSE_ERROR`、`TOOL_SCHEMA_ERROR`、`TOOL_EXEC_ERROR`、`PREMATURE_ANSWER`。

### `_REFLECTION_MARKER`

值为 `[B4_REFLECTION]`，用于在临时 system message 中标记 reflection JSON。`_reflection_from_messages()` 会用它反向提取 reflection。

## 2. JSON 与配置基础工具

### `safe_json_loads(text)`

解析模型输出中的 JSON object。

它比 `json.loads()` 更宽松：

- 接受普通 JSON object。
- 接受 markdown fence 包裹的 JSON，例如 ```json ... ```。
- 如果文本前面有少量说明，会从第一个 `{` 开始尝试 `raw_decode()`。

主要用于 reflection 输出解析，也可处理模型偶尔夹带前缀文本的情况。

### `_load_model_config(model_config)`

读取 YAML 模型配置文件，返回：

```python
(config_path, config_dict)
```

如果 YAML 顶层不是 object，会抛出错误。

### `_artifact_paths(artifact_dir, stem)`

计算一次 B4 调用要写的三个产物路径：

- `{stem}_raw_model_output.json`
- `{stem}_ai_message.json`
- `llm_run_log.jsonl`

`stem` 为空时不加前缀。

### `_extract_tool_result(message)`

从 ToolMessage 的 `content` 字段解析 SkillResult JSON。

如果 `content` 不是合法 JSON object，会抛 `ValueError`。

### `_three_points(text)`

把文本按换行和中英文句末标点粗略切分，取前三个不重复要点。用于 mock 模式下把文件内容等工具结果转成简短答案。

如果不足三点，会补：

```text
工具结果未提供更多可提取内容
```

## 3. 工具可用性和搜索路由

### `_tool_available(tools_schema, name)`

检查当前工具 schema 中是否包含指定工具名。自动路由和 mock 工具选择都会用它避免调用不存在的工具。

### `_looks_like_network_search_request(text)`

判断用户文本是否显式像网络搜索请求。

当前匹配关键词包括：

- 中文：`网络搜索`、`联网搜索`、`网上`、`互联网`、`搜索一下`、`搜一下`、`查一下`、`最新`、`新闻`
- 英文：`web search`、`internet search`、`network_search`、`online`、`latest`、`news`

注意：它不是“陌生关键词自动搜索”策略，只是显式搜索/时效性关键词触发。

### `_network_search_provider()`

读取环境变量：

```bash
AGENT_NETWORK_SEARCH_PROVIDER
```

如果未设置，默认返回 `mock`。

### `_make_network_search_ai_message(query)`

构造一个标准 AIMessage，要求调用 `network_search`：

```json
{
  "content": "",
  "tool_calls": [
    {
      "id": "call_001",
      "name": "network_search",
      "args": {
        "query": "...",
        "top_k": 3,
        "provider": "...",
        "timeout": 8,
        "safe_search": true
      }
    }
  ]
}
```

### `_extract_arithmetic_expression(text)`

从用户文本中用正则提取可能的算术表达式，并取最长候选。

用于 mock 模式：当用户要求计算 `(128+72)*5/4` 时，mock 能稳定调用 `calculator`，而不是默认读文件。

### `_current_user_and_followups(messages)`

找到最后一条 user message，并返回：

```python
(current_user_text, messages_after_that_user)
```

主要用于判断当前轮是否已经执行过工具，以及修复网络查询里的年份。

### `_repair_temporal_network_queries(messages, ai_message)`

修复 `network_search` tool call 中丢失的年份。

逻辑：

1. 如果用户最新消息明确包含 `20xx` 年份，则使用这个年份。
2. 如果用户说“今天/今年/最新/current/latest”等相对时间，则从 system prompt 中的 `Current date: YYYY-MM-DD` 提取年份。
3. 如果模型生成的搜索 query 没带目标年份，就追加或替换年份。

返回修复记录列表，用于写入 raw artifact。

### `_route_network_search_request(messages, tools_schema)`

确定性网络搜索自动路由。

触发条件：

- 环境变量 `AGENT_AUTO_ROUTE_SEARCH` 没被设为 `0/false/no`。
- 当前最后一条 user 后面还没有 ToolMessage。
- 用户文本命中 `_looks_like_network_search_request()`。
- 当前 tool schema 中有 `network_search`。

命中后直接返回 `_make_network_search_ai_message()`。这条路径绕过真实模型，主要用于验收稳定性和兜底。

### `_network_search_followup(messages)`

当最后一条消息是 `network_search` ToolMessage 时，把搜索结果格式化成最终回答。

成功时输出：

- query
- provider
- 前 3 条 title / URL / snippet

失败时输出工具错误。

### `_network_search_error_followup(messages)`

只在搜索 ToolMessage 失败时触发，内部复用 `_network_search_followup()`。当 deterministic route 关闭时，B4 仍可用它对搜索失败做兜底格式化。

## 4. Reflection 提取与约束决策

### `_reflection_from_messages(messages)`

从临时 system message 中查找 `[B4_REFLECTION]` 标记，并解析后面的 reflection JSON。

如果没有 reflection 或解析失败，返回 `None`。

### `_tool_definition(tools_schema, name)`

从 tool schema 中查找某个工具的 `function` 定义。

用于 reflection 约束决策时确认工具存在，以及过滤参数。

### `_decision_from_reflection(reflection, tools_schema)`

把 reflection 里的 `next_action` 转换成强制工具调用 AIMessage。

仅当满足以下条件时返回 AIMessage：

- `next_action.type == "call_tool"`
- `preferred_tool` 是当前 schema 中存在的工具。
- `required_args_hint` 覆盖该工具所有 required 参数。

否则返回 `None`。

这用于两个地方：

- mock 模式看到 reflection 后直接按 reflection 修复。
- `generate_with_reflection()` 中，如果模型反思后仍没调用工具，可以强制执行 reflection 指定的合法工具调用。

## 5. Mock 生成路径

### `_mock_generate(messages, tools_schema=None)`

不加载真实模型的规则生成器，用于测试、CI、无 GPU 环境和 deterministic demo。

主要行为：

1. 如果 messages 中有 reflection，则优先按 `_decision_from_reflection()` 生成修复工具调用。
2. 如果当前轮还没有 ToolMessage：
   - 显式网络搜索请求 -> `network_search`
   - 发现算术表达式且有 calculator -> `calculator`
   - 否则默认读取 `docs/...` 路径，没找到路径时读 `docs/agent_intro.txt`
3. 如果已有 ToolMessage：
   - 工具失败 -> 返回错误文本
   - calculator 成功 -> 返回计算结果
   - network_search 成功 -> 格式化前三条搜索结果
   - 其他工具成功 -> 从结果内容提取三点摘要

## 6. 模型输出解析

### `_parse_tool_calls_fragment(raw_text, original_error)`

当模型输出不是完整 JSON，但文本里出现 `"tool_calls":[...]` 片段时，尝试截取并解析 tool_calls 数组。

用于修复这类坏输出：

```text
some text {"tool_calls":[...]} trailing text
```

成功时返回：

```python
{"content": "", "tool_calls": tool_calls}
```

### `_parse_json_with_backtick_tail(raw_text, original_error)`

当模型输出前半段是合法 JSON，但末尾多了反引号、引号、markdown fence 或工具标签时，容忍这些尾巴。

例如：

```text
{"content":"ok","tool_calls":[]}```
```

### `_candidate_to_message(candidate)`

把解析出的 JSON object 转成项目 AIMessage，并做严格校验。

规则：

- 顶层 key 只能是 `content` 和 `tool_calls`。
- 必须通过 `validate_ai_message()`。
- 不能同时有最终回答和工具调用；如果同时有，会清空 `content`，强制先执行工具。
- 不能既没有 content 又没有 tool_calls。

返回：

```python
(parsed_candidate, ai_message)
```

### `_parse_model_output(raw_text)`

模型输出解析总入口。

尝试顺序：

1. `json.loads(raw_text.strip())`
2. `_parse_json_with_backtick_tail()`
3. `_parse_tool_calls_fragment()`
4. `_candidate_to_message()`

失败会抛异常，由 `generate_ai_message()` 转成 parse error。

## 7. 模型加载与缓存

### `_dtype_value(torch_module, configured)`

把配置字符串转成 torch dtype：

- `auto`
- `bfloat16`
- `float16`
- `float32`

不支持的值会报错。

### `_model_cache_key(...)`

把模型路径、tokenizer 路径、adapter 路径、local_only、trust_remote_code、dtype、device_map、max_memory 等转换成可 hash 的缓存 key。

### `_load_model_bundle(...)`

加载 tokenizer 和模型，并可加载 LoRA adapter。

流程：

1. 用 `_model_cache_key()` 查 `_MODEL_CACHE`。
2. 缓存命中则返回。
3. `AutoTokenizer.from_pretrained()` 加载 tokenizer。
4. `AutoModelForCausalLM.from_pretrained()` 加载模型。
5. 如果配置了 `lora_adapter_path`，使用 `PeftModel.from_pretrained()` 加载 adapter。
6. 写入 `_MODEL_CACHE`。

注意：这里使用 `torch_dtype=dtype` 传给 transformers。

## 8. Prompt JSON 生成路径

### `_build_prompt_messages(messages, tools_schema)`

构造 prompt JSON 模式的实际 prompt messages。

它会：

- 深拷贝原 messages。
- 把全部 tools schema 追加到 system prompt。
- 追加严格 JSON 输出格式说明。
- 在最新 user message 后追加 envelope reminder。
- 如果最后一条消息是 ToolMessage，再追加一条 user reminder，要求模型基于工具结果输出最终回答，不要重复调用已完成工具。

目标是让模型输出二选一 schema：

```json
{"content":"final answer text","tool_calls":[]}
```

或：

```json
{"content":"","tool_calls":[{"id":"call_001","name":"file_reader","args":{"path":"docs/agent_intro.txt"}}]}
```

### `_prompt_json_generate(config_path, config, messages, tools_schema)`

prompt JSON 模式的真实模型调用。

流程：

1. 导入 `torch` 和 transformers。
2. 读取模型路径、tokenizer 路径、LoRA adapter、dtype、device_map 等配置。
3. 调用 `_load_model_bundle()`。
4. 调用 `_build_prompt_messages()` 注入工具 schema 和 JSON 格式要求。
5. 使用 tokenizer `apply_chat_template()` 编码。
6. 调用 `model.generate()`。
7. 只解码新生成 token。
8. 返回 `(raw_text, usage)`。

返回的 `raw_text` 还不是 AIMessage，后续由 `_parse_model_output()` 解析。

### `_plain_text_generate(config_path, config, system_prompt, user_prompt)`

不使用 AIMessage 工具 envelope 的普通文本生成。

目前主要给 reflection 使用：

- system prompt 是 `prompts/reflection_prompt.txt`
- user prompt 是 `build_reflection_prompt()` 生成的失败分析 payload

它仍复用 `_load_model_bundle()`，但 generation 参数优先读取配置中的 `reflection.max_new_tokens` 和 `reflection.do_sample`。

## 9. Native Tools 生成路径

### `_native_message(message)`

把项目内部 message 格式转换成 tokenizer 原生 chat template 更接近的格式。

转换点：

- assistant 的 `tool_calls` 转成 `{"type": "function", "function": ...}`。
- tool message 增加 `tool_call_id` 和 `name`。

### `_native_parameter_value(raw, schema)`

把原生工具标记中解析出来的字符串参数按 JSON schema 类型转换：

- integer -> `int`
- number -> `float`
- boolean -> `true/false`
- array/object -> `json.loads`
- 其他 -> string

### `_parse_native_tools_output(raw_text, tools_schema)`

解析 native tools 模式下模型输出的工具调用标记。

支持的标记形态大致为：

```text
<tool_call>
  <function=tool_name>
    <parameter=arg_name>value</parameter>
  </function>
</tool_call>
```

它会：

- 校验工具名存在。
- 校验参数名存在。
- 按 schema 转换参数值。
- 生成项目格式 tool_calls。
- 如果存在 tool call，则清空 content。

### `_native_tools_generate(config_path, config, messages, tools_schema)`

native tools 模式的真实模型调用。

流程和 `_prompt_json_generate()` 类似，但差异是：

- messages 先通过 `_native_message()` 转换。
- `tokenizer.apply_chat_template()` 传入 `tools=tools_schema`。
- 输出由 `_parse_native_tools_output()` 解析，而不是要求模型输出 JSON object。

## 10. B4 主入口

### `generate_ai_message(model_config, messages, tools_schema, mode="prompt_json", artifact_dir=None, artifact_stem=None)`

B1 调用 B4 的主入口。

输入：

- `model_config`：模型 YAML 路径。
- `messages`：当前对话消息。
- `tools_schema`：B3 导出的工具 schema。
- `mode`：`mock`、`prompt_json` 或 `native_tools`。
- `artifact_dir` / `artifact_stem`：可选产物目录和文件名前缀。

主要分支：

#### `mode == "mock"`

直接调用 `_mock_generate()`。

#### `mode == "prompt_json"`

先读取配置：

```yaml
tool_calling:
  deterministic_network_routes: true/false
```

如果 deterministic route 开启：

1. 先尝试 `_route_network_search_request()`。
2. 如果最后一条是 network_search ToolMessage，尝试 `_network_search_followup()`。
3. 如果命中 deterministic 结果，就不调用模型。

否则调用 `_prompt_json_generate()` 让模型自己判断是否调用工具，再用 `_parse_model_output()` 解析。

如果解析失败但当前是 network_search ToolMessage，可用 `_network_search_followup()` 兜底生成最终回答。

#### `mode == "native_tools"`

调用 `_native_tools_generate()`，再用 `_parse_native_tools_output()` 解析。

#### 统一后处理

无论哪种模式，成功后都会：

- 调用 `_repair_temporal_network_queries()` 修复搜索 query 年份。
- 写 raw model output、AIMessage 和 `llm_run_log.jsonl`。
- 返回：

```python
{
    "ai_message": ai_message,
    "status": status,
    "error": error,
    "usage": usage,
}
```

## 11. Reflection 辅助函数

### `_available_tool_names(tools_schema)`

从 tools schema 提取所有工具名，返回字符串列表。

### `_latest_user_text(messages)`

从 messages 倒序找到最后一条 user 内容。

### `_fallback_reflection(messages, tools_schema, failure_event, parse_error=None)`

规则版 reflection 生成器。当 mode 是 `mock`，或者真实 reflection 输出解析失败时使用。

它会根据失败类型构造：

- `failure_type`
- `root_cause`
- `repair_strategy`
- `next_action`
- `constraints`

典型修复：

- 文件不存在 -> 改用 `local_file_search` 查找可能路径。
- 工具 schema 错误 -> 从可用工具和用户文本重建参数。
- 提前回答 -> 根据用户请求改为先调用 `file_reader` / `local_file_search` / `calculator`。
- JSON 解析失败 -> 要求重新输出合法 AIMessage JSON。

### `_normalize_reflection(reflection, failure_event)`

校验并标准化 reflection object。

要求：

- `root_cause` 和 `repair_strategy` 是非空字符串。
- `next_action.type` 是 `call_tool/final_answer/ask_user/stop` 之一。
- `required_args_hint` 是 object。
- `avoid_repeating` 是 array。
- `constraints` 是 string array。

同时会用 `failure_event.failure_type` 覆盖 reflection 中的 failure_type，保证记录一致。

### `build_reflection_prompt(messages, tools_schema, last_ai_message, failure_event)`

构造给 reflection 模型看的 user prompt。

内容是一个 JSON payload，包含：

- 当前 messages
- tools_schema
- last_ai_message
- failure_event

前面加一句：

```text
Analyze this failure and output the reflection JSON now:
```

### `inject_reflection_message(messages, reflection)`

把 reflection 作为临时 system prompt 注入 messages。

规则：

- 如果原本有 system message，就追加到第一条 system content 后。
- 如果没有 system message，就插入一条新的 system message。
- 使用深拷贝，不修改原 messages。
- 内容中包含 `_REFLECTION_MARKER`，方便 mock 和后续逻辑识别。

### `reflect_on_failure(...)`

reflection 生成入口。

输入包括模型配置、messages、tools_schema、last_ai_message、failure_event、mode 和 artifact 参数。

流程：

1. 校验 `failure_event.failed`。
2. 读取模型配置和 `prompts/reflection_prompt.txt`。
3. 调用 `build_reflection_prompt()`。
4. 如果 `mode == "mock"`，使用 `_fallback_reflection()`。
5. 否则调用 `_plain_text_generate()` 让本地模型输出 reflection JSON。
6. 用 `safe_json_loads()` 和 `_normalize_reflection()` 解析校验。
7. 如果真实模型 reflection 解析失败，回退 `_fallback_reflection()`。
8. 可选写 `raw_reflection_output.txt` 和 `reflection.json`。

返回：

```python
{
    "reflection": reflection,
    "raw_output": raw_output,
    "usage": usage,
}
```

### `generate_with_reflection(...)`

B1 在失败后调用的 B4 reflection 总入口。

流程：

1. 调用 `reflect_on_failure()` 得到 reflection。
2. 调用 `inject_reflection_message()` 临时注入 reflection。
3. 调用 `generate_ai_message()` 重新生成 AIMessage。
4. 如果重新生成结果没有 tool_calls，但 reflection 指定了合法 `call_tool`，则用 `_decision_from_reflection()` 强制生成工具调用。
5. 把 `reflection`、`reflection_usage`、`reflection_enforced` 附加到返回结果。

这条路径不会把 reflection message 写回 B1 的持久 messages；它只影响这一次修复生成。

## 12. CLI 入口

### `build_parser()`

定义命令行参数：

- `--model_config`
- `--messages`
- `--tools_schema`
- `--mode`
- `--outdir`

### `main(argv=None)`

命令行入口。

流程：

1. 解析参数。
2. 读取 messages 和 tools_schema JSON。
3. 调用 `generate_ai_message()`。
4. 输出生成的 `ai_message.json` 路径。
5. 出错时打印 `fatal: ...` 并返回 1。

## 13. 常见调用关系

### B1 正常一轮调用

```text
B1 run_agent
  -> B4 generate_ai_message
    -> prompt_json:
       -> _route_network_search_request?  可选
       -> _prompt_json_generate
       -> _parse_model_output
       -> _repair_temporal_network_queries
  -> B3 execute_tool_calls 或最终回答
```

### B1 发现工具失败后的 reflection 调用

```text
B1 detect_tool_failure
  -> B4 generate_with_reflection
    -> reflect_on_failure
      -> build_reflection_prompt
      -> _plain_text_generate 或 _fallback_reflection
      -> _normalize_reflection
    -> inject_reflection_message
    -> generate_ai_message
    -> _decision_from_reflection?  可选强制修复
```

### Mock 验收路径

```text
generate_ai_message(mode="mock")
  -> _mock_generate
    -> reflection 修复?
    -> network_search 自动路由?
    -> calculator 表达式?
    -> file_reader 默认?
    -> ToolMessage 后格式化最终回答
```

## 14. 和配置文件的关系

常用配置字段：

```yaml
model:
  model_name_or_path: ...
  tokenizer_name_or_path: ...
  lora_adapter_path: ...
  local_files_only: true
  trust_remote_code: true
  torch_dtype: bfloat16
  device_map: auto
  max_memory: ...

generation:
  max_new_tokens: 1024
  do_sample: false

tool_calling:
  mode: prompt_json
  deterministic_network_routes: false

reflection:
  max_new_tokens: 512
  do_sample: false
```

其中 `deterministic_network_routes: false` 表示跳过 `_route_network_search_request()`，让模型自己根据 prompt 和 tools_schema 判断是否调用 `network_search`。

## 15. 维护提示

- 如果要加新的确定性搜索策略，优先改 `_looks_like_network_search_request()` 或 `_route_network_search_request()`。
- 如果要加强“陌生实体自动搜索”，建议新增独立函数，不要把所有逻辑塞进 `_looks_like_network_search_request()`。
- 如果模型经常输出坏 JSON，优先检查 `_build_prompt_messages()` 的格式约束和 `_parse_model_output()` 的容错边界。
- 如果 reflection 修复不符合预期，先看 `reflection.json`、`raw_reflection_output.txt`、`trace.json` 中的 `failure_event`。
- 如果 LoRA adapter 加载失败，检查 `_load_model_bundle()` 的 `lora_adapter_path`、`peft` 是否安装、adapter 文件是否存在。
