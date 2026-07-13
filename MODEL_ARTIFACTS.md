# 模型与运行产物说明

本仓库只保存 Agent 核心源码、配置、样例数据、文档和测试，不提交基础模型、
LoRA/DPO 权重、运行输出、长期记忆或真实 API Key。

服务器项目使用以下外部产物：

```text
基础模型：/data/shixun/models/qwen/Qwen3.5-4B
Search LoRA：outputs/search_tool_lora_serpapi_150_lora/adapter_model.safetensors
Search DPO：outputs/search_tool_dpo_serpapi_150_lora/adapter_model.safetensors
```

最终 adapter 的 SHA-256：

```text
Search LoRA  87b7f1e34338215d1e18b60cc04cbf75d878afcd17ba0f9009ffce2c4e10fb77
Search DPO   ccca03cf7876efb214aa6b08394e2ba2913ffe78b8d1031d5ecf58a616454bb2
```

在其他环境运行时，请准备对应模型和 adapter，并修改 `configs/model*.yaml`
中的路径。联网搜索配置可从 `.agent_search_env.example` 复制，真实密钥只能保存在
未跟踪的 `.agent_search_env` 中。
