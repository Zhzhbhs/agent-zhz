# 本地 Agent 框架（2026 实训 B 方向）

本项目实现 B1–B5 本地 Agent 全链路，并提供 Qwen3.5-4B + Search DPO、9 个 Skill、SerpApi 网络搜索、工具执行轨迹、可视化对话和跨会话长期记忆。

GitHub 仓库仅包含可复现的核心源码、配置、样例数据、文档和测试。基础模型、
训练后的 adapter、运行输出和长期记忆不在仓库中，详见
[`MODEL_ARTIFACTS.md`](MODEL_ARTIFACTS.md)。

完整的启动方法、界面操作、每个 Skill 的演示例子、输出目录与清理说明，请阅读：

## [PROJECT_USAGE.md](PROJECT_USAGE.md)

B2/B3 网页验收、9 Skill 任务包和进阶证据一键生成：[`docs/B2_B3_WEB_EVIDENCE_GUIDE.md`](docs/B2_B3_WEB_EVIDENCE_GUIDE.md)

B4 失败反思与二次决策功能说明：[`docs/B4_REFLECTION.md`](docs/B4_REFLECTION.md)

B4 结构化 Plan-and-Execute 与实体感知检索路由：[`docs/B4_PLAN_ENTITY_ROUTING.md`](docs/B4_PLAN_ENTITY_ROUTING.md)

SerpApi 配置请复制 `.agent_search_env.example` 为 `.agent_search_env`，再填写真实
API Key；`.agent_search_env` 已被 Git 忽略。

最常用的网页启动命令：

```bash
cd /data/shixun/zhz/agent
bash scripts/run_agent_web.sh 0 7860
```

浏览器访问：

```text
http://219.216.64.100:7860
```

旧版专项说明、审计结论和训练报告统一保存在 [`docs/archive/`](docs/archive/README.md)，未被删除。
