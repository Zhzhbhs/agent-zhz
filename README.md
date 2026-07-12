# 本地 Agent 框架（2026 实训 B 方向）

本项目实现 B1–B5 本地 Agent 全链路，并提供 Qwen3.5-4B + Search DPO、9 个 Skill、SerpApi 网络搜索、工具执行轨迹、可视化对话和跨会话长期记忆。

完整的启动方法、界面操作、每个 Skill 的演示例子、输出目录与清理说明，请阅读：

## [PROJECT_USAGE.md](PROJECT_USAGE.md)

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
