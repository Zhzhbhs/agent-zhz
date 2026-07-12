# 2026 实训 B 方向项目审计（2026-07-11）

审计依据：`B方向_Agent智能体_说明文档.docx`、`2026实训B方向.pptx`，以及
Kimi K2 技术报告第 3 节 Post-Training。

## 结论

- B1-B5 基础要求：通过。
- B1-B5 进阶功能：均存在可运行实现；其中 B3 自动 schema、B1 中断恢复和
  B4 原生 tools 绑定在本次审计中发现并修复了实质问题。
- Kimi K2 第 3 节：完成了 B2/B3 范围内的课程规模复现，不是完整 K2 复现。
  工具规格/任务/rubric/轨迹/验证筛选/SFT/偏好优化有真实代码与训练证据；
  K2 精确 RL 目标、学习型闭环 self-critic、PTX 辅助损失及集群 RL 基础设施
  未按原规模复现。边界详见 `KIMI_K2_POST_TRAINING_MAPPING.md`。

## 基础要求验证

- B1：fixture、integrated、真实 `prompt_json` 完整闭环通过，真实运行产生 1 轮
  工具调用和 2 次 LLM 调用。
- B2：5 个基础 Skill 的正常样例全部通过；5 个异常样例分别产生结构化错误码。
- B3：schema 导出、参数校验、未知工具、缺少必填参数、B2 执行和 ToolMessage
  留痕均通过。
- B4：Qwen3.5-4B 真实 prompt 注入模式成功生成 tool call 和最终回答。
- B5：完整真实运行成功读取记忆、注入 B1、保存对话记忆并更新索引。

## 进阶要求验证与修复

- B1：多轮、批量、历史压缩、prompt 模板切换通过。checkpoint 现在记录 active
  user turn 和 pending B4-to-B3 stage；人工构造的中断点恢复后只有 1 条 user
  message、2 次 LLM 调用、1 轮工具执行。
- B2：TF-IDF 本地检索、复合 Skill、受限代码执行、错误码和资源限制通过。
- B3：修复 postponed annotations 导致自动 schema 把所有参数生成为 string 的
  问题；integer/boolean/array 现已正确生成。重试、缓存、统计通过。
- B4：新增 Qwen chat-template 原生 `tools` 参数、原生 `<tool_call>` 解析和真实
  token 统计；新增 `evaluate_tool_calling.py` 批量比较工具绑定/描述/模型。
- B5：关键词 top-k、hash-vector top-k、长度压缩、更新去重和错误记忆风险分析
  均可运行；它们是轻量课程实现，不等同于 embedding 服务或学习型摘要器。

## 真实模型对比

5 条工具选择任务的结果：

- Qwen3.5-4B，native tools：准确率 1.00，解析 5/5，平均输入 1149.6 tokens，
  平均输出 47.4 tokens。
- Qwen3.5-4B，prompt JSON + 完整描述：准确率 0.60，解析 4/5，平均输入
  1248.6 tokens，平均输出 42.8 tokens。
- Qwen3.5-4B，prompt JSON + name-only：准确率 0.60，解析 4/5，平均输入
  1119.6 tokens，平均输出 28.2 tokens。
- DeepSeek-R1-Qwen-7B 在 128-token 预算内未完成结构化工具输出：prompt JSON
  解析 0/5，native tools 直接回答 5/5 但工具选择准确率为 0。该结果说明模型/模板
  适配对工具调用成功率有明显影响。

## Kimi K2 课程规模证据

- 154 条搜索任务与真实 B3/B2 轨迹。
- 154 条 rubric/verifier reward 记录。
- 479 条 SFT train、53 条 eval、532 条 preference pairs。
- Qwen3.5-4B LoRA 和 DPO adapter 均真实训练 60 steps；trainer state 和 adapter
  推理证据保存在 `outputs/paper_reproduction_evidence/`。

## 主要验证产物

- `outputs/codex_audit_20260711/final_regression/full_prompt_json/`
- `outputs/codex_audit_20260711/full_native/`
- `outputs/codex_audit_20260711/B1_checkpoint_fixed/`
- `outputs/codex_audit_20260711/advanced_fixed/`
- `outputs/codex_audit_20260711/error_cases/`
- `outputs/codex_audit_20260711/real_tool_calling_compare/`
- `outputs/codex_audit_20260711/real_tool_calling_compare_deepseek/`

审计前版本已保留为相应文件的 `*.bak_codex_20260711`。
