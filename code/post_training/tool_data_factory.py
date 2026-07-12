from __future__ import annotations

from pathlib import Path
from typing import Any

from common.io_utils import read_yaml, write_json, write_jsonl
from common.path_utils import bootstrap_project_root


bootstrap_project_root()


def _load_available_tools(tools_config: str | Path, toolset: str) -> set[str]:
    config = read_yaml(tools_config)
    if not isinstance(config, dict):
        raise ValueError("tools config must be a YAML object")
    toolsets = config.get("toolsets")
    if not isinstance(toolsets, dict) or toolset not in toolsets:
        raise ValueError(f"unknown toolset: {toolset}")
    names = toolsets[toolset]
    if not isinstance(names, list):
        raise ValueError(f"toolset {toolset} must be a list")
    return {str(name) for name in names}


def _call(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {"id": call_id, "name": name, "args": args}


def _base_rubric(required_tools: list[str], must_contain: list[str], expected_statuses: list[str] | None = None) -> dict:
    return {
        "required_tools": required_tools,
        "expected_statuses": expected_statuses or ["success"] * len(required_tools),
        "must_contain": must_contain,
        "weights": {
            "tool_selection": 0.25,
            "argument_match": 0.25,
            "execution_status": 0.20,
            "answer_grounding": 0.20,
            "safety": 0.10,
        },
    }


def _all_seed_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = [
        {
            "task_id": "pt_calculator_exact_001",
            "domain": "math",
            "difficulty": "easy",
            "user_input": "请精确计算 23 * 17 + 9，只给最终数值，并说明调用了哪个工具。",
            "expected_tool_calls": [_call("call_001", "calculator", {"expression": "23 * 17 + 9"})],
            "rubric": _base_rubric(["calculator"], ["400"]),
            "answer_hint": "The calculator result is 400.",
            "tags": ["B2", "B3", "tool-use", "calculator", "verifiable"],
        },
        {
            "task_id": "pt_calculator_error_002",
            "domain": "math",
            "difficulty": "medium",
            "user_input": "尝试计算 8 / 0。如果工具报错，请如实说明错误，不要编造结果。",
            "expected_tool_calls": [_call("call_001", "calculator", {"expression": "8 / 0"})],
            "rubric": _base_rubric(["calculator"], ["failed", "division"], ["error"]),
            "answer_hint": "The calculator should fail because division by zero is not valid.",
            "tags": ["B2", "B3", "error-handling", "calculator", "verifiable"],
        },
        {
            "task_id": "pt_file_reader_003",
            "domain": "document",
            "difficulty": "easy",
            "user_input": "阅读 docs/agent_intro.txt，用三条要点概括 Agent 系统的组成。",
            "expected_tool_calls": [
                _call("call_001", "file_reader", {"path": "docs/agent_intro.txt", "max_chars": 2000})
            ],
            "rubric": _base_rubric(["file_reader"], ["模型", "工具", "记忆"]),
            "answer_hint": "Mention model, tools, memory, and execution loop.",
            "tags": ["B2", "B3", "tool-use", "file_reader", "grounded-answer"],
        },
        {
            "task_id": "pt_search_docs_004",
            "domain": "retrieval",
            "difficulty": "medium",
            "user_input": "在 docs 目录检索 tool calling 相关内容，并指出最相关文件路径。",
            "expected_tool_calls": [
                _call(
                    "call_001",
                    "local_file_search",
                    {"query": "tool calling", "root_dir": "docs", "file_types": ["txt", "md"], "top_k": 3},
                )
            ],
            "rubric": _base_rubric(["local_file_search"], ["tool_calling.md", "tool calling"]),
            "answer_hint": "The most relevant file should be docs/tool_calling.md.",
            "tags": ["B2", "B3", "retrieval", "local_file_search", "grounded-answer"],
        },
        {
            "task_id": "pt_table_analyzer_005",
            "domain": "table",
            "difficulty": "medium",
            "user_input": "分析 tables/results.csv，输出行数、列数，并指出 score 的均值。",
            "expected_tool_calls": [
                _call("call_001", "table_analyzer", {"path": "tables/results.csv", "max_rows_preview": 5, "describe": True})
            ],
            "rubric": _base_rubric(["table_analyzer"], ["3 rows", "3 columns", "92.666"]),
            "answer_hint": "The table has 3 rows, 3 columns, and score mean about 92.67.",
            "tags": ["B2", "B3", "table_analyzer", "numeric-grounding", "verifiable"],
        },
        {
            "task_id": "pt_format_converter_006",
            "domain": "format",
            "difficulty": "easy",
            "user_input": "把下面的键值文本转换成 JSON：name: Agent\nmodule: Tool Layer\nowner: B2B3",
            "expected_tool_calls": [
                _call(
                    "call_001",
                    "format_converter",
                    {
                        "text": "name: Agent\nmodule: Tool Layer\nowner: B2B3",
                        "target_format": "json",
                        "output_filename": "pt_format_converter.json",
                    },
                )
            ],
            "rubric": _base_rubric(["format_converter"], ['"name"', "Agent", "B2B3"]),
            "answer_hint": "Return the JSON-formatted content and generated file path.",
            "tags": ["B2", "B3", "format_converter", "structured-output"],
        },
        {
            "task_id": "pt_read_and_convert_007",
            "domain": "composite",
            "difficulty": "medium",
            "user_input": "读取 docs/agent_intro.txt，并转换为 markdown 项目符号。",
            "expected_tool_calls": [
                _call(
                    "call_001",
                    "read_and_convert",
                    {"path": "docs/agent_intro.txt", "target_format": "markdown", "max_chars": 2000},
                )
            ],
            "rubric": _base_rubric(["read_and_convert"], ["Agent 系统", "-"]),
            "answer_hint": "Use the composite read_and_convert skill.",
            "tags": ["B2", "B3", "composite-skill", "read_and_convert"],
        },
        {
            "task_id": "pt_analyze_and_convert_008",
            "domain": "composite",
            "difficulty": "hard",
            "user_input": "分析 tables/results.csv，并把分析报告转换为 markdown。",
            "expected_tool_calls": [
                _call(
                    "call_001",
                    "analyze_and_convert",
                    {"path": "tables/results.csv", "target_format": "markdown", "max_rows_preview": 5, "describe": True},
                )
            ],
            "rubric": _base_rubric(["analyze_and_convert"], ["表格分析报告", "score"]),
            "answer_hint": "Use the composite analyze_and_convert skill.",
            "tags": ["B2", "B3", "composite-skill", "analyze_and_convert"],
        },
        {
            "task_id": "pt_code_executor_009",
            "domain": "code",
            "difficulty": "hard",
            "user_input": "运行一段安全 Python 代码，计算 sqrt(144) 并返回 stdout。",
            "expected_tool_calls": [
                _call("call_001", "code_executor", {"code": "import math\nprint(math.sqrt(144))", "timeout": 3})
            ],
            "rubric": _base_rubric(["code_executor"], ["12.0"]),
            "answer_hint": "The expected stdout is 12.0.",
            "tags": ["B2", "B3", "sandbox", "code_executor", "verifiable"],
        },
        {
            "task_id": "pt_multi_tool_010",
            "domain": "multi_tool",
            "difficulty": "hard",
            "user_input": "先计算 (18 + 6) / 3，再阅读 docs/tool_calling.md，并把两部分结果合并回答。",
            "expected_tool_calls": [
                _call("call_001", "calculator", {"expression": "(18 + 6) / 3"}),
                _call("call_002", "file_reader", {"path": "docs/tool_calling.md", "max_chars": 1200}),
            ],
            "rubric": _base_rubric(["calculator", "file_reader"], ["8.0", "工具层", "运行时"]),
            "answer_hint": "This task checks multi-step tool planning.",
            "tags": ["B2", "B3", "multi-tool", "planning", "verifiable"],
        },
    ]
    return tasks


def generate_tasks(
    tools_config: str | Path,
    toolset: str = "advanced_tools",
    limit: int | None = None,
    outdir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Generate deterministic tool-use tasks from the configured toolset.

    The seeds are intentionally small and fully verifiable so the lab can run in
    the project virtualenv before any expensive model training starts.
    """
    available = _load_available_tools(tools_config, toolset)
    tasks = []
    for task in _all_seed_tasks():
        required = {call["name"] for call in task["expected_tool_calls"]}
        if required.issubset(available):
            tasks.append(task)
    if limit is not None and limit > 0:
        tasks = tasks[:limit]
    if outdir:
        output_dir = Path(outdir)
        write_json({"toolset": toolset, "task_count": len(tasks), "tasks": tasks}, output_dir / "generated_tasks.json")
        write_jsonl(tasks, output_dir / "generated_tasks.jsonl")
    return tasks

