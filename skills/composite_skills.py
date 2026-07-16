from __future__ import annotations

from typing import Callable

from skills.file_reader import file_reader
from skills.format_converter import format_converter
from skills.table_analyzer import table_analyzer


class CompositeSkillError(Exception):
    """复合 Skill 执行失败的专用异常。"""


def _run_step(step_name: str, func: Callable, **kwargs) -> dict:
    """执行单个复合步骤，并保留清晰的失败步骤名称。"""
    try:
        result = func(**kwargs)
        return {"status": "success", "result": result}
    except Exception as exc:
        raise CompositeSkillError(f"Step '{step_name}' failed: {exc}") from exc


def read_and_convert(
    path: str,
    target_format: str = "markdown",
    max_chars: int = 5000,
    *,
    data_root: str | None = None,
    output_dir: str | None = None,
) -> dict:
    """读取本地 txt/md 文件，再转换为 Markdown 或 JSON。"""
    step1 = _run_step(
        "file_reader",
        file_reader,
        path=path,
        max_chars=max_chars,
        data_root=data_root,
    )
    content = step1["result"]["content"]
    step2 = _run_step(
        "format_converter",
        format_converter,
        text=content,
        target_format=target_format,
        output_dir=output_dir,
    )
    return {
        "composite_name": "read_and_convert",
        "steps": ["file_reader", "format_converter"],
        "step_results": {
            "file_reader": step1["result"],
            "format_converter": step2["result"],
        },
        "final_output": step2["result"]["formatted_text"],
        "generated_file_path": step2["result"].get("generated_file_path"),
    }


def analyze_and_convert(
    path: str,
    target_format: str = "markdown",
    max_rows_preview: int = 10,
    describe: bool = True,
    *,
    data_root: str | None = None,
    output_dir: str | None = None,
) -> dict:
    """分析 CSV/TSV 表格，再把分析报告转换为 Markdown 或 JSON。"""
    step1 = _run_step(
        "table_analyzer",
        table_analyzer,
        path=path,
        max_rows_preview=max_rows_preview,
        describe=describe,
        data_root=data_root,
    )
    analysis = step1["result"]
    report_text = _format_analysis_as_text(analysis)
    step3 = _run_step(
        "format_converter",
        format_converter,
        text=report_text,
        target_format=target_format,
        output_dir=output_dir,
    )
    return {
        "composite_name": "analyze_and_convert",
        "steps": ["table_analyzer", "format_converter"],
        "step_results": {
            "table_analyzer": analysis,
            "format_converter": step3["result"],
        },
        "final_output": step3["result"]["formatted_text"],
        "generated_file_path": step3["result"].get("generated_file_path"),
    }


def _format_analysis_as_text(analysis: dict) -> str:
    """将 table_analyzer 的结果格式化为可转换的报告文本。"""
    lines = [
        "# 表格分析报告",
        "",
        "## 基本信息",
        f"- 文件路径: {analysis['path']}",
        f"- 行数: {analysis['num_rows']}",
        f"- 列数: {analysis['num_columns']}",
        f"- 列名: {', '.join(analysis['columns'])}",
        "",
        "## 数据预览",
    ]
    for index, row in enumerate(analysis["preview"][:5], 1):
        lines.append(f"### 第{index}行")
        for column, value in row.items():
            lines.append(f"- {column}: {value}")
        lines.append("")
    if analysis.get("describe"):
        lines.append("## 统计摘要")
        for column, stats in analysis["describe"].items():
            lines.append(f"### {column}")
            for stat_name, stat_value in stats.items():
                lines.append(f"- {stat_name}: {stat_value}")
            lines.append("")
    return "\n".join(lines)


COMPOSITE_SKILLS = {
    "read_and_convert": read_and_convert,
    "analyze_and_convert": analyze_and_convert,
}
