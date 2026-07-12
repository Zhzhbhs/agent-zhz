from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from b3_tool_layer import execute_tool_calls
from common.io_utils import write_json, write_jsonl
from common.path_utils import bootstrap_project_root


bootstrap_project_root()


SYSTEM_PROMPT = (
    "You are a local tool-use agent. Select the smallest useful set of tools, "
    "wait for tool results, and answer only with grounded information."
)


def parse_tool_result(message: dict[str, Any]) -> dict[str, Any]:
    try:
        value = json.loads(message.get("content", "{}"))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def _shorten(text: str, limit: int = 420) -> str:
    normalized = " ".join(text.split())
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 3] + "..."


def _summarize_success(name: str, output: dict[str, Any]) -> str:
    if name == "calculator":
        return f"calculator result: {output.get('result')}"
    if name == "file_reader":
        return f"file_reader source={output.get('source')} content={_shorten(str(output.get('content', '')))}"
    if name == "local_file_search":
        results = output.get("results") or []
        if not results:
            return "local_file_search found no matched files."
        chunks = []
        for item in results[:3]:
            chunks.append(f"{item.get('path')} score={item.get('score')} snippet={_shorten(str(item.get('snippet', '')), 120)}")
        return "local_file_search results: " + " | ".join(chunks)
    if name == "table_analyzer":
        stats = output.get("describe") or {}
        stat_chunks = []
        for column, values in stats.items():
            if isinstance(values, dict):
                mean = values.get("mean")
                stat_chunks.append(f"{column}.mean={mean}")
        return (
            f"table_analyzer path={output.get('path')} {output.get('num_rows')} rows, "
            f"{output.get('num_columns')} columns, columns={output.get('columns')}, stats={'; '.join(stat_chunks)}"
        )
    if name == "format_converter":
        return (
            f"format_converter generated_file_path={output.get('generated_file_path')} "
            f"formatted_text={_shorten(str(output.get('formatted_text', '')))}"
        )
    if name in {"read_and_convert", "analyze_and_convert"}:
        return (
            f"{name} steps={output.get('steps')} generated_file_path={output.get('generated_file_path')} "
            f"final_output={_shorten(str(output.get('final_output', '')))}"
        )
    if name == "code_executor":
        return (
            f"code_executor returncode={output.get('returncode')} stdout={_shorten(str(output.get('stdout', '')).strip())} "
            f"stderr={_shorten(str(output.get('stderr', '')).strip())}"
        )
    return f"{name} output={_shorten(json.dumps(output, ensure_ascii=False, sort_keys=True))}"


def build_teacher_final_answer(
    task: dict[str, Any],
    tool_messages: list[dict[str, Any]],
    include_answer_hint: bool = True,
) -> str:
    lines = ["已根据工具结果完成回答。"]
    for message in tool_messages:
        result = parse_tool_result(message)
        name = result.get("skill_name") or message.get("name", "unknown")
        status = result.get("status") or message.get("status", "unknown")
        if status == "success":
            output = result.get("output") or {}
            lines.append(f"- {name}: {_summarize_success(name, output)}")
        else:
            error = result.get("error") or {}
            message_text = error.get("message") or json.dumps(error, ensure_ascii=False)
            lines.append(f"- {name}: failed with error: {message_text}")
    hint = task.get("answer_hint") if include_answer_hint else None
    if isinstance(hint, str) and hint:
        lines.append(f"核验提示: {hint}")
    return "\n".join(lines)


def _counterfactual_calls(task: dict[str, Any]) -> list[dict[str, Any]]:
    expected = json.loads(json.dumps(task.get("expected_tool_calls", []), ensure_ascii=False))
    if not expected:
        return [{"id": "call_cf_001", "name": "unknown_tool", "args": {}}]
    calls = expected[:1]
    calls[0]["id"] = f"{calls[0].get('id', 'call_001')}_counterfactual"
    args = calls[0].get("args") or {}
    if args:
        first_key = next(iter(args))
        calls[0]["args"] = {key: value for key, value in args.items() if key != first_key}
    else:
        calls[0]["name"] = "unknown_tool"
    return calls


def _run_one_trajectory(
    task: dict[str, Any],
    tool_calls: list[dict[str, Any]],
    tools_config: str | Path,
    toolset: str,
    task_dir: Path,
    trajectory_id: str,
    policy: str,
    include_answer_hint: bool,
) -> dict[str, Any]:
    task_dir.mkdir(parents=True, exist_ok=True)
    tool_messages = execute_tool_calls(tool_calls, str(tools_config), toolset, str(task_dir))
    final_answer = build_teacher_final_answer(task, tool_messages, include_answer_hint)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task["user_input"]},
        {"role": "assistant", "content": "", "tool_calls": tool_calls},
        *tool_messages,
        {"role": "assistant", "content": final_answer, "tool_calls": []},
    ]
    trajectory = {
        "trajectory_id": trajectory_id,
        "task_id": task["task_id"],
        "teacher_policy": policy,
        "candidate_role": "chosen_candidate" if include_answer_hint else "counterfactual_candidate",
        "toolset": toolset,
        "status": _execution_status(tool_messages),
        "task": task,
        "tool_calls": tool_calls,
        "tool_messages": tool_messages,
        "final_answer": final_answer,
        "messages": messages,
        "artifacts_dir": str(task_dir),
    }
    write_json(trajectory, task_dir / "trajectory.json")
    write_json(messages, task_dir / "messages.json")
    return trajectory


def _execution_status(tool_messages: list[dict[str, Any]]) -> str:
    statuses = [parse_tool_result(message).get("status", message.get("status")) for message in tool_messages]
    if not statuses:
        return "no_tools"
    if all(status == "success" for status in statuses):
        return "success"
    if any(status == "success" for status in statuses):
        return "partial"
    return "error"


def run_rollouts(
    tasks: list[dict[str, Any]],
    tools_config: str | Path,
    toolset: str,
    outdir: str | Path,
    candidates_per_task: int = 2,
) -> list[dict[str, Any]]:
    """Execute positive and counterfactual candidates through the real B3/B2 layer."""
    output_dir = Path(outdir)
    output_dir.mkdir(parents=True, exist_ok=True)
    trajectories = []
    for index, task in enumerate(tasks, 1):
        base = output_dir / f"{index:02d}_{task['task_id']}"
        trajectories.append(
            _run_one_trajectory(
                task,
                task["expected_tool_calls"],
                tools_config,
                toolset,
                base / "positive",
                f"traj_{index:03d}_{task['task_id']}_positive",
                "deterministic_expected_tool_calls",
                True,
            )
        )
        for candidate_index in range(1, max(1, candidates_per_task)):
            trajectories.append(
                _run_one_trajectory(
                    task,
                    _counterfactual_calls(task),
                    tools_config,
                    toolset,
                    base / f"counterfactual_{candidate_index:02d}",
                    f"traj_{index:03d}_{task['task_id']}_counterfactual_{candidate_index:02d}",
                    "deterministic_counterfactual_tool_call",
                    False,
                )
            )
    write_json({"trajectory_count": len(trajectories), "trajectories": trajectories}, output_dir / "trajectories.json")
    write_jsonl(trajectories, output_dir / "trajectories.jsonl")
    return trajectories
