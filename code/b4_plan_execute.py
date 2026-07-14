from __future__ import annotations

import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable

from common.io_utils import append_jsonl, read_text, write_json, write_text
from common.logging_utils import now_iso
from common.schemas import make_ai_message, validate_ai_message


ToolExecutor = Callable[[list[dict[str, Any]]], list[dict[str, Any]]]


def _tool_definitions(tools_schema: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    definitions = {}
    for item in tools_schema:
        function = item.get("function", {}) if isinstance(item, dict) else {}
        name = function.get("name")
        if isinstance(name, str) and name:
            definitions[name] = function
    return definitions


def _new_step(
    index: int,
    description: str,
    expected_tool: str | None,
    args_hint: dict[str, Any] | None = None,
    depends_on: list[str] | None = None,
    output_key: str | None = None,
) -> dict[str, Any]:
    return {
        "step_id": f"s{index}",
        "description": description,
        "expected_tool": expected_tool,
        "args_hint": args_hint or {},
        "depends_on": depends_on or [],
        "output_key": output_key or f"step_{index}_result",
        "status": "pending",
    }


def _mock_plan(goal: str, tools_schema: list[dict[str, Any]]) -> dict[str, Any]:
    available = set(_tool_definitions(tools_schema))
    steps: list[dict[str, Any]] = []
    path_match = re.search(r"(?:data/)?(?:docs|tables)/[A-Za-z0-9_.\-/]+", goal)
    path = path_match.group(0) if path_match else None
    if path and path.startswith("data/"):
        path = path[5:]
    lower = goal.casefold()

    if path and path.endswith((".csv", ".tsv")) and "table_analyzer" in available:
        steps.append(
            _new_step(
                len(steps) + 1,
                "Analyze the requested table.",
                "table_analyzer",
                {"path": path, "max_rows_preview": 5, "describe": True},
                output_key="table_analysis",
            )
        )
    elif path and "file_reader" in available:
        steps.append(
            _new_step(
                len(steps) + 1,
                "Read the requested local file.",
                "file_reader",
                {"path": path, "max_chars": 4000},
                output_key="file_content",
            )
        )

    expression = re.search(r"(?<![A-Za-z0-9])(-?\d+(?:\.\d+)?(?:\s*[-+*/]\s*-?\d+(?:\.\d+)?)+)", goal)
    if expression and "calculator" in available:
        steps.append(
            _new_step(
                len(steps) + 1,
                "Calculate the requested arithmetic expression.",
                "calculator",
                {"expression": expression.group(1)},
                output_key="calculation",
            )
        )

    explicit_local_search = any(marker in lower for marker in ("搜索文件", "查找文件", "search local", "find file"))
    if explicit_local_search and "local_file_search" in available:
        steps.append(
            _new_step(
                len(steps) + 1,
                "Search local documents for relevant evidence.",
                "local_file_search",
                {"query": goal, "root_dir": "docs", "file_types": ["txt", "md"], "top_k": 3},
                output_key="local_search_results",
            )
        )

    needs_conversion = any(marker in lower for marker in ("转换", "convert", "markdown 表格", "markdown格式"))
    if needs_conversion and "format_converter" in available and steps:
        dependency = steps[-1]["step_id"]
        steps.append(
            _new_step(
                len(steps) + 1,
                "Convert the preceding result to the requested format.",
                "format_converter",
                {"text": "$latest_tool_output", "target_format": "markdown"},
                [dependency],
                "converted_output",
            )
        )

    if steps:
        dependencies = [step["step_id"] for step in steps]
        steps.append(
            _new_step(
                len(steps) + 1,
                "Synthesize a grounded final response from completed step results.",
                None,
                depends_on=dependencies,
                output_key="answer_draft",
            )
        )
    else:
        steps.append(_new_step(1, "Answer the user's request directly.", None, output_key="answer_draft"))
    return {
        "plan_id": "plan_001",
        "goal": goal,
        "status": "running",
        "revision": 1,
        "steps": steps,
    }


def validate_plan(
    plan: dict[str, Any],
    tools_schema: list[dict[str, Any]],
    max_plan_steps: int = 5,
) -> dict[str, Any]:
    if not isinstance(plan, dict):
        raise ValueError("plan must be an object")
    normalized = deepcopy(plan)
    if not isinstance(normalized.get("plan_id"), str) or not normalized["plan_id"]:
        raise ValueError("plan_id must be a non-empty string")
    if not isinstance(normalized.get("goal"), str) or not normalized["goal"].strip():
        raise ValueError("plan goal must be a non-empty string")
    revision = normalized.get("revision", 1)
    if not isinstance(revision, int) or isinstance(revision, bool) or revision < 1:
        raise ValueError("plan revision must be a positive integer")
    steps = normalized.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError("plan must contain at least one step")
    if len(steps) > max_plan_steps:
        raise ValueError(f"plan exceeds max_plan_steps={max_plan_steps}")
    available = set(_tool_definitions(tools_schema))
    ids = []
    for index, step in enumerate(steps, 1):
        if not isinstance(step, dict):
            raise ValueError(f"step {index} must be an object")
        step_id = step.get("step_id")
        if not isinstance(step_id, str) or not step_id:
            raise ValueError(f"step {index} has invalid step_id")
        ids.append(step_id)
        if not isinstance(step.get("description"), str) or not step["description"].strip():
            raise ValueError(f"step {step_id} needs a description")
        tool = step.get("expected_tool")
        if tool is not None and tool not in available:
            raise ValueError(f"step {step_id} references unavailable tool: {tool}")
        step.setdefault("args_hint", {})
        step.setdefault("depends_on", [])
        step.setdefault("output_key", f"step_{index}_result")
        step.setdefault("status", "pending")
        if not isinstance(step["args_hint"], dict):
            raise ValueError(f"step {step_id} args_hint must be an object")
        if not isinstance(step["depends_on"], list) or not all(isinstance(dep, str) for dep in step["depends_on"]):
            raise ValueError(f"step {step_id} depends_on must be a string array")
        if step["status"] not in {"pending", "running", "done", "failed", "skipped"}:
            raise ValueError(f"step {step_id} has invalid status")
    if len(ids) != len(set(ids)):
        raise ValueError("plan step_id values must be unique")
    id_set = set(ids)
    for step in steps:
        missing = set(step["depends_on"]) - id_set
        if missing:
            raise ValueError(f"step {step['step_id']} depends on missing steps: {sorted(missing)}")
        if step["step_id"] in step["depends_on"]:
            raise ValueError(f"step {step['step_id']} cannot depend on itself")
    visiting: set[str] = set()
    visited: set[str] = set()
    graph = {step["step_id"]: step["depends_on"] for step in steps}

    def visit(step_id: str) -> None:
        if step_id in visiting:
            raise ValueError("plan dependencies contain a cycle")
        if step_id in visited:
            return
        visiting.add(step_id)
        for dependency in graph[step_id]:
            visit(dependency)
        visiting.remove(step_id)
        visited.add(step_id)

    for step_id in ids:
        visit(step_id)
    normalized["status"] = normalized.get("status", "running")
    return normalized


def _model_json_decision(
    prompt_name: str,
    payload: dict[str, Any],
    model_config: str,
    mode: str,
) -> dict[str, Any]:
    from b4_local_agent_llm import generate_ai_message, safe_json_loads

    prompt_path = Path(__file__).resolve().parents[1] / "prompts" / prompt_name
    prompt = read_text(prompt_path)
    result = generate_ai_message(
        model_config,
        [
            {"role": "system", "content": prompt},
            {
                "role": "user",
                "content": "Return the requested object as JSON inside AIMessage.content.\n" + json.dumps(payload, ensure_ascii=False),
            },
        ],
        [],
        mode,
    )
    if result.get("status") != "success":
        raise ValueError(f"B4 {prompt_name} generation failed: {result.get('error')}")
    return safe_json_loads(result["ai_message"]["content"])


def b4_plan(
    messages: list[dict[str, Any]],
    tools_schema: list[dict[str, Any]],
    goal: str,
    model_config: str | None = None,
    mode: str = "mock",
    max_plan_steps: int = 5,
) -> dict[str, Any]:
    if mode == "mock":
        raw = _mock_plan(goal, tools_schema)
    else:
        if not model_config:
            raise ValueError("model_config is required for non-mock planning")
        raw = _model_json_decision(
            "plan_execute_planner.txt",
            {"goal": goal, "messages": messages, "tools_schema": tools_schema, "max_plan_steps": max_plan_steps},
            model_config,
            mode,
        )
    return validate_plan(raw, tools_schema, max_plan_steps)


def init_plan_state(plan: dict[str, Any]) -> dict[str, Any]:
    return {
        "plan_id": plan["plan_id"],
        "current_step_id": None,
        "status": "running",
        "step_results": {},
        "revision": plan["revision"],
        "updated_at": now_iso(),
    }


def select_next_step(plan: dict[str, Any], plan_state: dict[str, Any]) -> dict[str, Any] | None:
    done = {
        step_id
        for step_id, result in plan_state.get("step_results", {}).items()
        if result.get("status") == "done"
    }
    for step in plan["steps"]:
        if step.get("status") != "pending":
            continue
        if all(dependency in done for dependency in step.get("depends_on", [])):
            return step
    return None


def _latest_tool_output(messages: list[dict[str, Any]]) -> dict[str, Any]:
    for message in reversed(messages):
        if message.get("role") != "tool":
            continue
        try:
            payload = json.loads(message.get("content", "{}"))
        except (TypeError, json.JSONDecodeError):
            continue
        output = payload.get("output") if isinstance(payload, dict) else None
        if isinstance(output, dict):
            return output
    return {}


def _resolve_args(args_hint: dict[str, Any], messages: list[dict[str, Any]]) -> dict[str, Any]:
    output = _latest_tool_output(messages)
    resolved = {}
    for name, value in args_hint.items():
        if value == "$latest_tool_output":
            value = output.get("formatted_text") or output.get("content") or json.dumps(output, ensure_ascii=False)
        elif value == "$search_result.path":
            rows = output.get("results", [])
            value = rows[0].get("path") if rows and isinstance(rows[0], dict) else ""
        resolved[name] = value
    return resolved


def b4_execute_step(
    goal: str,
    current_step: dict[str, Any],
    plan_state: dict[str, Any],
    messages: list[dict[str, Any]],
    tools_schema: list[dict[str, Any]],
    model_config: str | None = None,
    mode: str = "mock",
) -> dict[str, Any]:
    expected_tool = current_step.get("expected_tool")
    if mode == "mock":
        if expected_tool:
            definition = _tool_definitions(tools_schema).get(expected_tool)
            if definition is None:
                raise ValueError(f"current step references unavailable tool: {expected_tool}")
            properties = definition.get("parameters", {}).get("properties", {})
            args = _resolve_args(current_step.get("args_hint", {}), messages)
            args = {
                name: value
                for name, value in args.items()
                if name in properties and value is not None and value != ""
            }
            missing = [name for name in definition.get("parameters", {}).get("required", []) if name not in args]
            if missing:
                raise ValueError(f"current step is missing required args for {expected_tool}: {missing}")
            message = make_ai_message(
                "",
                [{"id": f"call_{current_step['step_id']}", "name": expected_tool, "args": args}],
            )
        else:
            message = make_ai_message(f"Completed plan step {current_step['step_id']}: {current_step['description']}", [])
    else:
        if not model_config:
            raise ValueError("model_config is required for non-mock execution")
        from b4_local_agent_llm import generate_ai_message

        executor_prompt = read_text(Path(__file__).resolve().parents[1] / "prompts" / "plan_execute_executor.txt")
        result = generate_ai_message(
            model_config,
            [
                {"role": "system", "content": executor_prompt},
                {
                    "role": "user",
                    "content": json.dumps(
                        {"goal": goal, "current_step": current_step, "plan_state": plan_state, "messages": messages},
                        ensure_ascii=False,
                    ),
                },
            ],
            tools_schema,
            mode,
        )
        if result.get("status") != "success":
            raise ValueError(f"B4 executor failed: {result.get('error')}")
        message = result["ai_message"]
        if expected_tool and any(call.get("name") != expected_tool for call in message.get("tool_calls", [])):
            raise ValueError("executor attempted a tool outside the current plan step")
    validate_ai_message(message)
    return message


def _next_step_number(plan: dict[str, Any]) -> int:
    numbers = []
    for step in plan["steps"]:
        match = re.fullmatch(r"s(\d+)", step["step_id"])
        if match:
            numbers.append(int(match.group(1)))
    return max(numbers, default=0) + 1


def b4_replan(
    old_plan: dict[str, Any],
    failed_step: dict[str, Any],
    failure_event: dict[str, Any],
    tools_schema: list[dict[str, Any]],
    model_config: str | None = None,
    mode: str = "mock",
    max_plan_steps: int = 5,
) -> dict[str, Any]:
    if mode != "mock":
        if not model_config:
            raise ValueError("model_config is required for non-mock replanning")
        raw = _model_json_decision(
            "plan_execute_replanner.txt",
            {"old_plan": old_plan, "failed_step": failed_step, "failure_event": failure_event, "tools_schema": tools_schema},
            model_config,
            mode,
        )
        raw["revision"] = old_plan["revision"] + 1
        return validate_plan(raw, tools_schema, max_plan_steps)

    plan = deepcopy(old_plan)
    plan["revision"] = int(old_plan.get("revision", 1)) + 1
    plan["status"] = "running"
    plan["replan_reason"] = failure_event.get("message", "The current step failed.")
    available = set(_tool_definitions(tools_schema))
    failed_id = failed_step["step_id"]
    failed_tool = failed_step.get("expected_tool")
    insertion = next(index for index, step in enumerate(plan["steps"]) if step["step_id"] == failed_id) + 1
    recovery_steps: list[dict[str, Any]] = []
    next_number = _next_step_number(plan)
    recovery_result_id = None
    if failed_tool == "file_reader" and "local_file_search" in available and "file_reader" in available:
        failed_path = str(failed_step.get("args_hint", {}).get("path", ""))
        filename = Path(failed_path).name or failed_path or plan["goal"]
        search = _new_step(
            next_number,
            "Search local documents to recover from the missing file path.",
            "local_file_search",
            {"query": filename, "root_dir": "docs", "file_types": ["txt", "md"], "top_k": 3},
            output_key="recovered_paths",
        )
        retry = _new_step(
            next_number + 1,
            "Read the best path returned by the recovery search.",
            "file_reader",
            {"path": "$search_result.path", "max_chars": 4000},
            [search["step_id"]],
            "recovered_file_content",
        )
        recovery_steps = [search, retry]
        recovery_result_id = retry["step_id"]
    elif failed_tool:
        recovery = _new_step(
            next_number,
            f"Record the {failed_tool} failure and finish with a transparent partial answer.",
            None,
            output_key=f"reported_{failed_step.get('output_key', failed_id)}",
        )
        recovery_steps = [recovery]
        recovery_result_id = recovery["step_id"]
    if not recovery_steps or len(plan["steps"]) + len(recovery_steps) > max_plan_steps:
        plan["status"] = "failed"
        return validate_plan(plan, tools_schema, max(max_plan_steps, len(plan["steps"])))
    for step in plan["steps"]:
        if failed_id in step.get("depends_on", []):
            step["depends_on"] = [recovery_result_id if dep == failed_id else dep for dep in step["depends_on"]]
    plan["steps"][insertion:insertion] = recovery_steps
    return validate_plan(plan, tools_schema, max_plan_steps)


def _decode_tool_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    decoded = []
    for message in messages:
        if message.get("role") != "tool":
            continue
        try:
            payload = json.loads(message.get("content", "{}"))
        except (TypeError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict):
            decoded.append(payload)
    return decoded


def _three_points(text: str) -> list[str]:
    pieces = [piece.strip(" \t\r\n。") for piece in re.split(r"\n+|(?<=[。！？.!?])", text) if piece.strip()]
    points = []
    for piece in pieces:
        if piece not in points:
            points.append(piece)
        if len(points) == 3:
            break
    return points


def b4_finalize(
    goal: str,
    plan: dict[str, Any],
    plan_state: dict[str, Any],
    messages: list[dict[str, Any]],
    model_config: str | None = None,
    mode: str = "mock",
) -> dict[str, Any]:
    if mode != "mock":
        if not model_config:
            raise ValueError("model_config is required for non-mock finalization")
        from b4_local_agent_llm import generate_ai_message

        prompt = read_text(Path(__file__).resolve().parents[1] / "prompts" / "plan_execute_finalizer.txt")
        result = generate_ai_message(
            model_config,
            [
                {"role": "system", "content": prompt},
                {
                    "role": "user",
                    "content": json.dumps(
                        {"goal": goal, "plan": plan, "plan_state": plan_state, "messages": messages},
                        ensure_ascii=False,
                    ),
                },
            ],
            [],
            mode,
        )
        if result.get("status") != "success":
            raise ValueError(f"B4 finalizer failed: {result.get('error')}")
        return result["ai_message"]

    tool_results = _decode_tool_messages(messages)
    failures = [result for result in tool_results if result.get("status") != "success"]
    successful = [result for result in tool_results if result.get("status") == "success"]
    if not successful:
        if failures:
            detail = "; ".join(str((item.get("error") or {}).get("message", "unknown error")) for item in failures)
            return make_ai_message(f"任务未能取得足够证据，已完成的恢复尝试仍失败：{detail}", [])
        if "agent" in goal.casefold():
            return make_ai_message("Agent 是能够感知输入、进行决策并执行动作以完成目标的软件系统。", [])
        return make_ai_message(f"已按计划完成：{goal}", [])
    sections = []
    for result in successful:
        name = result.get("skill_name", "tool")
        output = result.get("output") if isinstance(result.get("output"), dict) else {}
        if name == "file_reader":
            content = str(output.get("content", ""))
            if "三条" in goal or "three" in goal.casefold():
                points = _three_points(content)
                sections.append("\n".join(f"{index}. {point}" for index, point in enumerate(points, 1)))
            else:
                sections.append(content)
        elif name == "calculator":
            sections.append(f"计算结果：{output.get('result')}")
        elif name == "local_file_search":
            rows = output.get("results", [])
            sections.append(f"本地检索返回 {len(rows)} 条结果。")
        elif name == "table_analyzer":
            sections.append(f"表格共有 {output.get('num_rows')} 行、{output.get('num_columns')} 列。")
        elif name == "format_converter":
            sections.append(str(output.get("formatted_text", "")))
        else:
            sections.append(json.dumps(output, ensure_ascii=False))
    if failures:
        sections.append("部分步骤失败，但以上回答仅使用成功工具返回的证据。")
    return make_ai_message("\n\n".join(section for section in sections if section).strip(), [])


def detect_step_failure(ai_message: dict[str, Any], tool_messages: list[dict[str, Any]], retry_count: int) -> dict[str, Any]:
    calls = {call.get("id"): call for call in ai_message.get("tool_calls", [])}
    schema_codes = {"TOOL_CALL_INVALID", "TOOL_NOT_FOUND", "SCHEMA_INVALID", "SCHEMA_VALIDATION_FAILED"}
    for message in tool_messages:
        try:
            payload = json.loads(message.get("content", "{}"))
        except (TypeError, json.JSONDecodeError):
            payload = {}
        if message.get("status") == "success" and payload.get("status") == "success":
            continue
        error = payload.get("error") if isinstance(payload.get("error"), dict) else {}
        code = str(error.get("code", ""))
        call = calls.get(message.get("tool_call_id"), {})
        return {
            "failed": True,
            "failure_type": "TOOL_SCHEMA_ERROR" if code in schema_codes else "TOOL_EXEC_ERROR",
            "message": str(error.get("message", "Tool execution failed.")),
            "evidence": {"tool_name": call.get("name"), "args": call.get("args", {}), "tool_error": error},
            "retry_count": retry_count,
        }
    return {"failed": False}


def _update_step(plan: dict[str, Any], step_id: str, status: str) -> None:
    for step in plan["steps"]:
        if step["step_id"] == step_id:
            step["status"] = status
            return
    raise ValueError(f"step not found: {step_id}")


def run_plan_execute_task(
    goal: str,
    messages: list[dict[str, Any]],
    tools_schema: list[dict[str, Any]],
    execute_tools: ToolExecutor,
    outdir: str | Path,
    model_config: str | None = None,
    mode: str = "mock",
    max_turns: int = 8,
    max_replans: int = 2,
    max_plan_steps: int = 5,
) -> dict[str, Any]:
    output_dir = Path(outdir)
    output_dir.mkdir(parents=True, exist_ok=True)
    working_messages = deepcopy(messages)
    plan = b4_plan(working_messages, tools_schema, goal, model_config, mode, max_plan_steps)
    plan_state = init_plan_state(plan)
    write_json(plan, output_dir / "plan.json")
    write_json(plan_state, output_dir / "plan_state.json")
    write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", output_dir / "raw_plan_output.txt")
    replans = 0
    executed_steps = 0
    while executed_steps < max_turns and plan.get("status") == "running":
        step = select_next_step(plan, plan_state)
        if step is None:
            pending = [item for item in plan["steps"] if item["status"] == "pending"]
            if pending:
                plan["status"] = "failed"
                plan_state["status"] = "failed"
            break
        executed_steps += 1
        step_id = step["step_id"]
        plan_state["current_step_id"] = step_id
        _update_step(plan, step_id, "running")
        step_dir = output_dir / f"step_{executed_steps:03d}"
        write_json(step, step_dir / "current_step.json")
        ai_message = b4_execute_step(goal, step, plan_state, working_messages, tools_schema, model_config, mode)
        working_messages.append(ai_message)
        write_json(ai_message, step_dir / "ai_message.json")
        write_text(json.dumps(ai_message, ensure_ascii=False, indent=2) + "\n", step_dir / "raw_execute_output.txt")
        tool_messages: list[dict[str, Any]] = []
        if ai_message.get("tool_calls"):
            tool_messages = execute_tools(ai_message["tool_calls"])
            working_messages.extend(tool_messages)
            write_json(tool_messages, step_dir / "tool_messages.json")
            failure = detect_step_failure(ai_message, tool_messages, replans + 1)
        else:
            failure = {"failed": False}
        if failure.get("failed"):
            _update_step(plan, step_id, "failed")
            plan_state["step_results"][step_id] = {
                "status": "failed",
                "tool_messages": tool_messages,
                "failure_event": failure,
            }
            append_jsonl(
                {"event": "step_failed", "step_id": step_id, "status": "failed", "timestamp": now_iso()},
                output_dir / "plan_execute_trace.jsonl",
            )
            if replans >= max_replans:
                plan["status"] = "failed"
                plan_state["status"] = "failed"
                break
            replans += 1
            replan_dir = output_dir / f"replan_{replans:03d}"
            write_json(failure, replan_dir / "failure_event.json")
            new_plan = b4_replan(plan, step, failure, tools_schema, model_config, mode, max_plan_steps)
            write_json(new_plan, replan_dir / "new_plan.json")
            write_text(json.dumps(new_plan, ensure_ascii=False, indent=2) + "\n", replan_dir / "raw_replan_output.txt")
            plan = new_plan
            plan_state["revision"] = plan["revision"]
            plan_state["current_step_id"] = None
            append_jsonl(
                {"event": "replan", "revision": plan["revision"], "reason": failure["message"], "timestamp": now_iso()},
                output_dir / "plan_execute_trace.jsonl",
            )
        else:
            _update_step(plan, step_id, "done")
            plan_state["step_results"][step_id] = {
                "status": "done",
                "tool_call_ids": [call.get("id") for call in ai_message.get("tool_calls", [])],
                "tool_messages": tool_messages,
                "summary": ai_message.get("content") or f"{len(tool_messages)} tool result(s) recorded.",
            }
            plan_state["current_step_id"] = None
            append_jsonl(
                {
                    "event": "step_done",
                    "step_id": step_id,
                    "tool": step.get("expected_tool"),
                    "status": "done",
                    "timestamp": now_iso(),
                },
                output_dir / "plan_execute_trace.jsonl",
            )
        plan_state["updated_at"] = now_iso()
        write_json(plan, output_dir / "plan.json")
        write_json(plan_state, output_dir / "plan_state.json")

    if plan.get("status") == "running":
        pending = [step for step in plan["steps"] if step["status"] == "pending"]
        if pending and executed_steps >= max_turns:
            plan["status"] = "failed"
            plan_state["status"] = "max_turns_exceeded"
        else:
            plan["status"] = "done"
            plan_state["status"] = "done"
    failed_results = [item for item in plan_state["step_results"].values() if item.get("status") == "failed"]
    successful_tool_results = [
        message
        for item in plan_state["step_results"].values()
        for message in item.get("tool_messages", [])
        if message.get("status") == "success"
    ]
    if failed_results and not successful_tool_results and plan_state["status"] == "done":
        plan_state["status"] = "partial"
    final_message = b4_finalize(goal, plan, plan_state, working_messages, model_config, mode)
    working_messages.append(final_message)
    plan_state["updated_at"] = now_iso()
    write_json(plan, output_dir / "plan.json")
    write_json(plan_state, output_dir / "plan_state.json")
    write_json(final_message, output_dir / "ai_message_final.json")
    write_text(json.dumps(final_message, ensure_ascii=False, indent=2) + "\n", output_dir / "raw_final_output.txt")
    write_text(final_message["content"].rstrip() + "\n", output_dir / "final_answer.md")
    return {
        "status": "success" if plan_state["status"] == "done" else "partial",
        "plan": plan,
        "plan_state": plan_state,
        "messages": working_messages,
        "final_ai_message": final_message,
        "replan_count": replans,
        "executed_steps": executed_steps,
    }
