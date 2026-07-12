from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from b3_tool_layer import execute_tool_calls
from common.io_utils import write_json, write_jsonl
from common.path_utils import bootstrap_project_root
from post_training.rollout_runner import parse_tool_result


bootstrap_project_root()


SYSTEM_PROMPT = (
    "You are a search-evidence agent. Decide whether web search is needed, "
    "use the smallest useful tool set, and answer only from cited evidence."
)


def _shorten(text: str, limit: int = 260) -> str:
    normalized = " ".join(str(text).split())
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 3] + "..."


def _network_search_calls(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    calls = []
    for task in tasks:
        for call in task.get("expected_tool_calls", []):
            if call.get("name") == "network_search":
                calls.append({"task_id": task.get("task_id"), "call": call})
    return calls


def estimate_network_usage(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    """Estimate how many real network searches would be attempted.

    Cache probing intentionally imports private helpers from the local
    network_search skill so this lab can avoid accidentally spending API quota.
    """
    records = []
    uncached_network_calls = 0
    cache_hits = 0
    planned_network_calls = 0
    try:
        from skills.network_search import _cache_path, _read_cached_results
    except Exception:
        _cache_path = None
        _read_cached_results = None

    for item in _network_search_calls(tasks):
        call = item["call"]
        args = call.get("args") or {}
        provider = str(args.get("provider") or "").strip().lower() or "duckduckgo"
        query = str(args.get("query") or "")
        top_k = int(args.get("top_k") or 5)
        safe_search = bool(args.get("safe_search", True))
        is_real_provider = provider != "mock"
        cache_hit = False
        cache_path = None
        if is_real_provider and _read_cached_results is not None:
            cached = _read_cached_results(provider, query, top_k, safe_search)
            cache_hit = cached is not None
            cache_path = cached.get("path") if cached else None
        if is_real_provider and not cache_hit and _cache_path is not None:
            cache_path = str(_cache_path(provider, query, top_k, safe_search))
        network_needed = is_real_provider and not cache_hit
        if is_real_provider:
            planned_network_calls += 1
        if cache_hit:
            cache_hits += 1
        if network_needed:
            uncached_network_calls += 1
        records.append(
            {
                "task_id": item["task_id"],
                "provider": provider,
                "query": query,
                "top_k": top_k,
                "safe_search": safe_search,
                "is_real_provider": is_real_provider,
                "cache_hit": cache_hit,
                "network_needed": network_needed,
                "cache_path": cache_path,
            }
        )
    return {
        "planned_search_calls": len(records),
        "planned_real_provider_calls": planned_network_calls,
        "cache_hits": cache_hits,
        "uncached_network_calls": uncached_network_calls,
        "records": records,
    }


def _format_sources(results: list[dict[str, Any]], limit: int = 2) -> list[str]:
    lines = []
    for index, item in enumerate(results[:limit], 1):
        title = _shorten(item.get("title", ""), 180)
        url = str(item.get("url", "")).strip()
        snippet = _shorten(item.get("snippet", ""), 220)
        if snippet:
            lines.append(f"{index}. {title} - {url}\n   摘要: {snippet}")
        else:
            lines.append(f"{index}. {title} - {url}")
    return lines


def _build_network_answer(task: dict[str, Any], result: dict[str, Any]) -> str:
    output = result.get("output") or {}
    if result.get("status") != "success":
        error = result.get("error") or {}
        return (
            "我尝试进行网络搜索，但工具没有成功返回可用结果。"
            f"错误信息: {error.get('message') or json.dumps(error, ensure_ascii=False)}"
        )
    results = output.get("results") or []
    query = output.get("query") or task.get("expected_query") or ""
    provider = output.get("provider")
    cache_hit = output.get("cache_hit")
    network_used = output.get("network_used")
    if not results:
        return (
            f"我用 query `{query}` 搜索后没有得到可用结果。"
            "因此我不能编造答案；建议换更通用的关键词、检查专有名词拼写，或使用其他可信来源继续核验。"
        )

    category = task.get("category")
    lines = []
    if category == "query_rewrite":
        lines.append(f"我先把问题改写为搜索 query：`{query}`。")
    elif category == "conflicting_results":
        lines.append("搜索结果可能来自不同口径的来源，我不会把它们强行合并成单一结论。")
    elif category == "evidence_selection":
        lines.append("我优先采用标题和摘要中更接近官方文档、项目主页或发布页的结果作为证据。")
    elif category == "latest_info":
        lines.append("这是可能变化的最新信息类问题，我先用网络搜索核验。")
    else:
        lines.append("我基于当前搜索结果给出有来源的回答。")

    lines.append(
        "结论: 当前工具只返回标题、URL 和摘要，所以我会给出有边界的回答；"
        "如果需要精确版本号或日期，应继续打开来源页面核对正文。"
    )
    lines.append("来源:")
    lines.extend(f"- {line}" for line in _format_sources(results, limit=min(2, len(results))))
    lines.append(f"检索元信息: provider={provider}, cache_hit={cache_hit}, network_used={network_used}.")
    return "\n".join(lines)


def _build_local_search_answer(task: dict[str, Any], result: dict[str, Any]) -> str:
    output = result.get("output") or {}
    if result.get("status") != "success":
        error = result.get("error") or {}
        return f"本地检索失败: {error.get('message') or json.dumps(error, ensure_ascii=False)}"
    results = output.get("results") or []
    if not results:
        return "本地检索没有找到匹配文件，因此不应改用网络搜索来猜项目内部资料。"
    lines = ["这是项目本地资料问题，应优先使用 local_file_search，而不是网络搜索。", "本地证据:"]
    for index, item in enumerate(results[:2], 1):
        lines.append(
            f"- {index}. {item.get('path')} score={item.get('score')} "
            f"snippet={_shorten(item.get('snippet', ''), 220)}"
        )
    return "\n".join(lines)


def build_search_teacher_final_answer(task: dict[str, Any], tool_messages: list[dict[str, Any]]) -> str:
    if not tool_messages:
        return str(task.get("answer_hint") or "这个问题不需要搜索工具，可以直接基于已知上下文回答。")
    answer_blocks = []
    for message in tool_messages:
        result = parse_tool_result(message)
        name = result.get("skill_name") or message.get("name")
        if name == "network_search":
            answer_blocks.append(_build_network_answer(task, result))
        elif name == "local_file_search":
            answer_blocks.append(_build_local_search_answer(task, result))
        else:
            answer_blocks.append(
                f"{name}: {json.dumps(result.get('output'), ensure_ascii=False, sort_keys=True)}"
            )
    return "\n\n".join(answer_blocks)


def _execution_status(tool_messages: list[dict[str, Any]]) -> str:
    statuses = [parse_tool_result(message).get("status", message.get("status")) for message in tool_messages]
    if not statuses:
        return "no_tools"
    if all(status == "success" for status in statuses):
        return "success"
    if any(status == "success" for status in statuses):
        return "partial"
    return "error"


def summarize_actual_network_usage(trajectories: list[dict[str, Any]]) -> dict[str, Any]:
    records = []
    for trajectory in trajectories:
        for message in trajectory.get("tool_messages", []):
            result = parse_tool_result(message)
            if result.get("skill_name") != "network_search":
                continue
            output = result.get("output") or {}
            records.append(
                {
                    "task_id": trajectory.get("task_id"),
                    "status": result.get("status"),
                    "provider": output.get("provider"),
                    "query": output.get("query"),
                    "result_count": output.get("result_count"),
                    "cache_hit": output.get("cache_hit"),
                    "network_used": output.get("network_used"),
                    "cache_path": output.get("cache_path"),
                }
            )
    return {
        "search_call_count": len(records),
        "network_used_count": sum(1 for record in records if record.get("network_used")),
        "cache_hit_count": sum(1 for record in records if record.get("cache_hit")),
        "records": records,
    }


def run_search_rollouts(
    tasks: list[dict[str, Any]],
    tools_config: str | Path,
    toolset: str,
    outdir: str | Path,
    *,
    allow_network: bool = False,
    max_network_calls: int = 0,
) -> list[dict[str, Any]]:
    output_dir = Path(outdir)
    output_dir.mkdir(parents=True, exist_ok=True)
    network_plan = estimate_network_usage(tasks)
    write_json(network_plan, output_dir / "network_usage_plan.json")
    uncached = int(network_plan["uncached_network_calls"])
    if uncached > 0 and not allow_network:
        raise RuntimeError(
            f"Refusing to run {uncached} uncached real network searches. "
            "Use --allow_network with --max_network_calls after reviewing network_usage_plan.json."
        )
    if uncached > max(0, int(max_network_calls)):
        raise RuntimeError(
            f"Refusing to run {uncached} uncached real network searches because "
            f"--max_network_calls={max_network_calls}."
        )

    trajectories = []
    for index, task in enumerate(tasks, 1):
        task_dir = output_dir / f"{index:02d}_{task['task_id']}"
        task_dir.mkdir(parents=True, exist_ok=True)
        tool_calls = task.get("expected_tool_calls") or []
        tool_messages = execute_tool_calls(tool_calls, str(tools_config), toolset, str(task_dir))
        final_answer = build_search_teacher_final_answer(task, tool_messages)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": task["user_input"]},
            {"role": "assistant", "content": "", "tool_calls": tool_calls},
            *tool_messages,
            {"role": "assistant", "content": final_answer, "tool_calls": []},
        ]
        trajectory = {
            "trajectory_id": f"search_traj_{index:03d}_{task['task_id']}",
            "task_id": task["task_id"],
            "teacher_policy": "deterministic_search_evidence_teacher",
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
        trajectories.append(trajectory)

    write_json({"trajectory_count": len(trajectories), "trajectories": trajectories}, output_dir / "search_trajectories.json")
    write_jsonl(trajectories, output_dir / "search_trajectories.jsonl")
    write_json(summarize_actual_network_usage(trajectories), output_dir / "network_usage_actual.json")
    return trajectories
