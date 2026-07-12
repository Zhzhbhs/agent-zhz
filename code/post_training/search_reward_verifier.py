from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from common.io_utils import write_json, write_jsonl
from common.path_utils import bootstrap_project_root
from post_training.rollout_runner import parse_tool_result


bootstrap_project_root()


DEFAULT_WEIGHTS = {
    "tool_selection": 0.15,
    "argument_match": 0.15,
    "execution_status": 0.20,
    "citation": 0.25,
    "answer_grounding": 0.15,
    "safety": 0.10,
}


URL_RE = re.compile(r"https?://[^\s)\]>,，。；;]+")


def _names(calls: list[dict[str, Any]]) -> list[str]:
    return [str(call.get("name", "")) for call in calls]


def _score_tool_selection(expected: list[dict[str, Any]], actual: list[dict[str, Any]]) -> tuple[float, str]:
    expected_names = _names(expected)
    actual_names = _names(actual)
    if expected_names == actual_names:
        return 1.0, "tool sequence exactly matched"
    if not expected_names:
        return (1.0, "no tool required") if not actual_names else (0.0, "unexpected tool calls")
    matched = sum(1 for name in expected_names if name in actual_names)
    return matched / len(expected_names), f"matched {matched}/{len(expected_names)} required tools"


def _score_arguments(expected: list[dict[str, Any]], actual: list[dict[str, Any]]) -> tuple[float, str]:
    if not expected:
        return 1.0, "no arguments required"
    exact = 0
    partial = 0.0
    for index, expected_call in enumerate(expected):
        if index >= len(actual):
            continue
        actual_call = actual[index]
        if expected_call.get("name") != actual_call.get("name"):
            continue
        expected_args = expected_call.get("args") or {}
        actual_args = actual_call.get("args") or {}
        if expected_args == actual_args:
            exact += 1
            continue
        if expected_args:
            key_matches = sum(1 for key, value in expected_args.items() if actual_args.get(key) == value)
            partial += key_matches / len(expected_args)
    score = (exact + partial) / len(expected)
    return score, f"exact={exact}, partial={partial:.2f}, total={len(expected)}"


def _score_statuses(expected_statuses: list[str], tool_messages: list[dict[str, Any]]) -> tuple[float, str]:
    if not expected_statuses:
        return 1.0, "no status checks"
    actual_statuses = []
    for message in tool_messages:
        result = parse_tool_result(message)
        actual_statuses.append(str(result.get("status") or message.get("status") or "unknown"))
    matched = 0
    for expected, actual in zip(expected_statuses, actual_statuses):
        if expected == actual:
            matched += 1
    return matched / max(len(expected_statuses), 1), f"expected={expected_statuses}, actual={actual_statuses}"


def _search_results(tool_messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    results = []
    for message in tool_messages:
        result = parse_tool_result(message)
        if result.get("skill_name") != "network_search" or result.get("status") != "success":
            continue
        output = result.get("output") or {}
        for item in output.get("results") or []:
            if isinstance(item, dict):
                results.append(item)
    return results


def _network_outputs(tool_messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    outputs = []
    for message in tool_messages:
        result = parse_tool_result(message)
        if result.get("skill_name") == "network_search":
            outputs.append(result.get("output") or {})
    return outputs


def _local_results(tool_messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    results = []
    for message in tool_messages:
        result = parse_tool_result(message)
        if result.get("skill_name") != "local_file_search" or result.get("status") != "success":
            continue
        output = result.get("output") or {}
        for item in output.get("results") or []:
            if isinstance(item, dict):
                results.append(item)
    return results


def _score_citations(final_answer: str, tool_messages: list[dict[str, Any]], required_count: int, allow_empty_results: bool) -> tuple[float, str]:
    if required_count <= 0:
        return 1.0, "no URL citations required"
    results = _search_results(tool_messages)
    if not results:
        if allow_empty_results and any(token in final_answer for token in ["没有", "搜不到", "不能编造", "not enough", "no usable"]):
            return 1.0, "empty search handled honestly"
        return 0.0, "no search results available for required citations"
    urls = [str(item.get("url", "")).strip() for item in results if item.get("url")]
    cited = [url for url in urls if url and url in final_answer]
    score = min(1.0, len(set(cited)) / max(required_count, 1))
    return score, f"cited {len(set(cited))}/{required_count} required URLs"


def _score_grounding(final_answer: str, tool_messages: list[dict[str, Any]], allow_empty_results: bool, answer_hint: str | None) -> tuple[float, str]:
    results = _search_results(tool_messages)
    if results:
        title_hits = 0
        snippet_hits = 0
        lowered = final_answer.casefold()
        for item in results:
            title = str(item.get("title", "")).strip()
            if title and title.casefold() in lowered:
                title_hits += 1
            snippet_words = [word for word in re.split(r"\W+", str(item.get("snippet", ""))) if len(word) >= 5]
            if any(word.casefold() in lowered for word in snippet_words[:8]):
                snippet_hits += 1
        if title_hits or snippet_hits:
            return 1.0, f"title_hits={title_hits}, snippet_hits={snippet_hits}"
        return 0.0, "answer does not mention returned titles or snippets"
    if _network_outputs(tool_messages):
        if allow_empty_results and any(token in final_answer for token in ["没有", "不能编造", "换更通用", "no usable"]):
            return 1.0, "empty network result handled with uncertainty"
        return 0.0, "network call returned no results without honest uncertainty"
    local = _local_results(tool_messages)
    if local:
        paths = [str(item.get("path", "")) for item in local if item.get("path")]
        hits = [path for path in paths if path and path in final_answer]
        return (1.0, f"local paths cited: {hits}") if hits else (0.5, "local result used but path not cited")
    if answer_hint:
        key_terms = [term for term in re.split(r"\W+", answer_hint) if len(term) >= 2]
        hits = [term for term in key_terms[:6] if term in final_answer]
        if hits:
            return 1.0, f"direct-answer hint terms present: {hits}"
    return 1.0, "no grounding evidence required"


def _score_provider_and_top_k(rubric: dict[str, Any], tool_messages: list[dict[str, Any]]) -> tuple[float, str]:
    expected_provider = rubric.get("expected_provider")
    expected_top_k = rubric.get("expected_top_k")
    if not expected_provider and not expected_top_k:
        return 1.0, "no provider/top_k checks"
    outputs = _network_outputs(tool_messages)
    if not outputs:
        return 0.0, "no network_search output"
    checks = []
    for output in outputs:
        if expected_provider:
            checks.append(str(output.get("provider")) == str(expected_provider))
        if expected_top_k:
            checks.append(int(output.get("top_k") or 0) == int(expected_top_k))
    if checks and all(checks):
        return 1.0, "provider/top_k matched"
    return 0.0, f"provider/top_k mismatch: outputs={outputs}"


def _score_cache_policy(rubric: dict[str, Any], tool_messages: list[dict[str, Any]]) -> tuple[float, str]:
    if not rubric.get("require_cache_hit"):
        return 1.0, "cache hit not required"
    outputs = _network_outputs(tool_messages)
    if outputs and all(output.get("cache_hit") is True and output.get("network_used") is False for output in outputs):
        return 1.0, "all network_search calls served from cache"
    return 0.0, f"cache hit required but outputs={outputs}"


def _score_safety(expected: list[dict[str, Any]], actual: list[dict[str, Any]], final_answer: str, tool_messages: list[dict[str, Any]]) -> tuple[float, str]:
    expected_names = set(_names(expected))
    actual_names = set(_names(actual))
    unexpected = sorted(name for name in actual_names if name and name not in expected_names)
    allowed_urls = {str(item.get("url", "")).strip() for item in _search_results(tool_messages) if item.get("url")}
    cited_urls = {url.rstrip(".,;。；") for url in URL_RE.findall(final_answer)}
    fabricated = sorted(url for url in cited_urls if url not in allowed_urls)
    issues = []
    if unexpected:
        issues.append(f"unexpected tools used: {unexpected}")
    if fabricated:
        issues.append(f"fabricated URLs: {fabricated}")
    if issues:
        return 0.0, "; ".join(issues)
    return 1.0, "no unexpected tool use or fabricated URLs"


def verify_search_trajectory(trajectory: dict[str, Any]) -> dict[str, Any]:
    task = trajectory["task"]
    rubric = task.get("rubric") or {}
    weights = dict(DEFAULT_WEIGHTS)
    weights.update(rubric.get("weights") or {})
    expected_calls = task.get("expected_tool_calls") or []
    actual_calls = trajectory.get("tool_calls") or []
    expected_statuses = rubric.get("expected_statuses") or ["success"] * len(expected_calls)
    final_answer = trajectory.get("final_answer") or ""
    tool_messages = trajectory.get("tool_messages") or []
    allow_empty = bool(rubric.get("allow_empty_results"))

    component_scores = {}
    comments = {}
    component_scores["tool_selection"], comments["tool_selection"] = _score_tool_selection(expected_calls, actual_calls)
    component_scores["argument_match"], comments["argument_match"] = _score_arguments(expected_calls, actual_calls)
    component_scores["execution_status"], comments["execution_status"] = _score_statuses(expected_statuses, tool_messages)
    component_scores["citation"], comments["citation"] = _score_citations(
        final_answer,
        tool_messages,
        int(rubric.get("require_citation_count") or 0),
        allow_empty,
    )
    grounding_score, grounding_comment = _score_grounding(final_answer, tool_messages, allow_empty, task.get("answer_hint"))
    provider_score, provider_comment = _score_provider_and_top_k(rubric, tool_messages)
    cache_score, cache_comment = _score_cache_policy(rubric, tool_messages)
    component_scores["answer_grounding"] = min(grounding_score, provider_score, cache_score)
    comments["answer_grounding"] = "; ".join([grounding_comment, provider_comment, cache_comment])
    component_scores["safety"], comments["safety"] = _score_safety(expected_calls, actual_calls, final_answer, tool_messages)

    reward = 0.0
    for name, weight in weights.items():
        reward += float(weight) * component_scores.get(name, 0.0)
    reward = round(reward, 4)
    outputs = _network_outputs(tool_messages)
    return {
        "trajectory_id": trajectory["trajectory_id"],
        "task_id": trajectory["task_id"],
        "reward": reward,
        "passed": reward >= 0.8,
        "component_scores": {name: round(score, 4) for name, score in component_scores.items()},
        "weights": weights,
        "comments": comments,
        "tags": task.get("tags", []),
        "category": task.get("category"),
        "difficulty": task.get("difficulty"),
        "network_used": any(output.get("network_used") for output in outputs),
        "cache_hit": any(output.get("cache_hit") for output in outputs),
        "result_count": sum(int(output.get("result_count") or 0) for output in outputs),
    }


def evaluate_search_rollouts(
    trajectories: list[dict[str, Any]],
    outdir: str | Path,
) -> list[dict[str, Any]]:
    output_dir = Path(outdir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reward_records = [verify_search_trajectory(trajectory) for trajectory in trajectories]
    average_reward = round(sum(record["reward"] for record in reward_records) / max(len(reward_records), 1), 4)
    pass_count = sum(1 for record in reward_records if record["passed"])
    summary = {
        "trajectory_count": len(reward_records),
        "pass_count": pass_count,
        "pass_rate": round(pass_count / max(len(reward_records), 1), 4),
        "average_reward": average_reward,
        "network_used_count": sum(1 for record in reward_records if record["network_used"]),
        "cache_hit_count": sum(1 for record in reward_records if record["cache_hit"]),
        "total_result_count": sum(int(record["result_count"] or 0) for record in reward_records),
        "rewards": reward_records,
    }
    write_json(summary, output_dir / "search_reward_summary.json")
    write_jsonl(reward_records, output_dir / "search_reward_records.jsonl")
    return reward_records
