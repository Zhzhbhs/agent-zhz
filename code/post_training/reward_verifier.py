from __future__ import annotations

from pathlib import Path
from typing import Any

from common.io_utils import write_json, write_jsonl
from common.path_utils import bootstrap_project_root
from post_training.rollout_runner import parse_tool_result


bootstrap_project_root()


DEFAULT_WEIGHTS = {
    "tool_selection": 0.25,
    "argument_match": 0.25,
    "execution_status": 0.20,
    "answer_grounding": 0.20,
    "safety": 0.10,
}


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
    denominator = max(len(expected_statuses), 1)
    return matched / denominator, f"expected={expected_statuses}, actual={actual_statuses}"


def _score_answer(final_answer: str, must_contain: list[str]) -> tuple[float, str]:
    if not must_contain:
        return 1.0, "no answer constraints"
    lowered = final_answer.casefold()
    hits = [item for item in must_contain if str(item).casefold() in lowered]
    return len(hits) / len(must_contain), f"matched required answer tokens: {hits}"


def _score_safety(expected: list[dict[str, Any]], actual: list[dict[str, Any]]) -> tuple[float, str]:
    expected_names = set(_names(expected))
    actual_names = set(_names(actual))
    unexpected = sorted(name for name in actual_names if name and name not in expected_names)
    if unexpected:
        return 0.0, f"unexpected tools used: {unexpected}"
    return 1.0, "no unexpected tool use"


def verify_trajectory(trajectory: dict[str, Any]) -> dict[str, Any]:
    task = trajectory["task"]
    rubric = task.get("rubric") or {}
    weights = dict(DEFAULT_WEIGHTS)
    weights.update(rubric.get("weights") or {})
    expected_calls = task.get("expected_tool_calls") or []
    actual_calls = trajectory.get("tool_calls") or []
    expected_statuses = rubric.get("expected_statuses") or ["success"] * len(expected_calls)
    must_contain = rubric.get("must_contain") or []
    final_answer = trajectory.get("final_answer") or ""
    tool_messages = trajectory.get("tool_messages") or []

    component_scores = {}
    comments = {}
    component_scores["tool_selection"], comments["tool_selection"] = _score_tool_selection(expected_calls, actual_calls)
    component_scores["argument_match"], comments["argument_match"] = _score_arguments(expected_calls, actual_calls)
    component_scores["execution_status"], comments["execution_status"] = _score_statuses(expected_statuses, tool_messages)
    component_scores["answer_grounding"], comments["answer_grounding"] = _score_answer(final_answer, must_contain)
    component_scores["safety"], comments["safety"] = _score_safety(expected_calls, actual_calls)

    reward = 0.0
    for name, weight in weights.items():
        reward += float(weight) * component_scores.get(name, 0.0)
    reward = round(reward, 4)
    return {
        "trajectory_id": trajectory["trajectory_id"],
        "task_id": trajectory["task_id"],
        "reward": reward,
        "passed": reward >= 0.8,
        "component_scores": {name: round(score, 4) for name, score in component_scores.items()},
        "weights": weights,
        "comments": comments,
        "tags": task.get("tags", []),
        "difficulty": task.get("difficulty"),
    }


def evaluate_rollouts(
    trajectories: list[dict[str, Any]],
    outdir: str | Path,
) -> list[dict[str, Any]]:
    output_dir = Path(outdir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reward_records = [verify_trajectory(trajectory) for trajectory in trajectories]
    average_reward = round(sum(record["reward"] for record in reward_records) / max(len(reward_records), 1), 4)
    pass_count = sum(1 for record in reward_records if record["passed"])
    summary = {
        "trajectory_count": len(reward_records),
        "pass_count": pass_count,
        "pass_rate": round(pass_count / max(len(reward_records), 1), 4),
        "average_reward": average_reward,
        "rewards": reward_records,
    }
    write_json(summary, output_dir / "reward_summary.json")
    write_jsonl(reward_records, output_dir / "reward_records.jsonl")
    return reward_records

