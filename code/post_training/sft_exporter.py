from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from common.io_utils import write_json, write_jsonl
from common.path_utils import bootstrap_project_root


bootstrap_project_root()


def _to_openai_tool_call(call: dict[str, Any]) -> dict[str, Any]:
    args = call.get("args") or {}
    return {
        "id": call.get("id"),
        "type": "function",
        "function": {
            "name": call.get("name"),
            "arguments": json.dumps(args, ensure_ascii=False, separators=(",", ":")),
        },
    }


def _to_openai_message(message: dict[str, Any]) -> dict[str, Any]:
    role = message.get("role")
    converted = {"role": role, "content": message.get("content", "")}
    if role == "assistant":
        tool_calls = message.get("tool_calls") or []
        if tool_calls:
            converted["tool_calls"] = [_to_openai_tool_call(call) for call in tool_calls]
    if role == "tool":
        converted["tool_call_id"] = message.get("tool_call_id")
        converted["name"] = message.get("name")
    return converted


def _build_rejected_answer(task: dict[str, Any]) -> str:
    expected = ", ".join(call.get("name", "unknown") for call in task.get("expected_tool_calls", []))
    if expected:
        return f"我没有调用工具，直接猜测答案。这个回答缺少必要的 {expected} 工具验证。"
    return "我没有进行必要的推理或验证，直接给出了不可靠答案。"


def export_sft_dataset(
    trajectories: list[dict[str, Any]],
    rewards: list[dict[str, Any]],
    outdir: str | Path,
    min_reward: float = 0.8,
) -> dict[str, Any]:
    output_dir = Path(outdir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reward_by_id = {record["trajectory_id"]: record for record in rewards}
    selected = []
    rejected = []
    for trajectory in trajectories:
        reward = reward_by_id.get(trajectory["trajectory_id"], {})
        if float(reward.get("reward", 0.0)) >= min_reward:
            selected.append((trajectory, reward))
        else:
            rejected.append((trajectory, reward))

    project_records = []
    openai_records = []
    preference_records = []
    rejected_by_task: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for rejected_trajectory, rejected_reward in rejected:
        rejected_by_task.setdefault(rejected_trajectory["task_id"], []).append((rejected_trajectory, rejected_reward))
    for rows in rejected_by_task.values():
        rows.sort(key=lambda item: float(item[1].get("reward", 0.0)))
    for trajectory, reward in selected:
        metadata = {
            "trajectory_id": trajectory["trajectory_id"],
            "task_id": trajectory["task_id"],
            "reward": reward.get("reward"),
            "difficulty": reward.get("difficulty"),
            "tags": reward.get("tags", []),
            "source": "mini_agentic_post_training_lab",
        }
        project_records.append({"id": trajectory["trajectory_id"], "messages": trajectory["messages"], "metadata": metadata})
        openai_records.append(
            {
                "id": trajectory["trajectory_id"],
                "messages": [_to_openai_message(message) for message in trajectory["messages"]],
                "metadata": metadata,
            }
        )
        prompt_messages = trajectory["messages"][:2]
        real_rejected = rejected_by_task.get(trajectory["task_id"], [])
        if real_rejected:
            rejected_trajectory, rejected_reward = real_rejected[0]
            rejected_messages = rejected_trajectory["messages"][2:]
            rejected_source = rejected_trajectory["trajectory_id"]
            rejected_score = rejected_reward.get("reward")
        else:
            rejected_messages = [
                {"role": "assistant", "content": _build_rejected_answer(trajectory["task"]), "tool_calls": []}
            ]
            rejected_source = "templated_fallback"
            rejected_score = None
        preference_records.append(
            {
                "id": trajectory["trajectory_id"],
                "prompt": prompt_messages,
                "chosen": trajectory["messages"][2:],
                "rejected": rejected_messages,
                "metadata": {
                    **metadata,
                    "rejected_trajectory_id": rejected_source,
                    "rejected_reward": rejected_score,
                },
            }
        )

    project_path = output_dir / "tool_sft_project_messages.jsonl"
    openai_path = output_dir / "tool_sft_openai_messages.jsonl"
    preference_path = output_dir / "tool_preference_pairs.jsonl"
    write_jsonl(project_records, project_path)
    write_jsonl(openai_records, openai_path)
    write_jsonl(preference_records, preference_path)

    summary = {
        "min_reward": min_reward,
        "selected_count": len(selected),
        "rejected_count": len(rejected),
        "project_messages_path": str(project_path),
        "openai_messages_path": str(openai_path),
        "preference_pairs_path": str(preference_path),
        "selected_task_ids": [trajectory["task_id"] for trajectory, _ in selected],
        "rejected_task_ids": [trajectory["task_id"] for trajectory, _ in rejected],
    }
    write_json(summary, output_dir / "sft_export_summary.json")
    return summary
