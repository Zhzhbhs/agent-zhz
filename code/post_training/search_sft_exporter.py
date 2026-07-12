from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from common.io_utils import write_json, write_jsonl
from common.path_utils import bootstrap_project_root
from post_training.rollout_runner import parse_tool_result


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
        return (
            "我没有查看工具结果，也没有引用来源标题或 URL，直接凭印象回答。"
            f"这个回答缺少必要的 {expected} 证据。"
        )
    return "我在不需要搜索的问题上调用了不必要的搜索工具，增加了成本和噪声。"


def _clone_messages_with_final(trajectory: dict[str, Any], user_input: str, final_answer: str) -> list[dict[str, Any]]:
    messages = json.loads(json.dumps(trajectory["messages"], ensure_ascii=False))
    if len(messages) >= 2 and messages[1].get("role") == "user":
        messages[1]["content"] = user_input
    if messages and messages[-1].get("role") == "assistant":
        messages[-1]["content"] = final_answer
    return messages


def _network_outputs(trajectory: dict[str, Any]) -> list[dict[str, Any]]:
    outputs = []
    for message in trajectory.get("tool_messages", []):
        result = parse_tool_result(message)
        if result.get("skill_name") == "network_search" and result.get("status") == "success":
            outputs.append(result.get("output") or {})
    return outputs


def _source_lines(output: dict[str, Any], limit: int = 2) -> list[str]:
    lines = []
    for index, item in enumerate((output.get("results") or [])[:limit], 1):
        title = " ".join(str(item.get("title", "")).split())
        url = str(item.get("url", "")).strip()
        snippet = " ".join(str(item.get("snippet", "")).split())
        if snippet:
            lines.append(f"{index}. {title} - {url}\n   Evidence: {snippet[:260]}")
        else:
            lines.append(f"{index}. {title} - {url}")
    return lines


def _build_augmented_records(
    trajectory: dict[str, Any],
    reward: dict[str, Any],
    augment_per_trajectory: int,
) -> list[tuple[str, list[dict[str, Any]], dict[str, Any]]]:
    task = trajectory["task"]
    base_meta = {
        "trajectory_id": trajectory["trajectory_id"],
        "task_id": trajectory["task_id"],
        "reward": reward.get("reward"),
        "difficulty": reward.get("difficulty"),
        "category": reward.get("category"),
        "tags": reward.get("tags", []),
        "network_used": reward.get("network_used"),
        "cache_hit": reward.get("cache_hit"),
        "source": "search_evidence_post_training_lab",
    }
    records: list[tuple[str, list[dict[str, Any]], dict[str, Any]]] = [
        ("base", trajectory["messages"], {**base_meta, "augmentation": "base"})
    ]
    if augment_per_trajectory <= 1:
        return records

    outputs = _network_outputs(trajectory)
    if not outputs:
        hint = str(task.get("answer_hint") or trajectory.get("final_answer") or "")
        variants = [
            (
                "tool_selection",
                "Decide whether this request needs web search. " + task["user_input"],
                "This request should be handled without web search. " + hint,
            )
        ]
    else:
        output = outputs[0]
        query = output.get("query") or task.get("expected_query") or ""
        provider = output.get("provider")
        result_count = int(output.get("result_count") or 0)
        if result_count <= 0:
            variants = [
                (
                    "no_results",
                    "Search this request and answer honestly if no evidence is found. " + task["user_input"],
                    f"The search query `{query}` returned no usable results from {provider}. I should not invent an answer; I would ask for a broader query or another source.",
                )
            ]
        else:
            sources = "\n".join(f"- {line}" for line in _source_lines(output, 2))
            variants = [
                (
                    "query_rewrite",
                    "Rewrite the user request into the exact web query you will use, then answer from the search evidence. " + task["user_input"],
                    f"Search query: `{query}`.\nI used this query because it targets the core entity and asks for reliable current evidence.\nSources:\n{sources}",
                ),
                (
                    "evidence_selection",
                    "Choose the best evidence from the search results and explain why it is reliable. " + task["user_input"],
                    f"I would prioritize results whose titles indicate official documentation, project pages, papers, or primary organizations.\nSelected evidence:\n{sources}",
                ),
                (
                    "citation_format",
                    "Answer using source title plus URL for every factual claim. " + task["user_input"],
                    f"Based on the returned search snippets, the answer should stay bounded to the evidence below.\nSources:\n{sources}",
                ),
                (
                    "uncertainty",
                    "Answer carefully when search results provide only snippets. " + task["user_input"],
                    f"The tool returned titles, URLs, and snippets rather than full pages, so I should avoid overclaiming. The safest answer cites the sources and says that exact details should be checked on the linked pages.\nSources:\n{sources}",
                ),
            ]
            if task.get("category") == "conflicting_results":
                variants.append(
                    (
                        "conflict_handling",
                        "If the search results conflict, do not merge them into one unsupported conclusion. " + task["user_input"],
                        f"The returned sources may have different wording, freshness, or authority. I should cite them separately and describe the difference instead of forcing a single conclusion.\nSources:\n{sources}",
                    )
                )
    for suffix, user_input, final_answer in variants[: max(0, augment_per_trajectory - 1)]:
        records.append(
            (
                suffix,
                _clone_messages_with_final(trajectory, user_input, final_answer),
                {**base_meta, "augmentation": suffix},
            )
        )
    return records


def export_search_sft_dataset(
    trajectories: list[dict[str, Any]],
    rewards: list[dict[str, Any]],
    outdir: str | Path,
    min_reward: float = 0.8,
    augment_per_trajectory: int = 1,
    eval_ratio: float = 0.0,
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
    for trajectory, reward in selected:
        for suffix, messages, metadata in _build_augmented_records(trajectory, reward, max(1, augment_per_trajectory)):
            record_id = trajectory["trajectory_id"] if suffix == "base" else f"{trajectory['trajectory_id']}__{suffix}"
            project_records.append({"id": record_id, "messages": messages, "metadata": metadata})
            openai_records.append(
                {
                    "id": record_id,
                    "messages": [_to_openai_message(message) for message in messages],
                    "metadata": metadata,
                }
            )
            prompt_messages = messages[:2]
            preference_records.append(
                {
                    "id": record_id,
                    "prompt": prompt_messages,
                    "chosen": messages[2:],
                    "rejected": [
                        {"role": "assistant", "content": _build_rejected_answer(trajectory["task"]), "tool_calls": []}
                    ],
                    "metadata": metadata,
                }
            )

    project_path = output_dir / "search_sft_project_messages.jsonl"
    openai_path = output_dir / "search_sft_openai_messages.jsonl"
    preference_path = output_dir / "search_preference_pairs.jsonl"
    write_jsonl(project_records, project_path)
    write_jsonl(openai_records, openai_path)
    write_jsonl(preference_records, preference_path)
    eval_count = int(len(openai_records) * max(0.0, min(0.5, eval_ratio)))
    eval_records = openai_records[-eval_count:] if eval_count else []
    train_records = openai_records[:-eval_count] if eval_count else openai_records
    train_path = output_dir / "search_sft_openai_train.jsonl"
    eval_path = output_dir / "search_sft_openai_eval.jsonl"
    write_jsonl(train_records, train_path)
    write_jsonl(eval_records, eval_path)

    summary = {
        "min_reward": min_reward,
        "selected_count": len(selected),
        "rejected_count": len(rejected),
        "augment_per_trajectory": max(1, augment_per_trajectory),
        "exported_project_record_count": len(project_records),
        "exported_openai_record_count": len(openai_records),
        "train_record_count": len(train_records),
        "eval_record_count": len(eval_records),
        "project_messages_path": str(project_path),
        "openai_messages_path": str(openai_path),
        "openai_train_path": str(train_path),
        "openai_eval_path": str(eval_path),
        "preference_pairs_path": str(preference_path),
        "selected_task_ids": [trajectory["task_id"] for trajectory, _ in selected],
        "rejected_task_ids": [trajectory["task_id"] for trajectory, _ in rejected],
    }
    write_json(summary, output_dir / "search_sft_export_summary.json")
    return summary
