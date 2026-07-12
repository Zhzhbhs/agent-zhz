from __future__ import annotations

import argparse
import html
from pathlib import Path

from b3_tool_layer import get_tools_schema
from common.io_utils import write_json, write_text
from common.path_utils import resolve_cli_path
from post_training.reward_verifier import evaluate_rollouts
from post_training.rollout_runner import run_rollouts
from post_training.sft_exporter import export_sft_dataset
from post_training.tool_data_factory import generate_tasks


def _write_markdown_report(
    outdir: Path,
    tasks: list[dict],
    trajectories: list[dict],
    rewards: list[dict],
    export_summary: dict,
    toolset: str,
) -> Path:
    reward_by_task = {}
    for record in rewards:
        current = reward_by_task.get(record["task_id"])
        if current is None or float(record.get("reward", 0.0)) > float(current.get("reward", 0.0)):
            reward_by_task[record["task_id"]] = record
    pass_count = sum(1 for record in rewards if record["passed"])
    average_reward = sum(record["reward"] for record in rewards) / max(len(rewards), 1)
    lines = [
        "# Mini Agentic Post-Training Lab",
        "",
        "This report upgrades B2/B3 from isolated tools into a deterministic teacher-data pipeline for post-training experiments.",
        "",
        "## Summary",
        "",
        f"- Toolset: `{toolset}`",
        f"- Generated tasks: `{len(tasks)}`",
        f"- Executed trajectories: `{len(trajectories)}`",
        f"- Reward pass count: `{pass_count}/{len(rewards)}`",
        f"- Average reward: `{average_reward:.4f}`",
        f"- Reward range: `{min((record['reward'] for record in rewards), default=0):.4f}` to `{max((record['reward'] for record in rewards), default=0):.4f}`",
        f"- SFT selected samples: `{export_summary['selected_count']}`",
        f"- SFT rejected samples: `{export_summary['rejected_count']}`",
        "",
        "## Outputs",
        "",
        f"- Generated tasks: `generated_tasks.jsonl`",
        f"- Tool schema: `schema/tools_schema.json`",
        f"- Teacher trajectories: `rollouts/trajectories.jsonl`",
        f"- Reward records: `evaluation/reward_records.jsonl`",
        f"- Project-format SFT data: `sft/tool_sft_project_messages.jsonl`",
        f"- OpenAI-style SFT data: `sft/tool_sft_openai_messages.jsonl`",
        f"- Preference pairs: `sft/tool_preference_pairs.jsonl`",
        "",
        "## Task Rewards",
        "",
        "| Task | Difficulty | Reward | Passed | Tags |",
        "|---|---|---:|---|---|",
    ]
    for task in tasks:
        reward = reward_by_task.get(task["task_id"], {})
        tags = ", ".join(task.get("tags", []))
        lines.append(
            f"| `{task['task_id']}` | `{task.get('difficulty')}` | `{reward.get('reward', 0):.4f}` | "
            f"`{reward.get('passed')}` | {tags} |"
        )
    lines.extend(
        [
            "",
            "## How To Use For Training",
            "",
            "1. Use `sft/tool_sft_openai_messages.jsonl` when your trainer expects OpenAI-style tool calls.",
            "2. Use `sft/tool_sft_project_messages.jsonl` when debugging with this project message schema.",
            "3. Use `sft/tool_preference_pairs.jsonl` for DPO/RL-style preference experiments.",
            "4. Increase task diversity before real training by adding cases in `code/post_training/tool_data_factory.py`.",
        ]
    )
    target = outdir / "post_training_report.md"
    write_text("\n".join(lines).rstrip() + "\n", target)
    return target


def _write_html_report(outdir: Path, rewards: list[dict], export_summary: dict) -> Path:
    rows = []
    for record in rewards:
        rows.append(
            "<tr>"
            f"<td>{html.escape(record['task_id'])}</td>"
            f"<td>{record['reward']:.4f}</td>"
            f"<td>{html.escape(str(record['passed']))}</td>"
            f"<td>{html.escape(', '.join(record.get('tags', [])))}</td>"
            "</tr>"
        )
    text = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>Mini Agentic Post-Training Lab</title>
  <style>
    body {{ font-family: Arial, "Microsoft YaHei", sans-serif; margin: 0; background: #f6f7fb; color: #1f2937; }}
    header {{ padding: 24px 36px; background: #111827; color: white; }}
    main {{ max-width: 1100px; margin: 0 auto; padding: 24px; }}
    section {{ margin-bottom: 20px; }}
    table {{ width: 100%; border-collapse: collapse; background: white; }}
    th, td {{ padding: 10px 12px; border-bottom: 1px solid #e5e7eb; text-align: left; }}
    th {{ background: #eef2f7; }}
    code {{ background: #eef2f7; padding: 2px 5px; border-radius: 4px; }}
  </style>
</head>
<body>
  <header>
    <h1>Mini Agentic Post-Training Lab</h1>
    <p>B2/B3 tool-use task generation, deterministic teacher rollouts, reward verification, and SFT export.</p>
  </header>
  <main>
    <section>
      <h2>Dataset Export</h2>
      <p>Selected samples: <code>{export_summary['selected_count']}</code>; rejected samples: <code>{export_summary['rejected_count']}</code>.</p>
    </section>
    <section>
      <h2>Reward Records</h2>
      <table>
        <thead><tr><th>Task</th><th>Reward</th><th>Passed</th><th>Tags</th></tr></thead>
        <tbody>{''.join(rows)}</tbody>
      </table>
    </section>
  </main>
</body>
</html>
"""
    target = outdir / "post_training_report.html"
    write_text(text, target)
    return target


def run_lab(args: argparse.Namespace) -> dict:
    if args.candidates_per_task < 1:
        raise ValueError("candidates_per_task must be positive")
    outdir = resolve_cli_path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    tools_config = resolve_cli_path(args.tools_config)
    limit = args.limit if args.limit and args.limit > 0 else None

    tasks = generate_tasks(tools_config, args.toolset, limit, outdir)
    schema_dir = outdir / "schema"
    schema_dir.mkdir(parents=True, exist_ok=True)
    get_tools_schema(str(tools_config), args.toolset, str(schema_dir))

    trajectories = run_rollouts(
        tasks,
        tools_config,
        args.toolset,
        outdir / "rollouts",
        args.candidates_per_task,
    )
    rewards = evaluate_rollouts(trajectories, outdir / "evaluation")
    export_summary = export_sft_dataset(trajectories, rewards, outdir / "sft", args.min_reward)

    markdown_report = _write_markdown_report(outdir, tasks, trajectories, rewards, export_summary, args.toolset)
    html_report = _write_html_report(outdir, rewards, export_summary)
    pass_count = sum(1 for record in rewards if record["passed"])
    has_positive_per_task = export_summary["selected_count"] >= len(tasks)
    has_negative_per_task = args.candidates_per_task <= 1 or export_summary["rejected_count"] >= len(tasks)
    summary = {
        "status": "success" if has_positive_per_task and has_negative_per_task else "partial",
        "toolset": args.toolset,
        "task_count": len(tasks),
        "trajectory_count": len(trajectories),
        "pass_count": pass_count,
        "rejected_count": len(rewards) - pass_count,
        "candidates_per_task": args.candidates_per_task,
        "average_reward": round(sum(record["reward"] for record in rewards) / max(len(rewards), 1), 4),
        "markdown_report": str(markdown_report),
        "html_report": str(html_report),
        "sft_export": export_summary,
    }
    write_json(summary, outdir / "post_training_summary.json")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the B2/B3 mini agentic post-training lab.")
    parser.add_argument("--tools_config", default="../configs/tools.yaml")
    parser.add_argument("--toolset", default="advanced_tools")
    parser.add_argument("--outdir", default="../outputs/post_training_lab")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--min_reward", type=float, default=0.8)
    parser.add_argument("--candidates_per_task", type=int, default=2)
    return parser


def main(argv: list[str] | None = None) -> int:
    summary = run_lab(build_parser().parse_args(argv))
    print(summary["markdown_report"])
    return 0 if summary["status"] == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
