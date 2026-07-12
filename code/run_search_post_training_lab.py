from __future__ import annotations

import argparse
import html
import sys
from pathlib import Path

from b3_tool_layer import get_tools_schema
from common.io_utils import write_json, write_text
from common.path_utils import resolve_cli_path
from post_training.search_data_factory import generate_search_tasks
from post_training.search_reward_verifier import evaluate_search_rollouts
from post_training.search_rollout_runner import estimate_network_usage, run_search_rollouts
from post_training.search_sft_exporter import export_search_sft_dataset


def _write_markdown_report(
    outdir: Path,
    tasks: list[dict],
    rewards: list[dict],
    export_summary: dict,
    network_plan: dict,
    toolset: str,
    provider: str,
) -> Path:
    pass_count = sum(1 for record in rewards if record["passed"])
    average_reward = sum(record["reward"] for record in rewards) / max(len(rewards), 1)
    lines = [
        "# Search Evidence Post-Training Lab",
        "",
        "This lab builds teacher trajectories for evidence-grounded search answers with quota-aware network guards.",
        "",
        "## Summary",
        "",
        f"- Toolset: `{toolset}`",
        f"- Provider: `{provider}`",
        f"- Generated tasks: `{len(tasks)}`",
        f"- Reward pass count: `{pass_count}/{len(rewards)}`",
        f"- Average reward: `{average_reward:.4f}`",
        f"- SFT selected samples: `{export_summary['selected_count']}`",
        f"- SFT rejected samples: `{export_summary['rejected_count']}`",
        f"- Exported SFT records: `{export_summary.get('exported_openai_record_count', export_summary['selected_count'])}`",
        f"- Train/eval records: `{export_summary.get('train_record_count', 0)}` / `{export_summary.get('eval_record_count', 0)}`",
        "",
        "## Network Guard",
        "",
        f"- Planned search calls: `{network_plan['planned_search_calls']}`",
        f"- Planned real-provider calls: `{network_plan['planned_real_provider_calls']}`",
        f"- Cache hits before rollout: `{network_plan['cache_hits']}`",
        f"- Uncached real network calls: `{network_plan['uncached_network_calls']}`",
        "",
        "## Outputs",
        "",
        f"- Generated tasks: `generated_search_tasks.jsonl`",
        f"- Tool schema: `schema/tools_schema.json`",
        f"- Teacher trajectories: `rollouts/search_trajectories.jsonl`",
        f"- Reward records: `evaluation/search_reward_records.jsonl`",
        f"- Project-format SFT data: `sft/search_sft_project_messages.jsonl`",
        f"- OpenAI-style SFT data: `sft/search_sft_openai_messages.jsonl`",
        f"- OpenAI train split: `sft/search_sft_openai_train.jsonl`",
        f"- OpenAI eval split: `sft/search_sft_openai_eval.jsonl`",
        f"- Preference pairs: `sft/search_preference_pairs.jsonl`",
        "",
        "## Task Rewards",
        "",
        "| Task | Category | Difficulty | Reward | Passed | Network Used | Cache Hit |",
        "|---|---|---|---:|---|---|---|",
    ]
    reward_by_task = {record["task_id"]: record for record in rewards}
    for task in tasks:
        reward = reward_by_task.get(task["task_id"], {})
        lines.append(
            f"| `{task['task_id']}` | `{task.get('category')}` | `{task.get('difficulty')}` | "
            f"`{reward.get('reward', 0):.4f}` | `{reward.get('passed')}` | "
            f"`{reward.get('network_used')}` | `{reward.get('cache_hit')}` |"
        )
    target = outdir / "search_post_training_report.md"
    write_text("\n".join(lines).rstrip() + "\n", target)
    return target


def _write_html_report(outdir: Path, rewards: list[dict], export_summary: dict, network_plan: dict) -> Path:
    rows = []
    for record in rewards:
        rows.append(
            "<tr>"
            f"<td>{html.escape(record['task_id'])}</td>"
            f"<td>{html.escape(str(record.get('category')))}</td>"
            f"<td>{record['reward']:.4f}</td>"
            f"<td>{html.escape(str(record['passed']))}</td>"
            f"<td>{html.escape(str(record.get('network_used')))}</td>"
            f"<td>{html.escape(str(record.get('cache_hit')))}</td>"
            "</tr>"
        )
    text = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>Search Evidence Post-Training Lab</title>
  <style>
    body {{ font-family: Arial, "Microsoft YaHei", sans-serif; margin: 0; background: #f8fafc; color: #111827; }}
    header {{ padding: 24px 36px; background: #0f172a; color: white; }}
    main {{ max-width: 1120px; margin: 0 auto; padding: 24px; }}
    table {{ width: 100%; border-collapse: collapse; background: white; }}
    th, td {{ padding: 10px 12px; border-bottom: 1px solid #e5e7eb; text-align: left; }}
    th {{ background: #eef2f7; }}
    code {{ background: #eef2f7; padding: 2px 5px; border-radius: 4px; }}
  </style>
</head>
<body>
  <header>
    <h1>Search Evidence Post-Training Lab</h1>
    <p>Quota-aware search trajectories, evidence citation rewards, and SFT export.</p>
  </header>
  <main>
    <section>
      <h2>Network Guard</h2>
      <p>Planned search calls: <code>{network_plan['planned_search_calls']}</code>;
      uncached real network calls: <code>{network_plan['uncached_network_calls']}</code>.</p>
      <p>Selected samples: <code>{export_summary['selected_count']}</code>;
      rejected samples: <code>{export_summary['rejected_count']}</code>.</p>
    </section>
    <section>
      <h2>Reward Records</h2>
      <table>
        <thead><tr><th>Task</th><th>Category</th><th>Reward</th><th>Passed</th><th>Network Used</th><th>Cache Hit</th></tr></thead>
        <tbody>{''.join(rows)}</tbody>
      </table>
    </section>
  </main>
</body>
</html>
"""
    target = outdir / "search_post_training_report.html"
    write_text(text, target)
    return target


def _write_blocked_summary(outdir: Path, tasks: list[dict], network_plan: dict, reason: str) -> dict:
    summary = {
        "status": "blocked_by_network_guard",
        "reason": reason,
        "task_count": len(tasks),
        "network_plan_path": str(outdir / "network_usage_plan.json"),
        "planned_search_calls": network_plan["planned_search_calls"],
        "planned_real_provider_calls": network_plan["planned_real_provider_calls"],
        "cache_hits": network_plan["cache_hits"],
        "uncached_network_calls": network_plan["uncached_network_calls"],
    }
    write_json(summary, outdir / "search_post_training_summary.json")
    return summary


def run_lab(args: argparse.Namespace) -> dict:
    outdir = resolve_cli_path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    tools_config = resolve_cli_path(args.tools_config)
    limit = args.limit if args.limit and args.limit > 0 else None
    provider = (args.provider or "mock").strip().lower()
    top_k = min(max(args.top_k, 1), 3)

    tasks = generate_search_tasks(
        tools_config,
        args.toolset,
        provider=provider,
        top_k=top_k,
        timeout=args.timeout,
        limit=limit,
        outdir=outdir,
        require_cache_hit=args.require_cache_hit,
        task_bank_size=args.task_bank_size,
    )
    network_plan = estimate_network_usage(tasks)
    write_json(network_plan, outdir / "network_usage_plan.json")

    uncached = int(network_plan["uncached_network_calls"])
    max_network_calls = max(0, int(args.max_network_calls))
    if args.plan_only:
        summary = {
            "status": "plan_only",
            "task_count": len(tasks),
            "network_plan_path": str(outdir / "network_usage_plan.json"),
            "planned_search_calls": network_plan["planned_search_calls"],
            "planned_real_provider_calls": network_plan["planned_real_provider_calls"],
            "cache_hits": network_plan["cache_hits"],
            "uncached_network_calls": uncached,
        }
        write_json(summary, outdir / "search_post_training_summary.json")
        return summary
    if uncached > 0 and not args.allow_network:
        reason = (
            f"Refusing to run {uncached} uncached real network searches. "
            "Review network_usage_plan.json first, then pass --allow_network and --max_network_calls."
        )
        _write_blocked_summary(outdir, tasks, network_plan, reason)
        raise RuntimeError(reason)
    if uncached > max_network_calls:
        reason = (
            f"Refusing to run {uncached} uncached real network searches because "
            f"--max_network_calls={max_network_calls}."
        )
        _write_blocked_summary(outdir, tasks, network_plan, reason)
        raise RuntimeError(reason)

    schema_dir = outdir / "schema"
    schema_dir.mkdir(parents=True, exist_ok=True)
    get_tools_schema(str(tools_config), args.toolset, str(schema_dir))

    trajectories = run_search_rollouts(
        tasks,
        tools_config,
        args.toolset,
        outdir / "rollouts",
        allow_network=args.allow_network,
        max_network_calls=max_network_calls,
    )
    rewards = evaluate_search_rollouts(trajectories, outdir / "evaluation")
    export_summary = export_search_sft_dataset(
        trajectories,
        rewards,
        outdir / "sft",
        args.min_reward,
        augment_per_trajectory=args.augment_per_trajectory,
        eval_ratio=args.eval_ratio,
    )

    markdown_report = _write_markdown_report(outdir, tasks, rewards, export_summary, network_plan, args.toolset, provider)
    html_report = _write_html_report(outdir, rewards, export_summary, network_plan)
    pass_count = sum(1 for record in rewards if record["passed"])
    summary = {
        "status": "success" if pass_count == len(rewards) else "partial",
        "toolset": args.toolset,
        "provider": provider,
        "top_k": top_k,
        "task_count": len(tasks),
        "trajectory_count": len(trajectories),
        "pass_count": pass_count,
        "average_reward": round(sum(record["reward"] for record in rewards) / max(len(rewards), 1), 4),
        "network_plan": {
            "planned_search_calls": network_plan["planned_search_calls"],
            "planned_real_provider_calls": network_plan["planned_real_provider_calls"],
            "cache_hits": network_plan["cache_hits"],
            "uncached_network_calls": network_plan["uncached_network_calls"],
        },
        "markdown_report": str(markdown_report),
        "html_report": str(html_report),
        "sft_export": export_summary,
    }
    write_json(summary, outdir / "search_post_training_summary.json")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the search-evidence post-training lab.")
    parser.add_argument("--tools_config", default="../configs/tools.yaml")
    parser.add_argument("--toolset", default="advanced_tools")
    parser.add_argument("--outdir", default="../outputs/search_post_training_lab")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--min_reward", type=float, default=0.8)
    parser.add_argument("--provider", default="mock")
    parser.add_argument("--top_k", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=8)
    parser.add_argument("--task_bank_size", type=int, default=150)
    parser.add_argument("--augment_per_trajectory", type=int, default=4)
    parser.add_argument("--eval_ratio", type=float, default=0.1)
    parser.add_argument("--plan_only", action="store_true")
    parser.add_argument("--allow_network", action="store_true")
    parser.add_argument("--max_network_calls", type=int, default=0)
    parser.add_argument("--require_cache_hit", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        summary = run_lab(build_parser().parse_args(argv))
    except RuntimeError as exc:
        print(f"blocked: {exc}", file=sys.stderr)
        return 2
    print(summary.get("markdown_report") or summary.get("network_plan_path") or summary.get("status"))
    return 0 if summary["status"] in {"success", "plan_only"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
