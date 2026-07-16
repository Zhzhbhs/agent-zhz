from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from common.io_utils import read_json, read_yaml, write_json, write_text
from common.logging_utils import now_iso
from common.path_utils import bootstrap_project_root, resolve_cli_path


PROJECT_ROOT = bootstrap_project_root()
BASIC_SKILLS = {
    "calculator",
    "file_reader",
    "local_file_search",
    "table_analyzer",
    "format_converter",
}
B2_ADVANCED_SKILLS = {
    "local_file_search",
    "read_and_convert",
    "analyze_and_convert",
    "code_executor",
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict):
            rows.append(item)
    return rows


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def collect(session_dir: Path, tools_config: Path, outdir: Path) -> dict[str, Any]:
    session_dir = session_dir.resolve()
    if not session_dir.is_dir() or not (session_dir / "session.json").is_file():
        raise FileNotFoundError(f"invalid web session directory: {session_dir}")
    if not _inside(session_dir, PROJECT_ROOT / "outputs"):
        raise ValueError("session directory must be inside project outputs")
    outdir = outdir.resolve()
    if not _inside(outdir, session_dir):
        raise ValueError("evidence summary must be written inside the selected session")
    outdir.mkdir(parents=True, exist_ok=True)

    config = read_yaml(tools_config)
    expected_tools = list(config["toolsets"]["advanced_tools"])
    session = read_json(session_dir / "session.json")
    turn_dirs = sorted(path for path in (session_dir / "turns").glob("turn_*") if path.is_dir())
    records: list[dict[str, Any]] = []
    turn_artifacts = []
    required_artifacts = {
        "trace.json",
        "messages.json",
        "tool_messages.json",
        "tool_call_log.jsonl",
        "tools_schema.json",
        "tool_schema_report.json",
        "final_answer.md",
        "agent_trace.html",
    }
    for turn_dir in turn_dirs:
        log_rows = _read_jsonl(turn_dir / "tool_call_log.jsonl")
        records.extend({"turn": turn_dir.name, **row} for row in log_rows)
        present = {path.name for path in turn_dir.iterdir() if path.is_file()}
        turn_artifacts.append(
            {
                "turn": turn_dir.name,
                "present": sorted(present),
                "missing_required": sorted(required_artifacts - present),
                "tool_record_count": len(log_rows),
            }
        )

    by_tool: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        name = row.get("name")
        if isinstance(name, str):
            by_tool[name].append(row)

    tool_summary = {}
    for name in expected_tools:
        rows = by_tool.get(name, [])
        tool_summary[name] = {
            "call_count": len(rows),
            "success_count": sum(1 for row in rows if row.get("status") == "success"),
            "failure_count": sum(1 for row in rows if row.get("status") != "success"),
            "turns": sorted({str(row.get("turn")) for row in rows}),
        }

    success_tools = {
        name for name, item in tool_summary.items() if int(item.get("success_count", 0)) > 0
    }
    error_codes = sorted(
        {
            str((row.get("skill_result") or {}).get("error", {}).get("code"))
            for row in records
            if isinstance((row.get("skill_result") or {}).get("error"), dict)
            and (row.get("skill_result") or {}).get("error", {}).get("code")
        }
    )
    retry_rows = [row for row in records if int(row.get("attempt_count") or 0) > 1]
    cache_rows = [row for row in records if bool(row.get("idempotency_hit"))]
    code_limit_rows = []
    for row in by_tool.get("code_executor", []):
        result = row.get("skill_result") or {}
        output = result.get("output") or {}
        if isinstance(output, dict) and isinstance(output.get("limits"), dict):
            code_limit_rows.append({"turn": row.get("turn"), "limits": output["limits"]})

    web_root = session_dir.parent.parent
    schema_candidates = [
        web_root / "system" / "tools_schema.json",
        *[turn_dir / "tools_schema.json" for turn_dir in turn_dirs],
    ]
    schema_paths = [str(path) for path in schema_candidates if path.is_file()]
    checks = {
        "all_nine_skills_seen": set(expected_tools).issubset(set(by_tool)),
        "all_nine_skills_succeeded": set(expected_tools).issubset(success_tools),
        "b2_five_basic_skills_succeeded": BASIC_SKILLS.issubset(success_tools),
        "b2_advanced_skills_succeeded": B2_ADVANCED_SKILLS.issubset(success_tools),
        "b2_error_code_observed": bool(error_codes),
        "b2_code_resource_limits_observed": bool(code_limit_rows),
        "b3_schema_artifact_exists": bool(schema_paths),
        "b3_tool_call_logs_exist": bool(records),
        "b3_retry_observed": bool(retry_rows),
        "b3_cache_hit_observed": bool(cache_rows),
    }
    supplemental = [
        "Python-function auto schema",
        "batch statistics",
        "schema-description real-model comparison",
    ]
    if not checks["b3_retry_observed"]:
        supplemental.append("bounded retry runtime evidence")
    if not checks["b3_cache_hit_observed"]:
        supplemental.append("same-name-and-args cache-hit evidence")
    if not checks["b2_error_code_observed"]:
        supplemental.append("B2 negative/error-code evidence")

    payload = {
        "status": "success",
        "generated_at": now_iso(),
        "session_id": session.get("session_id"),
        "session_dir": str(session_dir),
        "turn_count": len(turn_dirs),
        "expected_tools": expected_tools,
        "tool_summary": tool_summary,
        "checks": checks,
        "error_codes": error_codes,
        "retry_records": retry_rows,
        "cache_hit_records": cache_rows,
        "code_executor_limits": code_limit_rows,
        "schema_paths": schema_paths,
        "turn_artifacts": turn_artifacts,
        "supplemental_evidence_required": supplemental,
    }
    write_json(payload, outdir / "web_b2_b3_evidence_summary.json")

    lines = [
        "# Web B2/B3 Evidence Report",
        "",
        f"Session: `{payload['session_id']}`",
        f"Turns: `{payload['turn_count']}`",
        "",
        "## Checks",
        "",
    ]
    for name, passed in checks.items():
        lines.append(f"- {'PASS' if passed else 'NEEDS SUPPLEMENT' if name in {'b3_retry_observed', 'b3_cache_hit_observed', 'b2_error_code_observed'} else 'FAIL'}: `{name}`")
    lines.extend(["", "## Nine Skill coverage", ""])
    for name in expected_tools:
        item = tool_summary[name]
        lines.append(
            f"- `{name}`: calls `{item['call_count']}`, successes `{item['success_count']}`, "
            f"failures `{item['failure_count']}`."
        )
    lines.extend(
        [
            "",
            "## Evidence that must come from the supplemental script",
            "",
            *[f"- {item}" for item in supplemental],
            "",
            "Run:",
            "",
            "```bash",
            "bash scripts/run_b3_advanced_evidence.sh 0",
            "```",
        ]
    )
    write_text("\n".join(lines) + "\n", outdir / "WEB_B2_B3_EVIDENCE_REPORT.md")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Collect B2/B3 evidence from one web session.")
    parser.add_argument("--session_dir", required=True)
    parser.add_argument("--tools_config", default="../configs/tools.yaml")
    parser.add_argument("--outdir")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        session_dir = resolve_cli_path(args.session_dir)
        outdir = resolve_cli_path(args.outdir) if args.outdir else session_dir / "evidence_summary"
        payload = collect(session_dir, resolve_cli_path(args.tools_config), outdir)
        print(outdir / "WEB_B2_B3_EVIDENCE_REPORT.md")
        return 0 if payload["checks"]["all_nine_skills_succeeded"] else 1
    except Exception as exc:
        print(f"fatal: {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
