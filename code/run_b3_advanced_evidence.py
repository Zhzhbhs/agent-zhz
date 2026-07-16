from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from advanced_features import (
    compare_schema_descriptions,
    execute_with_retry_cache_stats,
    export_auto_schema,
)
from b3_tool_layer import execute_tool_calls, get_tools_schema
from common.io_utils import read_yaml, write_json, write_text
from common.logging_utils import now_iso
from common.path_utils import bootstrap_project_root, resolve_cli_path
from evaluate_tool_calling import CASES, _evaluate_variant, _name_only_schema


PROJECT_ROOT = bootstrap_project_root()


def _tool_result(message: dict[str, Any]) -> dict[str, Any]:
    content = message.get("content")
    if not isinstance(content, str):
        return {}
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _run_validation_cases(tools_config: Path, toolset: str, outdir: Path) -> dict[str, Any]:
    calls = [
        {"id": "validation_missing_required", "name": "calculator", "args": {}},
        {"id": "validation_unknown_tool", "name": "not_registered", "args": {}},
    ]
    messages = execute_tool_calls(calls, str(tools_config), toolset, str(outdir / "validation_cases"))
    rows = []
    for call, message in zip(calls, messages):
        result = _tool_result(message)
        rows.append(
            {
                "case": call["id"],
                "status": message.get("status"),
                "error_code": (result.get("error") or {}).get("code"),
                "tool_message": message,
            }
        )
    evidence = {
        "status": "success",
        "cases": rows,
        "checks": {
            "missing_required_rejected": rows[0]["error_code"] == "SCHEMA_VALIDATION_FAILED",
            "unknown_tool_rejected": rows[1]["error_code"] == "TOOL_NOT_FOUND",
        },
    }
    write_json(evidence, outdir / "b3_validation_evidence.json")
    return evidence


def _run_retry_case(tools_config: Path, toolset: str, outdir: Path) -> dict[str, Any]:
    env_names = ("GOOGLE_CSE_API_KEY", "GOOGLE_API_KEY", "GOOGLE_CSE_ID", "GOOGLE_CX")
    saved_env = {name: os.environ.get(name) for name in env_names}
    try:
        for name in env_names:
            os.environ.pop(name, None)
        calls = [
            {
                "id": "retry_missing_google_credentials",
                "name": "network_search",
                "args": {"query": "B3 retry evidence", "provider": "google_cse", "top_k": 1},
            }
        ]
        messages = execute_tool_calls(calls, str(tools_config), toolset, str(outdir / "retry_case"))
    finally:
        for name, value in saved_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    message = messages[0]
    result = _tool_result(message)
    attempts = int(result.get("attempt_count") or 0)
    evidence = {
        "status": "success",
        "case": calls[0],
        "observed_status": message.get("status"),
        "observed_attempt_count": attempts,
        "error": result.get("error"),
        "bounded_retry_proved": message.get("status") == "error" and attempts == 2,
        "note": "Credentials are temporarily removed so this test is deterministic and performs no network request.",
    }
    write_json(evidence, outdir / "b3_retry_evidence.json")
    return evidence


def _run_batch_stats(tools_config: Path, toolset: str, outdir: Path) -> dict[str, Any]:
    calls = [
        {
            "id": "batch_file_reader",
            "name": "file_reader",
            "args": {"path": "docs/agent_intro.txt", "max_chars": 500},
        },
        {"id": "batch_calculator_1", "name": "calculator", "args": {"expression": "23 * 17 + 9"}},
        {"id": "batch_calculator_2", "name": "calculator", "args": {"expression": "23 * 17 + 9"}},
        {
            "id": "batch_search",
            "name": "local_file_search",
            "args": {"query": "tool calling", "root_dir": "docs", "file_types": ["txt", "md"], "top_k": 2},
        },
        {"id": "batch_expected_error", "name": "calculator", "args": {"expression": "23 / 0"}},
    ]
    write_json({"tool_calls": calls}, outdir / "b3_advanced_batch_tool_calls.json")
    return execute_with_retry_cache_stats(calls, tools_config, toolset, outdir, max_retries=1)


def _run_real_model_comparison(
    model_config: Path,
    tools_config: Path,
    toolset: str,
    outdir: Path,
) -> dict[str, Any]:
    real_dir = outdir / "real_tool_calling_comparison"
    schema = get_tools_schema(str(tools_config), toolset, str(real_dir / "schema"))
    variants = [
        ("prompt_json_full", "prompt_json", schema),
        ("native_tools_full", "native_tools", schema),
        ("prompt_json_name_only", "prompt_json", _name_only_schema(schema)),
    ]
    results = [
        _evaluate_variant(name, mode, variant_schema, model_config, real_dir)
        for name, mode, variant_schema in variants
    ]
    payload = {
        "status": "success",
        "model_config": str(model_config),
        "toolset": toolset,
        "case_count_per_variant": len(CASES),
        "variants": results,
    }
    write_json(payload, real_dir / "real_tool_calling_comparison.json")
    return payload


def _manifest(outdir: Path) -> dict[str, Any]:
    files = []
    manifest_path = outdir / "evidence_manifest.json"
    for path in sorted(item for item in outdir.rglob("*") if item.is_file() and item != manifest_path):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        files.append(
            {
                "path": path.relative_to(outdir).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": digest,
            }
        )
    payload = {"generated_at": now_iso(), "file_count": len(files), "files": files}
    write_json(payload, manifest_path)
    return payload


def _write_report(
    outdir: Path,
    configured_schema: list[dict[str, Any]],
    auto_schema: list[dict[str, Any]],
    validation: dict[str, Any],
    retry: dict[str, Any],
    stats: dict[str, Any],
    schema_comparison: dict[str, Any],
    real_comparison: dict[str, Any],
    checks: dict[str, bool],
) -> None:
    real_lines = []
    if real_comparison.get("status") == "success":
        for item in real_comparison.get("variants", []):
            real_lines.append(
                f"- `{item['variant']}`: accuracy `{item['accuracy']}`, "
                f"parse `{item['successful_parse_count']}/{item['case_count']}`."
            )
    else:
        real_lines.append("- Skipped. Run without `--skip-real-model` for complete evidence.")

    lines = [
        "# B3 Advanced Evidence Report",
        "",
        f"Generated: `{now_iso()}`",
        "",
        "## Acceptance checks",
        "",
    ]
    for name, passed in checks.items():
        lines.append(f"- {'PASS' if passed else 'FAIL'}: `{name}`")
    lines.extend(
        [
            "",
            "## Auto schema from Python",
            "",
            f"- Configured tools: `{len(configured_schema)}`.",
            f"- Auto-generated tools: `{len(auto_schema)}`.",
            "- Evidence: `b3_auto_schema_from_python.json` and `b3_auto_schema_evidence.json`.",
            "",
            "## Validation and bounded retry",
            "",
            f"- Validation checks: `{validation['checks']}`.",
            f"- Retry attempts observed: `{retry['observed_attempt_count']}`.",
            "- Evidence: `b3_validation_evidence.json`, `b3_retry_evidence.json`, and `retry_case/tool_call_log.jsonl`.",
            "",
            "## Cache and statistics",
            "",
            f"- Total calls: `{stats['total_calls']}`; failures: `{stats['failure_count']}`; "
            f"cache hits: `{stats['cache_hits']}`; average latency: `{stats['average_latency_ms']} ms`.",
            "- Evidence: `b3_tool_cache.json` and `b3_tool_call_stats.json`.",
            "",
            "## Schema-description comparison",
            "",
            f"- Deterministic proxy variants: `{', '.join(schema_comparison['variants'])}`.",
            "- Real-model results:",
            *real_lines,
            "",
            "## Main evidence files",
            "",
            "- `b3_auto_schema_from_python.json`",
            "- `b3_retry_evidence.json`",
            "- `b3_tool_call_stats.json`",
            "- `b3_schema_description_comparison.json`",
            "- `real_tool_calling_comparison/real_tool_calling_comparison.json`",
            "- `b3_advanced_evidence_summary.json`",
            "- `evidence_manifest.json`",
        ]
    )
    write_text("\n".join(lines) + "\n", outdir / "B3_ADVANCED_EVIDENCE_REPORT.md")


def run(args: argparse.Namespace) -> tuple[dict[str, Any], bool]:
    outdir = resolve_cli_path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=False)
    tools_config = resolve_cli_path(args.tools_config)
    model_config = resolve_cli_path(args.model_config)

    configured_schema = get_tools_schema(str(tools_config), args.toolset, str(outdir / "configured_schema"))
    auto_schema = export_auto_schema(tools_config, args.toolset, outdir)
    configured_names = [item["function"]["name"] for item in configured_schema]
    auto_names = [item["function"]["name"] for item in auto_schema]
    auto_evidence = {
        "status": "success",
        "configured_names": configured_names,
        "auto_generated_names": auto_names,
        "same_tool_names": configured_names == auto_names,
    }
    write_json(auto_evidence, outdir / "b3_auto_schema_evidence.json")

    validation = _run_validation_cases(tools_config, args.toolset, outdir)
    retry = _run_retry_case(tools_config, args.toolset, outdir)
    stats = _run_batch_stats(tools_config, args.toolset, outdir)
    schema_comparison = compare_schema_descriptions(configured_schema, outdir)

    if args.skip_real_model:
        real_comparison: dict[str, Any] = {
            "status": "skipped",
            "reason": "--skip-real-model was supplied",
        }
        write_json(real_comparison, outdir / "real_model_comparison_skipped.json")
    else:
        real_comparison = _run_real_model_comparison(
            model_config,
            tools_config,
            args.real_model_toolset,
            outdir,
        )

    checks = {
        "python_auto_schema": bool(auto_evidence["same_tool_names"]),
        "schema_validation": all(validation["checks"].values()),
        "bounded_retry": bool(retry["bounded_retry_proved"]),
        "result_cache": int(stats.get("cache_hits", 0)) >= 1,
        "batch_statistics": int(stats.get("total_calls", 0)) >= 5
        and int(stats.get("failure_count", 0)) >= 1
        and "average_latency_ms" in stats,
        "schema_description_proxy": set(schema_comparison.get("variants", {}))
        == {"full_description", "name_only"},
        "real_model_comparison": real_comparison.get("status") == "success",
    }
    deterministic_checks = {name: value for name, value in checks.items() if name != "real_model_comparison"}
    success = all(deterministic_checks.values()) and (
        args.skip_real_model or checks["real_model_comparison"]
    )
    summary = {
        "status": "success" if success else "error",
        "generated_at": now_iso(),
        "outdir": str(outdir),
        "tools_config": str(tools_config),
        "model_config": str(model_config),
        "toolset": args.toolset,
        "real_model_toolset": args.real_model_toolset,
        "checks": checks,
        "real_model_skipped": args.skip_real_model,
        "main_report": str(outdir / "B3_ADVANCED_EVIDENCE_REPORT.md"),
    }
    write_json(summary, outdir / "b3_advanced_evidence_summary.json")
    _write_report(
        outdir,
        configured_schema,
        auto_schema,
        validation,
        retry,
        stats,
        schema_comparison,
        real_comparison,
        checks,
    )
    _manifest(outdir)
    return summary, success


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate auditable evidence for every B3 advanced requirement.")
    parser.add_argument("--tools_config", default="../configs/tools.yaml")
    parser.add_argument("--model_config", default="../configs/model.yaml")
    parser.add_argument("--toolset", default="advanced_tools")
    parser.add_argument("--real_model_toolset", default="basic_tools")
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--skip-real-model", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        summary, success = run(args)
        print(summary["main_report"])
        return 0 if success else 1
    except Exception as exc:
        print(f"fatal: {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
