from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from common.io_utils import read_yaml, write_json
from common.path_utils import resolve_cli_path
from entity_retrieval_routing import heuristic_route_plan, normalize_route_plan


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                payload = json.loads(line)
                if not isinstance(payload, dict):
                    raise ValueError("each routing case must be an object")
                rows.append(payload)
    return rows


def evaluate(cases_path: str | Path, config_path: str | Path, outdir: str | Path) -> dict:
    cases = _read_jsonl(Path(cases_path))
    config = read_yaml(config_path)
    output_dir = Path(outdir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    true_positive = false_positive = false_negative = true_negative = 0
    for case in cases:
        raw = heuristic_route_plan(case["user_input"], "", config)
        plan = normalize_route_plan(raw, config)
        expected = bool(case["expected_need_retrieval"])
        predicted = plan.need_retrieval
        if predicted and expected:
            true_positive += 1
        elif predicted and not expected:
            false_positive += 1
        elif not predicted and expected:
            false_negative += 1
        else:
            true_negative += 1
        predicted_terms = [term.term for term in plan.terms]
        row = {
            "id": case["id"],
            "expected_need_retrieval": expected,
            "predicted_need_retrieval": predicted,
            "expected_terms": case.get("expected_terms", []),
            "predicted_terms": predicted_terms,
            "route_correct": predicted == expected,
            "terms_covered": all(term in predicted_terms for term in case.get("expected_terms", [])),
        }
        rows.append(row)
        write_json({"route_plan": raw, "normalized": {**raw, "terms": [vars(term) for term in plan.terms]}}, output_dir / f"{case['id']}.json")
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 1.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 1.0
    no_search_count = false_positive + true_negative
    report = {
        "status": "success",
        "case_count": len(cases),
        "route_precision": round(precision, 4),
        "route_recall": round(recall, 4),
        "unnecessary_search_rate": round(false_positive / no_search_count, 4) if no_search_count else 0.0,
        "confusion": {
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "true_negative": true_negative,
        },
        "cases": rows,
    }
    write_json(report, output_dir / "entity_routing_evaluation.json")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate entity-aware retrieval routing.")
    parser.add_argument("--cases", default="../data/routing_cases/entity_route_cases.jsonl")
    parser.add_argument("--routing_config", default="../configs/routing.yaml")
    parser.add_argument("--outdir", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = evaluate(resolve_cli_path(args.cases), resolve_cli_path(args.routing_config), resolve_cli_path(args.outdir))
        print(json.dumps(report, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(f"fatal: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
