from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

from b3_tool_layer import get_tools_schema
from b4_local_agent_llm import generate_ai_message
from common.io_utils import write_json
from common.path_utils import resolve_cli_path


CASES = [
    ("calculator", "请精确计算 23 * 17 + 9，并使用计算工具。"),
    ("file_reader", "请读取 docs/agent_intro.txt 后再回答。"),
    ("local_file_search", "请在 docs 中检索 tool calling 相关内容。"),
    ("table_analyzer", "请分析 tables/results.csv 的行列与统计数据。"),
    ("format_converter", "请把 name: Agent 转换为 JSON。"),
]


def _name_only_schema(schema: list[dict]) -> list[dict]:
    result = deepcopy(schema)
    for item in result:
        function = item["function"]
        function["description"] = function["name"].replace("_", " ")
        for definition in function.get("parameters", {}).get("properties", {}).values():
            if isinstance(definition, dict):
                definition["description"] = ""
    return result


def _evaluate_variant(
    name: str,
    mode: str,
    schema: list[dict],
    model_config: Path,
    output_dir: Path,
) -> dict:
    records = []
    for index, (expected, user_input) in enumerate(CASES, 1):
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a tool-selection evaluator. Use a tool whenever the user requests an operation "
                    "that matches an available tool. Do not invent tool results."
                ),
            },
            {"role": "user", "content": user_input},
        ]
        result = generate_ai_message(
            str(model_config),
            messages,
            schema,
            mode,
            str(output_dir / "runs" / name / f"case_{index:02d}_{expected}"),
        )
        calls = result["ai_message"].get("tool_calls", [])
        predicted = [call.get("name") for call in calls]
        records.append(
            {
                "case_index": index,
                "user_input": user_input,
                "expected_tool": expected,
                "predicted_tools": predicted,
                "correct": predicted == [expected],
                "status": result.get("status"),
                "error": result.get("error"),
                "usage": result.get("usage"),
            }
        )
    successful = [record for record in records if record["status"] == "success"]
    usage_rows = [record["usage"] for record in records if isinstance(record.get("usage"), dict)]
    return {
        "variant": name,
        "mode": mode,
        "case_count": len(records),
        "successful_parse_count": len(successful),
        "correct_count": sum(1 for record in records if record["correct"]),
        "accuracy": round(sum(1 for record in records if record["correct"]) / len(records), 4),
        "average_input_tokens": round(sum(row["input_tokens"] for row in usage_rows) / len(usage_rows), 2)
        if usage_rows
        else None,
        "average_output_tokens": round(sum(row["output_tokens"] for row in usage_rows) / len(usage_rows), 2)
        if usage_rows
        else None,
        "records": records,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate real-model tool binding and schema-description variants.")
    parser.add_argument("--model_config", required=True)
    parser.add_argument("--tools_config", required=True)
    parser.add_argument("--toolset", default="basic_tools")
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--include_name_only", action="store_true")
    args = parser.parse_args()

    output_dir = resolve_cli_path(args.outdir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_config = resolve_cli_path(args.model_config)
    tools_config = resolve_cli_path(args.tools_config)
    full_schema = get_tools_schema(str(tools_config), args.toolset, str(output_dir / "schema"))
    variants = [
        ("prompt_json_full", "prompt_json", full_schema),
        ("native_tools_full", "native_tools", full_schema),
    ]
    if args.include_name_only:
        variants.append(("prompt_json_name_only", "prompt_json", _name_only_schema(full_schema)))
    results = [
        _evaluate_variant(name, mode, schema, model_config, output_dir)
        for name, mode, schema in variants
    ]
    summary = {
        "status": "success",
        "model_config": str(model_config),
        "toolset": args.toolset,
        "case_count_per_variant": len(CASES),
        "variants": results,
    }
    write_json(summary, output_dir / "real_tool_calling_comparison.json")
    print(output_dir / "real_tool_calling_comparison.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
