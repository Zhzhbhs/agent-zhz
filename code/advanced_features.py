from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path
from time import perf_counter
from types import UnionType
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

from b3_tool_layer import execute_tool_calls, get_tools_schema
from common.io_utils import read_json, read_text, read_yaml, write_json, write_text
from common.logging_utils import now_iso
from common.path_utils import bootstrap_project_root, resolve_cli_path, resolve_from_file
from common.schemas import make_ai_message


PROJECT_ROOT = bootstrap_project_root()


def _json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _tokenize(text: str) -> list[str]:
    return [item for item in re.split(r"[^A-Za-z0-9\u4e00-\u9fff]+", text.casefold()) if item]


def _write_report(path: Path, lines: list[str]) -> None:
    write_text("\n".join(lines).rstrip() + "\n", path)


# ---------------------------------------------------------------------------
# B3 advanced: auto schema, retry, cache, stats, schema-description comparison


def _json_schema_from_annotation(annotation: Any) -> dict[str, Any]:
    if annotation is inspect._empty:
        return {"type": "string"}
    origin = get_origin(annotation)
    if origin in {Union, UnionType}:
        choices = [item for item in get_args(annotation) if item is not type(None)]
        if len(choices) == 1:
            return _json_schema_from_annotation(choices[0])
        schemas = [_json_schema_from_annotation(item) for item in choices]
        return {"anyOf": schemas} if schemas else {"type": "string"}
    if origin is Literal:
        values = list(get_args(annotation))
        if not values:
            return {"type": "string"}
        schema = _json_schema_from_annotation(type(values[0]))
        schema["enum"] = values
        return schema
    if annotation in {str}:
        return {"type": "string"}
    if annotation in {int}:
        return {"type": "integer"}
    if annotation in {float}:
        return {"type": "number"}
    if annotation in {bool}:
        return {"type": "boolean"}
    if annotation in {dict} or origin is dict:
        return {"type": "object"}
    if annotation in {list, tuple, set} or origin in {list, tuple, set}:
        args = get_args(annotation)
        item_schema = _json_schema_from_annotation(args[0]) if args else {}
        return {"type": "array", "items": item_schema}
    return {"type": "string"}


def _auto_schema_for_tool(name: str, definition: dict) -> dict:
    module = importlib.import_module(definition["module"])
    function = getattr(module, definition["function"])
    signature = inspect.signature(function)
    try:
        type_hints = get_type_hints(function)
    except (NameError, TypeError):
        type_hints = {}
    properties = {}
    required = []
    for param_name, parameter in signature.parameters.items():
        if param_name in {"data_root", "output_dir"}:
            continue
        if parameter.kind in {inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD}:
            continue
        annotation = type_hints.get(param_name, parameter.annotation)
        properties[param_name] = _json_schema_from_annotation(annotation)
        properties[param_name]["description"] = f"Auto-inferred parameter `{param_name}` for {name}."
        if parameter.default is inspect._empty:
            required.append(param_name)
    doc = inspect.getdoc(function) or definition.get("description", "")
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": doc.splitlines()[0] if doc else f"Auto schema for {name}.",
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
            "x-generated-from": f"{definition['module']}.{definition['function']}",
        },
    }


def export_auto_schema(tools_config: Path, toolset: str, outdir: Path) -> list[dict]:
    config = read_yaml(tools_config)
    names = config["toolsets"][toolset]
    schema = [_auto_schema_for_tool(name, config["tools"][name]) for name in names]
    write_json(schema, outdir / "b3_auto_schema_from_python.json")
    return schema


def execute_with_retry_cache_stats(
    tool_calls: list[dict],
    tools_config: Path,
    toolset: str,
    outdir: Path,
    max_retries: int = 1,
) -> dict:
    cache_path = outdir / "b3_tool_cache.json"
    cache = read_json(cache_path) if cache_path.exists() else {}
    config = read_yaml(tools_config)
    definitions = config.get("tools", {}) if isinstance(config, dict) else {}
    messages = []
    records = []
    retryable_types = {"TimeoutError", "RuntimeError", "ConnectionError"}
    for index, call in enumerate(tool_calls, 1):
        definition = definitions.get(call.get("name"), {}) if isinstance(definitions, dict) else {}
        cacheable = bool(definition.get("cacheable", False))
        key = hashlib.sha256(
            _json_dumps(
                {
                    "name": call.get("name"),
                    "args": call.get("args", {}),
                    "version": definition.get("version", 1),
                }
            ).encode()
        ).hexdigest()
        cached_entry = cache.get(key)
        cache_valid = (
            cacheable
            and isinstance(cached_entry, dict)
            and float(cached_entry.get("expires_at", 0)) > time.time()
            and (cached_entry.get("tool_message") or {}).get("status") == "success"
        )
        if cache_valid:
            cached_message = dict(cache[key]["tool_message"])
            cached_message["cache_hit"] = True
            messages.append(cached_message)
            records.append(
                {
                    "index": index,
                    "name": call.get("name"),
                    "status": cached_message.get("status"),
                    "attempts": 0,
                    "cache_hit": True,
                    "latency_ms": 0.0,
                }
            )
            continue
        attempt = 0
        last_message = None
        start = perf_counter()
        while attempt <= max_retries:
            attempt += 1
            [last_message] = execute_tool_calls([call], str(tools_config), toolset, str(outdir))
            if last_message.get("status") == "success":
                break
            try:
                skill_result = json.loads(last_message.get("content", "{}"))
            except json.JSONDecodeError:
                skill_result = {}
            error = skill_result.get("error") or {}
            if error.get("type") not in retryable_types:
                break
            if attempt <= max_retries:
                time.sleep(0.05 * (2 ** (attempt - 1)))
        latency_ms = round((perf_counter() - start) * 1000, 3)
        messages.append(last_message)
        if cacheable and last_message.get("status") == "success":
            cache[key] = {
                "tool_call": call,
                "tool_version": definition.get("version", 1),
                "tool_message": last_message,
                "updated_at": now_iso(),
                "expires_at": time.time() + 3600,
            }
        records.append(
            {
                "index": index,
                "name": call.get("name"),
                "status": last_message.get("status"),
                "attempts": attempt,
                "cache_hit": False,
                "latency_ms": latency_ms,
            }
        )
    total = len(records)
    failures = sum(1 for item in records if item["status"] != "success")
    non_cached = [item["latency_ms"] for item in records if not item["cache_hit"]]
    stats = {
        "status": "success",
        "total_calls": total,
        "success_count": total - failures,
        "failure_count": failures,
        "failure_rate": round(failures / total, 4) if total else 0.0,
        "cache_hits": sum(1 for item in records if item["cache_hit"]),
        "average_latency_ms": round(sum(non_cached) / len(non_cached), 3) if non_cached else 0.0,
        "records": records,
        "per_tool": {},
    }
    for name in sorted({item["name"] for item in records}):
        tool_rows = [item for item in records if item["name"] == name]
        latencies = sorted(item["latency_ms"] for item in tool_rows if not item["cache_hit"])
        p95_index = max(0, math.ceil(len(latencies) * 0.95) - 1) if latencies else 0
        stats["per_tool"][name] = {
            "calls": len(tool_rows),
            "failures": sum(1 for item in tool_rows if item["status"] != "success"),
            "cache_hits": sum(1 for item in tool_rows if item["cache_hit"]),
            "p50_latency_ms": latencies[len(latencies) // 2] if latencies else 0.0,
            "p95_latency_ms": latencies[p95_index] if latencies else 0.0,
        }
    write_json(messages, outdir / "b3_advanced_tool_messages.json")
    write_json(cache, cache_path)
    write_json(stats, outdir / "b3_tool_call_stats.json")
    return stats


def compare_schema_descriptions(tools_schema: list[dict], outdir: Path) -> dict:
    tasks = [
        {"task": "read docs/agent_intro.txt", "expected": "file_reader"},
        {"task": "calculate 23 * 17 + 9", "expected": "calculator"},
        {"task": "search docs for tool calling", "expected": "local_file_search"},
        {"task": "analyze tables/results.csv", "expected": "table_analyzer"},
        {"task": "convert key value text to json", "expected": "format_converter"},
    ]
    variants = {
        "full_description": {
            item["function"]["name"]: item["function"]["description"] for item in tools_schema
        },
        "name_only": {item["function"]["name"]: item["function"]["name"].replace("_", " ") for item in tools_schema},
    }
    rows = []
    for variant_name, descriptions in variants.items():
        correct = 0
        for task in tasks:
            task_tokens = set(_tokenize(task["task"]))
            best_name = None
            best_score = -1
            for name, description in descriptions.items():
                score = len(task_tokens & set(_tokenize(name + " " + description)))
                if score > best_score:
                    best_name = name
                    best_score = score
            ok = best_name == task["expected"]
            correct += int(ok)
            rows.append({"variant": variant_name, **task, "predicted": best_name, "score": best_score, "correct": ok})
    result = {
        "status": "success",
        "metric": "keyword-overlap proxy for schema-description tool-selection accuracy",
        "variants": {
            name: {
                "accuracy": round(sum(1 for row in rows if row["variant"] == name and row["correct"]) / len(tasks), 4),
                "case_count": len(tasks),
            }
            for name in variants
        },
        "cases": rows,
    }
    write_json(result, outdir / "b3_schema_description_comparison.json")
    return result


# ---------------------------------------------------------------------------
# B4 advanced: multiple tool calls, Plan-and-Execute, model/profile comparison


def plan_tool_calls(task: str) -> tuple[list[str], list[dict]]:
    plan = []
    calls = []
    call_index = 1
    path_match = re.search(r"(docs/[A-Za-z0-9_.\-/]+|tables/[A-Za-z0-9_.\-/]+\.(?:csv|tsv))", task)
    if path_match and not path_match.group(1).endswith((".csv", ".tsv")):
        plan.append("Read the requested local document before answering.")
        calls.append(
            {
                "id": f"call_{call_index:03d}",
                "name": "file_reader",
                "args": {"path": path_match.group(1), "max_chars": 2000},
            }
        )
        call_index += 1
    expr_match = re.search(r"(\d+(?:\s*[-+*/]\s*\d+)+)", task)
    if expr_match:
        plan.append("Calculate the arithmetic expression exactly.")
        calls.append(
            {
                "id": f"call_{call_index:03d}",
                "name": "calculator",
                "args": {"expression": expr_match.group(1)},
            }
        )
        call_index += 1
    if any(word in task.lower() for word in ["search", "检索", "搜索"]):
        plan.append("Search local documents for matching passages.")
        calls.append(
            {
                "id": f"call_{call_index:03d}",
                "name": "local_file_search",
                "args": {"query": task, "root_dir": "docs", "file_types": ["txt", "md"], "top_k": 3},
            }
        )
        call_index += 1
    if path_match and path_match.group(1).endswith((".csv", ".tsv")):
        plan.append("Analyze the requested table.")
        calls.append(
            {
                "id": f"call_{call_index:03d}",
                "name": "table_analyzer",
                "args": {"path": path_match.group(1), "max_rows_preview": 5, "describe": True},
            }
        )
    if not calls:
        plan.append("No tool is required; answer directly.")
    return plan, calls


def final_answer_from_tool_messages(tool_messages: list[dict]) -> dict:
    sections = []
    for message in tool_messages:
        result = json.loads(message["content"])
        name = result["skill_name"]
        if result["status"] != "success":
            sections.append(f"- {name}: failed: {result.get('error')}")
            continue
        output = result.get("output") or {}
        if name == "file_reader":
            sections.append(f"- file_reader: read {output.get('source')} ({output.get('num_chars')} chars).")
        elif name == "calculator":
            sections.append(f"- calculator: result = {output.get('result')}.")
        elif name == "local_file_search":
            sections.append(f"- local_file_search: {len(output.get('results', []))} matches.")
        elif name == "table_analyzer":
            sections.append(f"- table_analyzer: {output.get('num_rows')} rows and {output.get('num_columns')} columns.")
        else:
            sections.append(f"- {name}: {json.dumps(output, ensure_ascii=False)[:180]}")
    return make_ai_message("Plan-and-Execute result:\n" + "\n".join(sections), [])


def run_plan_execute_demo(tools_config: Path, outdir: Path) -> dict:
    task = "请读取 docs/agent_intro.txt，并计算 23 * 17 + 9，最后合并回答。"
    plan, calls = plan_tool_calls(task)
    first_ai_message = make_ai_message("", calls)
    tool_messages = execute_tool_calls(calls, str(tools_config), "advanced_tools", str(outdir))
    final_ai_message = final_answer_from_tool_messages(tool_messages)
    report = {
        "status": "success",
        "task": task,
        "plan": plan,
        "first_ai_message": first_ai_message,
        "tool_messages": tool_messages,
        "final_ai_message": final_ai_message,
        "supports_multiple_tool_calls": len(calls) > 1,
        "supports_multiple_tool_messages": len(tool_messages) > 1,
    }
    write_json(report, outdir / "b4_plan_execute_report.json")
    return report


def compare_b4_tool_binding_modes(model_config: Path, tools_schema: list[dict], outdir: Path) -> dict:
    config = read_yaml(model_config)
    schema_chars = len(json.dumps(tools_schema, ensure_ascii=False))
    profiles = config.get("model_profiles") or {
        "default": {
            "model_name_or_path": config.get("model", {}).get("model_name_or_path"),
            "tokenizer_name_or_path": config.get("model", {}).get("tokenizer_name_or_path"),
        }
    }
    result = {
        "status": "success",
        "model_profiles": profiles,
        "mode_comparison": [
            {
                "mode": "prompt_json",
                "tool_binding": "schema injected into prompt",
                "estimated_schema_chars": schema_chars,
                "available_in_code": True,
            },
            {
                "mode": "native_tools",
                "tool_binding": "tokenizer chat template tools parameter when supported, otherwise documented fallback",
                "estimated_schema_chars": schema_chars,
                "available_in_code": True,
            },
        ],
        "token_usage_proxy": {
            "prompt_json_schema_chars": schema_chars,
            "native_tools_schema_chars": schema_chars,
            "note": "Exact token counts require model tokenizer during real runs; this report records a deterministic proxy.",
        },
    }
    write_json(result, outdir / "b4_model_and_tool_binding_comparison.json")
    return result


# ---------------------------------------------------------------------------
# B5 advanced: keyword/vector search, compression, updates, bad-memory analysis


def _memory_paths(config_path: Path) -> dict[str, Path | int]:
    config = read_yaml(config_path)
    memory = config["memory"]
    root = resolve_from_file(memory["root_dir"], config_path)
    return {
        "root": root,
        "index": root / memory["index_path"],
        "conversations": root / memory["conversation_memory_dir"],
        "global": root / memory["global_memory_dir"],
        "max_chars": int(memory["max_memory_chars"]),
    }


def _read_memory_docs(config_path: Path) -> list[dict]:
    paths = _memory_paths(config_path)
    index = read_json(paths["index"]) if Path(paths["index"]).exists() else {}
    docs = []
    for memory_id, metadata in index.items():
        rel_path = metadata.get("path")
        if not isinstance(rel_path, str):
            continue
        doc_path = (paths["root"] / rel_path).resolve()
        if not doc_path.is_file():
            continue
        docs.append({"memory_id": memory_id, "metadata": metadata, "content": read_text(doc_path), "path": doc_path})
    return docs


def _hash_vector(tokens: list[str], dims: int = 64) -> list[float]:
    vec = [0.0] * dims
    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = digest[0] % dims
        sign = 1.0 if digest[1] % 2 == 0 else -1.0
        vec[index] += sign
    norm = math.sqrt(sum(value * value for value in vec)) or 1.0
    return [value / norm for value in vec]


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def search_memory(config_path: Path, query: str, top_k: int, mode: str, outdir: Path) -> dict:
    query_tokens = _tokenize(query)
    query_counter = Counter(query_tokens)
    query_vector = _hash_vector(query_tokens)
    rows = []
    for doc in _read_memory_docs(config_path):
        text = f"{doc['metadata'].get('title', '')} {doc['metadata'].get('summary', '')} {doc['content']}"
        tokens = _tokenize(text)
        if mode == "keyword":
            counts = Counter(tokens)
            score = sum(query_counter[token] * counts.get(token, 0) for token in query_counter)
        elif mode == "vector":
            score = _cosine(query_vector, _hash_vector(tokens))
        else:
            raise ValueError("mode must be keyword or vector")
        snippet = doc["content"][:180].replace("\n", " ")
        rows.append(
            {
                "memory_id": doc["memory_id"],
                "title": doc["metadata"].get("title"),
                "memory_type": doc["metadata"].get("memory_type"),
                "score": round(float(score), 6),
                "path": doc["metadata"].get("path"),
                "snippet": snippet,
            }
        )
    rows.sort(key=lambda item: item["score"], reverse=True)
    result = {"status": "success", "mode": mode, "query": query, "top_k": top_k, "results": rows[:top_k]}
    write_json(result, outdir / f"b5_{mode}_search.json")
    return result


def compress_text(text: str, max_chars: int = 420) -> str:
    pieces = [item.strip() for item in re.split(r"\n+|(?<=[。！？.!?])", text) if item.strip()]
    summary = []
    total = 0
    for piece in pieces:
        if total + len(piece) > max_chars:
            break
        summary.append(piece)
        total += len(piece)
    if not summary:
        return text[:max_chars]
    return "\n".join(summary)


def _memory_field(line: str) -> tuple[str, str] | None:
    """Parse a simple ``field: value`` memory line for deterministic merging."""
    stripped = line.strip().lstrip("-*").strip()
    if ":" not in stripped and "：" not in stripped:
        return None
    separator = "：" if "：" in stripped else ":"
    field, value = stripped.split(separator, 1)
    field = field.strip()
    value = value.strip()
    if not field or not value or len(field) > 80:
        return None
    return field.casefold(), value


def merge_memory_content(existing: str, incoming: str) -> tuple[str, dict[str, Any]]:
    """Merge memory text and record duplicate, supplement, and conflict actions.

    Exact duplicate lines are ignored.  A new ``field: value`` line replaces an
    older line with the same field and a different value; other new lines are
    appended as supplements.  The returned comparison is the evidence required
    to explain how the old and new documents were reconciled.
    """
    existing_lines = [line.rstrip() for line in existing.splitlines()]
    normalized_to_index = {
        line.strip().casefold(): index
        for index, line in enumerate(existing_lines)
        if line.strip()
    }
    fields: dict[str, tuple[int, str]] = {}
    for index, line in enumerate(existing_lines):
        parsed = _memory_field(line)
        if parsed:
            fields[parsed[0]] = (index, parsed[1])

    duplicates: list[str] = []
    supplements: list[str] = []
    conflicts: list[dict[str, str]] = []
    for raw_line in incoming.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        normalized = line.casefold()
        if normalized in normalized_to_index:
            duplicates.append(line)
            continue
        parsed = _memory_field(line)
        if parsed and parsed[0] in fields:
            index, old_value = fields[parsed[0]]
            if old_value.casefold() == parsed[1].casefold():
                duplicates.append(line)
                continue
            old_line = existing_lines[index]
            existing_lines[index] = line
            conflicts.append(
                {
                    "field": parsed[0],
                    "old_line": old_line,
                    "new_line": line,
                    "resolution": "replace_old_with_new",
                }
            )
            normalized_to_index.pop(old_line.strip().casefold(), None)
            normalized_to_index[normalized] = index
            fields[parsed[0]] = (index, parsed[1])
            continue
        existing_lines.append(line)
        normalized_to_index[normalized] = len(existing_lines) - 1
        if parsed:
            fields[parsed[0]] = (len(existing_lines) - 1, parsed[1])
        supplements.append(line)

    merged = "\n".join(existing_lines).rstrip() + "\n"
    comparison = {
        "duplicate_lines_skipped": duplicates,
        "supplement_lines_appended": supplements,
        "conflicts_resolved": conflicts,
        "policy": "exact duplicate -> skip; same field with new value -> replace; otherwise -> append",
    }
    return merged, comparison


def update_memory_document(config_path: Path, outdir: Path) -> dict:
    paths = _memory_paths(config_path)
    Path(paths["conversations"]).mkdir(parents=True, exist_ok=True)
    index = read_json(paths["index"]) if Path(paths["index"]).exists() else {}
    memory_id = "mem_conversation_advanced_update_demo"
    rel_path = "conversations/advanced_update_demo.md"
    target = paths["root"] / rel_path
    previous_persisted = read_text(target) if target.exists() else None
    # Use a fixed baseline for this controlled acceptance case so every run
    # demonstrates all three branches even after the demo document was updated
    # by an earlier run.  Only this dedicated demo memory is reset.
    existing = (
        "# Advanced Update Demo\n\n"
        "模型配置：Qwen3.5-4B\n"
        "检索能力：关键词检索\n"
        "补充：当前只记录关键词检索。\n"
    )
    incoming = (
        "# Advanced Update Demo\n"
        "模型配置：Qwen3.5-4B + Search DPO\n"
        "检索能力：关键词检索\n"
        "补充：Agent memory 支持更新、去重、关键词检索和向量检索。\n"
        "补充能力：向量检索与冲突管理\n"
    )
    merged, comparison = merge_memory_content(existing, incoming)
    if comparison["conflicts_resolved"]:
        action = "conflict_resolved"
    elif comparison["supplement_lines_appended"]:
        action = "supplement_appended"
    else:
        action = "duplicates_skipped"
    write_text(merged, target)
    now = now_iso()
    index[memory_id] = {
        "memory_id": memory_id,
        "memory_type": "conversation",
        "title": "Advanced Update Demo",
        "summary": compress_text(merged, 180),
        "path": rel_path,
        "conversation_id": "advanced_update_demo",
        "created_at": index.get(memory_id, {}).get("created_at", now),
        "updated_at": now,
    }
    write_json(index, paths["index"])
    result = {
        "status": "success",
        "memory_id": memory_id,
        "action": action,
        "path": rel_path,
        "previous_persisted_content": previous_persisted,
        "old_content": existing,
        "incoming_content": incoming,
        "merged_content": merged,
        "comparison": comparison,
    }
    write_json(result, outdir / "b5_memory_update_result.json")
    return result


def analyze_bad_memory_effect(config_path: Path, outdir: Path) -> dict:
    query = "Agent 系统如何调用工具？"
    selected = search_memory(config_path, query, 3, "keyword", outdir)
    bad_memory = "错误记忆：Agent 不能调用工具，也不会读取本地文件。"
    bad_tokens = set(_tokenize(bad_memory))
    risk_rows = []
    for item in selected["results"]:
        snippet_tokens = set(_tokenize(item["snippet"]))
        overlap = len(bad_tokens & snippet_tokens)
        risk_rows.append({"memory_id": item["memory_id"], "conflict_overlap": overlap, "risk": "high" if overlap >= 2 else "low"})
    result = {
        "status": "success",
        "query": query,
        "bad_memory": bad_memory,
        "risk_assessment": risk_rows,
        "mitigation": "低分或冲突 memory 应在注入前降权、标注或人工复核。",
    }
    write_json(result, outdir / "b5_bad_memory_effect_analysis.json")
    return result


# ---------------------------------------------------------------------------
# One-command demo


def _module_outdirs(args: argparse.Namespace) -> tuple[dict[str, Path], Path]:
    if args.evidence_root:
        root = resolve_cli_path(args.evidence_root)
        run_id = str(args.run_id or "advanced").strip()
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", run_id):
            raise ValueError("run_id may contain only letters, numbers, dot, underscore, and hyphen")
        directories = {name: root / name / run_id / "advanced" for name in ("B1", "B2", "B3", "B4", "B5")}
        index_dir = root
    elif args.outdir:
        legacy = resolve_cli_path(args.outdir)
        directories = {name: legacy for name in ("B1", "B2", "B3", "B4", "B5")}
        index_dir = legacy
    else:
        raise ValueError("either --evidence_root or --outdir is required")
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)
    index_dir.mkdir(parents=True, exist_ok=True)
    return directories, index_dir


def run_all(args: argparse.Namespace) -> dict:
    module_dirs, index_dir = _module_outdirs(args)
    b1_dir = module_dirs["B1"]
    b2_dir = module_dirs["B2"]
    b3_dir = module_dirs["B3"]
    b4_dir = module_dirs["B4"]
    b5_dir = module_dirs["B5"]
    tools_config = resolve_cli_path(args.tools_config)
    memory_config = resolve_cli_path(args.memory_config)
    model_config = resolve_cli_path(args.model_config)

    write_json(
        {
            "status": "implemented",
            "features": [
                "multi-turn input and repeated tool loop",
                "checkpoint resume at the B4-to-B3 boundary",
                "batch execution",
                "history compression",
                "system-prompt template switching and addition",
            ],
            "runtime": "code/b1_agent_runtime.py",
            "terminal_evidence": "scripts/run_module_evidence.sh",
        },
        b1_dir / "b1_advanced_feature_map.json",
    )
    write_json(
        {
            "status": "implemented",
            "features": [
                "TF-IDF local search",
                "sandboxed code execution",
                "composite skills",
                "structured error codes",
                "resource and risk limits",
            ],
            "runtime": "code/b2_run_skill.py",
            "terminal_evidence": "scripts/run_module_evidence.sh",
        },
        b2_dir / "b2_advanced_feature_map.json",
    )

    tools_schema = get_tools_schema(str(tools_config), args.toolset, str(b3_dir))
    auto_schema = export_auto_schema(tools_config, args.toolset, b3_dir)
    batch_calls = [
        {"id": "call_file_001", "name": "file_reader", "args": {"path": "docs/agent_intro.txt", "max_chars": 500}},
        {"id": "call_calc_001", "name": "calculator", "args": {"expression": "23 * 17 + 9"}},
        {"id": "call_calc_002", "name": "calculator", "args": {"expression": "23 * 17 + 9"}},
        {"id": "call_search_001", "name": "local_file_search", "args": {"query": "tool calling", "root_dir": "docs", "file_types": ["txt", "md"], "top_k": 2}},
    ]
    write_json({"tool_calls": batch_calls}, b3_dir / "b3_advanced_batch_tool_calls.json")
    b3_stats = execute_with_retry_cache_stats(batch_calls, tools_config, args.toolset, b3_dir, max_retries=1)
    b3_compare = compare_schema_descriptions(tools_schema, b3_dir)

    b4_plan = run_plan_execute_demo(tools_config, b4_dir)
    b4_compare = compare_b4_tool_binding_modes(model_config, tools_schema, b4_dir)

    b5_keyword = search_memory(memory_config, "Agent 工具调用 memory", args.top_k, "keyword", b5_dir)
    b5_vector = search_memory(memory_config, "Agent 工具调用 memory", args.top_k, "vector", b5_dir)
    b5_update = update_memory_document(memory_config, b5_dir)
    b5_bad = analyze_bad_memory_effect(memory_config, b5_dir)

    report_lines = [
        "# Advanced Requirements Report",
        "",
        "## B1",
        "- Done: multi-turn input, repeated tool-call loop, checkpoint resume, batch tasks, deterministic history compression, prompt-template switching.",
        "- Evidence: `B1_ADVANCED_USAGE.md`, `data/b1_advanced/`, and `b1_agent_runtime.py`.",
        "",
        "## B2",
        "- Done: enhanced local search, sandboxed code execution, composite skills, error codes, and resource limits.",
        "- Evidence: `skills/local_file_search.py`, `skills/code_executor.py`, `skills/composite_skills.py`, `b2_run_skill.py`.",
        "",
        "## B3",
        f"- Auto schema generated from Python functions: `{len(auto_schema)}` tools.",
        f"- Retry/cache/statistics report: `{b3_stats['success_count']}` successes, cache hits `{b3_stats['cache_hits']}`.",
        f"- Schema-description comparison variants: `{', '.join(b3_compare['variants'])}`.",
        "",
        "## B4",
        f"- Plan-and-Execute produced `{len(b4_plan['first_ai_message']['tool_calls'])}` tool calls and `{len(b4_plan['tool_messages'])}` ToolMessages.",
        f"- Tool-binding/model comparison profiles: `{', '.join(b4_compare['model_profiles'])}`.",
        "",
        "## B5",
        f"- Keyword memory search results: `{len(b5_keyword['results'])}`.",
        f"- Vector memory search results: `{len(b5_vector['results'])}`.",
        f"- Memory update action: `{b5_update['action']}`.",
        f"- Bad-memory analysis rows: `{len(b5_bad['risk_assessment'])}`.",
        "",
        "## Output Files",
    ]
    for module_name, directory in module_dirs.items():
        report_lines.append(f"- `{module_name}`: `{directory}`")
    report_name = f"advanced_requirements_report_{args.run_id}.md" if args.evidence_root and args.run_id else "advanced_requirements_report.md"
    report_path = index_dir / report_name
    _write_report(report_path, report_lines)
    result = {
        "status": "success",
        "module_outdirs": {name: str(path) for name, path in module_dirs.items()},
        "report_path": str(report_path),
    }
    summary_name = f"advanced_requirements_summary_{args.run_id}.json" if args.evidence_root and args.run_id else "advanced_requirements_summary.json"
    write_json(result, index_dir / summary_name)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run advanced B1-B5 requirement demonstrations.")
    parser.add_argument("--tools_config", default="../configs/tools.yaml")
    parser.add_argument("--memory_config", default="../configs/memory.yaml")
    parser.add_argument("--model_config", default="../configs/model.yaml")
    parser.add_argument("--toolset", default="advanced_tools")
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--outdir", help="Legacy single-directory output mode.")
    parser.add_argument("--evidence_root", help="Canonical root containing outputs/B1 through outputs/B5.")
    parser.add_argument("--run_id", help="Run directory name used with --evidence_root.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = run_all(args)
        print(result["report_path"])
        return 0
    except Exception as exc:
        print(f"fatal: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
