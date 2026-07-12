from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from common.io_utils import append_jsonl, read_json, read_text, read_yaml, write_json, write_text
from common.logging_utils import now_iso
from common.path_utils import resolve_cli_path, resolve_from_file


def _memory_paths(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path).resolve()
    config = read_yaml(path)
    if not isinstance(config, dict) or not isinstance(config.get("memory"), dict):
        raise ValueError("memory.yaml must define a memory object")
    memory = config["memory"]
    required = ["root_dir", "global_memory_dir", "conversation_memory_dir", "index_path", "max_memory_chars"]
    missing = [name for name in required if name not in memory]
    if missing:
        raise ValueError(f"memory.yaml missing: {', '.join(missing)}")
    root = resolve_from_file(memory["root_dir"], path)
    max_chars = memory["max_memory_chars"]
    if not isinstance(max_chars, int) or isinstance(max_chars, bool) or max_chars <= 0:
        raise ValueError("max_memory_chars must be a positive integer")
    return {
        "root": root,
        "global": root / memory["global_memory_dir"],
        "conversations": root / memory["conversation_memory_dir"],
        "long_term": root / memory.get("long_term_memory_dir", "long_term"),
        "index": root / memory["index_path"],
        "max_chars": max_chars,
        "auto_recall": _recall_config(memory.get("auto_recall")),
        "long_term_config": _long_term_config(memory.get("long_term")),
    }


def _recall_config(raw: Any) -> dict[str, Any]:
    raw = raw if isinstance(raw, dict) else {}
    memory_types = raw.get("memory_types", ["long_term", "conversation"])
    if not isinstance(memory_types, list) or not all(isinstance(item, str) for item in memory_types):
        raise ValueError("memory.auto_recall.memory_types must be a list of strings")
    return {
        "enabled": bool(raw.get("enabled", True)),
        "top_k": max(1, int(raw.get("top_k", 4))),
        "min_score": max(0.0, float(raw.get("min_score", 0.08))),
        "memory_types": memory_types,
        "max_chars_per_doc": max(200, int(raw.get("max_chars_per_doc", 1000))),
        "recency_weight": max(0.0, float(raw.get("recency_weight", 0.15))),
    }


def _long_term_config(raw: Any) -> dict[str, Any]:
    raw = raw if isinstance(raw, dict) else {}
    return {
        "enabled": bool(raw.get("enabled", True)),
        "max_turns": max(1, int(raw.get("max_turns", 30))),
        "max_chars_per_turn": max(100, int(raw.get("max_chars_per_turn", 700))),
        "summary_max_chars": max(200, int(raw.get("summary_max_chars", 1200))),
    }


def _read_index(index_path: Path) -> dict:
    if not index_path.exists():
        return {}
    index = read_json(index_path)
    if not isinstance(index, dict):
        raise ValueError("memory_index.json must be an object")
    return index


def _tokenize(text: str) -> list[str]:
    lowered = text.casefold()
    latin = re.findall(r"[a-z0-9_./-]+", lowered)
    cjk_runs = re.findall(r"[\u4e00-\u9fff]+", lowered)
    cjk_tokens: list[str] = []
    for run in cjk_runs:
        cjk_tokens.extend(run)
        cjk_tokens.extend(run[index : index + 2] for index in range(max(0, len(run) - 1)))
    return latin + cjk_tokens


def _safe_document_path(root: Path, relative_path: str) -> Path:
    document_path = (root / relative_path).resolve()
    try:
        document_path.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError("memory path escapes root") from exc
    return document_path


def _parse_timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _memory_intent(query: str) -> bool:
    lowered = query.casefold()
    markers = ["记得", "之前", "上次", "以前", "旧会话", "历史", "previous", "remember", "last time"]
    return any(marker in lowered for marker in markers)


def _relevant_excerpt(text: str, query_tokens: list[str], max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    query_counts = Counter(query_tokens)
    paragraphs = [item.strip() for item in re.split(r"\n\s*\n", text) if item.strip()]
    scored = []
    for index, paragraph in enumerate(paragraphs):
        counts = Counter(_tokenize(paragraph))
        overlap = sum(min(counts[token], count) for token, count in query_counts.items())
        structural_bonus = 0.3 if paragraph.startswith(("## Final Answer", "## Dialogue", "User:", "Assistant:")) else 0.0
        scored.append((overlap + structural_bonus, index, paragraph))
    chosen = sorted(scored, key=lambda item: (-item[0], item[1]))[:8]
    chosen.sort(key=lambda item: item[1])
    pieces = []
    used = 0
    for _, _, paragraph in chosen:
        remaining = max_chars - used
        if remaining <= 0:
            break
        piece = paragraph[:remaining]
        pieces.append(piece)
        used += len(piece) + 2
    return "\n\n".join(pieces)[:max_chars]


def _rank_memories(
    index: dict,
    root: Path,
    query: str,
    recall: dict[str, Any],
    excluded_ids: set[str],
    excluded_conversation_id: str | None,
) -> list[dict[str, Any]]:
    query_tokens = _tokenize(query)
    if not query_tokens:
        return []
    candidates = []
    for memory_id, metadata in index.items():
        if memory_id in excluded_ids or not isinstance(metadata, dict):
            continue
        if excluded_conversation_id and metadata.get("conversation_id") == excluded_conversation_id:
            continue
        if metadata.get("memory_type") not in recall["memory_types"]:
            continue
        relative_path = metadata.get("path")
        if not isinstance(relative_path, str):
            continue
        try:
            path = _safe_document_path(root, relative_path)
        except ValueError:
            continue
        if not path.is_file():
            continue
        content = read_text(path)
        searchable = " ".join(
            [
                str(metadata.get("title", "")),
                str(metadata.get("summary", "")),
                " ".join(str(item) for item in metadata.get("keywords", []) if isinstance(item, str)),
                content[:20000],
            ]
        )
        tokens = _tokenize(searchable)
        candidates.append(
            {
                "memory_id": memory_id,
                "metadata": metadata,
                "path": path,
                "content": content,
                "tokens": tokens,
            }
        )
    if not candidates:
        return []
    document_frequency = Counter()
    for candidate in candidates:
        document_frequency.update(set(candidate["tokens"]))
    query_counts = Counter(query_tokens)
    query_weight = 0.0
    idf_by_token = {}
    for token in query_counts:
        idf = math.log((len(candidates) + 1.0) / (document_frequency.get(token, 0) + 0.5)) + 1.0
        idf_by_token[token] = idf
        query_weight += idf * query_counts[token]
    now = datetime.now(timezone.utc)
    allow_recency_fallback = _memory_intent(query)
    rows = []
    for candidate in candidates:
        counts = Counter(candidate["tokens"])
        lexical = sum(
            idf_by_token[token] * min(counts.get(token, 0), query_counts[token])
            for token in query_counts
        ) / max(query_weight, 1e-9)
        updated = _parse_timestamp(candidate["metadata"].get("updated_at"))
        age_days = max(0.0, (now - updated).total_seconds() / 86400.0) if updated else 3650.0
        recency = 1.0 / (1.0 + age_days / 30.0)
        type_bonus = 0.08 if candidate["metadata"].get("memory_type") == "long_term" else 0.0
        score = lexical + recall["recency_weight"] * recency + type_bonus
        if lexical < recall["min_score"] and not (allow_recency_fallback and recency > 0.1):
            continue
        rows.append(
            {
                **candidate,
                "score": round(score, 6),
                "lexical_score": round(lexical, 6),
                "recency_score": round(recency, 6),
            }
        )
    rows.sort(key=lambda item: (item["score"], item["metadata"].get("updated_at", "")), reverse=True)
    return rows[: recall["top_k"]]


def load_memory(
    config_path: str,
    selected_memory_ids: list[str],
    use_global_memory: bool,
    query: str | None = None,
    outdir: str | None = None,
    auto_recall: bool | None = None,
    recall_top_k: int | None = None,
    exclude_conversation_id: str | None = None,
) -> dict:
    if not isinstance(selected_memory_ids, list) or not all(isinstance(item, str) for item in selected_memory_ids):
        raise ValueError("selected_memory_ids must be a list of strings")
    paths = _memory_paths(config_path)
    index = _read_index(paths["index"])
    ordered_entries: list[dict[str, Any]] = []
    if use_global_memory:
        ordered_entries.extend(
            {"memory_id": key, "selection_reason": "global", "score": None}
            for key, item in sorted(index.items())
            if isinstance(item, dict) and item.get("memory_type") == "global"
        )
    ordered_entries.extend(
        {"memory_id": memory_id, "selection_reason": "explicit", "score": None}
        for memory_id in selected_memory_ids
    )
    deduplicated = []
    seen_ids: set[str] = set()
    for entry in ordered_entries:
        if entry["memory_id"] not in seen_ids:
            deduplicated.append(entry)
            seen_ids.add(entry["memory_id"])
    ordered_entries = deduplicated

    recall = dict(paths["auto_recall"])
    if auto_recall is not None:
        recall["enabled"] = bool(auto_recall)
    if recall_top_k is not None:
        if not isinstance(recall_top_k, int) or isinstance(recall_top_k, bool) or recall_top_k < 1:
            raise ValueError("recall_top_k must be a positive integer")
        recall["top_k"] = recall_top_k
    recalled = []
    if recall["enabled"] and isinstance(query, str) and query.strip():
        recalled = _rank_memories(
            index,
            paths["root"],
            query,
            recall,
            seen_ids,
            exclude_conversation_id,
        )
        for row in recalled:
            ordered_entries.append(
                {
                    "memory_id": row["memory_id"],
                    "selection_reason": "auto_recall",
                    "score": row["score"],
                    "lexical_score": row["lexical_score"],
                    "recency_score": row["recency_score"],
                }
            )
            seen_ids.add(row["memory_id"])

    docs = []
    errors = []
    remaining = int(paths["max_chars"])
    any_truncated = False
    for entry in ordered_entries:
        memory_id = entry["memory_id"]
        metadata = index.get(memory_id)
        if not isinstance(metadata, dict):
            errors.append({"memory_id": memory_id, "type": "MemoryNotFound", "message": "memory_id does not exist"})
            continue
        relative_path = metadata.get("path")
        if not isinstance(relative_path, str):
            errors.append({"memory_id": memory_id, "type": "InvalidMetadata", "message": "memory path is missing"})
            continue
        try:
            document_path = _safe_document_path(paths["root"], relative_path)
        except ValueError:
            errors.append({"memory_id": memory_id, "type": "InvalidPath", "message": "memory path escapes root"})
            continue
        if not document_path.is_file():
            errors.append({"memory_id": memory_id, "type": "FileNotFoundError", "message": f"memory file not found: {relative_path}"})
            continue
        original = read_text(document_path)
        per_doc_limit = int(recall["max_chars_per_doc"]) if entry["selection_reason"] == "auto_recall" else len(original)
        include_limit = min(remaining, per_doc_limit) if remaining > 0 else 0
        included = (
            _relevant_excerpt(original, _tokenize(query or ""), include_limit)
            if entry["selection_reason"] == "auto_recall" and include_limit > 0
            else original[:include_limit]
        )
        truncated = len(included) < len(original)
        any_truncated = any_truncated or truncated
        if included:
            docs.append(
                {
                    "memory_id": memory_id,
                    "memory_type": metadata.get("memory_type"),
                    "title": metadata.get("title", memory_id),
                    "path": relative_path,
                    "content": included,
                    "original_chars": len(original),
                    "included_chars": len(included),
                    "truncated": truncated,
                    "selection_reason": entry["selection_reason"],
                    "score": entry.get("score"),
                    "lexical_score": entry.get("lexical_score"),
                    "recency_score": entry.get("recency_score"),
                }
            )
            remaining -= len(included)
    if errors and docs:
        status = "partial"
    elif errors:
        status = "error"
    else:
        status = "success"
    result = {
        "status": status,
        "query": query,
        "selected_memory_docs": docs,
        "max_memory_chars": paths["max_chars"],
        "total_chars": sum(item["included_chars"] for item in docs),
        "truncated": any_truncated,
        "auto_recall": {
            "enabled": recall["enabled"],
            "top_k": recall["top_k"],
            "memory_types": recall["memory_types"],
            "recalled_ids": [item["memory_id"] for item in docs if item["selection_reason"] == "auto_recall"],
        },
        "errors": errors,
    }
    if outdir:
        output_dir = Path(outdir)
        write_json(result, output_dir / "selected_memory.json")
        append_jsonl(
            {
                "timestamp": now_iso(),
                "operation": "load",
                "status": status,
                "selected_ids": [item["memory_id"] for item in docs],
                "auto_recalled_ids": [item["memory_id"] for item in docs if item["selection_reason"] == "auto_recall"],
                "errors": errors,
            },
            output_dir / "memory_log.jsonl",
        )
    return result


def _safe_conversation_id(conversation_id: str) -> str:
    if not isinstance(conversation_id, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", conversation_id):
        raise ValueError("conversation_id may only contain letters, numbers, dot, underscore, and hyphen")
    return conversation_id


def save_memory(
    config_path: str,
    conversation_id: str,
    save_type: str,
    messages_path: str,
    trace_path: str,
    answer_path: str,
    outdir: str | None = None,
) -> dict:
    conversation_id = _safe_conversation_id(conversation_id)
    if save_type not in {"conversation", "global"}:
        raise ValueError("save_type must be conversation or global")
    paths = _memory_paths(config_path)
    messages = read_json(messages_path)
    trace = read_json(trace_path)
    answer = read_text(answer_path).strip()
    if not isinstance(messages, list) or not isinstance(trace, dict):
        raise ValueError("messages must be an array and trace must be an object")
    now = now_iso()
    memory_id = f"mem_{save_type}_{conversation_id}"
    target_dir = paths["conversations"] if save_type == "conversation" else paths["global"]
    relative_dir = "conversations" if save_type == "conversation" else "global"
    target_path = Path(target_dir) / f"{conversation_id}.md"
    relative_path = f"{relative_dir}/{conversation_id}.md"
    title = f"{save_type.title()} {conversation_id}"
    summary = answer[:200]
    markdown = (
        f"# {title}\n\n"
        f"- memory_id: `{memory_id}`\n"
        f"- conversation_id: `{conversation_id}`\n"
        f"- created_or_updated_at: `{now}`\n\n"
        "## Final Answer\n\n"
        f"{answer}\n\n"
        "## Messages\n\n```json\n"
        f"{json.dumps(messages, ensure_ascii=False, indent=2)}\n```\n\n"
        "## Trace\n\n```json\n"
        f"{json.dumps(trace, ensure_ascii=False, indent=2)}\n```\n"
    )
    write_text(markdown, target_path)
    index = _read_index(paths["index"])
    existing = index.get(memory_id, {})
    created_at = existing.get("created_at", now)
    index[memory_id] = {
        "memory_id": memory_id,
        "memory_type": save_type,
        "title": title,
        "summary": summary,
        "path": relative_path,
        "conversation_id": conversation_id,
        "created_at": created_at,
        "updated_at": now,
    }
    write_json(index, paths["index"])
    result = {
        "status": "success",
        "memory_id": memory_id,
        "memory_type": save_type,
        "conversation_id": conversation_id,
        "title": title,
        "summary": summary,
        "path": relative_path,
        "index_path": Path(paths["index"]).name,
        "created_at": created_at,
        "updated_at": now,
        "source_paths": {
            "messages": str(messages_path),
            "trace": str(trace_path),
            "answer": str(answer_path),
        },
    }
    if outdir:
        output_dir = Path(outdir)
        write_json(result, output_dir / "saved_memory.json")
        append_jsonl(
            {"timestamp": now, "operation": "save", "status": "success", "memory_id": memory_id},
            output_dir / "memory_log.jsonl",
        )
    return result


def _compact_text(text: str, max_chars: int) -> str:
    normalized = re.sub(r"\s+", " ", str(text)).strip()
    return normalized if len(normalized) <= max_chars else normalized[: max_chars - 3] + "..."


def _memory_keywords(text: str, limit: int = 24) -> list[str]:
    stopwords = {
        "the", "and", "for", "with", "this", "that", "一个", "这个", "可以", "进行", "以及",
        "用户", "助手", "回答", "问题", "我们", "你们", "他们", "什么", "怎么", "需要",
    }
    counts = Counter(
        token
        for token in _tokenize(text)
        if token not in stopwords and ((token.isascii() and len(token) >= 3) or (not token.isascii() and len(token) >= 2))
    )
    return [token for token, _ in counts.most_common(limit)]


def save_long_term_memory(
    config_path: str,
    session_id: str,
    turns: list[dict[str, Any]],
    outdir: str | None = None,
) -> dict:
    session_id = _safe_conversation_id(session_id)
    if not isinstance(turns, list):
        raise ValueError("turns must be a list")
    paths = _memory_paths(config_path)
    settings = paths["long_term_config"]
    if not settings["enabled"]:
        return {"status": "disabled", "session_id": session_id}
    paths["long_term"].mkdir(parents=True, exist_ok=True)
    state_path = paths["long_term"] / f"{session_id}.json"
    existing_turns = []
    if state_path.is_file():
        state = read_json(state_path)
        if isinstance(state, dict) and isinstance(state.get("turns"), list):
            existing_turns = state["turns"]
    combined_turns = [*existing_turns, *turns]
    normalized = []
    seen = set()
    for index, item in enumerate(combined_turns, 1):
        if not isinstance(item, dict):
            raise ValueError(f"turns[{index}] must be an object")
        user_input = _compact_text(item.get("user_input", ""), settings["max_chars_per_turn"])
        final_answer = _compact_text(item.get("final_answer", ""), settings["max_chars_per_turn"])
        if not user_input and not final_answer:
            continue
        key = (user_input, final_answer)
        if key in seen:
            continue
        seen.add(key)
        normalized.append(
            {
                "conversation_id": str(item.get("conversation_id", "")),
                "user_input": user_input,
                "final_answer": final_answer,
                "tool_names": [str(name) for name in item.get("tool_names", []) if isinstance(name, str)],
                "timestamp": str(item.get("timestamp", "")),
            }
        )
    normalized = normalized[-settings["max_turns"] :]
    if not normalized:
        raise ValueError("cannot save empty long-term memory")
    now = now_iso()
    memory_id = f"mem_long_term_{session_id}"
    target_path = paths["long_term"] / f"{session_id}.md"
    relative_path = f"long_term/{session_id}.md"
    dialogue_lines = []
    for index, turn in enumerate(normalized, 1):
        dialogue_lines.extend(
            [
                f"### Turn {index}",
                "",
                f"User: {turn['user_input']}",
                "",
                f"Assistant: {turn['final_answer']}",
            ]
        )
        if turn["tool_names"]:
            dialogue_lines.extend(["", f"Tools: {', '.join(turn['tool_names'])}"])
        dialogue_lines.append("")
    searchable_text = "\n".join(dialogue_lines)
    summary_parts = []
    for turn in normalized[-6:]:
        summary_parts.append(f"User: {turn['user_input']}")
        if turn["final_answer"]:
            summary_parts.append(f"Assistant: {turn['final_answer']}")
    summary = _compact_text(" | ".join(summary_parts), settings["summary_max_chars"])
    keywords = _memory_keywords(summary + " " + searchable_text)
    markdown = (
        f"# Long-term Session {session_id}\n\n"
        f"- memory_id: `{memory_id}`\n"
        f"- session_id: `{session_id}`\n"
        f"- updated_at: `{now}`\n"
        f"- turn_count: `{len(normalized)}`\n"
        f"- keywords: `{', '.join(keywords)}`\n\n"
        "## Session Summary\n\n"
        f"{summary}\n\n"
        "## Dialogue Highlights\n\n"
        + searchable_text.rstrip()
        + "\n"
    )
    write_text(markdown, target_path)
    write_json({"session_id": session_id, "turns": normalized, "updated_at": now}, state_path)
    index = _read_index(paths["index"])
    existing = index.get(memory_id, {})
    created_at = existing.get("created_at", now)
    source_conversation_ids = [item["conversation_id"] for item in normalized if item["conversation_id"]]
    index[memory_id] = {
        "memory_id": memory_id,
        "memory_type": "long_term",
        "title": f"Long-term Session {session_id}",
        "summary": summary,
        "keywords": keywords,
        "path": relative_path,
        "state_path": f"long_term/{session_id}.json",
        "conversation_id": session_id,
        "source_conversation_ids": source_conversation_ids,
        "turn_count": len(normalized),
        "created_at": created_at,
        "updated_at": now,
    }
    write_json(index, paths["index"])
    result = {
        "status": "success",
        "memory_id": memory_id,
        "memory_type": "long_term",
        "session_id": session_id,
        "summary": summary,
        "keywords": keywords,
        "path": relative_path,
        "turn_count": len(normalized),
        "created_at": created_at,
        "updated_at": now,
    }
    if outdir:
        output_dir = Path(outdir)
        write_json(result, output_dir / "saved_long_term_memory.json")
        append_jsonl(
            {"timestamp": now, "operation": "save_long_term", "status": "success", "memory_id": memory_id},
            output_dir / "memory_log.jsonl",
        )
    return result


def parse_bool(value: str) -> bool:
    lowered = value.lower()
    if lowered in {"true", "1", "yes"}:
        return True
    if lowered in {"false", "0", "no"}:
        return False
    raise argparse.ArgumentTypeError("expected true or false")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Select or save local memory documents.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--select_memory_ids", nargs="*")
    parser.add_argument("--use_global_memory", type=parse_bool)
    parser.add_argument("--auto_recall", type=parse_bool)
    parser.add_argument("--recall_top_k", type=int)
    parser.add_argument("--exclude_conversation_id")
    parser.add_argument("--query")
    parser.add_argument("--save_type", choices=["conversation", "global"])
    parser.add_argument("--save_input_path")
    parser.add_argument("--outdir", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config_path = resolve_cli_path(args.config)
        outdir = resolve_cli_path(args.outdir)
        if args.save_type or args.save_input_path:
            if not args.save_type or not args.save_input_path:
                raise ValueError("--save_type and --save_input_path must be provided together")
            input_path = resolve_cli_path(args.save_input_path)
            payload = read_json(input_path)
            if payload.get("save_type") != args.save_type:
                raise ValueError("CLI save_type must match memory_save_input.json")
            base = input_path.parent
            result = save_memory(
                str(config_path),
                payload["conversation_id"],
                args.save_type,
                str((base / payload["messages_path"]).resolve()),
                str((base / payload["trace_path"]).resolve()),
                str((base / payload["answer_path"]).resolve()),
                str(outdir),
            )
            print(outdir / "saved_memory.json")
        else:
            if args.select_memory_ids is None and args.use_global_memory is None:
                raise ValueError("select mode requires --select_memory_ids or --use_global_memory")
            result = load_memory(
                str(config_path),
                args.select_memory_ids or [],
                bool(args.use_global_memory),
                args.query,
                str(outdir),
                args.auto_recall,
                args.recall_top_k,
                args.exclude_conversation_id,
            )
            print(outdir / "selected_memory.json")
        return 0
    except Exception as exc:
        print(f"fatal: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
