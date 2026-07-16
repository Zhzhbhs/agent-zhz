from __future__ import annotations

import argparse
import json
from pathlib import Path


RUNTIME_CHAT_PREFIXES = ("chat_", "chat_demo_", "acceptance_demo_")
PROTECTED_MEMORY_TYPES = ("global",)
PROTECTED_FIXTURE_IDS = (
    "mem_conversation_chat_demo_001",
    "mem_conversation_chat_verify_001",
)


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _is_runtime_chat(memory_id: str, record: dict) -> bool:
    if memory_id in PROTECTED_FIXTURE_IDS:
        return False
    memory_type = str(record.get("memory_type") or "")
    conversation_id = str(record.get("conversation_id") or "")
    path = str(record.get("path") or "")
    if memory_type == "long_term" or path.startswith("long_term/"):
        return True
    if memory_type != "conversation":
        return False
    return conversation_id.startswith(RUNTIME_CHAT_PREFIXES) or memory_id.startswith(
        tuple(f"mem_conversation_{prefix}" for prefix in RUNTIME_CHAT_PREFIXES)
    )


def cleanup(project_root: Path, dry_run: bool, all_generated: bool = False) -> dict:
    root = project_root.resolve()
    memory_root = (root / "memory").resolve()
    index_path = memory_root / "memory_index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"memory index not found: {index_path}")
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("memory_index.json must contain an object")

    removed_ids: list[str] = []
    removed_paths: list[str] = []
    for memory_id, record in list(payload.items()):
        if not isinstance(record, dict):
            continue
        memory_type = str(record.get("memory_type") or "")
        should_remove = memory_type not in PROTECTED_MEMORY_TYPES if all_generated else _is_runtime_chat(memory_id, record)
        if not should_remove:
            continue
        removed_ids.append(memory_id)
        relative = record.get("path")
        if isinstance(relative, str) and relative:
            target = (memory_root / relative).resolve()
            if not _inside(target, memory_root):
                raise RuntimeError(f"refusing to remove memory outside memory root: {target}")
            for candidate in (target, target.with_suffix(".json") if target.suffix == ".md" else None):
                if candidate is None or not candidate.exists():
                    continue
                removed_paths.append(str(candidate))
                if not dry_run:
                    candidate.unlink()
        if not dry_run:
            payload.pop(memory_id, None)

    if removed_ids and not dry_run:
        temporary = index_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(index_path)

    graph_path = memory_root / "memory_graph.json"
    if all_generated and graph_path.exists():
        removed_paths.append(str(graph_path))
        if not dry_run:
            graph_path.unlink()

    return {
        "status": "dry_run" if dry_run else "cleaned",
        "all_generated": all_generated,
        "removed_memory_ids": removed_ids,
        "removed_paths": removed_paths,
        "preserved_memory_types": list(PROTECTED_MEMORY_TYPES),
        "preserved_fixture_prefixes": [] if all_generated else ["mem_conversation_conv_", "mem_conversation_showcase_"],
        "preserved_fixture_ids": [] if all_generated else list(PROTECTED_FIXTURE_IDS),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Remove runtime chat memories while preserving global and course-fixture memories."
    )
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--all-generated",
        action="store_true",
        help="Remove every non-global memory document, including course/demo conversation fixtures.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    print(
        json.dumps(
            cleanup(Path(args.project_root), args.dry_run, args.all_generated),
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
