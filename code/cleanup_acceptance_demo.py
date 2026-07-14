from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


PROTECTED_OUTPUTS = (
    "search_post_training_lab_serpapi_150",
    "search_tool_lora_serpapi_150_lora",
    "search_tool_dpo_serpapi_150_lora",
    "network_search_cache",
    "paper_reproduction_evidence",
)


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _remove_path(path: Path, dry_run: bool, removed: list[str]) -> None:
    if not path.exists() and not path.is_symlink():
        return
    removed.append(str(path))
    if dry_run:
        return
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()


def cleanup(project_root: Path, dry_run: bool, include_shared_transients: bool) -> dict:
    root = project_root.resolve()
    outputs_root = (root / "outputs").resolve()
    removed: list[str] = []
    for relative_name in (
        "B1/acceptance_demo",
        "B1/web_chat",
        "acceptance_demo",  # legacy path retained for safe cleanup
        "web_chat",  # legacy path retained for safe cleanup
    ):
        target = (outputs_root / relative_name).resolve()
        if not _inside(target, outputs_root) or target == outputs_root:
            raise RuntimeError(f"unsafe output path: {target}")
        _remove_path(target, dry_run, removed)
    if include_shared_transients:
        transient = (outputs_root / "format_converter_files").resolve()
        if not _inside(transient, outputs_root):
            raise RuntimeError(f"unsafe transient output path: {transient}")
        _remove_path(transient, dry_run, removed)
    return {
        "status": "dry_run" if dry_run else "cleaned",
        "removed_paths": removed,
        "memory_changed": False,
        "protected_outputs": [str(outputs_root / name) for name in PROTECTED_OUTPUTS],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Safely remove only acceptance-demo artifacts.")
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--include-shared-transients", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    result = cleanup(Path(args.project_root), args.dry_run, args.include_shared_transients)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
