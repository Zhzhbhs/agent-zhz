from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


TARGET_OUTPUTS = (Path("B4") / "web_reflection_test", Path("web_reflection_test"))


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def cleanup(project_root: Path, dry_run: bool) -> dict:
    root = project_root.resolve()
    outputs_root = (root / "outputs").resolve()
    removed_paths: list[str] = []
    for relative_target in TARGET_OUTPUTS:
        target = (outputs_root / relative_target).resolve()
        if not _inside(target, outputs_root) or target == outputs_root:
            raise RuntimeError(f"unsafe output path: {target}")
        if target.exists() or target.is_symlink():
            removed_paths.append(str(target))
            if not dry_run:
                if target.is_dir() and not target.is_symlink():
                    shutil.rmtree(target)
                else:
                    target.unlink()

    return {
        "status": "dry_run" if dry_run else "cleaned",
        "removed_paths": removed_paths,
        "memory_changed": False,
        "preserved_paths": [
            str(root / "memory"),
            str(outputs_root / "search_post_training_lab_serpapi_150"),
            str(outputs_root / "search_tool_lora_serpapi_150_lora"),
            str(outputs_root / "search_tool_dpo_serpapi_150_lora"),
            str(outputs_root / "network_search_cache"),
            str(outputs_root / "paper_reproduction_evidence"),
        ],
        "note": "Stop any web service using this output directory before a real cleanup.",
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Safely remove B4 web-reflection evidence (including the legacy path) without changing memory or models."
    )
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    result = cleanup(Path(args.project_root), args.dry_run)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
