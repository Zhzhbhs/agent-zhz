#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
OUTPUT_ROOT="$(realpath -m -- "$PROJECT_ROOT/outputs")"
WEB_OUTPUT="$OUTPUT_ROOT/B2/web_evidence"
B3_OUTPUT="$OUTPUT_ROOT/B3/advanced_evidence"
MODE="${1:---delete}"

case "$MODE" in
  --delete)
    ;;
  --dry-run)
    ;;
  -h|--help)
    cat <<'EOF'
Usage:
  bash scripts/clean_b2_b3_evidence.sh [--delete|--dry-run]

With no argument, the script deletes only these two generated-output roots:
  outputs/B2/web_evidence
  outputs/B3/advanced_evidence

Use --dry-run to inspect the targets without deleting anything.
EOF
    exit 0
    ;;
  *)
    echo "[ERROR] Unknown option: $MODE" >&2
    echo "Use --delete, --dry-run, or --help." >&2
    exit 2
    ;;
esac

if command -v pgrep >/dev/null 2>&1; then
  ACTIVE_WEB="$(pgrep -af '[a]gent_web.py' || true)"
  if [[ "$ACTIVE_WEB" == *"$WEB_OUTPUT/"* ]]; then
    echo "[ERROR] The B2/B3 evidence web server is still running." >&2
    echo "Stop it with Ctrl+C before deleting its output directory." >&2
    exit 3
  fi
fi

safe_clean() {
  local label="$1"
  local requested="$2"
  local allowed="$3"
  local resolved

  resolved="$(realpath -m -- "$requested")"
  if [[ "$resolved" != "$allowed" ]]; then
    echo "[ERROR] Safety check failed for $label: $resolved" >&2
    exit 4
  fi

  if [[ ! -e "$resolved" && ! -L "$resolved" ]]; then
    echo "[SKIP] $label: not present"
    return
  fi

  local size
  local files
  size="$(du -sh -- "$resolved" 2>/dev/null | awk '{print $1}')"
  files="$(find "$resolved" -type f 2>/dev/null | wc -l | tr -d ' ')"

  if [[ "$MODE" == "--dry-run" ]]; then
    echo "[DRY-RUN] $label: $resolved ($size, $files files)"
    return
  fi

  rm -rf --one-file-system -- "$resolved"
  if [[ -e "$resolved" || -L "$resolved" ]]; then
    echo "[ERROR] Failed to remove $resolved" >&2
    exit 5
  fi
  echo "[REMOVED] $label: $resolved ($size, $files files)"
}

echo "============================================================"
echo " B2/B3 Generated Evidence Cleanup"
echo "============================================================"
echo "Project: $PROJECT_ROOT"
echo "Mode:    $MODE"
echo

safe_clean "web evidence" "$WEB_OUTPUT" "$OUTPUT_ROOT/B2/web_evidence"
safe_clean "B3 advanced evidence" "$B3_OUTPUT" "$OUTPUT_ROOT/B3/advanced_evidence"

echo
if [[ "$MODE" == "--dry-run" ]]; then
  echo "[DONE] Dry run only; no files were deleted."
else
  echo "[DONE] Task-generated evidence was removed. Source code, configs, data, docs, and other outputs were not touched."
fi
