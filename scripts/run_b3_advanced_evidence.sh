#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
MODEL_PYTHON="${AGENT_MODEL_PYTHON:-/data/shixun/Anaconda3/envs/agent/bin/python}"
GPU_INDEX="${1:-${CUDA_VISIBLE_DEVICES:-0}}"
OUTPUT_BASE="${2:-$PROJECT_ROOT/outputs/B3/advanced_evidence}"
MODE="${3:-full}"

if [[ ! -x "$MODEL_PYTHON" ]]; then
  echo "[ERROR] Python environment not found: $MODEL_PYTHON" >&2
  exit 1
fi
if [[ "$OUTPUT_BASE" != /* ]]; then
  OUTPUT_BASE="$PROJECT_ROOT/$OUTPUT_BASE"
fi
RUN_ID="run_$(date -u +%Y%m%d_%H%M%S)_$$"
OUTDIR="$OUTPUT_BASE/$RUN_ID"
mkdir -p "$OUTPUT_BASE"
printf '%s\n' "$OUTDIR" > "$OUTPUT_BASE/LATEST_RUN.txt"

EXTRA_ARGS=()
if [[ "$MODE" == "skip-real-model" ]]; then
  EXTRA_ARGS+=(--skip-real-model)
elif [[ "$MODE" != "full" ]]; then
  echo "[ERROR] Third argument must be 'full' or 'skip-real-model'." >&2
  exit 2
fi

echo "============================================================"
echo " B3 Advanced Evidence"
echo "============================================================"
echo "GPU:      $GPU_INDEX"
echo "Mode:     $MODE"
echo "Output:   $OUTDIR"
echo

cd "$PROJECT_ROOT/code"
CUDA_VISIBLE_DEVICES="$GPU_INDEX" "$MODEL_PYTHON" run_b3_advanced_evidence.py \
  --tools_config ../configs/tools.yaml \
  --model_config ../configs/model.yaml \
  --toolset advanced_tools \
  --real_model_toolset basic_tools \
  --outdir "$OUTDIR" \
  "${EXTRA_ARGS[@]}"

echo
echo "[DONE] Main report: $OUTDIR/B3_ADVANCED_EVIDENCE_REPORT.md"
echo "[DONE] Summary:     $OUTDIR/b3_advanced_evidence_summary.json"
echo "[DONE] Manifest:    $OUTDIR/evidence_manifest.json"
