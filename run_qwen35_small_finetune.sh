#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

LOG_FILE="$PROJECT_ROOT/qwen35_small_finetune.log"
MODEL_DIR="$PROJECT_ROOT/models/Qwen3.5-4B"
MODEL_ARCHIVE="$PROJECT_ROOT/models/Qwen3.5-4B.tar.gz"
PYTHON_BIN="${PYTHON_BIN:-$PROJECT_ROOT/.venv-agent/bin/python}"
DATASET="$PROJECT_ROOT/outputs/search_post_training_lab_mock/sft/search_preference_pairs.jsonl"
OUTDIR="$PROJECT_ROOT/outputs/qwen35_4b_small_search_dpo_lora"

timestamp() {
  date "+%Y-%m-%d %H:%M:%S"
}

log() {
  echo "[$(timestamp)] $*"
}

log "Starting small Qwen3.5-4B DPO fine-tune bootstrap"
log "Project root: $PROJECT_ROOT"
log "Python: $PYTHON_BIN"
log "Dataset: $DATASET"
log "Output: $OUTDIR"
log "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  log "ERROR: Python environment not found or not executable: $PYTHON_BIN"
  exit 2
fi

if [[ ! -s "$DATASET" ]]; then
  log "ERROR: Preference dataset is missing or empty: $DATASET"
  exit 2
fi

if [[ ! -d "$MODEL_DIR" ]]; then
  if [[ ! -f "$MODEL_ARCHIVE" ]]; then
    log "ERROR: Model directory and archive are both missing."
    log "Expected directory: $MODEL_DIR"
    log "Expected archive: $MODEL_ARCHIVE"
    exit 2
  fi
  log "Model directory is missing; validating archive before extraction: $MODEL_ARCHIVE"
  if ! tar -tzf "$MODEL_ARCHIVE" >/dev/null; then
    log "ERROR: Model archive is incomplete or corrupted: $MODEL_ARCHIVE"
    log "Please replace it with a complete Qwen3.5-4B archive or an extracted $MODEL_DIR directory."
    exit 2
  fi
  available_kb="$(df -Pk "$PROJECT_ROOT" | awk 'NR==2 {print $4}')"
  required_kb="${REQUIRED_MODEL_FREE_KB:-20000000}"
  log "Available disk KB: $available_kb; required before extraction KB: $required_kb"
  if (( available_kb < required_kb )); then
    log "ERROR: Not enough free disk space to extract/train Qwen3.5-4B."
    exit 2
  fi
  log "Extracting model archive"
  tar -xzf "$MODEL_ARCHIVE" -C "$PROJECT_ROOT/models"
fi

if [[ ! -f "$MODEL_DIR/config.json" ]]; then
  log "ERROR: Model config not found after validation: $MODEL_DIR/config.json"
  exit 2
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$PROJECT_ROOT/outputs/hf_cache"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false
export WANDB_DISABLED=true

mkdir -p "$OUTDIR" "$HF_HOME"

log "Package check"
"$PYTHON_BIN" - <<'PY'
import importlib.util
for name in ["torch", "transformers", "datasets", "peft", "trl", "accelerate", "safetensors"]:
    print(f"{name}: {bool(importlib.util.find_spec(name))}")
PY

log "Launching reduced-scale DPO training"
"$PYTHON_BIN" "$PROJECT_ROOT/code/train_search_dpo.py" \
  --dataset "$DATASET" \
  --model_path "$MODEL_DIR" \
  --initial_adapter_path "" \
  --outdir "$OUTDIR" \
  --epochs 1 \
  --max_steps "${MAX_STEPS:-1}" \
  --learning_rate "${LEARNING_RATE:-5e-7}" \
  --batch_size 1 \
  --gradient_accumulation_steps 1 \
  --max_length "${MAX_LENGTH:-256}" \
  --beta 0.1 \
  --eval_ratio 0 \
  --lora_r "${LORA_R:-4}" \
  --lora_alpha "${LORA_ALPHA:-8}" \
  --lora_dropout 0.05 \
  --target_modules "${TARGET_MODULES:-q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj}" \
  --run

log "Fine-tune finished successfully"
log "Output directory: $OUTDIR"
