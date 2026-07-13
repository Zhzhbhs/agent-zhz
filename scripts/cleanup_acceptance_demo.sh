#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON="${AGENT_UTILITY_PYTHON:-/data/shixun/Anaconda3/envs/agent/bin/python}"

exec "$PYTHON" "$PROJECT_ROOT/code/cleanup_acceptance_demo.py" \
  --project-root "$PROJECT_ROOT" \
  --include-shared-transients \
  "$@"
