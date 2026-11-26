#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
config="${1:-configs/train_magpie_full_b32.json}"
processes="${2:-8}"
stage_args=()
if [[ -n "${3:-}" ]]; then
  stage_args=(--stage "$3")
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
exec python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$processes" \
  train_bridge.py --config "$config" train "${stage_args[@]}"
