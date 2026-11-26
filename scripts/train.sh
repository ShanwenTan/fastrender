#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
config="${1:-configs/train_magpie_full_b32.json}"
processes="${2:-8}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
exec python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$processes" \
  train_bridge.py --config "$config" train
