#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
config="${1:-configs/train_magpie_full_b32.json}"
processes="${2:-8}"
mkdir -p logs
for stage in short full; do
  bash scripts/train.sh "$config" "$processes" "$stage" \
    2>&1 | tee "logs/train-magpie-${stage}-b32.log"
done
