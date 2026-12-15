#!/usr/bin/env bash
# Full experiment for the datasets of the paper:
#   step 0 (source training) -> iterative adaptation -> non-iterative adaptation.
#
# Usage:  bash scripts/run_all.sh [dataset ...]            (default: thyroid fundus)
#         CONFIG=configs/my.yaml bash scripts/run_all.sh fundus
#         MAKE_SPLITS=1 bash scripts/run_all.sh             (first generate the fundus splits)
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG=${CONFIG:-configs/original.yaml}
DATASETS=("$@")
if [ ${#DATASETS[@]} -eq 0 ]; then
  DATASETS=(thyroid fundus)
fi

if [ "${MAKE_SPLITS:-0}" = "1" ]; then
  python main.py splits --config "$CONFIG" --dataset fundus
fi

for dataset in "${DATASETS[@]}"; do
  if [ "$dataset" = "thyroid" ]; then
    # one process per label: every label's source model is trained from the same seed
    for label in 1 2 4 0 3; do
      python main.py source --config "$CONFIG" --dataset thyroid --label-idx "$label"
    done
  else
    python main.py source --config "$CONFIG" --dataset "$dataset"
  fi
  python main.py adapt --config "$CONFIG" --dataset "$dataset" --mode iterative
  python main.py adapt --config "$CONFIG" --dataset "$dataset" --mode non-iterative
done
