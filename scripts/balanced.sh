#!/bin/bash
set -euo pipefail
rate=$1
shift
for name in "sal$rate" "$@"; do
    while [[ ! -e logs/$name.exit || $(cat logs/$name.exit) == running ]]; do sleep 10; done
    [[ $(cat logs/$name.exit) == 0 ]] || exit 1
done
mkdir -p "runs/balanced$rate"
if [[ ! -e runs/balanced$rate/model.pt ]]; then ln -s "../mix$rate/model.pt" "runs/balanced$rate/model.pt"; fi
for task in suim usod; do
    python -m hpe.balanced "$task" "$rate"
    python -m hpe.audit "$rate" "$task" --group balanced
    python -m hpe.eval_dense "$task" "balanced$rate" --group native --models "runs/native_${task}1/model.pt" "runs/native_${task}2/model.pt"
    python -m hpe.eval_dense "$task" "balanced$rate" --group fixed
    python scripts/report.py
done
