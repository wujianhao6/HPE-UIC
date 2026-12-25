#!/bin/bash
# Re-measure the provided streams from scratch on one GPU. Keep existing reports untouched.
set -euo pipefail
source scripts/env.sh
rate=$1
case "$rate" in 10|16|32) ;; *) exit 2;; esac
run=mix$rate
python -m hpe.benchmark "$rate" suim usod ruod
for task in suim usod ruod; do
    python -m hpe.audit "$rate" "$task"
done
for task in suim usod; do
    python -m hpe.eval_dense "$task" original "$run" --group replay_fixed
    python -m hpe.eval_dense "$task" original "$run" --group replay_native --models "runs/native_${task}1/model.pt" "runs/native_${task}2/model.pt"
done
for item in original "$run"; do
    python -m hpe.eval_det "$item" --world 1 --group replay_fixed
    python -m hpe.eval_det "$item" --merge --world 1 --group replay_fixed
done
