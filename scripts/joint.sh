#!/bin/bash
set -euo pipefail
rate=$1
name=joint$rate
while [[ ! -e logs/obj$rate.exit || $(cat logs/obj$rate.exit) == running ]];do sleep 10;done
[[ $(cat logs/obj$rate.exit) == 0 ]] || exit 1
if [[ ! -e runs/$name/model.pt ]]; then python -m hpe.joint "$rate"; fi
python -m hpe.benchmark "$rate" suim usod ruod --group joint
for task in suim usod ruod;do python -m hpe.audit "$rate" "$task" --group joint;done
for task in suim usod; do
    python -m hpe.eval_dense "$task" "$name" --group fixed
    python -m hpe.eval_dense "$task" "$name" --group native --models "runs/native_${task}1/model.pt" "runs/native_${task}2/model.pt"
done
for group in adapted fixed; do
    weights=model
    if [[ $group == adapted ]];then weights=adapted;fi
    python -m hpe.eval_det "$name" --world 1 --group "$group" --weights "$weights"
    python -m hpe.eval_det "$name" --world 1 --group "$group" --merge
done
python scripts/report.py
python scripts/overview.py
