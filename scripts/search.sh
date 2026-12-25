#!/bin/bash
set -euo pipefail
rate=$1
for name in joint$rate large_suim large_usod; do
    while [[ ! -e logs/$name.exit || $(cat logs/$name.exit) == running ]];do sleep 10;done
    [[ $(cat logs/$name.exit) == 0 ]] || exit 1
done
mkdir -p runs/search$rate
if [[ ! -e runs/search$rate/model.pt ]];then ln -s "../joint$rate/model.pt" "runs/search$rate/model.pt";fi
for task in suim usod;do
    python -m hpe.joint_guided "$task" "$rate"
    python -m hpe.audit "$rate" "$task" --group search
    python -m hpe.eval_dense "$task" "search$rate" --group fixed
    python -m hpe.eval_dense "$task" "search$rate" --group large --models "runs/large_$task/model.pt" "runs/native_${task}1/model.pt" "runs/native_${task}2/model.pt" --batch 4
    if [[ -e results/contour/${task}_validation.json ]];then python -m hpe.contour "$task" "search$rate";fi
    python scripts/report.py
    python scripts/overview.py
done
