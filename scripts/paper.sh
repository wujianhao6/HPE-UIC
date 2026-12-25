#!/bin/bash
# One independent training per rate. Wait only for the jobs that share this GPU.
set -euo pipefail
rate=$1
shift
for job in prior "$@"; do
    while [[ ! -e logs/$job.exit || $(cat logs/$job.exit) == running ]]; do sleep 10; done
    [[ $(cat logs/$job.exit) == 0 ]] || { echo "Earlier job $job failed"; exit 1; }
done
name=paper$rate
options=()
if [[ -e runs/$name/last.pt ]]; then options+=(--resume); fi
if [[ ! -e runs/$name/model.pt ]]; then
    python -m hpe.train "$name" "$rate" "${options[@]}"
fi
if (( rate > 32 )); then exit 0; fi
python -m hpe.benchmark "$rate" suim usod ruod --group paper
for task in suim usod ruod; do
    python -m hpe.audit "$rate" "$task" --group paper
done
for task in suim usod; do
    python -m hpe.eval_dense "$task" "$name" --group fixed
    python -m hpe.eval_dense "$task" "$name" --group native --models "runs/native_${task}1/model.pt" "runs/native_${task}2/model.pt"
done
python -m hpe.eval_det "$name" --world 1
python -m hpe.eval_det "$name" --world 1 --merge
python scripts/report.py
