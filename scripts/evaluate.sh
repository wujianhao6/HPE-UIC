#!/bin/bash
# Measure one of the three released checkpoints with a separate results directory.
set -euo pipefail
source scripts/env.sh
rate=${1:-16}
case "$rate" in 10|16|32) ;; *) echo "Expected rate 10, 16 or 32." >&2; exit 2;; esac
run="released$rate"
sha256sum -c checkpoints/SHA256SUMS
python -m hpe.benchmark "$rate" suim ruod usod --group released
for task in suim ruod usod; do
    python -m hpe.audit "$rate" "$task" --group released
done
if [[ ${CODEC_ONLY:-0} == 1 ]]; then exit 0; fi
for task in suim usod; do
    python -m hpe.eval_dense "$task" original "$run" --group released_native \
        --models "runs/native_${task}1/model.pt" "runs/native_${task}2/model.pt"
done
for item in original "$run"; do
    python -m hpe.eval_det "$item" --world 1 --group released_fixed
    python -m hpe.eval_det "$item" --world 1 --group released_fixed --merge
done
