#!/bin/bash
set -euo pipefail
for pair in 0:10 1:16 5:32; do
    gpu=${pair%:*}
    k=${pair#*:}
    if [[ ! -f logs/obj$k.exit || $(cat logs/obj$k.exit) != running ]]; then continue; fi
    tmux new-session -d -s pr_accel$k "bash scripts/job.sh $gpu accel$k python -m hpe.guide_det $k --reverse"
done
