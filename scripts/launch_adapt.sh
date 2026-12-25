#!/bin/bash
set -eu
for pair in 1:1 5:2; do
    gpu=${pair%:*}
    seed=${pair#*:}
    tmux new-session -d -s pr_adapt$seed "bash scripts/job.sh $gpu adapt$seed bash scripts/adapt_det.sh $seed"
done
