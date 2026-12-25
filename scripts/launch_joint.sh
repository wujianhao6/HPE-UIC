#!/bin/bash
set -eu
for pair in 0:10 1:16 5:32;do
    gpu=${pair%:*}
    k=${pair#*:}
    tmux new-session -d -s pr_joint$k "bash scripts/job.sh $gpu joint$k bash scripts/joint.sh $k"
done
