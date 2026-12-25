#!/bin/bash
set -eu
for pair in 0:10 1:16 7:32; do
    g=${pair%:*}
    k=${pair#*:}
    if [[ -e logs/guide$k.exit && $(cat logs/guide$k.exit) == 0 ]]; then continue; fi
    tmux new-session -d -s "pr_guide$k" "bash scripts/job.sh $g guide$k bash scripts/guided.sh $k"
done
