#!/bin/bash
set -eu
for pair in 0:10 1:16 5:32;do
    gpu=${pair%:*}
    k=${pair#*:}
    tmux new-session -d -s pr_search$k "bash scripts/job.sh $gpu search$k bash scripts/search.sh $k"
done
