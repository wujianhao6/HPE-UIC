#!/bin/bash
set -eu
for pair in 6:10 4:16 5:32; do
    gpu=${pair%:*}
    k=${pair#*:}
    if [[ -e logs/sal$k.exit && $(cat logs/sal$k.exit) == 0 ]]; then continue; fi
    tmux new-session -d -s pr_sal$k "bash scripts/job.sh $gpu sal$k bash scripts/sal_guided.sh $k"
done
