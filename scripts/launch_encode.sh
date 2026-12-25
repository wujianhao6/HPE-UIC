#!/bin/bash
set -euo pipefail
for entry in 1:10:0 0:16:0 6:32:0 7:10:1 4:16:1 5:32:1; do
    IFS=: read -r gpu rate rank <<< "$entry"
    name=encode${rate}_$rank
    if [[ -f logs/$name.exit && $(cat logs/$name.exit) == 0 ]]; then continue; fi
    tmux new-session -d -s pr_$name "bash scripts/job.sh $gpu $name bash scripts/encode.sh $rate $rank"
done
