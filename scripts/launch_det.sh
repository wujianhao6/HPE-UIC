#!/bin/bash
set -eu
group=${1:-fixed}
weights=${2:-model}
for entry in 2:original:0 3:original:1 1:mix10:0 7:mix10:1 0:mix16:0 4:mix16:1 6:mix32:0 5:mix32:1; do
    IFS=: read -r gpu run rank <<< "$entry"
    name=det_${group}_${run}_$rank
    if [[ -f logs/$name.exit && $(cat logs/$name.exit) == 0 ]]; then continue; fi
    tmux new-session -d -s pr_$name "bash scripts/job.sh $gpu $name bash scripts/det_worker.sh $run $rank $group $weights"
done
