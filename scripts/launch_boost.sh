#!/bin/bash
set -euo pipefail
for group in "$@";do
    for pair in 0:10 1:16 5:32;do
        gpu=${pair%:*}
        k=${pair#*:}
        name=boost_$group$k
        tmux new-session -d -s pr_$name "bash scripts/job.sh $gpu $name bash scripts/boost.sh $group $k 3"
    done
done
