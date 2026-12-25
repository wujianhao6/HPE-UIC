#!/bin/bash
set -eu
launch(){
    local gpu=$1 rate=$2
    shift 2
    if [[ -f logs/paper$rate.exit && $(cat logs/paper$rate.exit) == 0 ]]; then return; fi
    tmux new-session -d -s pr_paper$rate "bash scripts/job.sh $gpu paper$rate bash scripts/paper.sh $rate $*"
}
launch 7 10 guide32
launch 6 16 native_suim2
launch 4 32 usod1
launch 3 75 det_fixed_original_1
launch 2 150 det_fixed_original_0
