#!/bin/bash
set -euo pipefail
start_job(){
    local gpu=$1 name=$2
    shift 2
    if [[ -f logs/$name.exit && $(cat logs/$name.exit) == 0 ]]; then return; fi
    tmux new-session -d -s pr_$name "bash scripts/job.sh $gpu $name bash scripts/after.sh $*"
}
start_job 7 native_suim1 refine suim 1
start_job 6 native_suim2 refine suim 2
start_job 1 native_usod1 refine usod 1
start_job 0 native_usod2 refine usod 2
start_job 4 fixed_suim dense suim fixed
start_job 5 alt_suim dense suim native
start_job 7 fixed_usod dense usod fixed
start_job 6 alt_usod dense usod native
