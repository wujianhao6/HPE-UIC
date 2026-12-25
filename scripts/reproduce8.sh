#!/bin/bash
set -euo pipefail
source scripts/env.sh
mkdir -p logs runs results
if [[ -e logs/prior.exit ]]; then echo 'Use an empty experiment directory for a new run.'; exit 1; fi
if [[ -d results/bytes || -d runs/mix10 ]]; then
    echo "Create a clean experiment with just the source, requirements and prepared inputs." >&2
    exit 1
fi
touch logs/clean_rerun
start(){
    local gpu=$1 name=$2
    shift 2
    tmux new-session -d -s "pr_$name" "bash scripts/job.sh $gpu $name $*"
}
start 2 ruod1 python -m hpe.det 1
start 3 ruod2 python -m hpe.det 2
start 4 usod1 python -m hpe.dense usod 1
start 5 usod2 python -m hpe.dense usod 2
start 6 suim1 python -m hpe.dense suim 1
start 7 suim2 python -m hpe.dense suim 2
start 0 prior python -m hpe.prior
start 1 mix10 bash scripts/rate.sh 10
start 0 mix16 bash scripts/rate.sh 16
start 6 mix32 bash scripts/rate.sh 32
sleep 2
bash scripts/launch_encode.sh
bash scripts/launch_dense.sh
bash scripts/launch_det.sh
tmux new-session -d -s pr_audit "bash scripts/job.sh '' audit bash scripts/audit.sh"
bash scripts/launch_guided.sh
if [[ ${LONG_TRAIN:-0} == 1 ]]; then bash scripts/launch_paper.sh; fi
tmux new-session -d -s pr_segcal "bash scripts/job.sh 0 segcal bash scripts/calibration.sh"
tmux new-session -d -s pr_monitor "bash scripts/job.sh '' monitor bash scripts/monitor.sh"
bash scripts/launch_sal.sh
bash scripts/launch_adapt.sh
tmux new-session -d -s pr_postadapt "bash scripts/job.sh '' postadapt bash scripts/after_adapt.sh"
bash scripts/launch_guide_det.sh

if [[ ${EXTENDED:-0} == 1 ]]; then
    bash scripts/launch_joint.sh
    bash scripts/launch_balanced.sh
    bash scripts/launch_large.sh
    bash scripts/launch_search.sh
    if [[ ${CONTOUR:-0} == 1 ]]; then bash scripts/launch_contour.sh; fi
fi
if [[ ${EXTENDED:-0} == 1 || ${LONG_TRAIN:-0} == 1 ]]; then
    tmux new-session -d -s pr_complete "bash scripts/job.sh '' complete bash scripts/complete.sh monitor ${EXTENDED:-0} ${LONG_TRAIN:-0} ${CONTOUR:-0}"
fi
