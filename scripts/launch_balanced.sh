#!/bin/bash
set -eu
tmux new-session -d -s pr_balanced10 'bash scripts/job.sh 4 balanced10 bash scripts/balanced.sh 10 det_adapted_mix16_1'
tmux new-session -d -s pr_balanced16 'bash scripts/job.sh 7 balanced16 bash scripts/balanced.sh 16 det_adapted_mix10_1'
tmux new-session -d -s pr_balanced32 'bash scripts/job.sh 6 balanced32 bash scripts/balanced.sh 32 det_adapted_mix32_0'
