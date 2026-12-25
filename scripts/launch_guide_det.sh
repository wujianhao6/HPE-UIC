#!/bin/bash
set -eu
tmux new-session -d -s pr_obj10 'bash scripts/job.sh 0 obj10 bash scripts/guide_det.sh 10'
tmux new-session -d -s pr_obj16 'bash scripts/job.sh 1 obj16 bash scripts/guide_det.sh 16 adapt1'
tmux new-session -d -s pr_obj32 'bash scripts/job.sh 5 obj32 bash scripts/guide_det.sh 32 adapt2'
