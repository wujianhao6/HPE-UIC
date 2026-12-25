#!/bin/bash
set -eu
mkdir -p weights/dinov2-large
for name in config.json model.safetensors; do
    p=weights/dinov2-large/$name
    if [[ ! -f $p ]]; then
        curl -fLsS --retry 4 -C - -o "$p.part" "https://huggingface.co/facebook/dinov2-large/resolve/47b73eefe95e8d44ec3623f8890bd894b6ea2d6c/$name"
        mv "$p.part" "$p"
    fi
done
sha256sum -c scripts/large.sha256
tmux new-session -d -s pr_large_usod 'bash scripts/job.sh 2 large_usod bash scripts/large.sh usod 0'
tmux new-session -d -s pr_large_suim 'bash scripts/job.sh 3 large_suim bash scripts/large.sh suim 1'
