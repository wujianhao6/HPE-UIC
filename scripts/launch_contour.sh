#!/bin/bash
set -euo pipefail
mkdir -p weights/sam2
for file in config.json model.safetensors preprocessor_config.json processor_config.json; do
    if [[ ! -e weights/sam2/$file ]]; then
        curl -fsSL -C - --retry 3 -o "weights/sam2/$file.part" "https://huggingface.co/facebook/sam2.1-hiera-large/resolve/665f8e2ad61cf5f53d65644ff27c8ee525124610/$file"
        mv "weights/sam2/$file.part" "weights/sam2/$file"
    fi
done
sha256sum -c scripts/sam2.sha256
tmux new-session -d -s pr_contour_suim 'bash scripts/job.sh 3 contour_suim bash scripts/contour.sh suim large_suim'
tmux new-session -d -s pr_contour_usod 'bash scripts/job.sh 4 contour_usod bash scripts/contour.sh usod balanced10 balanced16 balanced32'
