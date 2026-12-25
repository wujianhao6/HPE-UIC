#!/bin/bash
set -euo pipefail
source scripts/env.sh
mkdir -p logs runs results
export CUDA_VISIBLE_DEVICES=$1
name=$2
shift 2
exec 9>"logs/$name.lock"
flock -n 9 || exit 2
trap 'echo $? > "logs/$name.exit"' EXIT
echo "running" > "logs/$name.exit"
exec >> "logs/$name.log" 2>&1
echo "$(date -u -Iseconds) GPU=$CUDA_VISIBLE_DEVICES $*"
if [[ -f logs/clean_rerun ]]; then bash scripts/schedule.sh "$name"; fi
"$@"
