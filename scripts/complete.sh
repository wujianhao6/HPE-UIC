#!/bin/bash
set -euo pipefail
source scripts/env.sh
opts=(--all --det-guided)
jobs=("$1")
if [[ ${2:-0} == 1 ]]; then
    jobs+=(balanced10 balanced16 balanced32 large_usod large_suim joint10 joint16 joint32 search10 search16 search32)
    opts+=(--extended --joint --search)
fi
if [[ ${3:-0} == 1 ]]; then
    jobs+=(paper10 paper16 paper32 paper75 paper150)
    opts+=(--paper)
fi
if [[ ${2:-0} == 1 && ${4:-0} == 1 ]]; then
    jobs+=(contour_suim contour_usod)
    opts+=(--contour)
fi
for name in "${jobs[@]}"; do
    while [[ ! -f logs/$name.exit || $(cat logs/$name.exit) == running ]]; do sleep 30; done
    [[ $(cat logs/$name.exit) == 0 ]] || { echo "Failed job $name"; exit 1; }
done
python scripts/report.py
python scripts/overview.py
python scripts/check_results.py "${opts[@]}"
python scripts/recheck_coco.py > results/recheck_coco.log
if [[ ${2:-0} == 1 && ${3:-0} == 1 && ${4:-0} == 1 && -e results/contour/search32_suim.json ]]; then python scripts/findings.py;fi
python scripts/release.py --weights
