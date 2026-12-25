#!/bin/bash
set -euo pipefail
task=$1
for name in mix10 mix16 mix32 det_adapted_original_$2; do
    while [[ ! -f logs/$name.exit || $(cat logs/$name.exit) == running ]]; do sleep 10; done
    [[ $(cat logs/$name.exit) == 0 ]] || exit 1
done
sha256sum -c scripts/large.sha256
if [[ ! -f runs/large_$task/model.pt ]]; then
    python -m hpe.large "$task"
fi
for name in native_${task}1 native_${task}2 guide10 guide16 guide32 sal10 sal16 sal32; do
    while [[ ! -f logs/$name.exit || $(cat logs/$name.exit) == running ]]; do sleep 10; done
    [[ $(cat logs/$name.exit) == 0 ]] || exit 1
done
python -m hpe.eval_dense "$task" original mix10 mix16 mix32 guided10 guided16 guided32 --batch 4 --group large --models "runs/large_$task/model.pt" "runs/native_${task}1/model.pt" "runs/native_${task}2/model.pt"
python scripts/report.py
for name in balanced10 balanced16 balanced32; do
    while [[ ! -e logs/$name.exit || $(cat logs/$name.exit) == running ]]; do sleep 10; done
    [[ $(cat logs/$name.exit) == 0 ]] || exit 1
done
python -m hpe.eval_dense "$task" balanced10 balanced16 balanced32 --batch 4 --group large --models "runs/large_$task/model.pt" "runs/native_${task}1/model.pt" "runs/native_${task}2/model.pt"
python scripts/report.py
