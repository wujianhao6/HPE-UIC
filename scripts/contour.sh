#!/bin/bash
set -euo pipefail
task=$1
shift
for name in "$@"; do
    while [[ ! -e logs/$name.exit || $(cat logs/$name.exit) == running ]]; do sleep 10; done
    [[ $(cat logs/$name.exit) == 0 ]] || exit 1
done
if [[ $task == usod ]]; then
    until [[ -s results/large/calibration.json ]]; do
        [[ $(cat logs/large_usod.exit) == running ]] || exit 1
        sleep 20
    done
fi
sha256sum -c scripts/sam2.sha256
python -m hpe.contour "$task" original mix10 mix16 mix32 balanced10 balanced16 balanced32 --fit
python scripts/report.py
python scripts/overview.py
