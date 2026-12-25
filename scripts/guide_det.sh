#!/bin/bash
set -eu
rate=$1
shift
for job in ruod1 guide$rate "$@"; do
    while [[ ! -f logs/$job.exit || $(cat logs/$job.exit) == running ]]; do sleep 10; done
    [[ $(cat logs/$job.exit) == 0 ]] || exit 1
done
python -m hpe.guide_det "$rate"
python -m hpe.audit "$rate" ruod --group guided
for group in fixed adapted; do
    if [[ $group == adapted ]]; then
        for name in adapt1 adapt2; do [[ $(cat logs/$name.exit) == 0 ]]; done
        weights=adapted
    else
        weights=model
    fi
    python -m hpe.eval_det "guided$rate" --world 1 --group "$group" --weights "$weights"
    python -m hpe.eval_det "guided$rate" --world 1 --group "$group" --weights "$weights" --merge
done
python scripts/report.py
