#!/bin/bash
set -euo pipefail
run=$1
rank=$2
group=${3:-fixed}
weights=${4:-model}
deps=(ruod1 ruod2)
if [[ $run != original ]]; then
    deps+=("encode${run#mix}_0" "encode${run#mix}_1")
fi
for name in "${deps[@]}"; do
    while [[ ! -f logs/$name.exit || $(cat logs/$name.exit) == running ]]; do sleep 10; done
    [[ $(cat logs/$name.exit) == 0 ]] || exit 1
done
python -m hpe.eval_det "$run" --rank "$rank" --group "$group" --weights "$weights"
if [[ $rank == 0 ]]; then
    until [[ -f runs/$run/det_$group/pred_1_2.json ]]; do
        [[ $(cat "logs/det_${group}_${run}_1.exit") == running ]] || exit 1
        sleep 5
    done
    python -m hpe.eval_det "$run" --merge --group "$group"
fi
