#!/bin/bash
set -eu
rate=$1
wait_jobs(){
    for name in "$@"; do
        while [[ ! -f logs/$name.exit || $(cat logs/$name.exit) == running ]]; do sleep 5; done
        [[ $(cat logs/$name.exit) == 0 ]] || exit 1
    done
}
wait_jobs usod1 usod2 guide$rate
python -m hpe.guided "$rate" --task usod --steps 6
python -m hpe.audit "$rate" usod --group guided
wait_jobs fixed_usod
python -m hpe.eval_dense usod "guided$rate" --group fixed
wait_jobs alt_usod
python -m hpe.eval_dense usod "guided$rate" --group native --models runs/native_usod1/model.pt runs/native_usod2/model.pt
