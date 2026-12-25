#!/bin/bash
set -euo pipefail
wait_for() {
    for run in "$@"; do
        while [[ ! -f logs/$run.exit || $(cat logs/$run.exit) == running ]]; do sleep 5; done
        [[ $(cat logs/$run.exit) == 0 ]] || { echo "Failed dependency $run"; exit 1; }
    done
}
case "$1" in
    refine)
        task=$2
        seed=$3
        wait_for "$task$seed"
        opts=()
        if [[ $seed == 2 ]]; then wait_for mix10 mix16 mix32; opts+=(--codec); fi
        if [[ $task == usod ]]; then
            while [[ ! -f native/masks/00001.png ]]; do sleep 5; done
            opts+=(--epochs 5)
        else
            opts+=(--epochs 12)
        fi
        python -m hpe.refine "$task" "$seed" "${opts[@]}"
        ;;
    dense)
        task=$2
        group=$3
        opts=()
        wait_for "${task}1" "${task}2"
        if [[ $group == native ]]; then
            wait_for "native_${task}1" "native_${task}2"
            opts+=(--models "runs/native_${task}1/model.pt" "runs/native_${task}2/model.pt")
        fi
        for k in 10 16 32; do
            for i in 0 1; do
                until [[ -f runs/mix$k/$task/bytes_${i}_of_2.json ]]; do
                    [[ $(cat logs/encode${k}_$i.exit) == running ]] || exit 1
                    sleep 5
                done
            done
        done
        python -m hpe.eval_dense "$task" --group "$group" "${opts[@]}"
        ;;
    *) exit 2 ;;
esac
