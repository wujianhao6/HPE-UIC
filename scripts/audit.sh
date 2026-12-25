#!/bin/bash
set -eu
for task in suim usod ruod; do
    for k in 10 16 32; do
        for i in 0 1; do
            until [[ -f runs/mix$k/$task/bytes_${i}_of_2.json ]]; do
                [[ $(cat logs/encode${k}_$i.exit) == running ]] || exit 1
                sleep 5
            done
        done
        python -m hpe.audit "$k" "$task"
    done
done
