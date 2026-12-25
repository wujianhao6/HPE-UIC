#!/bin/bash
set -eu
k=$1
rank=$2
python -m hpe.portable "$k" "$rank"
until [[ -f results/bytes/guided${k}_usod.json ]]; do
    [[ $(cat logs/sal$k.exit) == running ]] || exit 1
    sleep 5
done
python -m hpe.portable "$k" "$rank" --sal
