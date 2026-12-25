#!/bin/bash
set -eu
rate=$1
shift
if [[ ${1:-} == --paper ]]; then
    while [[ ! -f results/bytes/paper${rate}_ruod.json ]];do
        [[ $(cat logs/paper$rate.exit) == running ]] || exit 1
        sleep 10
    done
fi
pids=()
for rank in 0 1;do
    python -m hpe.verify_pixels --rate "$rate" --rank "$rank" "$@" &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}";do wait "$pid" || status=1;done
exit "$status"
