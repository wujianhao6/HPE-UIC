#!/bin/bash
set -eu
group=$1 rate=$2 world=$3
name=$group$rate
while [[ ! -f runs/$name/model.pt ]]; do
    if [[ -e logs/$name.exit && $(cat logs/$name.exit) != running ]]; then exit 1;fi
    sleep 10
done
pids=()
for ((i=0;i<world;i++));do
    python -m hpe.accelerate "$group" "$rate" "$i" "$world" &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}";do wait "$pid" || status=1;done
exit "$status"
