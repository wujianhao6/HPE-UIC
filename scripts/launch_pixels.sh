#!/bin/bash
set -eu
source scripts/env.sh
tag=pixels
if [[ ${1:-} == --paper ]];then tag=pixels_paper;fi
for pair in 0:10 1:16 5:32;do
    gpu=${pair%:*}
    k=${pair#*:}
    name=$tag$k
    tmux new-session -d -s pr_$name "bash scripts/job.sh $gpu $name bash scripts/pixels.sh $k $*"
done
for k in 10 16 32;do
    while [[ ! -e logs/$tag$k.exit || $(cat logs/$tag$k.exit) == running ]];do sleep 10;done
    [[ $(cat logs/$tag$k.exit) == 0 ]] || exit 1
done
python -m hpe.verify_pixels --merge "$@"
