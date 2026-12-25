#!/bin/bash
set -eu
while [[ ! -e logs/prior.exit || $(cat logs/prior.exit) == running ]]; do sleep 4; done
[[ $(cat logs/prior.exit) == 0 ]]
rate=$1
extra=()
if [[ -f runs/mix$rate/last.pt ]]; then extra+=(--resume); fi
python -m hpe.train "mix$rate" "$rate" --steps 3000 --mixed "${extra[@]}"
