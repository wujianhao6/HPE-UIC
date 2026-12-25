#!/bin/bash
set -euo pipefail
rate=$1
rank=$2
while [[ ! -f runs/mix$rate/model.pt ]]; do
  [[ $(cat "logs/mix$rate.exit") =~ ^(running|0)$ ]]
  sleep 5
done
python -m hpe.benchmark "$rate" suim usod ruod --rank "$rank" --world 2
