#!/bin/bash
set -eu
seed=$1
while [[ $(cat logs/ruod$seed.exit) == running ]]; do sleep 5; done
[[ $(cat logs/ruod$seed.exit) == 0 ]]
for name in mix10 mix16 mix32; do
    while [[ ! -f logs/$name.exit || $(cat logs/$name.exit) == running ]]; do sleep 10; done
    [[ $(cat logs/$name.exit) == 0 ]] || exit 1
done
python -m hpe.adapt_det "$seed"
