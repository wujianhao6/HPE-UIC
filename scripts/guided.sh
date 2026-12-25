#!/bin/bash
set -eu
rate=$1
for stage in suim1 suim2 mix$rate; do
    while [[ ! -f logs/$stage.exit || $(cat logs/$stage.exit) == running ]]; do sleep 5; done
    [[ $(cat logs/$stage.exit) == 0 ]]
done
mkdir -p runs/guided$rate
if [[ ! -e runs/guided$rate/model.pt ]]; then
    ln -s ../mix$rate/model.pt runs/guided$rate/model.pt
fi
python -m hpe.guided "$rate"
python -m hpe.audit "$rate" suim --group guided
python -m hpe.eval_dense suim "guided$rate" --group fixed
for stage in native_suim1 native_suim2; do
    while [[ $(cat logs/$stage.exit) == running ]]; do sleep 5; done
    [[ $(cat logs/$stage.exit) == 0 ]]
done
python -m hpe.eval_dense suim "guided$rate" --group native --models runs/native_suim1/model.pt runs/native_suim2/model.pt
