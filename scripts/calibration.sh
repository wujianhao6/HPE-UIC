#!/bin/bash
set -euo pipefail
for job in guide10 guide16 guide32; do
    while [[ ! -f logs/$job.exit || $(cat logs/$job.exit) == running ]]; do sleep 5; done
    [[ $(cat logs/$job.exit) == 0 ]] || exit 1
done
python -m hpe.calibrate_seg
