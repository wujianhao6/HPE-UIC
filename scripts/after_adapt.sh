#!/bin/bash
set -euo pipefail
for name in adapt1 adapt2 det_fixed_original_0 det_fixed_mix10_0 det_fixed_mix16_0 det_fixed_mix32_0; do
    while [[ ! -f logs/$name.exit || $(cat logs/$name.exit) == running ]]; do sleep 10; done
    [[ $(cat logs/$name.exit) == 0 ]] || exit 1
done
bash scripts/launch_det.sh adapted adapted
