#!/bin/bash
# Generate a consistent snapshot only once every required test has succeeded.
set -euo pipefail
source scripts/env.sh
for name in obj10 obj16 obj32 det_adapted_original_0 det_adapted_mix10_0 det_adapted_mix16_0 det_adapted_mix32_0 sal10 sal16 sal32 audit fixed_suim alt_suim guide10 guide16 guide32 segcal fixed_usod alt_usod det_fixed_original_0 det_fixed_mix10_0 det_fixed_mix16_0 det_fixed_mix32_0; do
    while [[ ! -f logs/$name.exit || $(cat logs/$name.exit) == running ]]; do sleep 10; done
    [[ $(cat logs/$name.exit) == 0 ]] || { echo "Failed job $name"; exit 1; }
done
python scripts/report.py
python scripts/overview.py
python scripts/check_results.py --all --det-guided
python scripts/release.py --weights
