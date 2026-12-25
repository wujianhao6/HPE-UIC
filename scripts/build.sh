#!/bin/bash
set -eu
source scripts/env.sh
g++ -O3 -std=c++17 -Wall -fPIC -shared $(python -m pybind11 --includes) hpe/arithmetic.cpp -o "hpe/_arithmetic$(python -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
