#!/bin/bash
set -eu
source scripts/env.sh
export CUDA_VISIBLE_DEVICES=
python -m "$@"
