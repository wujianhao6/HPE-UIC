#!/bin/bash
# Limit concurrent high-memory work on the same 24 GB card for a clean rerun.
set -euo pipefail
wait_jobs(){
    for name in "$@"; do
        while [[ ! -f logs/$name.exit || $(cat logs/$name.exit) == running ]]; do sleep 10; done
        [[ $(cat logs/$name.exit) == 0 ]] || { echo "Failed dependency $name"; exit 1; }
    done
}
case "$1" in
    mix32) wait_jobs suim1 ;;
    native_suim1) wait_jobs suim2 ;;
    native_usod1) wait_jobs mix10 encode10_0 ;;
    native_usod2) wait_jobs mix16 encode16_0 ;;
    encode10_1) wait_jobs native_suim1 ;;
    encode16_1|fixed_suim) wait_jobs usod1 ;;
    encode32_1|alt_suim) wait_jobs usod2 ;;
    guide10) wait_jobs native_usod2 ;;
    guide16) wait_jobs native_usod1 ;;
    guide32) wait_jobs native_suim1 encode10_1 ;;
    fixed_usod) wait_jobs guide32 ;;
    alt_usod) wait_jobs native_suim2 ;;
    adapt1) wait_jobs native_usod1 guide16 det_fixed_mix10_0 ;;
    adapt2) wait_jobs usod2 alt_suim det_fixed_mix32_1 ;;
    sal10) wait_jobs alt_usod det_fixed_mix32_0 ;;
    sal16) wait_jobs fixed_suim det_fixed_mix16_1 ;;
    sal32) wait_jobs alt_suim det_fixed_mix32_1 adapt2 ;;
    obj10) wait_jobs segcal det_fixed_mix16_0 ;;
    obj16) wait_jobs adapt1 ;;
    obj32) wait_jobs sal32 ;;
    det_fixed_mix10_0) wait_jobs guide16 ;;
    det_fixed_mix10_1) wait_jobs fixed_usod ;;
    det_fixed_mix16_0) wait_jobs segcal ;;
    det_fixed_mix16_1) wait_jobs fixed_suim ;;
    det_fixed_mix32_0) wait_jobs alt_usod ;;
    det_fixed_mix32_1) wait_jobs alt_suim ;;
    det_adapted_mix32_1) wait_jobs sal32 ;;
    det_adapted_mix32_0) wait_jobs sal10 ;;
    det_adapted_mix16_1) wait_jobs sal16 ;;
esac
