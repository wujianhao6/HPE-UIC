#!/bin/bash
set -euo pipefail
root=${REMOTE:?Set REMOTE to the remote experiment directory, e.g. host:/path/to/HPE-UIC}
mkdir -p results/logs
rsync -az --exclude=scores.md --exclude=overview.json --exclude=summary.json "$root/results/" results/
rsync -az --include='*.exit' --include='*.log' --exclude='*' "$root/logs/" results/logs/
python3 scripts/report.py
python3 scripts/overview.py
