#!/usr/bin/env bash
set -euo pipefail
study=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export HBF_RESULTS_DIR
HBF_RESULTS_DIR=$(realpath -m "$1")
mkdir "$HBF_RESULTS_DIR"
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1
py=${HBF_PYTHON:-python3}
printf '%s\n' 384 512 768 1024 | xargs -P 2 -I rate timeout -k 10s 75m "$py" "$study/boundary.py" rate
timeout -k 10s 20m "$py" "$study/backend-comparison/compare.py" "$HBF_RESULTS_DIR/backend-comparison"
