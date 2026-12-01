#!/usr/bin/env bash
set -euo pipefail
study=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export HBF_RESULTS_DIR
HBF_RESULTS_DIR=$(realpath -m "$1")
mkdir "$HBF_RESULTS_DIR"
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1
py=${HBF_PYTHON:-python3}
printf '%s\n' '1 refill' '1 fence' '2 refill' '2 fence' '3 refill' '3 fence' \
    | xargs -P 2 -n 2 bash -c '
    topology=16x4
    if [[ "$3" == 1 ]]; then topology=8x8; fi
    timeout -k 10s 20m "$1" "$2" 1024 4 --context 131072 --topology "$topology" --planes 16 --speed-grade "$3" --submit "$4"
' _ "$py" "$study/exploring-fig3-70b/experiment.py"
for name in batch-diagnostic geometry-op-audit; do
    timeout -k 10s 6m "$py" "$study/hbfsim-event-timing/$name.py" "$HBF_RESULTS_DIR/$name"
done
