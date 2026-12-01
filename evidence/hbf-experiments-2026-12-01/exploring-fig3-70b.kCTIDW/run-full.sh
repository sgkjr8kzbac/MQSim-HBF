#!/usr/bin/env bash
set -euo pipefail
exp_dir=$(cd -- "$(dirname -- "$0")" && pwd)
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
run() {
  local rate=$1 batch=$2 fraction=${3:-1.0}
  local suffix=${fraction/./_}
  timeout 550s "${HBF_PYTHON:-python3}" "$exp_dir/experiment.py" \
    "$rate" "$batch" "$fraction" > "$exp_dir/point-$rate-b$batch-$suffix.log" 2>&1
  cat "$exp_dir/point-$rate-b$batch-$suffix.log"
}
for specification in "$@"; do
  read -r rate batch fraction <<< "$specification"
  run "$rate" "$batch" "${fraction:-1.0}"
done
