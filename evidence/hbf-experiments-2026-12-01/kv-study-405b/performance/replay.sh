#!/usr/bin/env bash
set -euo pipefail
workdir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="${HBF_REPO:-$(git -C "$workdir" rev-parse --show-toplevel)}"
cd "$repo"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$repo"
python_bin="${HBF_PYTHON:-python3}"
exec timeout -k 8s 900s "$python_bin" "$workdir/performance.py" "$@"
