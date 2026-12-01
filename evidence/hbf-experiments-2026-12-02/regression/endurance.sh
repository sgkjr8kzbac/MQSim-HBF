#!/usr/bin/env bash
set -euo pipefail
study=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export HBF_REPO=$PWD
export OPENBLAS_NUM_THREADS=1
py=${HBF_PYTHON:-python3}
out=$(realpath -m "$1")
conversation=$(realpath "$2")
toolagent=$(realpath "$3")
mkdir "$out"
cd "$out"
run_life() {
    timeout -k 10s 35m "$py" "$study/kv-study-endurance/run.py" --trace "$conversation" "$@"
}
run_life --output main --rates 1,2,4
run_life --output sparse --rates 1 --formats bf16 --read-share 0.25
run_life --output prefix --rates 1 --prefix-mode conversation
run_life --output lower-x --rates 1 --rd-threshold 100000
run_life --output no-wear-level --rates 1 --wear none
run_life --output pressure-reserved --capacity-gib 128 --rates 4
run_life --trace "$toolagent" --output toolagent --rates 1
for format in bf16 fp8 int4; do
    run_life --output "day-$format" --rates 1 --formats "$format" --repeat 24
done
