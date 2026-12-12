#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
life_python=${LIFE_PYTHON:-python3}
export OPENBLAS_NUM_THREADS=1
life_plot_deps=${LIFE_PLOT_DEPS:-${PYTHONPATH:-}}

run_life() {
    timeout -k 4s "${LIFE_TIMEOUT:-4h}" "$life_python" run.py "$@"
}

run_life --output main --rates 1,2,4 --formats bf16,fp8,int4,int2
run_life --output sparse --rates 1 --formats bf16 --read-share 0.25
run_life --output prefix --rates 1 --prefix-mode conversation
run_life --output lower-x --rates 1 --rd-threshold 100000
run_life --output no-wear-level --rates 1 --wear none
run_life --output pressure-reserved --capacity-gib 128 --rates 4
if [[ ! -f toolagent_trace.jsonl ]]; then
    timeout -k 2s 30s curl --fail --silent --show-error --connect-timeout 5 --max-time 24 -L \
        -o toolagent_trace.jsonl \
        https://raw.githubusercontent.com/kvcache-ai/Mooncake/main/FAST25-release/traces/toolagent_trace.jsonl
fi
printf '%s\n' '48a2db1a13d3bc05e6330140c64f604ba366df20d3c9e128b5c35a01c1fa5f71  toolagent_trace.jsonl' | sha256sum -c -
run_life --trace toolagent_trace.jsonl --output toolagent --rates 1
life_pids=()
for format in bf16 fp8 int4 int2; do
    run_life --output "day-$format" --rates 1 --formats "$format" --repeat 24 &
    life_pids+=("$!")
done
for life_pid in "${life_pids[@]}"; do
    wait "$life_pid"
done
timeout -k 3s 40s "$life_python" audit.py --expect main sparse prefix lower-x no-wear-level \
    pressure-reserved toolagent day-bf16 day-fp8 day-int4 day-int2 | tee audit.log
MPLCONFIGDIR="$PWD/.matplotlib-cache" PYTHONPATH="$life_plot_deps" \
    timeout -k 3s 40s "$life_python" summarize.py
