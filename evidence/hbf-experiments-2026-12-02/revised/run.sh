#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
study=$(dirname "$here")
py=${HBF_PYTHON:-python3}
workers=${HBF_WORKERS:-4}
stage=$1
out=$(realpath -m "$2")
mkdir -p "$out"
export HBF_RESULTS_DIR="$out" PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg
trace=${HBF_MOONCAKE_TRACE:-"$PWD/.build/traces/mooncake/conversation_trace.jsonl"}
performance="$study/kv-study-405b/performance/performance.py"
devices="$here/device.py"
sliding="$study/kv-study-405b/sliding-read"
case "$stage" in
    1)
        "$py" "$study/kv-study-endurance/run.py" --trace "$trace" --output "$out/r" --rates 0.2552281 --repeat 6 &
        a=$!
        "$py" "$study/kv-study-endurance/run.py" --trace "$trace" --output "$out/half-r" --rates 0.1276140 --repeat 3 &
        b=$!
        status=0
        for pid in "$a" "$b"; do wait "$pid" || status=$?; done
        exit "$status"
        ;;
    2|5a)
        "$py" "$devices" "$stage" "$out" --workers "$workers"
        ;;
    3)
        "$py" "$devices" 3 "$out" --workers "$workers"
        extra=$(mktemp -d "$out/grade1.XXXXXX")
        if timeout -k 10s 8m env HBF_RESULTS_DIR="$extra" "$py" "$devices" 3g1 "$extra"; then
            sed '1d' "$extra/boundaries.csv" >> "$out/boundaries.csv"
            for p in "$extra"/pilot-*/experiment.json; do ln -s "$(dirname "$p")" "$out/$(basename "$(dirname "$p")")"; done
        fi
        ;;
    4)
        "$py" "$devices" 4 "$out" --workers "$workers"
        "$py" "$performance" 1024 128 9 bf16 --pilot --keep 0.25 --priority-metrics
        ;;
    5)
        "$py" "$here/capacity.py" "$out" --workers 3
        ;;
    5b)
        "$py" "$here/deployment.py" "$out" "$trace" --workers "$workers"
        ;;
    6)
        cases="$out/cases"
        if [[ -e $cases ]]; then
            attempt=$(mktemp -d "$out/retry.XXXXXX")
            cases="$attempt/cases"
        fi
        printf '%s\n' "$cases" > "$out/cases-current"
        "$py" "$sliding/continuous-mixed/replay.py" "$cases" 8 --blocking die --policies before after deferred
        ;;
    7)
        cases="$out/cases"
        if [[ -e $cases ]]; then
            attempt=$(mktemp -d "$out/retry.XXXXXX")
            cases="$attempt/cases"
        fi
        printf '%s\n' "$cases" > "$out/cases-current"
        "$py" "$sliding/media-variance/replay.py" "$cases"
        ;;
    8)
        "$py" "$here/window.py" "$out" --workers "$workers"
        ;;
    9)
        "$py" "$here/optional.py" "$out" --workers "$workers"
        ;;
    *) exit 2 ;;
esac
