#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
study=$(dirname "$here")
perf="$study/kv-study-405b/performance"
life="$study/kv-study-endurance"
py=${HBF_PYTHON:-python3}
export OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD"
section=$1
base=$(realpath -m "$2")
out="$base/${section,,}"
mkdir -p "$out"
export HBF_RESULTS_DIR="$out"

case "$section" in
    P1)
        printf '%s\n' '1024 128 bf16 --baseline --full' '384 128 bf16' '512 128 bf16' '768 128 bf16' '1024 64 bf16 --baseline' '384 64 bf16' |
            xargs -P 4 -L 1 "$py" "$here/measure.py"
        ;;
    P2)
        printf '%s\n' '1024 128 fp8 --baseline' '1024 128 int4 --baseline' '384 128 fp8' '384 128 int4' '1024 128 bf16 --keep 0.25' |
            xargs -P 4 -L 1 "$py" "$here/measure.py"
        ;;
    P3)
        trace=${HBF_MOONCAKE_TRACE:-"$PWD/.build/traces/mooncake/conversation_trace.jsonl"}
        r=$("$py" "$here/lifetime.py" "$out/prefill.json")
        half=$("$py" -c 'import sys; print(float(sys.argv[1])/2)' "$r")
        mkdir -p "$out/scaled"
        for rate in "$r" "$half"; do
            "$py" "$life/run.py" --trace "$trace" --output "$out/scaled/rate-$rate" --rates "$rate"  > "$out/scaled/rate-$rate.log" 2>&1 &
        done
        scaled_pids=$(jobs -pr)
        for format in bf16 fp8 int4; do
            for batch in 64 128 168; do printf '1024 16 %s %s\n' "$batch" "$format"; done
        done | xargs -P 3 -L 1 "$py" "$perf/performance.py" --pilot --priority-metrics
        "$py" "$here/lifetime.py" "$out/analysis.json" "$base/p1" "$base/p2" "$out"
        for pid in $scaled_pids; do wait "$pid"; done
        mkdir -p "$out/pd"
        "$py" "$here/lifetime.py" --pd-jobs "$out/analysis.json" |
            xargs -P 3 -n 3 bash -c '
                "$1" "$2" --trace "$3" --output "$4/$5" --formats "$6" --step-ms "$7" --rates 1
            ' _ "$py" "$life/run.py" "$trace" "$out/pd"
        ;;
    P4)
        reader="$study/kv-study-conflicts/read_experiment.py"
        "$py" "$reader" "$out/results-read" --extra-seeds --submit refill &
        a=$!
        "$py" "$reader" "$out/results-read" --extra-seeds --submit fence &
        b=$!
        "$py" "$reader" "$out/results-read-full" --focus --submit refill &
        c=$!
        "$py" "$reader" "$out/results-read-full" --focus --submit fence &
        e=$!
        status=0
        for pid in "$a" "$b" "$c" "$e"; do wait "$pid" || status=$?; done
        (( status == 0 )) || exit "$status"
        bash "$study/kv-study-405b/sliding-read/mixed/run.sh" "$out/mixed"
        ;;
    *) exit 2 ;;
esac
