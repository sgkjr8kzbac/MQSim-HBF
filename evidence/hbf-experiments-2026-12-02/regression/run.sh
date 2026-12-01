#!/usr/bin/env bash
set -euo pipefail
study=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
old=evidence/hbf-experiments-2026-12-01
ref=origin/tmp/hbf-experiments-2026-12-01
out=$(realpath -m "$1")
mkdir "$out"
py=${HBF_PYTHON:-python3}
upstream="$PWD/.build/hbfsim/$(cut -c1-12 hbf/hbfsim.commit)"
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1
for spec in hbf-bandwidth-local.WaRaW2 hbf-bandwidth-70b.GJTfSf; do
    name=${spec%.*}
    git show "$ref:$old/$spec/bandwidth-grid.json" > "$out/$name-grid.json"
    timeout -k 10s 24m "$py" -m hbf sweep "$out/$name-grid.json" --jobs 2 --skip-access-csv --output "$out/$name" > "$out/$name.log"
    git show "$ref:$old/$spec/bandwidth/summary.csv" | diff -u - "$out/$name/summary.csv" > "$out/$name.diff" || test "$?" = 1
done
for rate in 256 512 1024; do
    id=$(awk -F, -v r="$rate" '$3==131072 && $4==4 && $5==r {print $2}' "$out/hbf-bandwidth-70b/summary.csv")
    timeout -k 5s 120s "$py" -m hbf system "$out/hbf-bandwidth-70b/runs/$id" --timing aic --output "$out/aic-$rate"
    git show "$ref:$old/hbf-bandwidth-70b.GJTfSf/aic-spotcheck.gqp5Xf/$rate/system_steps.csv" | diff -u - "$out/aic-$rate/system_steps.csv" > "$out/aic-$rate.diff" || test "$?" = 1
done
timeout -k 10s 10m "$py" "$upstream/verification/gates/analytical.py" \
    --simulator "$upstream/build/hbfsim-reference" --repository "$upstream/../src" \
    --config "$upstream/../src/configs/systems/eight-stack-baseline.cfg" \
    --artifact-dir "$out/analytical-artifacts" --report "$out/analytical.json" > "$out/analytical.log"
git show "$ref:$old/hbfsim-analytical-review.IQM533/artifacts/phase-diagram.csv" \
    | diff -u - "$out/analytical-artifacts/phase-diagram.csv" > "$out/analytical.diff" || test "$?" = 1
timeout -k 10s 10m "$py" "$upstream/examples/03_read_bandwidth_ceiling.py" --out "$out/upstream-bandwidth" > "$out/upstream-bandwidth.log"
