#!/usr/bin/env bash
# Fetch pinned NVIDIA AIConfigurator commit into .build/aiconfigurator/<short-commit>
# and extract compact .npz lookup tables + manifest.json under .build/aiconfigurator/tables/.
#
# pyarrow is ONLY used during extraction (here); runtime hbf/ext/system/aic.py depends solely
# on numpy + Python stdlib.
#
# Defaults:
#   framework = vllm, version = 0.24.0 (cleanest direct coverage for B200/H100/H200 without reuse.yaml)
#   gpus      = b200_sxm,h100_sxm,h200_sxm
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMMIT_FILE="$ROOT/hbf/aic.commit"
REPO_URL="${AIC_REPO_URL:-https://github.com/ai-dynamo/aiconfigurator.git}"
CACHE_ROOT="${AIC_CACHE_DIR:-$ROOT/.build/aiconfigurator}"
TABLES_DIR="${AIC_TABLES_DIR:-$CACHE_ROOT/tables}"
FRAMEWORK="${AIC_FRAMEWORK:-vllm}"
VERSION="${AIC_VERSION:-0.24.0}"
GPUS="${AIC_GPUS:-b200_sxm,h100_sxm,h200_sxm}"

if [[ ! -f "$COMMIT_FILE" ]]; then
    echo "error: missing $COMMIT_FILE" >&2
    exit 1
fi
COMMIT="$(tr -d '[:space:]' < "$COMMIT_FILE")"
SHORT_COMMIT="${COMMIT:0:12}"

MIRROR_DIR="$CACHE_ROOT/src"
WORK_DIR="$CACHE_ROOT/$SHORT_COMMIT"
STAMP_FILE="$TABLES_DIR/.extracted.sha256"

SCRIPT_HASH="$(sha256sum "${BASH_SOURCE[0]}" | awk '{print $1}')"
FINGERPRINT="$(
    printf '%s\n%s\n%s\n%s\n%s\n' "$COMMIT" "$FRAMEWORK" "$VERSION" "$GPUS" "$SCRIPT_HASH" \
    | sha256sum | awk '{print $1}'
)"

if [[ -f "$STAMP_FILE" && "$(cat "$STAMP_FILE")" == "$FINGERPRINT" \
      && -f "$TABLES_DIR/manifest.json" ]]; then
    echo "$TABLES_DIR"
    exit 0
fi

mkdir -p "$CACHE_ROOT"

if [[ ! -d "$MIRROR_DIR/.git" ]]; then
    git clone --filter=blob:none --no-checkout "$REPO_URL" "$MIRROR_DIR"
fi
if ! git -C "$MIRROR_DIR" cat-file -e "${COMMIT}^{commit}" 2>/dev/null; then
    git -C "$MIRROR_DIR" fetch origin "$COMMIT"
fi

# Collect exact archive paths for the requested GPUs + framework/version.
IFS=',' read -r -a GPU_LIST <<< "$GPUS"
SYS_PREFIX="aic-core/src/aiconfigurator_core/systems"
ARCHIVE_PATHS=("LICENSE")
for g in "${GPU_LIST[@]}"; do
    ARCHIVE_PATHS+=(
        "$SYS_PREFIX/${g}.yaml"
        "$SYS_PREFIX/data/${g}/gemm/${FRAMEWORK}/${VERSION}"
        "$SYS_PREFIX/data/${g}/attention/${FRAMEWORK}/${VERSION}"
        "$SYS_PREFIX/data/${g}/comm/${FRAMEWORK}/${VERSION}"
        "$SYS_PREFIX/data/${g}/comm/nccl"
    )
done

# Extract pinned snapshot into .build/aiconfigurator/<short-commit> (only if missing or stale).
WORK_STAMP="$WORK_DIR/.checked_out.sha256"
WORK_FP="$(printf '%s\n%s\n%s\n%s\n' "$COMMIT" "$FRAMEWORK" "$VERSION" "$GPUS" | sha256sum | awk '{print $1}')"
if [[ ! -f "$WORK_STAMP" || "$(cat "$WORK_STAMP")" != "$WORK_FP" ]]; then
    rm -rf "$WORK_DIR"
    mkdir -p "$WORK_DIR"
    git -C "$MIRROR_DIR" archive "$COMMIT" "${ARCHIVE_PATHS[@]}" | tar -x -C "$WORK_DIR"
    printf '%s\n' "$WORK_FP" > "$WORK_STAMP"
fi

# Locate a Python with pyarrow + numpy (never installing into the repo's main runtime venv).
find_extract_python() {
    local candidates=()
    [[ -n "${AIC_PYTHON:-}" ]] && candidates+=("$AIC_PYTHON")
    candidates+=(
        "$CACHE_ROOT/.extract-venv/bin/python"
        "/tmp/aic-core-check/bin/python"
        "python3"
    )
    for py in "${candidates[@]}"; do
        if command -v "$py" >/dev/null 2>&1 || [[ -x "$py" ]]; then
            if "$py" -c "import pyarrow.parquet, numpy" >/dev/null 2>&1; then
                echo "$py"
                return 0
            fi
        fi
    done
    return 1
}

EXTRACT_PY="$(find_extract_python || true)"
if [[ -z "$EXTRACT_PY" ]]; then
    VENV_DIR="$CACHE_ROOT/.extract-venv"
    echo "Creating isolated extraction venv with pyarrow at $VENV_DIR..." >&2
    rm -rf "$VENV_DIR"
    if python3 -m venv "$VENV_DIR" 2>/dev/null; then
        "$VENV_DIR/bin/pip" install --quiet pyarrow numpy
    else
        python3 -m venv --without-pip "$VENV_DIR"
        # Use any available pip to install into the isolated venv without touching host venvs.
        PIP_HOST=""
        for candidate in "$(dirname "$ROOT")/work/venv/bin/python" python3; do
            if [[ -x "$candidate" ]] || command -v "$candidate" >/dev/null 2>&1; then
                if "$candidate" -m pip --version >/dev/null 2>&1; then
                    PIP_HOST="$candidate"
                    break
                fi
            fi
        done
        if [[ -z "$PIP_HOST" ]]; then
            echo "error: pyarrow not found and could not bootstrap extraction venv; set AIC_PYTHON" >&2
            exit 1
        fi
        "$PIP_HOST" -m pip --python "$VENV_DIR/bin/python" install --quiet pyarrow numpy
    fi
    EXTRACT_PY="$VENV_DIR/bin/python"
fi

mkdir -p "$TABLES_DIR"

"$EXTRACT_PY" - "$WORK_DIR/$SYS_PREFIX" "$TABLES_DIR" "$COMMIT" "$SHORT_COMMIT" "$FRAMEWORK" "$VERSION" "$GPUS" <<'PY'
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

systems_dir = Path(sys.argv[1])
tables_dir = Path(sys.argv[2])
commit = sys.argv[3]
short_commit = sys.argv[4]
framework = sys.argv[5]
version = sys.argv[6]
gpus = [g.strip() for g in sys.argv[7].split(",") if g.strip()]

GEMM_DTYPES = ("bfloat16", "fp8")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_system_yaml(path: Path) -> dict:
    """Minimal YAML reader for systems/<gpu>.yaml (avoids pyyaml dependency)."""
    text = path.read_text()
    hw = {}
    for key in (
        "mem_bw",
        "mem_capacity",
        "bfloat16_tc_flops",
        "fp8_tc_flops",
        "int8_tc_flops",
        "fp4_tc_flops",
        "sm_version",
        "power",
    ):
        m = re.search(rf"^\s*{key}:\s*([0-9eE.+_-]+)", text, re.MULTILINE)
        if m:
            raw = m.group(1)
            val = float(raw)
            hw[key] = int(val) if val.is_integer() and "e" not in raw.lower() else val
    nccl_m = re.search(r"^\s*nccl_version:\s*['\"]?([^'\"\s#]+)['\"]?", text, re.MULTILINE)
    if nccl_m:
        hw["nccl_version"] = nccl_m.group(1)
    return hw


def encode_strings(values, preferred_order=None):
    """Map string sequence to (names_array, int8_ids), preserving preferred_order or descending count."""
    items = [("" if v is None else str(v)) or "default" for v in values]
    if preferred_order is not None:
        names = [x for x in preferred_order if x in set(items)]
        for x in sorted(set(items)):
            if x not in names:
                names.append(x)
    else:
        counts = {}
        for v in items:
            counts[v] = counts.get(v, 0) + 1
        # Order by descending row count, then alphabetically (mirrors AIC density-ranked donor order).
        names = sorted(counts, key=lambda k: (-counts[k], k))
    lookup = {name: idx for idx, name in enumerate(names)}
    ids = np.array([lookup[v] for v in items], dtype=np.int8)
    return np.array(names, dtype=str), ids


def extract_gemm(parquet_path: Path, out_path: Path) -> dict:
    table = pq.read_table(parquet_path, columns=["gemm_dtype", "m", "n", "k", "latency"])
    dtypes = table["gemm_dtype"].to_pylist()
    ms = table["m"].to_numpy(zero_copy_only=False)
    ns = table["n"].to_numpy(zero_copy_only=False)
    ks = table["k"].to_numpy(zero_copy_only=False)
    lats = table["latency"].to_numpy(zero_copy_only=False).astype(np.float64)

    keep = np.array([d in GEMM_DTYPES and np.isfinite(l) and l > 0 for d, l in zip(dtypes, lats)], dtype=bool)
    kept_dtypes = [d for d, flag in zip(dtypes, keep) if flag]
    dtype_names, dtype_id = encode_strings(kept_dtypes, preferred_order=GEMM_DTYPES)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        dtype_names=dtype_names,
        dtype_id=dtype_id,
        m=ms[keep].astype(np.int32),
        n=ns[keep].astype(np.int32),
        k=ks[keep].astype(np.int32),
        latency_ms=lats[keep],
    )
    return {
        "rows": int(keep.sum()),
        "dtypes": dtype_names.tolist(),
        "sha256": sha256_file(out_path),
    }


def extract_attention(parquet_path: Path, out_path: Path, *, kind: str) -> dict:
    seq_col = "isl" if kind == "context" else "step"
    cols = [
        "kernel_source",
        "kv_cache_dtype",
        "attn_dtype",
        "num_heads",
        "num_key_value_heads",
        "head_dim",
        "window_size",
        seq_col,
        "batch_size",
        "latency",
    ]
    schema_names = set(pq.read_schema(parquet_path).names)
    present_cols = [c for c in cols if c in schema_names]
    table = pq.read_table(parquet_path, columns=present_cols)
    n_rows = table.num_rows
    lats = table["latency"].to_numpy(zero_copy_only=False).astype(np.float64)
    keep = np.isfinite(lats) & (lats > 0)

    def col_list(name, default):
        if name in present_cols:
            vals = table[name].to_pylist()
            return [v for v, flag in zip(vals, keep) if flag]
        return [default] * int(keep.sum())

    def col_i32(name, default=0):
        if name in present_cols:
            arr = table[name].to_numpy(zero_copy_only=False)[keep]
            return np.nan_to_num(arr, nan=default).astype(np.int32)
        return np.full(int(keep.sum()), default, dtype=np.int32)

    lane_names, lane_id = encode_strings(col_list("kernel_source", "default"))
    kv_names, kv_id = encode_strings(col_list("kv_cache_dtype", "bfloat16"), preferred_order=("bfloat16", "fp8", "int8"))
    fmha_names, fmha_id = encode_strings(col_list("attn_dtype", "bfloat16"), preferred_order=("bfloat16", "float16", "fp8"))

    payload = {
        "lane_names": lane_names,
        "lane_id": lane_id,
        "kv_dtype_names": kv_names,
        "kv_dtype_id": kv_id,
        "fmha_dtype_names": fmha_names,
        "fmha_dtype_id": fmha_id,
        "num_heads": col_i32("num_heads"),
        "num_kv_heads": col_i32("num_key_value_heads"),
        "head_dim": col_i32("head_dim"),
        "window_size": col_i32("window_size", 0),
        seq_col: col_i32(seq_col),
        "batch_size": col_i32("batch_size"),
        "latency_ms": lats[keep],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **payload)
    return {
        "rows": int(keep.sum()),
        "lanes": lane_names.tolist(),
        "kv_dtypes": kv_names.tolist(),
        "sha256": sha256_file(out_path),
    }


def extract_comm(custom_path: Path, nccl_path: Path, out_path: Path) -> dict:
    payload = {}
    info = {}
    if custom_path.is_file():
        t = pq.read_table(custom_path)
        lats = t["latency"].to_numpy(zero_copy_only=False).astype(np.float64)
        keep = np.isfinite(lats) & (lats > 0)
        b_col = "backend" if "backend" in t.schema.names else "kernel_source"
        b_names, b_ids = encode_strings([v for v, f in zip(t[b_col].to_pylist(), keep) if f])
        payload.update(
            custom_backend_names=b_names,
            custom_backend_id=b_ids,
            custom_num_gpus=t["num_gpus"].to_numpy(zero_copy_only=False)[keep].astype(np.int32),
            custom_message_size=t["message_size"].to_numpy(zero_copy_only=False)[keep].astype(np.int64),
            custom_latency_ms=lats[keep],
        )
        info["custom_allreduce_rows"] = int(keep.sum())
    if nccl_path is not None and nccl_path.is_file():
        t = pq.read_table(nccl_path)
        lats = t["latency"].to_numpy(zero_copy_only=False).astype(np.float64)
        keep = np.isfinite(lats) & (lats > 0)
        op_names, op_ids = encode_strings([v for v, f in zip(t["op_name"].to_pylist(), keep) if f])
        dt_names, dt_ids = encode_strings([v for v, f in zip(t["nccl_dtype"].to_pylist(), keep) if f])
        payload.update(
            nccl_op_names=op_names,
            nccl_op_id=op_ids,
            nccl_dtype_names=dt_names,
            nccl_dtype_id=dt_ids,
            nccl_num_gpus=t["num_gpus"].to_numpy(zero_copy_only=False)[keep].astype(np.int32),
            nccl_message_size=t["message_size"].to_numpy(zero_copy_only=False)[keep].astype(np.int64),
            nccl_latency_ms=lats[keep],
        )
        info["nccl_rows"] = int(keep.sum())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **payload)
    info["sha256"] = sha256_file(out_path)
    return info


manifest_path = tables_dir / "manifest.json"
if manifest_path.is_file():
    manifest = json.loads(manifest_path.read_text())
else:
    manifest = {}

entries = dict(manifest.get("entries") or {})
for gpu in gpus:
    yaml_path = systems_dir / f"{gpu}.yaml"
    if not yaml_path.is_file():
        raise SystemExit(f"error: missing system spec {yaml_path}")
    hw = parse_system_yaml(yaml_path)
    data_gpu = systems_dir / "data" / gpu
    rel_base = f"{gpu}/{framework}/{version}"
    out_base = tables_dir / rel_base

    gemm_src = data_gpu / "gemm" / framework / version / "gemm_perf.parquet"
    ctx_src = data_gpu / "attention" / framework / version / "context_attention_perf.parquet"
    gen_src = data_gpu / "attention" / framework / version / "generation_attention_perf.parquet"
    comm_custom_src = data_gpu / "comm" / framework / version / "custom_allreduce_perf.parquet"

    nccl_ver = hw.get("nccl_version")
    nccl_src = None
    if nccl_ver and (data_gpu / "comm" / "nccl" / nccl_ver / "nccl_perf.parquet").is_file():
        nccl_src = data_gpu / "comm" / "nccl" / nccl_ver / "nccl_perf.parquet"
    else:
        nccl_candidates = sorted((data_gpu / "comm" / "nccl").glob("*/nccl_perf.parquet"))
        if nccl_candidates:
            nccl_src = nccl_candidates[-1]
            nccl_ver = nccl_src.parent.name

    gemm_meta = extract_gemm(gemm_src, out_base / "gemm.npz")
    ctx_meta = extract_attention(ctx_src, out_base / "context_attention.npz", kind="context")
    gen_meta = extract_attention(gen_src, out_base / "generation_attention.npz", kind="generation")
    comm_meta = extract_comm(comm_custom_src, nccl_src, out_base / "comm.npz")

    entries[rel_base] = {
        "gpu": gpu,
        "framework": framework,
        "version": version,
        "nccl_version": nccl_ver,
        "hardware": {k: v for k, v in hw.items() if k != "nccl_version"},
        "tables": {
            "gemm": {"path": f"{rel_base}/gemm.npz", **gemm_meta},
            "context_attention": {"path": f"{rel_base}/context_attention.npz", **ctx_meta},
            "generation_attention": {"path": f"{rel_base}/generation_attention.npz", **gen_meta},
            "comm": {"path": f"{rel_base}/comm.npz", **comm_meta},
        },
    }

manifest = {
    "schema_version": 1,
    "commit": commit,
    "short_commit": short_commit,
    "license": "Apache-2.0",
    "source_repo": "https://github.com/ai-dynamo/aiconfigurator",
    "default_framework": framework,
    "default_version": version,
    "gpu_aliases": {
        "b200": "b200_sxm",
        "b200-sxm": "b200_sxm",
        "b200_sxm": "b200_sxm",
        "h100": "h100_sxm",
        "h100-sxm": "h100_sxm",
        "h100_sxm": "h100_sxm",
        "h200": "h200_sxm",
        "h200-sxm": "h200_sxm",
        "h200_sxm": "h200_sxm",
    },
    "entries": entries,
}
manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
PY

printf '%s\n' "$FINGERPRINT" > "$STAMP_FILE"
echo "$TABLES_DIR"
