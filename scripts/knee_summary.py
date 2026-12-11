"""Summarize SLO knee batch size B* and utilization from an ``hbf sweep`` directory.

Usage:
    python3 scripts/knee_summary.py SWEEP_DIR --slo 50 [--output knee.csv]

Reads ``SWEEP_DIR/summary.csv`` (plus optional ``grid.json`` and ``runs/<run>/{meta,config}.json``),
groups points by all varied parameters other than batch size, and reports for each group:
- Knee batch size ``B*`` (largest tested batch that fits in HBM and has ``tpot_hbf_est_ns <= slo_ms * 1e6``;
  flags ``all_meet`` / ``none_meet`` without extrapolating);
- TPOT (ms) and throughput (tokens/s) at ``B*``;
- KV footprint (GiB) and HBF capacity utilization (``kv_gib / (stacks * stack_gib)``) at ``B*``;
- HBF bandwidth utilization (``hbf_read_bytes / (tpot_ns * stacks * aggregate_gb_s)``) at ``B*``.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hbf.sweep import METRICS

BATCH_KEYS = ("batch", "placement.batch")
STACKS_KEYS = ("stacks", "placement.stacks")
BW_KEYS = ("aggregate_gb_s", "device.aggregate_gb_s")
GIB = float(1024 ** 3)

_FIXED_AND_METRIC_COLS = (
    set(METRICS)
    | {
        "index",
        "run",
        "seed",
        "status",
        "kv_bytes",
        "kv_gib",
        "hbf_read_bytes",
        "stack_gib",
        "page_bytes",
    }
)


def _float_or_none(val) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _int_or_none(val) -> int | None:
    f = _float_or_none(val)
    if f is None:
        return None
    return int(round(f))


def _first_present(mapping: dict, keys: tuple[str, ...]):
    for k in keys:
        if k in mapping and mapping[k] not in (None, ""):
            return mapping[k]
    return None


def _detect_group_and_batch_cols(fieldnames: list[str]) -> tuple[str, list[str]]:
    batch_col = next((k for k in BATCH_KEYS if k in fieldnames), None)
    if batch_col is None:
        raise ValueError(f"summary.csv must contain a batch column ({', '.join(BATCH_KEYS)})")
    if "run" in fieldnames and "seed" in fieldnames:
        lo = fieldnames.index("run") + 1
        hi = fieldnames.index("seed")
        varied = [c for c in fieldnames[lo:hi] if c != batch_col]
    else:
        varied = [
            c for c in fieldnames
            if c != batch_col
            and c not in _FIXED_AND_METRIC_COLS
            and not c.startswith("days_to_limit_")
        ]
    return batch_col, varied


def _load_run_metadata(sweep_dir: Path, run_name: str | None) -> tuple[dict, dict]:
    if not run_name:
        return {}, {}
    run_dir = sweep_dir / "runs" / run_name
    meta, cfg = {}, {}
    meta_path = run_dir / "meta.json"
    cfg_path = run_dir / "config.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    return meta, cfg


def _resolve_hw_and_kv(
    row: dict,
    batch: int,
    sweep_dir: Path,
    grid_base: dict,
    *,
    default_stacks: int,
    default_stack_gib: float,
    default_agg_gb_s: float,
    default_page_bytes: int,
) -> tuple[int, float, float, int, float | None, float | None]:
    """Return ``(stacks, stack_gib, agg_gb_s, page_bytes, kv_bytes, hbf_read_bytes)`` for one row."""
    meta, cfg = _load_run_metadata(sweep_dir, row.get("run"))
    sys_meta = meta.get("system") or {}
    dev_cfg = cfg.get("device") or {}
    plc_cfg = cfg.get("placement") or {}

    stacks = (
        _int_or_none(row.get("hbf_stacks"))
        or _int_or_none(_first_present(row, STACKS_KEYS))
        or _int_or_none(sys_meta.get("stacks"))
        or _int_or_none(plc_cfg.get("stacks"))
        or _int_or_none(_first_present(grid_base, STACKS_KEYS))
        or default_stacks
    )
    agg_gb_s = (
        _float_or_none(row.get("hbf_stack_gb_s"))
        or _float_or_none(_first_present(row, BW_KEYS))
        or _float_or_none(dev_cfg.get("aggregate_gb_s"))
        or _float_or_none(_first_present(grid_base, BW_KEYS))
        or default_agg_gb_s
    )
    page_bytes = (
        _int_or_none(row.get("page_bytes"))
        or _int_or_none(dev_cfg.get("page_bytes"))
        or default_page_bytes
    )

    stack_gib = _float_or_none(row.get("stack_gib"))
    if stack_gib is None and all(
        k in dev_cfg for k in ("channels", "chips", "dies", "planes", "blocks_per_plane", "pages_per_block")
    ):
        units = int(dev_cfg["channels"]) * int(dev_cfg["chips"]) * int(dev_cfg["dies"]) * int(dev_cfg["planes"])
        total_pages = units * int(dev_cfg["blocks_per_plane"]) * int(dev_cfg["pages_per_block"])
        stack_gib = total_pages * page_bytes / GIB
    if stack_gib is None:
        stack_gib = default_stack_gib

    per_stack = int(sys_meta.get("analysis_batch") or math.ceil(batch / stacks))
    scale = batch / per_stack if per_stack > 0 else float(stacks)

    pages = _float_or_none(row.get("pages"))
    hbf_read_bytes = _float_or_none(row.get("hbf_read_bytes"))
    if hbf_read_bytes is None and pages is not None:
        hbf_read_bytes = pages * page_bytes * scale

    kv_bytes = _float_or_none(row.get("kv_bytes"))
    if kv_bytes is None:
        kv_gib_cell = _float_or_none(row.get("kv_gib"))
        if kv_gib_cell is not None:
            kv_bytes = kv_gib_cell * GIB
    if kv_bytes is None and "kv_bytes_per_request" in sys_meta:
        hbm_tier = float(sys_meta.get("hbm_tier_bytes_per_request") or 0.0)
        kv_bytes = batch * max(0.0, float(sys_meta["kv_bytes_per_request"]) - hbm_tier)
    if kv_bytes is None and "kv_bytes" not in row and hbf_read_bytes is not None:
        kv_bytes = hbf_read_bytes

    return stacks, stack_gib, agg_gb_s, page_bytes, kv_bytes, hbf_read_bytes


def summarize_knee(
    sweep_dir: Path,
    slo_ms: float,
    *,
    default_stacks: int = 1,
    default_stack_gib: float = 512.0,
    default_agg_gb_s: float = 1024.0,
    default_page_bytes: int = 4096,
) -> tuple[list[str], list[dict]]:
    """Compute knee summary rows from ``sweep_dir/summary.csv`` at ``slo_ms`` (ms).

    Returns ``(group_cols, rows)``.
    """
    if slo_ms <= 0:
        raise ValueError(f"--slo must be positive (ms), got {slo_ms}")
    sweep_dir = Path(sweep_dir)
    csv_path = sweep_dir if sweep_dir.is_file() else (sweep_dir / "summary.csv")
    base_dir = csv_path.parent
    if not csv_path.is_file():
        raise FileNotFoundError(f"summary.csv not found at {csv_path}")

    grid_base: dict = {}
    grid_path = base_dir / "grid.json"
    if grid_path.is_file():
        grid_base = json.loads(grid_path.read_text(encoding="utf-8")).get("base") or {}

    with csv_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fieldnames = list(reader.fieldnames or [])
        batch_col, group_cols = _detect_group_and_batch_cols(fieldnames)
        raw_rows = list(reader)

    # Group rows by varied parameters other than batch, then by batch (averaging multiple seeds).
    grouped: dict[tuple, dict[int, list[dict]]] = {}
    group_order: list[tuple] = []
    for row in raw_rows:
        gkey = tuple(row.get(c, "") for c in group_cols)
        if gkey not in grouped:
            grouped[gkey] = defaultdict(list)
            group_order.append(gkey)
        status = (row.get("status") or "ok").strip()
        if status != "ok":
            continue
        batch = _int_or_none(row.get(batch_col))
        tpot_ns = _float_or_none(row.get("tpot_hbf_est_ns"))
        if batch is None or tpot_ns is None or tpot_ns <= 0:
            continue
        grouped[gkey][batch].append(row)

    slo_ns = slo_ms * 1e6
    out_rows: list[dict] = []
    for gkey in group_order:
        by_batch = grouped[gkey]
        entries = []
        for batch in sorted(by_batch):
            items = by_batch[batch]
            tpots = [_float_or_none(r["tpot_hbf_est_ns"]) for r in items]
            tpot_ns = sum(tpots) / len(tpots)
            tpss = [_float_or_none(r.get("tokens_per_s_hbf")) for r in items]
            if all(v is not None for v in tpss):
                tok_s = sum(tpss) / len(tpss)
            else:
                tok_s = batch / (tpot_ns * 1e-9)

            hw = [
                _resolve_hw_and_kv(
                    r, batch, base_dir, grid_base,
                    default_stacks=default_stacks,
                    default_stack_gib=default_stack_gib,
                    default_agg_gb_s=default_agg_gb_s,
                    default_page_bytes=default_page_bytes,
                )
                for r in items
            ]
            stacks, stack_gib, agg_gb_s, _ = hw[0][:4]
            kvs = [x[4] for x in hw if x[4] is not None]
            reads = [x[5] for x in hw if x[5] is not None]
            kv_bytes = (sum(kvs) / len(kvs)) if kvs else None
            read_bytes = (sum(reads) / len(reads)) if reads else None

            entries.append({
                "batch": batch,
                "fits": all(str(item.get("hbm_fits_hbf", "")).strip().lower() != "false" for item in items),
                "tpot_ns": tpot_ns,
                "tok_s": tok_s,
                "stacks": stacks,
                "stack_gib": stack_gib,
                "agg_gb_s": agg_gb_s,
                "kv_bytes": kv_bytes,
                "read_bytes": read_bytes,
            })

        base_record = {col: val for col, val in zip(group_cols, gkey)}
        meeting = [e for e in entries if e["fits"] and e["tpot_ns"] <= slo_ns]
        if not entries:
            knee_status = "no_valid_rows"
            chosen = None
        elif not meeting:
            knee_status = "none_meet"
            chosen = None
        elif len(meeting) == len(entries):
            knee_status = "all_meet"
            chosen = meeting[-1]
        else:
            knee_status = "knee"
            chosen = meeting[-1]

        if chosen is None:
            record = base_record | {
                "slo_ms": slo_ms,
                "knee_status": knee_status,
                "tested_batches": ",".join(str(e["batch"]) for e in entries),
                "knee_batch": None,
                "tpot_ms": None,
                "throughput_tok_s": None,
                "kv_gib": None,
                "hbf_capacity_gib": None,
                "capacity_util": None,
                "hbf_bw_util": None,
            }
        else:
            total_cap_gib = chosen["stacks"] * chosen["stack_gib"]
            kv_gib = (chosen["kv_bytes"] / GIB) if chosen["kv_bytes"] is not None else None
            cap_util = (kv_gib / total_cap_gib) if (kv_gib is not None and total_cap_gib > 0) else None
            total_bw = chosen["stacks"] * chosen["agg_gb_s"]
            bw_util = (
                chosen["read_bytes"] / (chosen["tpot_ns"] * total_bw)
                if (chosen["read_bytes"] is not None and total_bw > 0)
                else None
            )
            record = base_record | {
                "slo_ms": slo_ms,
                "knee_status": knee_status,
                "tested_batches": ",".join(str(e["batch"]) for e in entries),
                "knee_batch": chosen["batch"],
                "tpot_ms": round(chosen["tpot_ns"] / 1e6, 4),
                "throughput_tok_s": round(chosen["tok_s"], 2),
                "kv_gib": round(kv_gib, 4) if kv_gib is not None else None,
                "hbf_capacity_gib": round(total_cap_gib, 2),
                "capacity_util": round(cap_util, 6) if cap_util is not None else None,
                "hbf_bw_util": round(bw_util, 6) if bw_util is not None else None,
            }
        record["hbm_infeasible_batches"] = ",".join(str(e["batch"]) for e in entries if not e["fits"])
        out_rows.append(record)
    return group_cols, out_rows


def format_markdown(group_cols: list[str], rows: list[dict]) -> str:
    """Format knee summary rows as a GitHub-flavored Markdown table."""
    headers = [
        *group_cols,
        "status",
        "B*",
        "HBM-infeasible B",
        "TPOT (ms)",
        "tok/s",
        "KV (GiB)",
        "Cap util",
        "HBF BW util",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in group_cols) + (" | " if group_cols else "")
        + "--- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        b_cell = "—" if r["knee_batch"] is None else str(r["knee_batch"])
        if r["knee_status"] == "all_meet":
            b_cell = f">={b_cell} (all_meet)"
        elif r["knee_status"] == "none_meet":
            b_cell = "— (none_meet)"
        tpot = "—" if r["tpot_ms"] is None else f"{r['tpot_ms']:.2f}"
        tps = "—" if r["throughput_tok_s"] is None else f"{r['throughput_tok_s']:.1f}"
        kv = "—" if r["kv_gib"] is None else f"{r['kv_gib']:.2f}"
        cu = "—" if r["capacity_util"] is None else f"{r['capacity_util'] * 100:.2f}%"
        bu = "—" if r["hbf_bw_util"] is None else f"{r['hbf_bw_util'] * 100:.2f}%"
        infeasible = r.get("hbm_infeasible_batches") or "—"
        vals = [*(str(r[c]) for c in group_cols), r["knee_status"], b_cell, infeasible, tpot, tps, kv, cu, bu]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Summarize SLO knee batch B* from an hbf sweep directory.")
    parser.add_argument("sweep_dir", type=Path, help="hbf sweep output directory (or summary.csv path)")
    parser.add_argument("--slo", type=float, required=True, help="TPOT SLO threshold in milliseconds (required)")
    parser.add_argument("--output", type=Path, help="optional CSV output path")
    parser.add_argument("--stacks", type=int, default=1, help="fallback HBF stack count if absent from metadata")
    parser.add_argument("--stack-gib", type=float, default=512.0, help="fallback per-stack capacity in GiB (default 512)")
    parser.add_argument("--aggregate-gb-s", type=float, default=1024.0, help="fallback per-stack HBF bandwidth in GB/s")
    args = parser.parse_args(argv)

    group_cols, rows = summarize_knee(
        args.sweep_dir,
        args.slo,
        default_stacks=args.stacks,
        default_stack_gib=args.stack_gib,
        default_agg_gb_s=args.aggregate_gb_s,
    )
    print(format_markdown(group_cols, rows))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(rows[0].keys()) if rows else [
            *group_cols, "slo_ms", "knee_status", "tested_batches", "knee_batch",
            "tpot_ms", "throughput_tok_s", "kv_gib", "hbf_capacity_gib", "capacity_util", "hbf_bw_util",
            "hbm_infeasible_batches",
        ]
        with args.output.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
