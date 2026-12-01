"""Extend the 128K BF16 study with sampled HBFSim bursts at high occupancy."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
PERF = OUT.parent / "performance"
sys.path.insert(0, str(PERF))
from performance import (
    BIN, GPU, HBF_LAYERS, MODEL, OPTS, RATES, SPLIT, SUBBATCH,
    AddressTrace, Shape, StripedContiguous, communication, load, simulate_trace, validate,
)
from lower_bounds import WEIGHT_PAGES, fmt_size, gpu_time, make_rows
from hbf.ext.system.evaluate import check_hbm_capacity
from hbf.frontend.addrtrace import page_chunk
from hbf.frontend.weights import WeightLayout

CONTEXT_K = 128
GIB = 1 << 30
TARGETS = (100, 150, 200, 300, 500, 750, 1000, 1500, 2000, 2500, 3000)
FILLS = (.10, .25, .50, .75, .90, .95, 1.00)


def csv_read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def csv_write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def setup(rate, batch):
    cfg = load("ocp-16x64", stacks=4, stack_interleave="page", aggregate_gb_s=rate, batch_pages=SUBBATCH)
    layout = StripedContiguous(cfg, Shape(MODEL.layers, batch * MODEL.kv_heads, MODEL.head_dim, CONTEXT_K * 1024))
    segment_pages = cfg.units * cfg.pages_per_block
    local_end = math.ceil(layout.span / cfg.stacks)
    weight_start = math.ceil(local_end / segment_pages) * segment_pages
    weights = WeightLayout(cfg, MODEL, weights="split", weight_hbf_layers=HBF_LAYERS, base_local=weight_start)
    high = max(hi for _, hi in weights.resident)
    if high > cfg.total_capacity_pages:
        raise ValueError("weights and KV exceed HBF")
    return cfg, layout, weights, high


def capacity(rate, batch):
    cfg, layout, weights, high = setup(rate, batch)
    pages_per_request, burst_per_layer, _, _ = fmt_size("bf16", CONTEXT_K)
    assert pages_per_request == 2 * SUBBATCH
    staging = burst_per_layer * batch + max(WEIGHT_PAGES) * cfg.page_bytes
    hbm = check_hbm_capacity(MODEL, GPU, batch=batch, options=OPTS, hbf_stacks=cfg.stacks,
                             staging_bytes=staging, weights_on_hbm_frac=SPLIT.hbm_frac,
                             include_activations=True, strict=False)
    return dict(batch=batch, hbf_span_gib=high * cfg.page_bytes / GIB,
                hbf_data_gib=(layout.pages + weights.total_pages) * cfg.page_bytes / GIB,
                hbf_used_pct=100 * high / cfg.total_capacity_pages,
                hbf_usable_gib=cfg.total_capacity_pages * cfg.page_bytes / GIB,
                hbm_used_gb=hbm.hbm_required_bytes / 1e9, hbm_fits=hbm.fits)


def all_capacities():
    usable = []
    for batch in range(1, 513):
        try:
            row = capacity(RATES[-1], batch)
        except ValueError:
            break
        if row["hbm_fits"]:
            usable.append(row)
    return usable


def sample_batches(caps):
    # Include the mid-range point plus real physical addresses near four capacity landmarks.
    spans = [next(r["batch"] for r in caps if r["hbf_used_pct"] >= 100 * f)
             for f in (.25, .50, .75)]
    return sorted(set((24, *spans, caps[-1]["batch"])))


def probe(rate, batch):
    cfg, layout, weights, _ = setup(rate, batch)
    resident = [(0, layout.span), *weights.resident]
    cases = []
    # Each per-(tensor,head) BF16 region contains exactly one original 8192-page sub-batch.
    for layer in (0, 17, 35, 36, 63, 92, 125):
        for tensor in range(2):
            for head in sorted({0, 1, batch // 4, batch // 2, batch - 2, batch - 1}):
                lo = layout.lpa(layer, head, tensor, 0)
                assert layout.lpa(layer, head, tensor, SUBBATCH - 1) == lo + SUBBATCH - 1
                cases.append(("kv", layer, tensor, head, np.arange(lo, lo + SUBBATCH, dtype=np.int64)))
    # Replay full weight sub-batches at two actual layers, including the partial last burst.
    for layer in (0, HBF_LAYERS - 1):
        pages = weights.layer_lpas(layer)
        for i in range(0, len(pages), SUBBATCH):
            cases.append(("weight", layer, -1, i // SUBBATCH, pages[i : i + SUBBATCH]))
    dest = OUT / f"probe-{rate}-b{batch}"
    if (dest / "samples.csv").exists():
        return
    chunks = [page_chunk(cfg, 0, index, pages, "R", kind)
              for index, (kind, _, _, _, pages) in enumerate(cases)]
    trace = AddressTrace({"resident": resident}, chunks)
    validate(cfg, trace)
    b_rows, _, _, stats = simulate_trace(cfg, trace, dest, binary=BIN, streaming=True, speed_grade=2,
        die_blocking=True, initial_free_blocks_erased=True)
    assert len(b_rows) == len(cases)
    assert stats["total_read_pages"] == stats["total_media_page_reads"] == sum(len(x[-1]) for x in cases)
    assert not stats["total_read_buffer_hits"] and not stats["total_write_pages"]
    data = []
    for event, (kind, layer, tensor, head, pages) in zip(b_rows, cases):
        assert event["read_pages"] == len(pages) and event["media_page_reads"] == len(pages)
        data.append(dict(kind=kind, original_layer=layer, tensor=tensor, head_or_subbatch=head,
                         start_lpa=int(pages[0]), pages=len(pages), ns=event["hbfsim_ns"]))
    csv_write(dest / "samples.csv", data)
    print(f"rate {rate}, batch {batch}: {len(cases)} physical sub-batches", flush=True)


def model(caps):
    full = [r for r in csv_read(PERF / "performance.csv") if r["context_k"] == "128"
            and r["format"] == "bf16" and float(r["recent_fraction"]) == 1.0]
    summary = []
    grid = []
    for rate in RATES:
        sampled_kv, sampled_w = [], []
        for b in sample_batches(caps):
            rows = csv_read(OUT / f"probe-{rate}-b{b}" / "samples.csv")
            kv = [float(r["ns"]) for r in rows if r["kind"] == "kv"]
            wt = [sum(float(r["ns"]) for r in rows if r["kind"] == "weight" and int(r["original_layer"]) == l)
                  for l in (0, HBF_LAYERS - 1)]
            sampled_kv += kv
            sampled_w += wt
            summary.append(dict(nand_gb_s_per_stack=rate, sample_batch=b, kv_bursts=len(kv),
                                kv_min_ns=min(kv), kv_max_ns=max(kv),
                                weight_layers=len(wt), weight_layer_min_ns=min(wt), weight_layer_max_ns=max(wt)))
        # Derive one forecast rate from physically timed sub-batches, then compare
        # with the full 126-layer runs at smaller B before reusing it.
        kv_per_burst = math.fsum(sampled_kv) / len(sampled_kv)
        w_per_layer = math.fsum(sampled_w) / len(sampled_w)
        assert max(sampled_kv) - min(sampled_kv) < .1
        assert max(sampled_w) - min(sampled_w) < .1
        old = {int(r["batch"]): r for r in full if int(r["nand_gb_s_per_stack"]) == rate}
        for cap in caps:
            b = cap["batch"]
            kv_ms = 2 * b * MODEL.layers * kv_per_burst / 1e6
            w_ms = HBF_LAYERS * w_per_layer / 1e6
            gpu_ms = gpu_time(CONTEXT_K, b, "bf16")
            comm_ms = communication(b)
            predicted_ms = kv_ms + w_ms + gpu_ms + comm_ms
            cold_ms = sum(r["bound_ns"] for r in make_rows(rate, CONTEXT_K, b, "bf16")) / 1e6
            assert cold_ms <= kv_ms + w_ms and math.isfinite(gpu_ms)
            if b in old:
                assert abs(predicted_ms - float(old[b]["tpot_ms"])) < .01
                assert abs(cap["hbf_span_gib"] - float(old[b]["hbf_address_span_gib_per_gpu"])) < 1e-8
            grid.append(cap | dict(nand_gb_s_per_stack=rate, tpot_ms=predicted_ms,
                        hbf_kv_ms=kv_ms, hbf_weight_ms=w_ms, gpu_hbm_ms=gpu_ms, tp_nccl_ms=comm_ms,
                        transfer_and_system_floor_ms=cold_ms + gpu_ms + comm_ms,
                        full_replay_tpot_ms=old[b]["tpot_ms"] if b in old else ""))
    knees = []
    fills = []
    for rate in RATES:
        by_cap = [x for x in grid if x["nand_gb_s_per_stack"] == rate]
        for limit in TARGETS:
            viable = [x for x in by_cap if x["tpot_ms"] <= limit]
            assert viable
            knees.append(dict(target_tpot_ms=limit, **viable[-1]))
        for fill in FILLS:
            target = next((x for x in by_cap if x["hbf_used_pct"] >= fill * 100), None)
            if target is not None:
                fills.append(dict(target_hbf_used_pct=fill*100, **target))
        fills.append(dict(target_hbf_used_pct="highest_fitting_batch", **by_cap[-1]))
    csv_write(OUT / "probe-summary.csv", summary)
    csv_write(OUT / "batch-grid.csv", grid)
    csv_write(OUT / "tpot-targets.csv", knees)
    csv_write(OUT / "capacity-targets.csv", fills)
    print(f"{len(full)} full-run comparisons; {caps[-1]['batch']} maximum capacity-fitting batch; {len(grid)} grid points")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "probe", "summarize"))
    p.add_argument("--rate", type=int)
    p.add_argument("--batch", type=int)
    args = p.parse_args()
    if args.action == "probe":
        probe(args.rate, args.batch)
    else:
        caps = all_capacities()
        if args.action == "plan":
            for rate in RATES:
                for batch in sample_batches(caps):
                    print(rate, batch)
        else:
            model(caps)
