"""Audit paired replays and derive 100 ms integer batch boundaries."""
import json
import math

from replay import OUTPUT, MODEL, HBF_LAYERS, PAGE, WINDOW, PROBE_LAYERS, communication, make_rows, write_csv
from lower_bounds import gpu_time
import csv

PERF = OUTPUT.parent / "performance"
RATES = (384, 512, 768, 1024)
READ_NS = 4096
TARGET = 100.0


def table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def full(rate, batch):
    path = OUTPUT / f"full-{rate}-b{batch}-refill1024"
    point = json.loads((path / "result.json").read_text())
    phases = table(path / "phase-timing.csv")
    assert not point["sample"] and point["layers"] == MODEL.layers
    assert point["simulated_pages"] == point["full_model_pages"] == sum(int(r["pages"]) for r in phases)
    assert {(int(r["layer"]), r["kind"]) for r in phases} == {
        *((i, "kv") for i in range(MODEL.layers)), *((i, "weight") for i in range(HBF_LAYERS))
    }
    assert all(int(r["peak_inflight_pages"]) == WINDOW and int(r["overlapped_refills"]) > 0 for r in phases)
    for previous, row in zip(phases, phases[1:]):
        assert float(previous["finish_ns"]) <= float(row["first_issue_ns"])
    assert math.isclose(math.fsum(float(r["elapsed_ns"]) for r in phases) / 1e6, point["hbf_read_ms"])
    assert math.isclose(point["tpot_ms"], point["hbf_read_ms"] + point["gpu_hbm_ms"] + point["tp_ms"])
    assert math.isclose(point["gb_s_per_stack"], point["full_model_pages"] * PAGE / (4e6 * point["hbf_read_ms"]))
    assert point["max_hbm_gb"] <= 90
    return point


def floor(rate, batch):
    read_ns = math.fsum(
        READ_NS * (1 + (row["layer"] < HBF_LAYERS)) + row["burst_bytes"] / (4 * rate)
        for row in make_rows(rate, 128, batch, "bf16")
    )
    return read_ns / 1e6, gpu_time(128, batch, "bf16") + communication(batch)


def bounds(rate):
    by_batch = []
    for b in range(1, 256):
        hbf_ms, other_ms = floor(rate, b)
        total = hbf_ms + other_ms
        by_batch.append(dict(rate=rate, batch=b, hbf_lower_ms=hbf_ms,
                             gpu_hbm_and_tp_ms=other_ms, total_lower_ms=total))
        if hbf_ms > TARGET:
            # Transfer bytes are monotone, so every later batch also exceeds 100 ms.
            return by_batch
    raise AssertionError("No transfer-only upper bound")


def main():
    base = {int(r["nand_gb_s_per_stack"]): r for r in table(PERF / "performance.csv")
            if r["context_k"] == "128" and r["batch"] == "8" and r["format"] == "bf16"
            and float(r["recent_fraction"]) == 1.0}
    old_max = {int(r["nand_gb_s_per_stack"]): int(r["max_tested_pass_batch"]) for r in table(PERF / "slo-knees.csv")
               if r["context_k"] == "128" and r["format"] == "bf16" and r["verified_upper"] == "True"}
    comparison = []
    boundaries = []
    floor_rows = []
    verified_pages = 0
    for rate in RATES:
        old = base[rate]
        new = full(rate, 8)
        fence = json.loads((OUTPUT / f"sample-{rate}-b8-fence" / "result.json").read_text())
        assert fence["layers"] == len(PROBE_LAYERS)
        assert abs(float(old["hbf_ms"]) - fence["hbf_read_ms"]) < .01
        assert new["full_model_pages"] == int(old["hbf_read_pages"])
        assert abs(new["gpu_hbm_ms"] - float(old["gpu_hbm_ms"])) < 1e-6
        assert abs(new["tp_ms"] - float(old["tp_nccl_ms"])) < 1e-7
        verified_pages += new["simulated_pages"]
        comparison.append(dict(nand_gb_s_per_stack=rate, pages=new["full_model_pages"], inflight_cap=WINDOW,
                    fence_gb_s_per_stack=float(old["nand_media_gb_s_per_stack"]),
                    refill_gb_s_per_stack=new["gb_s_per_stack"],
                    fence_hbf_ms=float(old["hbf_ms"]), refill_hbf_ms=new["hbf_read_ms"],
                    fence_tpot_ms=float(old["tpot_ms"]), refill_tpot_ms=new["tpot_ms"],
                    speedup_pct=100 * (new["gb_s_per_stack"] / float(old["nand_media_gb_s_per_stack"]) - 1),
                    tpot_reduction_pct=100 * (1 - new["tpot_ms"] / float(old["tpot_ms"])),
                    overlapped_refills=new["overlapped_refills"]))
        candidates = bounds(rate)
        floor_rows += candidates
        upper = max(r["batch"] for r in candidates if r["total_lower_ms"] <= TARGET)
        best = full(rate, upper)
        assert best["tpot_ms"] <= TARGET
        assert best["tpot_ms"] >= candidates[upper - 1]["total_lower_ms"]
        verified_pages += best["simulated_pages"]
        boundaries.append(dict(nand_gb_s_per_stack=rate, fence_max_batch=old_max[rate], refill_max_batch=upper,
                    measured_refill_tpot_ms=best["tpot_ms"],
                    next_batch=upper + 1, next_batch_tpot_floor_ms=candidates[upper]["total_lower_ms"],
                    refill_tok_s=best["tokens_s"]))
    assert len(comparison) == len(boundaries) == 4
    write_csv(OUTPUT / "comparison.csv", comparison)
    write_csv(OUTPUT / "slo-boundaries.csv", boundaries)
    write_csv(OUTPUT / "lower-bounds.csv", floor_rows)
    print(f"8 complete replays, {verified_pages:,} physical read pages; 4 confirmed 100 ms knees.")
    for r in comparison:
        print(r)
    for r in boundaries:
        print(r)


if __name__ == "__main__":
    main()
