"""Create self-checking aggregate tables from HBFSim, address, capacity and system artifacts."""
from collections import defaultdict
import csv
import json
import math

from lower_bounds import fmt_size, gpu_time
from performance import SUBBATCH, WORK, calibrated_tpot_ms, communication

GIB = 2 ** 30
PAGE = 4096


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def collect():
    records = []
    for path in sorted(WORK.glob("*/experiment.json")):
        get = json.loads(path.read_text())
        if get["pilot"]:
            continue
        cfg, step = get["device"], get["result"]
        context, batch, fmt = get["logical_context"], get["batch"], get["format"]
        stacks = cfg["stacks"]
        assert stacks == 4 and cfg["aggregate_gb_s"] > 0
        kv_ms, wt_ms = [get[k + "_device_ms_for_replayed_layers"] for k in ("kv", "weight")]
        hbf_ms = step["hbf_read_est_ns"] / 1e6
        gpu_ms = step["gpu_ns"] / 1e6
        tp_ms = communication(batch)
        tpot_ms = calibrated_tpot_ms(get)
        kv_pages = get["kv_read_pages"]
        wt_pages = get["weight_read_pages"]
        media_pages = get["hbf_read_pages"]
        keep = float(get["requested_recent_fraction"])
        bf16_pages = fmt_size("bf16", context // 1024)[0] * batch * get["model"]["layers"]
        assert kv_pages + wt_pages == media_pages
        assert math.isclose(hbf_ms, kv_ms + wt_ms, abs_tol=1e-6)
        assert math.isclose(tpot_ms, hbf_ms + gpu_ms + tp_ms, abs_tol=1e-6)
        assert get["hbf_high_page"] <= get["hbf_usable_pages"]
        if keep == 1:
            expected_pages = fmt_size(fmt, context // 1024)[0] * batch * get["model"]["layers"]
            assert kv_pages == expected_pages
            assert abs(gpu_time(context // 1024, batch, fmt) - gpu_ms) < 1e-6
        cfg_items = (path.parent / "hbfsim.cfg").read_text().splitlines()
        caps = dict(line.split("=", 1) for line in cfg_items if "=" in line)
        assert int(caps["hbf-speed-grade"]) == 2
        assert float(caps["hbf-channel-bw"]) == cfg["aggregate_gb_s"] * (1 + 224 / 4096) / 16
        assert int(caps["hbf-stacks"]) == stacks and int(caps["hbf-read-ns"]) == 4096
        densities = list(get["pages_by_stack"].values())
        unused = (get["hbf_usable_pages"] - get["hbf_high_page"]) * PAGE / GIB
        usable = get["hbf_usable_pages"] * PAGE / GIB
        records.append(dict(
            case=get["case"], context_k=context // 1024, nand_gb_s_per_stack=cfg["aggregate_gb_s"],
            grade=2, ucie_peak_gb_s_per_stack=1536, batch=batch, format=fmt, recent_fraction=keep,
            subbatch_pages=cfg["batch_pages"], tpot_ms=tpot_ms, global_tokens_s=batch * 1000 / tpot_ms,
            output_tokens_s_per_gpu=batch * 1000 / (tpot_ms * get["tp"]),
            hbf_ms=hbf_ms, hbf_kv_ms=kv_ms, hbf_weight_ms=wt_ms, gpu_hbm_ms=gpu_ms, tp_nccl_ms=tp_ms,
            gpu_dequant_estimate_ms=get["dequant_ms_full"],
            hbf_share_pct=100 * hbf_ms / tpot_ms, hbf_wait_over_100_ms=tpot_ms - 100,
            hbf_read_pages=media_pages, kv_read_pages=kv_pages, weight_read_pages=wt_pages,
            kv_physical_gib=kv_pages * PAGE / GIB, same_work_bf16_kv_gib=bf16_pages * PAGE / GIB,
            physical_kv_page_reduction_pct=100 * (1 - kv_pages / bf16_pages),
            nand_media_gb_s_per_stack=media_pages * PAGE / (stacks * 1e6 * hbf_ms),
            kv_media_gb_s_per_stack=kv_pages * PAGE / (stacks * 1e6 * kv_ms),
            bf16_equivalent_kv_gb_s_per_stack=(bf16_pages * PAGE / (stacks * 1e6 * kv_ms) if keep == 1 else None),
            channel_utilization_pct=100 * media_pages * PAGE / (stacks * 1e6 * hbf_ms * cfg["aggregate_gb_s"]),
            hbf_usable_gib_per_gpu=usable, hbf_unallocated_gib_per_gpu=unused,
            hbf_unallocated_pct=100 * unused / usable,
            hbf_address_span_gib_per_gpu=get["hbf_high_page"] * PAGE / GIB,
            hbf_resident_gib_per_gpu=get["hbf_resident_pages"] * PAGE / GIB,
            hbm_gb_per_gpu=get["hbm_capacity_with_staging"]["hbm_required_bytes"] / 1e9,
            min_stack_read_pages=min(densities), max_stack_read_pages=max(densities),
            raw_dir=path.parent.name, native_runtime_s=get["wall_s"],
        ))
    return records


def boundaries(records):
    eligible = [r for r in records if r["recent_fraction"] == 1 and r["subbatch_pages"] == SUBBATCH]
    get_key = lambda row: (int(row["context_k"]), int(row["nand_gb_s_per_stack"]), row["format"])
    lower = defaultdict(dict)
    for r in read_csv(WORK / "slo-lower-bounds.csv"):
        key = int(r["context_k"]), int(r["nand_gb_s"]), r["format"]
        lower[key][int(r["batch"])] = float(r["tpot_lower_ms"])
    groups = defaultdict(dict)
    for r in eligible:
        groups[get_key(r)][r["batch"]] = r
    summary = []
    for key, points in sorted(groups.items()):
        if key not in lower:
            continue
        lower_cases = lower[key]
        for batch in set(lower_cases) & set(points):
            assert points[batch]["tpot_ms"] + 1e-7 >= lower_cases[batch]
        under = [b for b, point in points.items() if point["tpot_ms"] <= 100.0]
        if not under:
            continue
        best = max(under)
        pending = [b for b, ms in lower_cases.items() if ms <= 100 and b not in points and b > best]
        over = points.get(best + 1)
        anchor = points[best]
        summary.append({
            "context_k": key[0], "nand_gb_s_per_stack": key[1], "format": key[2],
            "verified_upper": not pending, "lower_bound_upper_batch": max((b for b, ms in lower_cases.items() if ms <= 100), default=0),
            "max_tested_pass_batch": best, "max_tpot_ms": anchor["tpot_ms"], "next_batch": best + 1,
            "next_tpot_ms": None if over is None else over["tpot_ms"],
            "higher_unverified": " ".join(str(b) for b in pending),
            "global_tokens_s": anchor["global_tokens_s"],
            "hbf_unallocated_gib_per_gpu": anchor["hbf_unallocated_gib_per_gpu"],
            "hbf_unallocated_pct": anchor["hbf_unallocated_pct"],
            "nand_media_gb_s_per_stack": anchor["nand_media_gb_s_per_stack"],
            "hbf_ms": anchor["hbf_ms"], "hbf_share_pct": anchor["hbf_share_pct"],
        })
    return summary


if __name__ == "__main__":
    cases = collect()
    write_csv(WORK / "performance.csv", cases)
    knees = boundaries(cases)
    write_csv(WORK / "slo-knees.csv", knees)
    print(f"{len(cases)} full cases, {len(knees)} SLO rows, {sum(r['verified_upper'] for r in knees)} proved upper bounds")
