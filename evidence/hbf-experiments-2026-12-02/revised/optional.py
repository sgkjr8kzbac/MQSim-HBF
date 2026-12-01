"""Run optional controls in the user-specified order, preserving each attempt."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import capacity
import device
from device import HERE, MODES, Profile, perf, probe
from report import rows, table, write_csv

OLD = "origin/tmp/hbf-experiments-2026-12-01"
PREFIX = "evidence/hbf-experiments-2026-12-01"
TASKS = ("64K 边界", "B16 格式对照", "三档 fence 对照", "两档容量拟合",
         "70B 配平介质", "读写扩展", "写入回归", "热模型来源评估")


def old_csv(path):
    raw = subprocess.check_output(["git", "show", f"{OLD}:{PREFIX}/{path}"], text=True, timeout=15)
    return list(csv.DictReader(raw.splitlines()))


def format_point(job):
    rate, fmt = job
    x = probe(Profile(f"{rate} {fmt}", rate, fmt=fmt), 16)
    return dict(rate=rate, format=fmt, batch=16, case=x["case"],
                hbf_ms=x["result"]["hbf_read_est_ns"] / 1e6, **x["tpot_band_ms"])


def format_matrix(out, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        data = list(pool.map(format_point, [(rate, fmt) for rate in (384,1024) for fmt in ("bf16","fp8","int4")]))
    old = {r["case"]: float(r["tpot_ms"]) for r in old_csv("kv-study-405b/performance/performance.csv")}
    for r in data:
        r["archive_fence_serial_staged_ms"] = old[r["case"].removeprefix("pilot-")]
    write_csv(out / "formats.csv", data)


def fence_point(rate):
    x = probe(Profile(f"{rate} fence", rate), 8, submit="fence")
    return dict(rate=rate, case=x["case"], fence_gb_s=device.device_rate(x),
                **{f"fence_{mode}_ms": x["tpot_band_ms"][mode] for mode in MODES})


def fence_matrix(out, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        data = list(pool.map(fence_point, (384,512,768)))
    ref = {int(r["GB/s cap"]): r for r in rows(HERE.parent / "preflight/reproduction.csv") if r["submit"]=="refill"}
    for r in data:
        base = ref[r["rate"]]
        r["refill_gb_s"] = float(base["GB/s/stack"])
        r["fence_bandwidth_underestimate_pct"] = 100 * (1 - r["fence_gb_s"]/r["refill_gb_s"])
        r.update({f"refill_{mode}_ms": float(base[mode]) for mode in MODES})
    write_csv(out / "fence.csv", data)


def pilot_70b(job):
    out, grade, rate, ns, topology = job
    sys.path.insert(0, str(HERE.parent / "exploring-fig3-70b"))
    import experiment as fig3
    fig3.WORK = out

    @lru_cache(maxsize=None)
    def measured(batch):
        path = out / f"pilot-exact-{rate}-b{batch}-128k-{topology}-g{grade}-tr{ns}/experiment.json"
        if not path.is_file():
            fig3.run(rate, batch, sample_exact=True, context=131072, speed_grade=grade,
                     topology=topology, read_ns=ns, planes=16)
        return json.loads(path.read_text())

    out_rows = []
    for mode in MODES:
        def fits(b):
            x = measured(b)
            return x["tpot_band_ms"][mode] <= 100 and x["hbm_fit_by_mode"][mode]["hbf_fits_hbm"]
        lo, hi = 0, 1
        while fits(hi):
            lo, hi = hi, hi*2
        while hi-lo > 1:
            mid = (lo+hi)//2
            if fits(mid):
                lo = mid
            else:
                hi = mid
        x = measured(lo) if lo else None
        n = measured(hi)
        bw = None if x is None else x["hbf_read_pages"]*x["device"]["page_bytes"]/4/x["replayed_read_ns"]
        out_rows.append(dict(grade=grade, topology=topology, read_ns=ns, rate=rate, mode=mode,
                             batch=lo, tpot_ms=x["tpot_band_ms"][mode] if x else "",
                             next_ms=n["tpot_band_ms"][mode], achieved_gb_s_stack=bw,
                             case=x["case"] if x else "", next_case=n["case"]))
    return out_rows


def seventy(out, workers):
    profiles = ((1,384,4096,"8x8"), (2,1536,2731,"16x4"), (3,3072,1365,"16x4"))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        data = [row for group in pool.map(pilot_70b, [(out, *p) for p in profiles]) for row in group]
    write_csv(out / "70b.csv", data)


def mixed_extra(out):
    script = HERE.parent / "kv-study-405b/sliding-read/continuous-mixed/replay.py"
    policies = ("before", "after", "deferred", "dedicated")
    groups = ((8, "die", ("dedicated",)), (8, "plane", policies),
              (12, "die", policies), (12, "plane", policies))
    data = []
    for batch, blocking, group_policies in groups:
        directory = out / f"{batch}-{blocking}"
        subprocess.run([sys.executable, str(script), str(directory), str(batch),
                        "--blocking", blocking, "--policies", *group_policies], check=True, timeout=1800)
        result = rows(directory / "summary.csv")
        assert len(result) == 1 + 2 * len(group_policies)
        data.extend(result)
    write_csv(out / "mixed.csv", data)


def writes(out):
    base = HERE.parent / "kv-study-conflicts"
    signal = []
    for script, case in (("write_experiment.py","results-write"), ("append_experiment.py","results-append")):
        subprocess.run([sys.executable, str(base / script), str(out / case)], check=True, timeout=600)
        old = old_csv(f"kv-study-conflicts/{case}/summary.csv")
        new = rows(out / case / "summary.csv")
        assert len(old) == len(new)
        count = 0
        for a, b in zip(old, new, strict=True):
            assert a.keys() == b.keys()
            for k, v in a.items():
                if b[k] == v:
                    continue
                assert math.isclose(float(b[k]),float(v),abs_tol=1e-9,rel_tol=1e-10), (case, k, v, b[k])
            count += 1
        signal.append(dict(case=case, rows=count, numerically_identical=True))
    write_csv(out / "writes.csv", signal)


def thermal(out):
    prefix = Path(".build/hbfsim/8ab183cc5117")
    example = (prefix / "examples/07_thermal_throttling.py").read_text()
    source = (prefix / "docs/reference/thermal-parameters.md").read_text()
    assert "COMPRESSED_CAPACITANCE_J_PER_C = 3.0e-7" in example
    assert "thermal-resistance-c-per-w" in source and "ISSCC 2025" in source
    (out / "thermal.md").write_text('''示例用 OCP v0.7 §9.2 的四个温度状态和每栈单节点 RC，环境温度与邻居传热折算为封装边界。默认 8 pJ/bit 读能耗来自 FlashAccel 转述的 ISSCC 2025 混合键合 NAND 原型测量。编程 150 pJ/bit 和擦除 131 µJ/block 用 Micron SLC 数据表的电流与忙时推算，并按读能耗归一。R=2.0 °C/W 从混合键合 HBM 热阻加 TIM、上盖和冷板估计，C=0.3 J/°C 由 16 层堆栈几何与材料估计，时间常数 0.6 s。

静态 2 W、封装边界、85/80/95/105 °C 门槛是探索性假设。示例把边界设为 70 °C，从轻度节流温度开始。5.5 W 是由假设边界反算的轻度预算，重度演示用 16.5 W，并把热容缩小一百万倍，使微秒级突发能演示触发和恢复。

这些参数可用于机制验证与敏感度分析。真实封装节流温度、稳态系统带宽及触发时间仍需产品与散热标定。此项只审查上游源码和参数说明。

- [示例 07](https://github.com/FlashLabAE/HBFSim/blob/8ab183cc5117/examples/07_thermal_throttling.py)
- [上游热参数推导](https://github.com/FlashLabAE/HBFSim/blob/8ab183cc5117/docs/reference/thermal-parameters.md)
''')


def run(out, workers):
    actions = (
        lambda dst: device.run("9a", dst, workers),
        lambda dst: format_matrix(dst, workers),
        lambda dst: fence_matrix(dst, workers),
        lambda dst: capacity.run(dst, (512,768), 3),
        lambda dst: seventy(dst, workers),
        mixed_extra, writes, thermal,
    )
    status = []
    deadline = int(os.environ.get("HBF_DEADLINE_EPOCH", "0"))
    for i, action in enumerate(actions, 1):
        if deadline and time.time() > deadline - 180:
            status += [dict(item=j, label=TASKS[j-1], seconds=0, status="墙钟余量不足")
                       for j in range(i, len(actions)+1)]
            break
        started = time.monotonic()
        dst = out / str(i)
        dst.mkdir()
        perf.WORK = dst
        try:
            action(dst)
            result = "完成"
        except Exception as e:
            (dst / "error.log").write_text(traceback.format_exc())
            result = f"{type(e).__name__} {e}".replace("\n"," ")[:350]
        duration = time.monotonic()-started
        status.append(dict(item=i, label=TASKS[i-1], seconds=duration, status=result))
        write_csv(out / "optional-status.csv", status)
        print(f"9.{i} {result} {duration:.1f}s", flush=True)
    write_csv(out / "optional-status.csv", status)


def render(source, dest):
    from summarize import archive, capacity_report, fmt, render_boundaries, typed_boundaries
    state = rows(source / "optional-status.csv")
    for r in state:
        folder = source / r["item"]
        if folder.is_dir():
            target = dest / r["item"]
            target.mkdir(exist_ok=True)
            archive(folder, target)
    body = [table(("子项", "内容", "实际分钟", "状态"),
                  ((r["item"],r["label"],fmt(float(r["seconds"])/60,1),r["status"].replace("|","/"))
                   for r in state))]
    if (source/"1/boundaries.csv").exists():
        body += ["### 9.1 64K 边界", render_boundaries(typed_boundaries(source/"1/boundaries.csv"))]
    if (source/"2/formats.csv").exists():
        body += ["### 9.2 B16 旧 fence → refill",
                 table(("带宽", "KV", "旧 serial-staged (ms)", *[m+" (ms)" for m in MODES]),
                       ((r["rate"],r["format"],fmt(r["archive_fence_serial_staged_ms"]),*(fmt(r[m]) for m in MODES))
                        for r in rows(source/"2/formats.csv")))]
    if (source/"3/fence.csv").exists():
        body += ["### 9.3 fence 对实际读带宽的低估",
                 table(("GB/s/栈", "fence (GB/s/栈)", "refill (GB/s/栈)", "低估", *[m+" fence → refill (ms)" for m in MODES]),
                       ((r["rate"],fmt(r["fence_gb_s"]),fmt(r["refill_gb_s"]),f'{fmt(r["fence_bandwidth_underestimate_pct"])}%',
                         *(f'{fmt(r["fence_"+m+"_ms"])} → {fmt(r["refill_"+m+"_ms"])}' for m in MODES))
                        for r in rows(source/"3/fence.csv")))]
    if (source/"4/frontier.csv").exists():
        body += ["### 9.4 512 / 768 容量曲线", capacity_report("9/4", source/"4")]
    if (source/"5/70b.csv").exists():
        body += ["### 9.5 70B 配平介质",
                 "Llama 3.1 70B，128K，沿用 B2 的单 GPU 设置。第 0 和 36 层各做一次设备回放并按权重位置外推。",
                 table(("档位", "口径", "最大 B", "TPOT (ms)", "下一 B (ms)", "实际读 (GB/s/栈)"),
                       ((r["grade"],r["mode"],r["batch"],fmt(r["tpot_ms"]),fmt(r["next_ms"]),fmt(r["achieved_gb_s_stack"]))
                        for r in rows(source/"5/70b.csv")))]
    if (source/"6/mixed.csv").exists():
        data = rows(source/"6/mixed.csv")
        dedicated = [r for r in data if r["policy"] == "dedicated"]
        before_plane = next(r for r in data if (r["batch"], r["blocking"], r["policy"], r["prefill"])
                            == ("8", "plane", "before", "True"))
        before_die = next(r for r in rows(HERE / "6/summary.csv") if
                          (r["policy"], r["prefill"]) == ("before", "True"))
        body += ["### 9.6 连续八层扩展",
                 "专用写 die 每栈预留一个 die，读地址重新条带化到其余 15 个 die。"
                 "读带宽降幅以相同 batch 和阻塞模型下的无写读取为基准。"
                 f"B8 在每层读前写并持续导入时，8 层读从 die 阻塞的 {fmt(before_die['read_ms'])} ms"
                 f"降为 plane 阻塞的 {fmt(before_plane['read_ms'])} ms。",
                 table(("batch", "阻塞", "含导入", "读带宽损失 (%)", "8 层读 (ms)", "写 p95 (µs)"),
                       ((r["batch"], r["blocking"], r["prefill"], fmt(r["read_bw_loss_pct"]),
                         fmt(r["read_ms"], 3), fmt(r["write_p95_us"])) for r in dedicated)),
                 "[B8/B12、die/plane 与专用 die 对照](revised/9/6/mixed.csv)"]
    if (source/"7/writes.csv").exists():
        body += ["### 9.7 写入回归", "[写入校验逐组统计](revised/9/7/writes.csv)"]
    if (source/"8/thermal.md").exists():
        text = (source/"8/thermal.md").read_text()
        # Time to the light threshold for a constant open-loop read from idle.
        media_w = 1e12 * 8 * 8e-12
        threshold_s = [-0.6 * math.log1p(-(85 - (boundary + 4)) / (2 * media_w))
                       for boundary in (45, 70)]
        estimate = (f"把 8 pJ/bit 外推到持续 1 TB/s/栈，读动态功率约 {media_w:.0f} W/栈。"
                    f"按上面的单节点 RC，从 45 / 70 °C 封装边界下的空闲稳态起步，"
                    f"恒定功率约 {threshold_s[0]:.2f} / {threshold_s[1]:.2f} s 到达 85 °C。"
                    "这只是轻度节流前的解析敏感度估计。4 KiB 页的逐页回放需要约 2.44 亿次读取/栈/秒，"
                    "示例的短突发适合检查状态迁移，秒级带宽预测还需聚合负载和包级校准。")
        text, links = text.rsplit("\n- [示例 07]", 1)
        text = text.rstrip() + "\n\n" + estimate + "\n\n- [示例 07]" + links
        (dest/"8/thermal.md").write_text(text)
        body += ["### 9.8 热模型评估", text.strip()]
    return "\n\n".join(body)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    run(args.output, args.workers)
