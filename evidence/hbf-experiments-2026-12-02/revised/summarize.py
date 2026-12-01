"""Turn verified revised experiment output into compact tables and replay receipts."""
import argparse
import csv
import json
from pathlib import Path

from device import HERE, MODES, render_boundaries, render_comparison
from report import rows, table, write_csv


def fmt(value, digits=2):
    return f"{float(value):.{digits}f}" if value not in ("", None) else "—"


def mlink(stage, name, label):
    return f"[{label}](revised/{stage}/{name})"


def archive(source, dest):
    for f in sorted(source.iterdir()):
        if f.is_file() and f.suffix in (".csv", ".json", ".pdf", ".png"):
            (dest / f.name).write_bytes(f.read_bytes()) if f.suffix in (".png", ".pdf") else (
                dest / f.name).write_text(f.read_text())
        elif f.is_dir():
            if not any((f / item).is_file() for item in ("experiment.json", "summary.json", "hbfsim.cfg")):
                continue
            target = dest / "receipts" / f.name
            target.mkdir(parents=True, exist_ok=True)
            for name in ("experiment.json", "hbfsim.cfg", "layers.csv", "summary.json", "timeseries.csv",
                         "phase-timing.csv"):
                if (f / name).is_file():
                    (target / name).write_text((f / name).read_text())


def typed_boundaries(path):
    data = rows(path)
    for r in data:
        for key in ("tpot", "pilot_tpot_ms", "next_tpot_ms", "node_tok_s", "baseline_ms", "baseline_tok_s",
                    "vs_b200_pct", "hbf_read_ms", "hbf_wait_pct", "actual_hbf_gb_s_stack",
                    "occupied_gib", "occupied_pct", "tp8_pct", "lm_head_pct", "linear_compute_floor_pct",
                    "linear_model_pct", "full_tpot_ms", "pilot_error_pct"):
            if r.get(key, ""):
                r[key] = float(r[key])
        r["prefetch_hbm_fits"] = {"True": True, "False": False}.get(r.get("prefetch_hbm_fits"))
    return data


def device_bottleneck(profile, measured, source):
    x = json.loads((source / profile["case"] / "experiment.json").read_text())
    cfg = dict(line.split("=", 1) for line in (source / profile["case"] / "hbfsim.cfg").read_text().splitlines()
               if "=" in line)
    n = float(cfg["hbf-page-size"])
    wire = n + float(cfg["hbf-oob-bytes"])
    channels = int(cfg["hbf-channels"])
    dies = channels * int(cfg["hbf-dies-per-channel"])
    gcc = float(cfg["hbf-ecc-decode-raw-bw"])
    grade = int(profile["grade"])
    hbio = {1: 384, 2: 1536, 3: 3072}[grade]
    # HBFSim's documented default command/address wire length is 8 bytes.
    tsv = float(cfg["hbf-tsv-bw"]) * n / (wire + 8)
    array = dies * int(cfg["hbf-planes-per-die"]) * n / float(cfg["hbf-read-ns"])
    ceilings = {"NAND 通道": int(profile["rate_gb_s_stack"]), "阵列": array, "UCIe": hbio,
                "TSV": tsv, "ECC": dies * gcc * n / wire}
    name = min(ceilings, key=ceilings.get)
    return dict(profile=profile["profile"], measured_gb_s_stack=measured, predicted_limiter=name,
                ecc_raw_per_die=gcc, ecc_payload_per_stack=ceilings["ECC"], tsv_payload_per_stack=tsv,
                ucie_per_stack=hbio, nand_payload_per_stack=ceilings["NAND 通道"],
                array_payload_per_stack=array, case=x["case"])


def fair_window(source):
    receipt = source / "pilot-128k-1024-b9-bf16-recent250" / "experiment.json"
    x = json.loads(receipt.read_text())
    assert 28.8 < x["all_hbm8_ms"] < 28.95 and x["batch"] == 9
    tps = 9000 / x["all_hbm8_ms"]
    old = [r for r in rows(HERE.parent / "priority/P2/boundaries.csv") if r["keep"] == "0.25"]
    result = []
    for r in old:
        result.append(dict(mode=r["mode"], batch=int(r["batch"]), tpot_ms=float(r["pilot_tpot_ms"]),
                           node_tok_s=float(r["node_token_s"]), hbf_read_ms=float(r["hbf_read_ms"]),
                           hbf_wait_pct=float(r["hbf_wait_pct"]), occupied_pct=float(r["hbf_resident_pct"]),
                           prefetch_hbm_fits=r["prefetch_hbm_fits"], baseline_batch=9,
                           baseline_ms=x["all_hbm8_ms"], baseline_tok_s=tps,
                           vs_b200_pct=100*(float(r["node_token_s"])/tps - 1)))
    return result


def device_report(stage, source, dest):
    data = typed_boundaries(source / "boundaries.csv")
    body = ["405B TP8，每卡 4 HBM + 4 HBF，36 层权重在 HBF。节点吞吐等于 batch 除以含 TP8 通信的 TPOT。"
            "容量按完整 KV 加 HBF 权重，原版 B200 用 8 HBM。", render_boundaries([r for r in data if r.get("batch") or r.get("status")]),
            mlink(stage, "boundaries.csv", "边界、下一整数与容量")]
    if stage in ("2", "3"):
        chosen = {}
        for r in data:
            if r.get("actual_hbf_gb_s_stack"):
                name = r["profile"]
                if name not in chosen or r["actual_hbf_gb_s_stack"] > chosen[name]["actual_hbf_gb_s_stack"]:
                    chosen[name] = r
        limits = [device_bottleneck(r, r["actual_hbf_gb_s_stack"], source) for r in chosen.values()]
        write_csv(dest / "device-ceilings.csv", limits)
        body += [table(("配置", "边界实测 (GB/s/栈)", "配置先到顶", "UCIe / TSV / ECC 有效上限 (GB/s/栈)"),
                       ((r["profile"], fmt(r["measured_gb_s_stack"]), r["predicted_limiter"],
                         " / ".join(fmt(r[k], 0) for k in ("ucie_per_stack", "tsv_payload_per_stack", "ecc_payload_per_stack")))
                        for r in limits)),
                 "TOP 限制按解析的配置上限与实测读带宽判定。TSV 有效上限扣除每页 OOB 和命令地址开销。"
                 "固定 101.25 GB/s/die 的 ECC 才对应约 1.62 TB/s 原始带宽，"
                 "现有配置生成器会随通道原始带宽抬升 ECC。"]
        if stage == "3":
            for r in limits:
                if "Grade 3" in r["profile"]:
                    body += [f"Grade 3 的本次配置将 ECC 设为 {r['ecc_raw_per_die']:.2f} GB/s/die，"
                             f"有效 ECC 上限约 {r['ecc_payload_per_stack']:.0f} GB/s/栈，"
                             f"因此先到顶的是 {r['predicted_limiter']}。"]
            groups = {}
            for r in data:
                if r.get("node_tok_s"):
                    groups.setdefault(r["profile"], []).append(f'{r["mode"]} {r["vs_b200_pct"]:+.1f}%')
            body += ["相对原版 B200 的吞吐变化为 " + "。".join(f"{key} " + " / ".join(val) for key, val in groups.items()) + "。"]
        if stage == "2":
            second = rows(source / "same-bandwidth.csv")
            second = [{k: float(v) if k in ("hbf_read_ms", "actual_hbf_gb_s_stack", *MODES) and v else v
                       for k, v in r.items()} for r in second]
            body += ["512 GB/s 的两种限速方法都用 B16。随机选页在设备侧采用逐请求均匀抽取的 K/V 配对页。",
                     render_comparison(second), mlink(stage, "same-bandwidth.csv", "B16 同档对照")]
    if stage == "4":
        checks = [r for r in data if r.get("full_tpot_ms", "")]
        matched = []
        for row in checks:
            pilot = json.loads((source / row["case"] / "experiment.json").read_text())
            full = json.loads((source / row["full_case"] / "experiment.json").read_text())
            assert pilot["system"]["selection"] == full["system"]["selection"] == "dynamic"
            assert pilot["attended_tokens_mean_per_request"] == full["attended_tokens_mean_per_request"]
            assert "prefetch1-staged" not in pilot["tpot_band_ms"] and "prefetch1-staged" not in full["tpot_band_ms"]
            for layer in (0, 35, 36, 125):
                def pair(receipt):
                    return next(r for r in rows(source / receipt["case"] / "layers.csv") if int(r["layer"]) == layer)
                p, f = pair(pilot), pair(full)
                assert int(p["read_pages"]) == int(f["read_pages"])
                assert abs(float(p["hbfsim_ns"]) - float(f["hbfsim_ns"])) < .01
            matched.append(dict(profile=row["profile"], mode=row["mode"], batch=row["batch"],
                                pilot_tpot_ms=row["pilot_tpot_ms"], full_tpot_ms=row["full_tpot_ms"],
                                pilot_error_pct=row["pilot_error_pct"], full_meets_100_ms=row["full_meets_100_ms"]))
        write_csv(dest / "pilot-vs-full.csv", matched)
        fair = fair_window(source)
        write_csv(dest / "fixed-window-fair.csv", fair)
        body += ["每个请求按 query 独立抽取 token 页，同一 token 页的 K 与 V 一起读。四层 pilot 与全层共用逐层种子。"
                 "25% 和 5% 两档的公平 HBM 基线用同一行访问记录，容量仍按全量 KV。"
                 "本实验模拟读路径，稀疏得分与选页算法在计时范围之外。",
                 table(("配置", "口径", "B", "pilot (ms)", "全层 (ms)", "pilot 相对差", "全层达标"),
                       ((r["profile"], r["mode"], r["batch"], fmt(r["pilot_tpot_ms"], 4), fmt(r["full_tpot_ms"], 4),
                         f'{r["pilot_error_pct"]:+.4f}%', r["full_meets_100_ms"]) for r in matched)),
                 "固定近期 25% 的全 HBM 基线同读近期窗口和 sink，B9 为 "
                 f"{fair[0]['baseline_ms']:.2f} ms、{fair[0]['baseline_tok_s']:.1f} token/s。",
                 table(("固定窗口径", "B", "TPOT (ms)", "吞吐 (token/s)", "相对公平 HBM"),
                       ((r["mode"], r["batch"], fmt(r["tpot_ms"]), fmt(r["node_tok_s"], 1), f'{r["vs_b200_pct"]:+.1f}%')
                        for r in fair)),
                 "固定窗口可预取时，测得 " + f"{fair[1]['node_tok_s']:.1f} token/s"
                 "。动态 25% 只能用两种串行口径，其边界吞吐与同读量 HBM 的差值见首表。",
                 mlink(stage, "pilot-vs-full.csv", "逐边界全层核对")]
    if stage == "5a":
        body += ["每个 decode 步的 TP8 通信与 LM head 占比由计时器直接给出。"
                 "线性层算力下界用矩阵 FLOP 除以有效 GPU FLOP/s，线性层模型耗时还含 HBM 权重访问。"
                 "重叠口径中的这些比例不可相加。",
                 table(("配置", "口径", "TP8 通信 (%)", "LM head (%)", "矩阵计算下界 (%)", "线性层模型 (%)"),
                       ((r["profile"], r["mode"], fmt(r["tp8_pct"], 1), fmt(r["lm_head_pct"], 1),
                         fmt(r["linear_compute_floor_pct"], 1), fmt(r["linear_model_pct"], 1))
                        for r in data if r["batch"])),
                 "按同一档位和口径，将相对 B200 的吞吐差与 P1 128K 对照即可量化短上下文的变化。"
                 "16K 和 32K 的全 HBM 容量上限均按全量 KV 和每卡 180 GB 减权重计算。"]
    return "\n\n".join(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage")
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    dest = HERE / args.stage
    dest.mkdir(exist_ok=True)
    archive(args.source, dest)
    if args.stage in ("2", "3", "4", "5a"):
        body = device_report(args.stage, args.source, dest)
    else:
        raise ValueError(args.stage)
    (args.source / "body.md").write_text(body + "\n")


if __name__ == "__main__":
    main()
