"""Isolate host-link and TSV effects on the tR=2.048 µs control."""
import argparse
from pathlib import Path

from device import perf
from report import write_csv
from hbf.backends.hbfsim.convert import convert_trace, hbfsim_geometry
from hbf.backends.hbfsim.run import HbfSimSession, _RefillWindow, write_config

CONTEXT = 131072
LAYER = 36


def run(out, batch, rate, read_ns, grade3_only=False):
    cfg = perf.load("ocp-16x64", stacks=4, stack_interleave="page", aggregate_gb_s=rate,
                    batch_pages=8192, read_ns=read_ns)
    layout = perf.StripedContiguous(cfg, perf.Shape(perf.MODEL.layers, batch, perf.MODEL.head_dim, CONTEXT))
    accesses = [a for a in perf.generate(cfg, layout, "dense") if a.layer == LAYER]
    meta, stream = perf.iter_trace(cfg, layout, accesses, stream_reads=True)
    meta, stream = perf.attach_read_weights(cfg, meta, stream, perf.MODEL, weights=perf.OPTS.weights,
                                            weight_hbf_layers=perf.HBF_LAYERS)
    chunks = [c for c in stream if c.layer == LAYER]
    trace = perf.AddressTrace(meta, chunks)
    perf.validate(cfg, trace)
    data = []
    settings = ((3, 1644), (3, 4096)) if grade3_only else ((2, 1644), (2, 4096), (3, 1644), (3, 4096))
    for grade, tsv in settings:
        root = out / f"g{grade}-tsv{tsv}"
        geom = hbfsim_geometry(cfg, grade)
        converted = convert_trace(cfg, trace, geom=geom)
        conf = root / "hbfsim.cfg"
        write_config(cfg, conf, geom=geom, die_blocking=True, initial_free_blocks_erased=True,
                     overrides={"hbf-tsv-bw":tsv})
        with HbfSimSession(conf, root, binary=perf.BIN, enable_hbm=False, enable_hbf=True,
                           static_blocks_per_plane=converted.resident_blocks_per_plane) as session:
            controller = _RefillWindow(session, 8192, 1024)
            stats = controller.read_phase(converted.batches)
            final = session.close()
        n = sum(d["page_reads"] for _, d in stats)
        assert n == batch * 2 * 8192
        busy = final["device_workload_totals"]["hbf"]["resource_busy"]
        elapsed = sum(t for t, _ in stats)
        row = dict(grade=grade, tsv_raw_gb_s=tsv, pages=n, layer_us=elapsed/1e3,
                   read_gb_s_stack=n*cfg.page_bytes/cfg.stacks/elapsed,
                   tsv_busy_pct=100*busy["tsv_busy_ns"]/busy["tsv_resources"]/elapsed,
                   ucie_data_busy_pct=100*busy["hbio_data_utilization"],
                   ucie_command_busy_pct=100*busy["hbio_command_utilization"],
                   channel_data_busy_pct=100*busy["channel_data_busy_ns"]/busy["channel_data_resources"]/elapsed,
                   ecc_busy_pct=100*busy["ecc_issue_utilization"])
        data.append(row)
        print(row, flush=True)
    write_csv(out / "media-isolation.csv", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--batch", type=int, default=31)
    parser.add_argument("--rate", type=int, default=2048)
    parser.add_argument("--read-ns", type=int, default=2048)
    parser.add_argument("--grade3-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir()
    run(args.out, args.batch, args.rate, args.read_ns, args.grade3_only)
