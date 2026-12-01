"""Measure overlapping window and threshold cases once on the seven sampled layers."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from device import MODES, Profile, device_rate, probe
from report import write_csv

LAYERS = (0, 17, 35, 36, 63, 92, 125)
PLAN = ((4096, 512), (8192, 1024), (16384, 2048), (32768, 4096), (8192, 256), (8192, 4096))


def measure(job):
    window, threshold = job
    x = probe(Profile("1024 GB/s", 1024), 8, inflight=window, threshold=threshold, layers=LAYERS)
    assert x["inflight_pages"] == window and x["refill_pages"] == threshold
    return dict(window_pages=window, window_pages_per_plane=window // 4096, threshold_pages=threshold,
                sample_layers=len(LAYERS), physical_read_gb_s_stack=device_rate(x),
                full_model_hbf_read_ms=x["result"]["hbf_read_est_ns"]/1e6, case=x["case"], **x["tpot_band_ms"],
                prefetch_hbm_fits=x["hbm_fit_by_mode"]["prefetch1-staged"]["hbf_fits_hbm"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        data = list(pool.map(measure, PLAN))
    write_csv(args.output / "windows.csv", data)
