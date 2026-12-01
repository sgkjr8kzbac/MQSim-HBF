"""Replay each prior Fig. 3 point and measure the three SLO crossings."""
import argparse
import csv
import json

from experiment import CONTEXT, WORK, run
from hbf.device.config import load

ANCHORS = {384: (2, 3), 512: (3, 4), 768: (5, 6), 1024: (6, 7)}


def profile_tag(context, topology, speed_grade, read_ns, **unused):
    if context == CONTEXT and topology == "ocp-16x64" and speed_grade == 2 and read_ns is None:
        return ""
    tr = load(topology).read_ns if read_ns is None else read_ns
    return f"-{context // 1024}k-{topology}-g{speed_grade}-tr{tr:g}"


def measure(rate, batch, keep=1.0, **options):
    label = f"recent{round(keep * 1000):04}" if keep != 1 else "dense"
    output = WORK / f"{label}-{rate}-b{batch}{profile_tag(**options)}" / "experiment.json"
    if not output.exists():
        run(rate, batch, label=label, keep=keep, **options)
    return json.loads(output.read_text())


def main(rate, **options):
    tag = profile_tag(**options)
    if not tag:
        for batch in ANCHORS[rate]:
            measure(rate, batch, **options)
    if rate == 1024 and not tag:
        for keep in (.95, .75):
            measure(rate, 7, keep, **options)

    pilot_path = WORK / f"pilot-{rate}-b4{tag}" / "experiment.json"
    if not pilot_path.exists():
        run(rate, 4, sample=True, **options)
    indices = json.loads(pilot_path.read_text())["predictions"]
    summary = []
    for mode in indices[0]["tpot_band_ms"]:
        guess = max((x["batch"] for x in indices if x["hbm_fit_by_mode"][mode]["hbf_fits_hbm"]
                     and x["tpot_band_ms"][mode] <= 100), default=1)

        def fits(b):
            x = measure(rate, b, **options)
            return x["hbm_fit_by_mode"][mode]["hbf_fits_hbm"] and x["tpot_band_ms"][mode] <= 100

        while guess and not fits(guess):
            guess -= 1
        while fits(guess + 1):
            guess += 1
        nxt = measure(rate, guess + 1, **options)
        row = {"rate": rate, "mode": mode, "batch": guess, "next_ms": nxt["tpot_band_ms"][mode],
               "next_fits_hbm": nxt["hbm_fit_by_mode"][mode]["hbf_fits_hbm"]}
        if guess:
            point = measure(rate, guess, **options)
            row.update(ms=point["tpot_band_ms"][mode],
                       free_hbf_gib=(point["hbf_usable_pages"] - point["hbf_high_page"])
                       * point["device"]["page_bytes"] / 2**30)
        summary.append(row)
    with (WORK / f"boundary-{rate}{tag}.csv").open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(key for row in summary for key in row)),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rate", type=int)
    parser.add_argument("--context", type=int, default=CONTEXT)
    parser.add_argument("--topology", default="ocp-16x64")
    parser.add_argument("--speed-grade", type=int, default=2)
    parser.add_argument("--read-ns", type=float)
    parser.add_argument("--planes", type=int)
    main(**vars(parser.parse_args()))
