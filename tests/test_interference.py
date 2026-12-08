"""Write/erase interference (hbf/lifetime/interference.py, M5): hand-computed values of design-B section 7."""
import csv
import json
import math

import numpy as np
import pytest

from hbf.lifetime.interference import (
    hbf_gaps, interference, main, pack, prefill_step_pages, residual_max, retime, unit_ops,
)
from hbf.ext.system import timeline

T_PROG, T_BERS = 100_000, 1_000_000
G = 7_864.32 + 60_293.12  # pre + post of Llama-3.1-8B at B = 8 on B200 (design-B section 5.4)
ROW = 1024  # pages of one row-striped write wave


def load(programs=0.0, erases=0.0, **extra):
    return {"programs": programs, "erases": erases, "gap_ns": G, "layers": 32} | extra


def test_17_fifo_one_wave():
    result = interference(load(ROW), "fifo", T_PROG, T_BERS)
    assert result["extra_step_ns"] == pytest.approx(100_000)
    assert result["extra_layer_ns"] == pytest.approx([100_000 / 32] * 32)
    assert result["program_ops"] == 1


def test_18_gaps_one_operation_per_layer():
    result = interference(load(32 * ROW), "gaps", T_PROG, T_BERS)
    assert result["extra_layer_ns"] == pytest.approx([31_842.56] * 32)
    # Design-B section 5.4: decode flushes alone (256 pages per step = 0.25 waves).
    assert interference(load(256), "gaps", T_PROG, T_BERS)["extra_step_ns"] == pytest.approx(0.25 * 31_842.56)
    assert interference(load(256), "fifo", T_PROG, T_BERS)["extra_step_ns"] == pytest.approx(25_000)
    # Refresh at X = 1e5: 21.5 waves per step.
    assert interference(load(21.5 * ROW), "gaps", T_PROG, T_BERS)["extra_step_ns"] == pytest.approx(
        21.5 * 31_842.56)
    assert interference(load(21.5 * ROW), "fifo", T_PROG, T_BERS)["extra_step_ns"] == pytest.approx(2_150_000)


def test_19_suspend():
    idle = 32 * G
    assert idle == pytest.approx(2_181_038.08)
    under = interference(load(21.5 * ROW), "suspend", T_PROG, T_BERS, suspend_ns=5_000)
    assert under["extra_step_ns"] == pytest.approx(160_000)
    assert under["overflow_ns"] == 0
    over = interference(load(30 * ROW), "suspend", T_PROG, T_BERS, suspend_ns=5_000)
    assert over["extra_step_ns"] == pytest.approx(160_000 + 3_000_000 - idle)
    assert over["extra_step_ns"] - 160_000 == pytest.approx(818_962, abs=1)
    with pytest.raises(ValueError, match="suspend"):
        interference(load(ROW), "suspend", T_PROG, T_BERS)


def test_20_random_and_correlated():
    # D = 64 dies, u = 0.01, T = 100 us; the design rounded the result to 26.2055 us.
    expected = 100 - 100 / (0.01 * 65) * (1 - 0.99 ** 65)
    assert residual_max(0.01, 100, 64) == pytest.approx(expected) == pytest.approx(26.2062, abs=1e-3)
    step = 1e8  # 100 ms step: one program wave per step keeps each die busy u = 0.001 of the time
    result = interference(load(ROW, step_ns=step / 10), "random", T_PROG, T_BERS)
    assert result["extra_layer_ns"][0] == pytest.approx(residual_max(0.01, T_PROG, 64))
    correlated = interference(load(ROW, step_ns=step / 10), "correlated", T_PROG, T_BERS)
    assert correlated["extra_layer_ns"][0] == pytest.approx(0.01 * T_PROG / 2) == pytest.approx(500)
    with pytest.raises(ValueError, match="step_ns"):
        interference(load(ROW), "random", T_PROG, T_BERS)


def test_wave_width_and_blocking_unit():
    # Waves of 64 or 16 banks (channel or die partitions) load each die like a full row ...
    assert unit_ops(ROW, 1024, 64, 16) == unit_ops(ROW, 64, 64, 16) == unit_ops(ROW, 16, 64, 16) == 1
    # ... but single-bank waves (per-bank replay) block a whole die for one bank's page.
    assert unit_ops(ROW, 1, 64, 16) == 16
    assert unit_ops(ROW, 1, 1024, 1) == 1  # bank-level blocking (optimistic ablation)
    die = interference(load(64, wave_banks=1), "fifo", T_PROG, T_BERS)
    bank = interference(load(64, wave_banks=1), "fifo", T_PROG, T_BERS, block_unit="bank")
    assert die["extra_step_ns"] == pytest.approx(16 * bank["extra_step_ns"]) == pytest.approx(T_PROG)


def test_erases_and_spikes():
    # One superblock erase (1,024 blocks) every 10 steps: 0.1 erase waves per step.
    result = interference(load(erases=102.4), "gaps", T_PROG, T_BERS)
    assert result["extra_step_ns"] == pytest.approx(0.1 * (T_BERS - G))
    assert result["max_step_extra_ns"] == pytest.approx(T_BERS - G)
    # An unspread superblock refresh (256 rows) in one step under gaps: 256 waves into 32 gaps.
    spike = interference(load(256, burst_programs=256 * ROW), "gaps", T_PROG, T_BERS)
    assert spike["max_step_extra_ns"] == pytest.approx(32 * (T_PROG - G) + (257 - 32) * T_PROG)
    # Fifo erases cost tBERS each.
    assert interference(load(erases=ROW), "fifo", T_PROG, T_BERS)["extra_step_ns"] == pytest.approx(T_BERS)


def test_pack_uses_large_gaps_first():
    gaps = [250, 50, 150]
    extra, left = pack(gaps, 2, 100)  # two free slots in the 250 gap
    assert list(extra) == [0, 0, 0] and list(left) == [50, 50, 150]
    extra, left = pack(gaps, 4, 100)  # 3 free (2 + 0 + 1); the 4th overflows the cheapest gap (cost 50)
    assert sum(extra) == pytest.approx(50)
    extra, _ = pack(gaps, 7, 100)  # 3 free, 3 overflow (50 + 50 + 50), 1 more at 100
    assert sum(extra) == pytest.approx(250)


@pytest.mark.parametrize("overlap,staged", [("serial", False), ("serial", True), ("prefetch:1", True),
                                            ("ideal", False)])
def test_gaps_sum_to_idle_time(overlap, staged):
    h, pre, attn, post = [300, 100, 200], [20, 20, 20], [50, 400, 10], [30, 30, 30]
    total, _, _ = timeline(h, pre, attn, post, overlap, staged)
    gaps = hbf_gaps(h, pre, attn, post, overlap, staged, tail_ns=77)
    assert len(gaps) == 3 and min(gaps) >= 0
    assert sum(gaps) == pytest.approx(total + 77 - sum(h))


def write_run(directory, h=200_000.0, pre=7_864.32, post=60_293.12, layers=32, lm_head=164_000.0):
    directory.mkdir()
    (directory / "meta.json").write_text(json.dumps({"system": {"overlap": "serial", "kv_consume": "stream"}}))
    rows = [{"step": 0, "layer": l, "hbf_est_ns": h, "hbf_bound_ns": h, "pre_ns": pre, "attn_ns": 1_000.0,
             "attn_staged_ns": 2_000.0, "post_ns": post} for l in range(layers)]
    with (directory / "system_layers.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tpot = layers * (pre + h + post) + lm_head
    with (directory / "system_steps.csv").open("w", newline="") as stream:
        stream.write(f"step,tpot_hbf_est_ns,tpot_hbf_bound_ns\n0,{tpot},{tpot}\n")
    return tpot


def test_retime_fixed_point(tmp_path):
    tpot = write_run(tmp_path / "run")
    # Step-driven: 0.25 waves per step under fifo.
    row = retime(tmp_path / "run", mode="fifo", programs_per_step=256)[0]
    assert row["tpot_m5_ns"] == pytest.approx(tpot + 25_000)
    # Time-driven: 1 GB/s of programs; under fifo TPOT' = TPOT + (B/s x TPOT' / 4096 / 1024) x tPROG.
    rate = 1e9 / 4096 / 1024 * T_PROG / 1e9  # extra ns per ns of TPOT'
    row = retime(tmp_path / "run", mode="fifo", write_gb_s=1.0)[0]
    assert row["tpot_m5_ns"] == pytest.approx(tpot / (1 - rate), rel=1e-5)
    # A load beyond what the device can absorb has no fixed point.
    assert math.isinf(retime(tmp_path / "run", mode="fifo", write_gb_s=50.0)[0]["tpot_m5_ns"])


@pytest.mark.parametrize("overlap", ["serial", "prefetch:1"])
def test_nonpreemptive_program_cannot_join_two_idle_windows(tmp_path, overlap):
    from hbf.ext.system.evaluate import SystemOptions, _finish_idle_windows, _scheduled_layers
    from hbf.util import write_table

    options = SystemOptions(overlap=overlap, kv_consume="staged")
    total, _, _, windows = _scheduled_layers([1, 1, 0], [6, 0, 0], [0, 0, 6], [0, 0, 0], options)
    windows = _finish_idle_windows(windows, 0, 0)
    assert windows == [(0, 6), (1, 6)]
    assert total == 14
    extra = interference({"gaps_ns": [6, 6], "gap_layers": [0, 0], "programs": ROW}, "gaps", 10, 100)
    assert extra["extra_step_ns"] == 4
    assert extra["extra_layer_ns"] == [4]

    (tmp_path / "meta.json").write_text("{}")
    write_table(tmp_path / "system_layers.csv", [{"step": 0, "layer": 0, "hbf_gap_est_ns": 12}])
    write_table(tmp_path / "system_steps.csv", [{
        "step": 0, "tpot_hbf_est_ns": total, "hbf_idle_windows_est": json.dumps(windows),
    }])
    timed, = retime(tmp_path, programs_per_step=ROW, t_prog=10, t_bers=100)
    assert (timed["idle_ns"], timed["extra_step_ns"], timed["tpot_m5_ns"]) == (12, 4, 18)


def test_cli_writes_steps(tmp_path):
    write_run(tmp_path / "run")
    rows = main([str(tmp_path / "run"), "--write-gb-s", "0.5", "--erases-per-s", "100", "--mode", "suspend",
                 "--suspend-ns", "5000", "--output", str(tmp_path / "out")])
    assert (tmp_path / "out" / "interference_steps.csv").is_file()
    assert "写入与擦除" in (tmp_path / "out" / "interference_report.md").read_text()
    assert rows[0]["tpot_m5_ns"] > rows[0]["tpot_ns"]


def test_suspend_zero_gap_scales_with_fractional_ops():
    # M4: with mean_gap == 0 and ops < 1, suspended layers scale by ops (continuous with gap -> 0+).
    zero = interference(load(0.1 * ROW, gap_ns=0.0), "suspend", T_PROG, T_BERS, suspend_ns=5_000)
    tiny = interference(load(0.1 * ROW, gap_ns=1e-6), "suspend", T_PROG, T_BERS, suspend_ns=5_000)
    assert zero["extra_step_ns"] == pytest.approx(0.1 * 32 * 5_000 + 0.1 * T_PROG)
    assert zero["extra_step_ns"] == pytest.approx(tiny["extra_step_ns"], rel=1e-6)


def test_retime_high_duty_convergence_and_inf_max_step(tmp_path):
    # M4: high-duty finite fixed point (rate = 0.95 -> TPOT' = 20 x TPOT) converges; non-converged
    # load reports inf for max_step_extra_ns as well as tpot_m5_ns and extra_step_ns.
    tpot = write_run(tmp_path / "run")
    write_gb_s = 0.95 / (1e9 / 4096 / 1024 * T_PROG / 1e9)
    high = retime(tmp_path / "run", mode="fifo", write_gb_s=write_gb_s)[0]
    assert high["tpot_m5_ns"] == pytest.approx(tpot / 0.05, rel=1e-4)
    diverged = retime(tmp_path / "run", mode="fifo", write_gb_s=50.0)[0]
    assert math.isinf(diverged["tpot_m5_ns"]) and math.isinf(diverged["extra_step_ns"])
    assert math.isinf(diverged["max_step_extra_ns"])
    assert math.isinf(diverged["tpot_m5_die_ns"]) and math.isinf(diverged["tpot_m5_bank_ns"])


def test_both_blocking_units_and_geometry_inferred(tmp_path):
    """R10.2 & R10.3: interference() and retime() report both die and bank with max_step_extra_ns
    and infer dies/banks_per_die from parameters.json when present."""
    res = interference(load(64, wave_banks=1), "fifo", T_PROG, T_BERS)
    assert res["extra_step_die_ns"] == pytest.approx(T_PROG)
    assert res["extra_step_bank_ns"] == pytest.approx(T_PROG / 16)
    assert res["max_step_extra_die_ns"] >= res["extra_step_die_ns"]
    assert res["max_step_extra_bank_ns"] >= res["extra_step_bank_ns"]

    run_dir = tmp_path / "run_16x32"
    write_run(run_dir)
    (run_dir / "parameters.json").write_text(json.dumps({
        "channels": 16, "chips": 1, "dies": 1, "planes": 32, "page_bytes": 4096,
    }))
    rows = main([str(run_dir), "--programs-per-step", "32", "--wave-banks", "1", "--mode", "fifo",
                 "--output", str(tmp_path / "out")])
    row = rows[0]
    assert (row["dies"], row["banks_per_die"]) == (16, 32)
    assert row["extra_step_die_ns"] == pytest.approx(32 * row["extra_step_bank_ns"])
    assert row["max_step_extra_die_ns"] >= row["extra_step_die_ns"]
    assert row["max_step_extra_bank_ns"] >= row["extra_step_bank_ns"]
    report = (tmp_path / "out" / "interference_report.md").read_text()
    assert "TPOT′(die)" in report and "TPOT′(bank)" in report and "单步最大(die)" in report and "单步最大(bank)" in report


def test_arrival_process_clips_at_observation_boundaries():
    from hbf.lifetime.interference import interference_arrival_process

    events = [(-1, -1, 100 * ROW), (-0.5, 0.5, 2 * ROW), (1.5, 2.5, 2 * ROW), (2, 2, 100 * ROW)]
    result = interference_arrival_process(events, 2, 1, load(), "fifo", T_PROG, T_BERS,
                                         bg_programs_per_step=ROW)
    assert result["prefill_programs_total"] == pytest.approx(2 * ROW)
    assert result["mean_programs_per_step"] == pytest.approx(2 * ROW)
    assert result["extra_step_ns"] == result["average_extra_step_ns"] == 2 * T_PROG


@pytest.mark.parametrize(("time_type", "page_type"), [
    (float, int),
    (np.float64, np.float64),
    (float, np.float32),
    (np.float32, float),
])
def test_prefill_step_pages_matches_scalar_at_boundaries(time_type, page_type):
    duration, step = time_type(6), time_type(0.0011)
    events = [
        (time_type(-0.3), time_type(5.1), page_type(20127)),
        (time_type(0.08), time_type(0.09), page_type(71)),
        (time_type(0.017), time_type(6.3), page_type(7813)),
        (time_type(2.4), time_type(2.4), page_type(128)),
        (duration, duration, page_type(321)),
    ]
    # An explicit calendar cuts off the last part of the observation window and
    # the longest intervals cross the vectorized chunk boundary.
    steps = 4993
    expected = np.zeros(steps)
    for lo, hi, pages in events:
        if lo == hi:
            if 0 <= lo < duration:
                expected[min(steps - 1, math.floor(lo / step))] += pages
            continue
        start = max(0.0, lo)
        end = min(duration, hi)
        last = min(steps - 1, math.floor(math.nextafter(end / step, -math.inf)))
        for idx in range(math.floor(start / step), last + 1):
            a = max(start, idx * step)
            b = min(end, (idx + 1) * step)
            if b > a:
                expected[idx] += pages * ((b - a) / (hi - lo))
    assert prefill_step_pages(iter(events), duration, step, steps=steps).tobytes() == expected.tobytes()


def test_prefill_step_pages_accepts_large_integer_page_counts():
    pages = 2**82 + 127
    actual = prefill_step_pages([(0.0, 16.0, pages)], 16.0, 0.125)
    assert actual.tolist() == [pages * (0.125 / 16.0)] * 128


def test_arrival_duty_matches_two_state_interference():
    step = load(10 * ROW, prefill_programs=8 * ROW, prefill_duty=0.25, gap_ns=100_000)
    burst = interference(step, "gaps", T_PROG, T_BERS, write_model="arrival")
    active = interference(step | {"programs": 34 * ROW}, "gaps", T_PROG, T_BERS)
    idle = interference(step | {"programs": 2 * ROW}, "gaps", T_PROG, T_BERS)
    assert burst["extra_step_ns"] == pytest.approx(.25 * active["extra_step_ns"] + .75 * idle["extra_step_ns"])
    assert burst["max_step_extra_ns"] == active["max_step_extra_ns"]
    assert interference(step | {"prefill_duty": 1}, "gaps", T_PROG, T_BERS, write_model="arrival") == (
        interference(step, "gaps", T_PROG, T_BERS))


def test_legacy_gaps_merge_zero_read_layer_with_step_tail():
    from hbf.lifetime.interference import hbf_gaps

    gaps = hbf_gaps([100, 0], [0, 0], [0, 0], [60, 50], tail_ns=10)
    assert gaps == [120]
    assert interference({"gaps_ns": gaps, "programs": 1}, "gaps", 100, 0,
                        dies=1, banks_per_die=1)["extra_step_ns"] == 0


@pytest.mark.parametrize("mode", ["random", "correlated"])
def test_retime_rejects_unstable_write_queue(tmp_path, mode):
    write_run(tmp_path / "run")
    params = dict(mode=mode, dies=1, banks_per_die=1, wave_banks=1, page_bytes=4096, t_prog=1e6)
    over, = retime(tmp_path / "run", write_gb_s=10_000 * 4096 / 1e9, **params)
    assert over["converged"] is False
    assert math.isinf(over["tpot_m5_ns"])
    saturated, = retime(tmp_path / "run", write_gb_s=1_000 * 4096 / 1e9, **params)
    assert saturated["converged"] is False
    stable, = retime(tmp_path / "run", write_gb_s=100 * 4096 / 1e9, **params)
    assert stable["converged"] is True
    assert stable["tpot_m5_ns"] > stable["tpot_ns"]
