"""Small deterministic checks for the experiment drivers without remote dependencies."""
from dataclasses import replace
import json

import pytest

from hbf.ext.system.clock import Clock
from hbf.ext.system.gpu import load_gpu
from hbf.frontend.trace.requests import RequestRecord, per_stack, workload_from_requests
from hbf.lifetime.geometry import Device, geometry_for
from hbf.lifetime.sim import SimOptions
from hbf.models import load_model
from scripts import r13_5_serveloop_crosscheck as cross
from scripts import sched_compare as sched
from scripts.knee_summary import format_markdown, summarize_knee
from scripts.mooncake_to_serveloop import select_mooncake_slice
from scripts.r7_mooncake_eval import without_prefix


def test_all_hbm_reference_matches_physical_stacks():
    model = load_model("llama-3.1-8b")
    geo, _ = geometry_for(model, "bf16")
    times = []
    for n in (8, 6, 4):
        result = cross.run_our_clock(
            model, geo, batch=4, ctx=4096, attach="cascade" if n == 8 else "replace",
            hbm_stacks=n, hbf_stacks=8 if n == 8 else 8-n, all_hbm=True,
        )
        assert result["hbm_bw_util_pct"] == pytest.approx(100.0)
        times.append(result["step_ms"])
    assert times == pytest.approx([times[0], times[0] * 8/6, times[0] * 2])
    large = cross.run_our_clock(model, geo, batch=32, ctx=131072, attach="replace",
                                hbm_stacks=4, hbf_stacks=4, all_hbm=True)
    assert not large["hbm_fits_hbm4"]


def test_crosscheck_rejects_missing_duplicate_or_rounded_failure():
    rows = [dict(suite="s", model="m", hbm_stacks=8, hbf_stacks=4, shared_link_gb_s="",
                 batch=b, context=1, hbm_fits=True) for b in range(1, 15)]
    assert cross.checks_pass(rows, [15] * 14)
    for err in [15.0001, -15.0001, float("nan")]:
        assert not cross.checks_pass(rows, [0] * 13 + [err])
    assert not cross.checks_pass(rows[:-1], [0] * 13)
    assert not cross.checks_pass(rows[:-1] + rows[:1], [0] * 14)
    assert not cross.checks_pass(rows[:-1] + [dict(rows[-1], hbm_fits=False)], [0] * 14)


def test_prefix_control_preserves_shard_and_lengths():
    records = [RequestRecord(i, 512+i, 5, prefix_id=i % 3, prefix_tokens=512,
                             session_id=i, prefix_hashes=(i % 3,)) for i in range(12)]
    shard = per_stack(workload_from_requests(records, retain_s=300), 4)
    control = without_prefix(shard)
    assert len(shard.script) == len(control.script) == 4
    assert control.script_loop_s == shard.script_loop_s
    assert control.retain_s == control.prefix_groups == 0
    for on, off in zip(shard.script, control.script):
        assert on["input"] + on["prefix_tokens"] == off["input"]
        for field in ("arrival", "output", "session_id", "retain_s"):
            assert on[field] == off[field]
        assert "prefix" not in off and "prefix_hashes" not in off


def test_unsorted_slice_and_ties_keep_original_indices_and_hashes(tmp_path):
    trace = tmp_path / "trace.jsonl"
    trace.write_text("".join(json.dumps(dict(timestamp=t, input_length=n, output_length=o,
                                             hash_ids=[41, 42])) + "\n"
                             for t, n, o in ((1000, 640, 8), (0, 1280, 3), (0, 1024, 4))))
    raw, records, _ = select_mooncake_slice(trace, stacks=1)
    assert [r["orig_index"] for r in raw] == [1, 2, 0]
    assert [r["input_length"] for r in raw] == [r.prompt_tokens for r in records]
    assert records[0].prefix_hashes == (41, 42)
    raw2, records2 = sched.scale_slice_arrivals(raw, records, 2)
    assert records2 == [replace(r, arrival_s=r.arrival_s/2) for r in records]
    assert raw2[-1]["arrival_s"] == 0.5


def test_partial_rate_bin_uses_observed_duration():
    stats = sched._write_rate_stats_intervals
    assert stats([(0, 1.5, 1.5e9)], 1.5, 1) == pytest.approx((1, 1, 1))
    assert stats([(0, 2, 2e9)], 1.5, 1) == pytest.approx((1, 1, 1))
    assert stats([(1.5, 1.5, 1.5e9)], 1.5, 1) == pytest.approx((1, 3, 3))


def test_schedule_cache_is_bound_to_slice_and_binary(tmp_path, monkeypatch):
    monkeypatch.setattr(sched, "CACHE_DIR", tmp_path / "cache")
    binary = tmp_path / "sim"
    binary.write_bytes(b"one")
    path = sched._cache_path("case", tmp_path, [1], binary)
    sched._save_cache(path, {"completed": 1})
    assert json.loads(path.read_text()) == {"completed": 1}
    assert sched._cache_path("case", tmp_path, [2], binary) != path
    binary.write_bytes(b"two")
    assert sched._cache_path("case", tmp_path, [1], binary) != path


def test_fifo_observer_uses_actual_commit_and_first_decode():
    model = load_model("llama-3.1-8b")
    geo, _ = geometry_for(model, "bf16")
    gpu = load_gpu("b200")
    clock = Clock(model, gpu, geo, kv_format="bf16")
    records = [RequestRecord(0, 512, 3, prefix_id=0, prefix_tokens=512),
               RequestRecord(0, 1024, 3, prefix_id=0, prefix_tokens=512)]
    workload = workload_from_requests(records, loop=False, retain_s=1)
    dev = Device(capacity_gib=64)
    options = SimOptions(hours=1/3600, warmup_h=0, prefill="colocated", prefill_rate=5120, m5="off")
    sim = sched.ObservedSimulator(geo, clock, workload, dev, options, model=model, gpu=gpu,
                                  record_events=True)
    result = sim.run()
    assert result["completed"] == 2
    assert sim.obs_prefill_toks == [512, 512]
    assert sim.obs_prefix_hit_tokens == 512
    assert [x[0] for x in sim.obs_write_events[:2]] == pytest.approx([0, 0.1])
    assert [x[1] for x in sim.obs_write_events[:2]] == pytest.approx([0.1, 0.2])
    times = list(sim.request_times.values())
    assert all(t["first_token_s"] > t["prefill_ready_s"] for t in times)
    assert sim.obs_req_tpot_ms == pytest.approx([(t["completion_s"] - t["first_token_s"]) * 500 for t in times])
    replay = sched.HbfWearReplayer(geo, clock, cap_gib=64, x_threshold=options.x, low_wm=sim.low_wm,
                                   model=model, gpu=gpu)
    stats = replay.replay(sim.exported_events)
    assert stats["kv_host_gb"] == pytest.approx(result["kv_write_gb_s"])


def test_knee_reports_incomplete_coverage_without_meeting_point(tmp_path):
    (tmp_path / "summary.csv").write_text(
        "index,run,batch,seed,status,tpot_hbf_est_ns\n1,r1,1,1,ok,120000000\n2,r2,2,1,error,\n")
    cols, rows = summarize_knee(tmp_path, 100)
    assert rows[0]["knee_status"] == "none_meet"
    assert rows[0]["coverage_complete"] is False
    assert "incomplete" in format_markdown(cols, rows)


def test_dsa_capacity_uses_full_hbf_by_default():
    from scripts.dsa_capacity import capacity_rows, expected_pages

    assert expected_pages(7, 7, 3) == 3
    assert expected_pages(7, 1, 3) == pytest.approx(1)
    rows = {(r["format"], r["index_tier"], r["batch"]): r for r in capacity_rows()}
    for fmt, limit in (("mla", 183), ("mla_fp8", 337)):
        last = rows[fmt, "hbf", limit]
        assert last["hbf_usable_gib"] == last["hbf_nominal_gib"] == 2048
        assert last["capacity_feasible"] and last["hbf_layout_span_gib"] <= last["hbf_usable_gib"]
        overflow = rows[fmt, "hbf", limit + 1]
        assert not overflow["capacity_feasible"] and overflow["hbf_layout_span_gib"] is None
        assert rows[fmt, "hbm", 60]["capacity_feasible"]
        assert not rows[fmt, "hbm", 61]["hbm_fits"]
        assert rows[fmt, "hbm", 32]["index_hbf_mib_per_layer"] == 0
        assert rows[fmt, "hbf", 32]["index_hbf_mib_per_layer"] == pytest.approx(528.625)


def test_dsa_capacity_with_explicit_overprovisioning(monkeypatch):
    from functools import partial
    from scripts import dsa_capacity

    monkeypatch.setattr(dsa_capacity, "load", partial(dsa_capacity.load, op_ratio=0.07))
    rows = {r["batch"]: r for r in dsa_capacity.capacity_rows()
            if r["format"] == "mla" and r["index_tier"] == "hbf"}
    assert rows[170]["capacity_feasible"] and not rows[171]["capacity_feasible"]
    assert rows[183]["hbf_usable_gib"] < rows[183]["hbf_page_gib"] <= rows[183]["hbf_nominal_gib"]
