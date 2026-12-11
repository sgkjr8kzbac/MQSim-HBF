from dataclasses import replace

import pytest

from hbf.frontend.kv.formats import parse_format
from hbf.frontend.kv.tensors import TensorSpec
from hbf.frontend.trace.requests import Workload, scripted
from hbf.lifetime.analytic import analytic
from hbf.lifetime.clock import ConstantClock, ReadTimeClock
from hbf.lifetime.geometry import Device, GIB, Geometry, geometry_for
from hbf.lifetime.sim import SimOptions, simulate
from hbf.models import ModelSpec
from hbf.registry import REGISTRY, ensure_loaded


PAGE = 4096
ONE_PAGE = Geometry(1, 1, (TensorSpec("K", 16, PAGE // 2),))


def device(banks=1, ppb=64, segments=64, **options):
    return Device(banks=banks, pages_per_block=ppb, capacity_gib=banks * ppb * segments * PAGE / GIB, **options)


def options(seconds, **kwargs):
    return SimOptions(**({"hours": seconds / 3600, "warmup_h": 0, "m5": "off", "retention_s": 0,
                         "stagger": False} | kwargs))


def replay(requests, seconds, *, geo=ONE_PAGE, clock=None, dev=None, max_batch=4, **kwargs):
    return simulate(geo, clock or ConstantClock(1e6), scripted(requests, max_batch=max_batch), dev or device(),
                    options(seconds, **kwargs))


@pytest.mark.parametrize("grouped", [False, True])
def test_hbm_tail_participates_in_attention(grouped):
    model = ModelSpec("test", 2, 256, 4, 2, 64, 512, 1024)
    geo, _ = geometry_for(model, "fp8", kv_spec="hybrid:pattern=GG" if grouped else None)
    base, tail = geo.demand([16]), geo.demand([16], [4])
    dense = geo.demand([20])
    for key in ("attended_tokens", "attended_elements", "dequant_ops"):
        assert tail[key] == dense[key] > base[key]
    assert tail["hbm_bytes"] == 4 * geo.hbf_token_bytes / geo.layers
    assert tail["hbf_elements"] == base["hbf_elements"]


@pytest.mark.parametrize("window_on", ("group", "tensor"))
def test_grouped_hbm_tail_stops_at_the_attention_window(window_on):
    from hbf.ext.kv_terms.kvspec import KVGroup, KVSpec

    model = ModelSpec("test", 1, 256, 4, 2, 64, 512, 1024)
    spec = "pyramid:first=16,last=16"
    if window_on == "tensor":
        tensors = tuple(replace(tensor, window=(0, 16)) for tensor in parse_format("fp8", 64).tensors)
        spec = KVSpec("windowed", {}, (KVGroup("kv", (0,), tensors=tensors),))
    geo, _ = geometry_for(model, "fp8", kv_spec=spec)

    assert geo.layer_demand([16], [4]) == geo.layer_demand([16])
    (prompt,) = geo.layer_demand([14])
    (tail,) = geo.layer_demand([14], [4])
    (at_limit,) = geo.layer_demand([16])
    for key in ("attended_tokens", "attended_elements", "dequant_ops"):
        assert tail[key] == at_limit[key] > prompt[key]
    assert tail["hbm_bytes"] == 2 * geo.hbf_token_bytes
    assert tail["burst_bytes"] == prompt["burst_bytes"]


def test_grouped_demand_averages_hbm_copy_writes_over_all_layers():
    model = ModelSpec("test", 2, 256, 4, 2, 64, 512, 1024)
    geo, _ = geometry_for(model, "bf16", kv_spec="cla:share=2,reuse=hbm")
    demand = geo.demand([16], [4])
    assert demand["hbm_reuse_write_bytes"] == 16 * 2 * 2 * 64 * 2 / 2


def test_half_open_window_counts_only_completed_steps_and_in_window_writes():
    sim = replay([dict(arrival=0, input=1, output=10), dict(arrival=1, input=4, output=1)], 1,
                 clock=ConstantClock(600e6), policy="hbm_decode")
    assert sim.t == 1
    assert sim.result["decode_steps"] == 1
    assert sim.result["tokens_per_s"] == 1
    assert sim.result["prefill_gb_s"] == PAGE / 1e9
    assert len(sim.request_times) == 1

    at_warmup = replay([dict(arrival=0, input=1, output=1), dict(arrival=.6, input=2, output=1)], 1.2,
                       clock=ConstantClock(600e6), warmup_h=.6 / 3600)
    assert at_warmup.warm["t"] == .6
    assert at_warmup.result["decode_steps"] == at_warmup.result["completed"] == 1
    assert at_warmup.result["tokens_per_s"] == pytest.approx(1 / .6)
    assert at_warmup.result["prefill_gb_s"] == pytest.approx(2 * PAGE / .6 / 1e9)
    assert at_warmup.result["decode_gb_s"] == pytest.approx(PAGE / .6 / 1e9)


def test_batch_changes_are_quantum_independent():
    class BatchClock:
        def step(self, contexts, *args):
            return ConstantClock(len(contexts) * 1e6).step(contexts)

    requests = [dict(arrival=0, input=1, output=3), dict(arrival=.001, input=1, output=2)]
    sims = [replay(requests, .01, clock=BatchClock(), quantum_s=q) for q in (1, .001)]
    for sim in sims:
        assert sim.result["decode_steps"] == 3
        assert sim.result["mean_tpot_ms"] == pytest.approx(5 / 3)
        assert sim.request_times[1]["first_token_s"] == pytest.approx(.003)


def test_context_crosses_a_read_round_within_quantum():
    dev = device(banks=4)
    clock = ReadTimeClock(ONE_PAGE, 1, banks=4, round_ns=1e6, layer_ns=0)
    sim = replay([dict(arrival=0, input=4, output=3)], .01, clock=clock, dev=dev)
    assert sim.result["mean_tpot_ms"] == pytest.approx(5 / 3)
    assert sim.request_times[0]["completion_s"] == pytest.approx(.005)


def test_timed_prefill_has_no_wear_before_transfer_and_transfers_partial_tail():
    geo = Geometry(1, 1, parse_format("fp8", 128).tensors)
    slow = replay([dict(arrival=0, input=320, output=1)], 2, geo=geo, retention_s=.5,
                  prefill_write_model="arrival", prefill_transfer_gb_s=8192 / 1e9)
    assert slow.programs.sum() == slow.block_erases == 0
    assert slow.result["refresh_events_ret"] == 0
    assert slow.request_times[0]["prefill_ready_s"] is None

    tail = replay([dict(arrival=0, input=31, output=1)], 2, geo=geo,
                  prefill_write_model="arrival", prefill_transfer_gb_s=7936 / 1e9)
    assert tail.request_times[0]["prefill_ready_s"] == pytest.approx(1)
    assert tail.request_times[0]["first_token_s"] == pytest.approx(1.001)


def test_timed_prefill_becomes_visible_at_commit_and_starts_retention_then():
    sim = replay([dict(arrival=0, input=1, output=1, retain_s=10)], 1.6, retention_s=.5,
                 policy="hbm_decode", prefill_write_model="arrival", prefill_transfer_gb_s=PAGE / 1e9,
                 refresh="replay")
    assert sim.request_times[0]["prefill_ready_s"] == pytest.approx(1)
    assert sim.result["refresh_events_ret"] == 1


@pytest.mark.parametrize("mode", ["average", "arrival"])
def test_colocated_prefill_and_decode_share_gpu(mode):
    requests = [dict(arrival=0, input=100, output=1000), dict(arrival=1.1, input=100, output=1000)]
    sim = replay(requests, 2.4, clock=ConstantClock(10e6), dev=device(16, 256),
                 prefill="colocated", prefill_rate=100, prefill_write_model=mode)
    assert sim.result["prefill_s"] == pytest.approx(2)
    assert sim.request_times[1]["prefill_ready_s"] == pytest.approx(2.1)
    assert sim.result["decode_steps"] == 39


def test_fifo_timestamps_and_latency_quantiles():
    sim = replay([dict(arrival=0, input=1, output=10)] * 2, .025, max_batch=1)
    req = sim.request_times[1]
    assert list(req.values()) == pytest.approx([1, 0, .010, .010, .011, .020])
    assert sim.result["queue_delay_p99_ms"] == pytest.approx(10)
    assert sim.result["ttft_p99_ms"] == pytest.approx(11)
    assert sim.result["tpot_p99_ms"] == pytest.approx(1)


def test_packed_reserves_row_padding():
    sim = replay([dict(arrival=0, input=1, output=1), dict(arrival=0, input=13, output=1)], .01,
                 dev=device(banks=4, ppb=2, segments=2), low_watermark=1)
    assert sim.result["completed"] == 2
    assert sim.request_times[1]["admission_s"] == pytest.approx(.001)


def test_dedicated_reuses_owner_room():
    sim = replay([dict(arrival=0, input=2, output=2)] * 2, .003, policy="dedicated",
                 dev=device(ppb=4, segments=2), low_watermark=1)
    assert sim.result["completed"] == 2
    assert sim.request_times[1]["admission_s"] == 0


def test_partial_row_refresh_uses_hottest_block():
    sim = replay([dict(arrival=0, input=1, output=30)], .0205, policy="hbm_decode", x=10,
                 dev=device(banks=16), rd_slack=0, refresh="replay")
    assert sim.result["refresh_events_rd"] == 2
    assert sim.reads.max() == 0


@pytest.mark.parametrize(("threshold", "duration", "reads", "refreshes"),
                         [(4, .0015, 0, 1), (1e6, .0035, 12, 0)])
def test_sliding_window_reads_pages_before_retiring_them(threshold, duration, reads, refreshes):
    geo = Geometry(1, 1, (TensorSpec("kv", 8, PAGE, window=(-4, None)),))
    requests = [dict(arrival=0, input=4, output=16)]
    for quantum in (.001, 1):
        sim = replay(requests, duration, geo=geo, x=threshold, quantum_s=quantum,
                     align="none", rd_slack=0, refresh="replay")
        assert sim.result["refresh_events_rd"] == refreshes
        assert sim.reads.max() == reads


@pytest.mark.parametrize("mode", ["average", "arrival"])
def test_partition_local_delay_is_actual_step_time(mode):
    dev = device(banks=1024, ppb=4, segments=128, partition="die")
    sim = replay([dict(arrival=0, input=16, output=1)], .003, dev=dev, policy="hbm_decode",
                 clock=ConstantClock(1e6, idle_share=0), m5="fifo", pre_open=True,
                 prefill_write_model=mode, prefill_transfer_gb_s=100, t_prog=100e3)
    assert sim.result["tpot_m5_ms"] == pytest.approx(1.1)
    assert sim.result["mean_scheduled_tpot_ms"] == pytest.approx(1.1)
    assert sim.result["tpot_p99_ms"] == pytest.approx(1.1)
    req = sim.request_times[0]
    assert req["first_token_s"] - req["prefill_ready_s"] == pytest.approx(.0011)


def test_programs_on_a_different_die_do_not_block_decode():
    dev = device(banks=32, ppb=16, segments=16, partition="die")
    sim = replay([dict(arrival=0, input=16, output=10), dict(arrival=.0011, input=16, output=1)],
                 .02, dev=dev, policy="hbm_decode", clock=ConstantClock(1e6, idle_share=0),
                 pre_open=True, prefill_write_model="arrival", prefill_transfer_gb_s=100, m5="fifo")
    assert sim.sl_part.tolist()[:2] == [0, 1]
    assert sim.request_times[0]["completion_s"] - sim.request_times[0]["prefill_ready_s"] == pytest.approx(.0101)
    assert sim.result["m5_affected_req_frac"] < 2 / sim.result["decode_steps"]


def test_strict_hbm_queues_while_observer_reports_actual_peak():
    ensure_loaded()
    evaluator = REGISTRY.get_evaluator("system", required=True)
    model = ModelSpec("test", 1, 256, 4, 2, 64, 512, 1024)
    geo = Geometry(1, 2, (TensorSpec("K", 16, 64), TensorSpec("V", 16, 64, tier="hbm")))
    clock = ConstantClock(1e6)
    clock.options = evaluator.SystemOptions(overlap="prefetch:1", strict_hbm_fit=True)
    capacity = model.weights_bytes + 35_000
    gpu = replace(evaluator.load_gpu("b200"), hbm_capacity=capacity)
    workload = scripted([dict(arrival=0, input=16, output=2)] * 2, max_batch=2)
    sim = simulate(geo, clock, workload, device(16), options(.01, observe_hbm=True), model=model, gpu=gpu)
    assert sim.result["completed"] == 2
    assert sim.result["hbm_admission_stalls"] >= 1
    assert sim.result["hbm_fits"] is True
    assert sim.result["hbm_over_capacity_decode_share"] == 0
    assert sim.request_times[1]["admission_s"] == pytest.approx(.002)


@pytest.mark.parametrize("with_decoder", (False, True))
def test_strict_hbm_reports_request_that_cannot_be_admitted(with_decoder):
    ensure_loaded()
    evaluator = REGISTRY.get_evaluator("system", required=True)
    model = ModelSpec("test", 1, 256, 4, 2, 64, 512, 1024)
    geo = Geometry(1, 2, (TensorSpec("K", 16, 64), TensorSpec("V", 16, 64, tier="hbm")))
    clock = ConstantClock(1e6)
    clock.options = evaluator.SystemOptions(strict_hbm_fit=True)
    capacity = 45_000 if with_decoder else 2_000
    gpu = replace(evaluator.load_gpu("b200"), hbm_capacity=model.weights_bytes + capacity)
    requests = ([dict(arrival=0, input=16, output=32), dict(arrival=.001, input=512, output=2)]
                if with_decoder else [dict(arrival=0, input=16, output=2)])
    workload = scripted(requests, max_batch=2)
    result = simulate(geo, clock, workload, device(16), options(.01, observe_hbm=True), model=model, gpu=gpu).result
    assert result["completed"] == 0
    assert (result["decode_steps"] > 0) == with_decoder
    assert result["hbm_admission_stalls"] == 1
    assert (result["hbm_required_peak_gb"] is not None) == with_decoder
    assert result["hbm_fits"] is False
    assert "cannot be admitted under strict HBM capacity" in result["hbm_fit_message"]


def test_analytic_prefix_misses_and_session_writeback():
    clock = ConstantClock(1e6)
    workload = Workload(input="fixed:1", output="fixed:2", concurrency=1,
                        prefix_share=1, prefix_groups=1, prefix_tokens=16)
    dev = device()
    prefix = analytic(ONE_PAGE, clock, workload, dev, m5="off", retention_s=1)[0]
    assert prefix["pages_per_request"] == 19
    assert prefix["prefix_miss_rate"] == 1
    assert prefix["refresh_ret_gb_s"] == 0
    retained = analytic(ONE_PAGE, clock, replace(workload, retain_s=1), dev, m5="off", retention_s=1)[0]
    assert retained["pages_per_request"] == 3
    assert retained["prefix_miss_rate"] == 0
    assert retained["refresh_ret_gb_s"] > 0

    session = Workload(input="fixed:2", output="fixed:2", history="fixed:2", calls=2, concurrency=1)
    estimate = analytic(ONE_PAGE, clock, session, dev, policy="hbm_decode", m5="off")[0]
    sim = simulate(ONE_PAGE, clock, session, dev, options(.02, warmup_h=.004 / 3600, policy="hbm_decode"))
    assert estimate["pages_per_request"] == 4 == sim.result["pages_per_request"]
    spread = analytic(ONE_PAGE, clock, workload, dev, stacks=8, m5="off")[0]
    assert spread["fleet_req_per_s"] == prefix["req_per_s"]


@pytest.mark.parametrize(("flags", "message"), [
    (["--prefill", "colocated", "--prefill-rate", "1"], "--prefill colocated requires the event simulation"),
    (["--weights", "hbf"], "HBF-resident weights require the event simulation"),
    (["--weights", "split", "--weight-hbf-layers", "1"], "HBF-resident weights require the event simulation"),
])
def test_analytic_cli_rejects_unsupported_prefill_or_weights(tmp_path, capsys, flags, message):
    from hbf.lifetime.cli import main

    output = tmp_path / "unsupported"
    with pytest.raises(SystemExit) as error:
        main(["--analytic", "--no-calibrate", "--output", str(output), *flags])
    assert error.value.code == 2
    assert message in capsys.readouterr().err
    assert not output.exists()


def test_recycled_occupancy_rows_start_with_fresh_read_geometry():
    from hbf.lifetime.sim.engine import Simulator

    workload = scripted([dict(arrival=i / 100, input=4, output=2) for i in range(30)], max_batch=1)
    sim = Simulator(ONE_PAGE, ConstantClock(1e6), workload, device(banks=4, ppb=1, segments=4),
                    options(.3, policy="hbm_decode", x=3, rd_slack=0, refresh="replay"))
    for name in ("c_e", "c_s", "c_n", "c_t", "c_v", "c_full"):
        setattr(sim, name, getattr(sim, name)[:4])
    result = sim.run()
    assert result["completed"] == 30
    assert result["refresh_events_rd"] == 0


def test_admission_recomputes_read_disturb_deadline():
    requests = [dict(arrival=0, input=1, output=100), dict(arrival=.005, input=40, output=100)]
    runs = [replay(requests, .1005, policy="hbm_decode", x=100, dev=device(4), align="none",
                   quantum_s=quantum, rd_slack=0, refresh="replay") for quantum in (1, .001)]
    assert runs[0].result["refresh_events_rd"] == runs[1].result["refresh_events_rd"] >= 9
    assert runs[0].reads.tolist() == runs[1].reads.tolist()


def test_fleet_write_rates_sum_the_physical_stack_rates():
    sim = replay([dict(arrival=0, input=4, output=1)] * 2, .003, stacks=2, stack_policy="per_request")
    row = sim.result
    assert row["rate_scope"] == "fleet"
    assert row["kv_write_gb_s"] == pytest.approx(row["stack_0_kv_write_gb_s"] + row["stack_1_kv_write_gb_s"])
    assert row["req_per_s"] == pytest.approx(row["stack_0_req_per_s"] + row["stack_1_req_per_s"])


def test_cli_fifo_writes_request_timestamps_and_rate_scope(tmp_path):
    import csv
    import json

    from hbf.lifetime.cli import main

    model = tmp_path / "model.json"
    model.write_text(json.dumps(dict(name="fixture", layers=1, hidden=256, q_heads=4, kv_heads=2,
                                     head_dim=64, intermediate=512, vocab=1024)))
    trace = tmp_path / "trace.csv"
    trace.write_text("arrival_s,prompt_tokens,output_tokens\n0,64,4\n0,64,4\n")
    out = tmp_path / "replay"
    main(["--model", str(model), "--requests-csv", str(trace), "--requests-no-loop", "--slots", "1",
          "--no-calibrate", "--hours", ".0001", "--warmup-h", "0", "--m5", "off",
          "--stacks", "2", "--stack-policy", "per_request", "--output", str(out)])
    with (out / "endurance_requests.csv").open(newline="") as stream:
        first, second = list(csv.DictReader(stream))
    assert float(second["admission_s"]) == pytest.approx(float(first["completion_s"]))
    assert float(second["first_token_s"]) > float(second["prefill_ready_s"])
    with (out / "endurance_summary.csv").open(newline="") as stream:
        summary, = list(csv.DictReader(stream))
    assert summary["rate_scope"] == "fleet"
    assert float(summary["ttft_p99_ms"]) == pytest.approx(1000 * float(second["first_token_s"]))
    assert "擦除/编程 | 擦除/KV" in (out / "report.md").read_text()
