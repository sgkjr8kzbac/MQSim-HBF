"""Device event timings in the system model and saved-run replay."""
import json

import pytest

from hbf.ext.system.evaluate import SystemOptions, evaluate, load_gpu, main
from hbf.frontend.weights import resolve_weight_split
from hbf.models import ModelSpec, load_model
from hbf.util import write_table


MODEL = ModelSpec("event-timing", 2, 256, 4, 2, 64, 512, 1024)
GPU = load_gpu("b200")
META = {"batch": 4, "stacks": 4, "analysis_batch": 4, "all_stacks": True, "selection": "static"}


def row(step, layer, *, burst_bytes=4096, est_ns=100000, bound_ns=50000):
    return {"group": 1, "step": step, "layer": layer, "est_ns": est_ns, "bound_ns": bound_ns,
            "burst_bytes": burst_bytes, "attended_tokens": 0}


def test_hbfsim_durations_feed_tpot_by_step_and_layer():
    rows = [row(0, 0), row(0, 1, burst_bytes=0, est_ns=0, bound_ns=0),
            row(1, 0, est_ns=None), row(1, 1)]
    analytic = evaluate(rows, MODEL, GPU, SystemOptions(), META)
    event = evaluate(rows, MODEL, GPU, SystemOptions(), META, event_layer_times={
        (0, 0): 200000, (1, 0): 300000, (1, 1): 400000,
    })

    assert [r["hbf_est_ns"] for r in event.layers] == [200000, 0, 300000, 400000]
    assert [s["hbf_read_est_ns"] for s in event.steps] == [200000, 700000]
    assert event.steps[0]["tpot_hbf_est_ns"] - analytic.steps[0]["tpot_hbf_est_ns"] == pytest.approx(100000)
    assert event.steps[1]["tpot_hbf_est_ns"] - event.steps[1]["gpu_ns"] == pytest.approx(700000)
    for actual, expected in zip(event.steps, analytic.steps):
        assert actual["tpot_hbm_ns"] == expected["tpot_hbm_ns"]
        assert actual["tpot_hbf_bound_ns"] == expected["tpot_hbf_bound_ns"]
    assert event.context["hbf_timing"] == "hbfsim"
    assert "hbf_timing" not in analytic.context


@pytest.mark.parametrize(("timings", "error"), [
    ({(0, 0): 12}, "Missing HBFSim timing for step 0, layer 1"),
    ({(0, 0): 12, (0, 1): 0}, "must be positive"),
    ({(0, 0): 12, (0, 1): float("nan")}, "finite non-negative"),
    ({(0, 0): 12, (0, 1): 12, (0, 2): 12}, "Unexpected HBFSim timing"),
])
def test_hbfsim_durations_reject_inconsistent_timings(timings, error):
    with pytest.raises(ValueError, match=error):
        evaluate([row(0, 0), row(0, 1)], MODEL, GPU, SystemOptions(), META, event_layer_times=timings)


def test_hbfsim_weights_including_lm_head_are_counted_once():
    options = SystemOptions(weights="hbf", kv_consume="staged")
    weights = resolve_weight_split(MODEL, "hbf")
    rows = [row(0, layer, burst_bytes=4096 + nbytes) for layer, nbytes in enumerate(weights.layer_hbf_bytes)]
    rows.append(row(0, MODEL.layers, burst_bytes=weights.lm_head_hbf_bytes))
    times = {(0, 0): 200000, (0, 1): 300000, (0, MODEL.layers): 400000}

    with pytest.raises(ValueError, match="requires HBF weight reads in the trace"):
        evaluate(rows, MODEL, GPU, options, META, event_layer_times=times)
    traced = META | {"weights_in_trace": True}
    analytic = evaluate(rows, MODEL, GPU, options, traced)
    event = evaluate(rows, MODEL, GPU, options, traced, event_layer_times=times)
    assert event.steps[0]["hbf_read_est_ns"] == 900000
    assert event.steps[0]["tpot_hbf_est_ns"] - analytic.steps[0]["tpot_hbf_est_ns"] == pytest.approx(600000)
    assert event.steps[0]["tpot_hbf_bound_ns"] == analytic.steps[0]["tpot_hbf_bound_ns"]


@pytest.mark.parametrize("selection", ["static", "dynamic"])
def test_system_cli_replays_recorded_hbfsim_timings(tmp_path, capsys, selection):
    model = load_model("llama-3.1-8b")
    rows = [row(0, layer, burst_bytes=0, est_ns=0, bound_ns=0) for layer in range(model.layers)]
    rows[0] = row(0, 0)
    write_table(tmp_path / "analysis_layers.csv", rows)
    write_table(tmp_path / "layers.csv", [
        {"step": -1, "layer": -1, "hbfsim_ns": 12345},
        {"step": 0, "layer": 0, "hbfsim_ns": 235000},
    ])
    (tmp_path / "meta.json").write_text(json.dumps({
        "system": META | {"hbf_timing": "hbfsim", "model": model.name, "gpu": GPU.name, "selection": selection},
    }))

    result = main([str(tmp_path)])
    assert result.steps[0]["hbf_read_est_ns"] == 235000
    assert "HBFSim" in (tmp_path / "system_report.md").read_text()
    with pytest.raises(SystemExit):
        main([str(tmp_path), "--batch", "8"])
    if selection == "dynamic":
        with pytest.raises(SystemExit):
            main([str(tmp_path), "--selection", "static", "--overlap", "prefetch:1"])
        assert "--selection must match the recorded HBFSim run" in capsys.readouterr().err
