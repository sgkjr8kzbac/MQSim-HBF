"""Device event timings in the system model and saved-run replay."""
import json

import pytest

from hbf.ext.system.evaluate import (SystemOptions, evaluate, event_replay_fingerprints, load_gpu, main,
                                     reconcile_event_layer_times)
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


def test_system_cli_remembers_evaluation_options_and_preserves_event_inputs(tmp_path):
    write_table(tmp_path / "analysis_layers.csv", [row(0, layer) for layer in range(32)])
    write_table(tmp_path / "layers.csv", [
        {"step": 0, "layer": layer, "hbfsim_ns": 235000} for layer in range(32)
    ])
    recorded = META | {
        "hbf_timing": "hbfsim", "model": "llama-3.1-8b", "gpu": "b200",
        "timing": "aic", "aic_commit": "old-tables", "aic_fallbacks": ["old fallback"],
    }
    fingerprints = event_replay_fingerprints(tmp_path)
    metadata = tmp_path / "meta.json"
    metadata.write_text(json.dumps({
        "system": recorded, "hbf_event_artifact_sha256": fingerprints, "submit": "refill",
    }))
    gpu = '{"preset":"b200","name":"replay-gpu","memory_eff":0.5}'
    overrides = ["--gpu", gpu, "--overlap", "prefetch:1", "--kv-consume", "staged", "--timing", "roofline"]

    original = metadata.read_bytes()
    separate = tmp_path / "separate"
    main([str(tmp_path), *overrides, "--output", str(separate)])
    assert metadata.read_bytes() == original

    first = main([str(tmp_path), *overrides])
    saved = json.loads(metadata.read_text())
    assert saved == json.loads((separate / "meta.json").read_text())
    assert saved["hbf_replay_system"] == recorded
    assert saved["hbf_event_artifact_sha256"] == event_replay_fingerprints(tmp_path) == fingerprints
    assert saved["submit"] == "refill"
    system = saved["system"]
    assert system["gpu_spec"]["memory_eff"] == 0.5
    assert system["overlap"] == "prefetch:1"
    assert system["kv_consume"] == "staged"
    assert system["timing"] == "roofline"
    assert "aic_commit" not in system and "aic_fallbacks" not in system

    replayed = main([str(tmp_path)])
    assert replayed.context["options"] == first.context["options"]
    assert replayed.context["base_gpu"] == first.context["base_gpu"]
    assert replayed.layers == first.layers and replayed.steps == first.steps
    assert json.loads(metadata.read_text()) == saved
    with pytest.raises(SystemExit):
        main([str(tmp_path), "--batch", "8"])

    # The device input comes from its original record even if a copied system field is stale.
    system["stacks"] = 2
    system["weights"] = "hbf"
    metadata.write_text(json.dumps(saved))
    replayed = main([str(tmp_path)])
    assert replayed.context["meta"]["stacks"] == META["stacks"]
    assert replayed.context["options"].weights == "hbm"
    assert replayed.steps == first.steps
    updated = json.loads(metadata.read_text())
    updated["system"]["model_spec"]["weight_bits"] = 8
    metadata.write_text(json.dumps(updated))
    with pytest.raises(SystemExit):
        main([str(tmp_path)])


@pytest.mark.parametrize("mismatch", [None, "pages", "writes", "empty-layer", "submit", "refill_pages"])
def test_system_cli_reconciles_event_artifacts(tmp_path, capsys, mismatch):
    model = load_model("llama-3.1-8b")
    rows = [row(0, layer, burst_bytes=0, est_ns=0, bound_ns=0) | {"pages": 0} for layer in range(model.layers)]
    rows[:2] = [row(0, index, burst_bytes=pages * 64) | {"pages": pages}
                for index, pages in enumerate((16, 32))]
    write_table(tmp_path / "analysis_layers.csv", rows)
    counts = (32, 16) if mismatch == "pages" else (16, 32)
    events = [
        {"step": 0, "layer": layer, "read_pages": pages, "write_pages": int(mismatch == "writes"), "hbfsim_ns": 12345}
        for layer, pages in enumerate(counts)
    ]
    if mismatch == "empty-layer":
        events.append({"step": 0, "layer": 2, "read_pages": 0, "write_pages": 0, "hbfsim_ns": 1_000_000_000})
    write_table(tmp_path / "layers.csv", events)
    meta = {"system": META | {"hbf_timing": "hbfsim", "model": model.name, "gpu": GPU.name},
            "backend": "hbfsim", "submit": "refill", "inflight_pages": 128, "refill_pages": 16}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    backend = {"hbfsim_submit": "fence" if mismatch == "submit" else "refill",
               "hbfsim_inflight_pages": 128, "hbfsim_refill_pages": 32 if mismatch == "refill_pages" else 16}
    (tmp_path / "config.json").write_text(json.dumps({"backend": backend}))
    if mismatch is None:
        assert main([str(tmp_path)]).steps[0]["hbf_read_est_ns"] == 24690
    else:
        with pytest.raises(SystemExit):
            main([str(tmp_path)])
        message = {"pages": "HBFSim read page count mismatch", "writes": "contains writes",
                   "empty-layer": "step 0, layer 2 must be zero with no reads or writes"}.get(
                       mismatch, f"HBFSim {mismatch} mismatch")
        assert message in capsys.readouterr().err
        assert not (tmp_path / "system_steps.csv").exists()


@pytest.mark.parametrize(("analysis_pages", "read_pages", "write_pages", "duration"), [
    (0, 0, 0, 0),
    (None, 0, 0, 12345),
    (0, None, 0, 12345),
    (0, 0, None, 12345),
])
def test_reconciliation_accepts_empty_layers_without_contradictory_counts(
    analysis_pages, read_pages, write_pages, duration,
):
    analysis = [{"step": 0, "layer": 0, "pages": analysis_pages}]
    events = [{"step": 0, "layer": 0, "read_pages": read_pages, "write_pages": write_pages, "hbfsim_ns": duration}]
    assert reconcile_event_layer_times(events, analysis) == {(0, 0): duration}


def test_reconciliation_checks_the_traced_lm_head_and_skips_prefill():
    analysis = [{"step": 0, "layer": MODEL.layers, "pages": 5}]
    events = [
        {"step": -1, "layer": -1, "read_pages": 0, "write_pages": 2, "hbfsim_ns": 12000},
        {"step": 0, "layer": MODEL.layers, "read_pages": 4, "hbfsim_ns": 20000},
    ]
    with pytest.raises(ValueError, match="layer 2: analysis has 5, device has 4"):
        reconcile_event_layer_times(events, analysis)
    events[-1]["read_pages"] = 5
    assert reconcile_event_layer_times(events, analysis) == {(0, MODEL.layers): 20000}
