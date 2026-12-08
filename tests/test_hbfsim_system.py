"""Device event timings in the system model and saved-run replay."""
import json

import pytest

from hbf.ext.system.evaluate import (EventLayerTime, SystemOptions, evaluate, event_replay_fingerprints, load_gpu, main,
                                     read_event_layer_times, reconcile_event_layer_times, write_outputs)
from hbf.frontend.weights import resolve_weight_split
from hbf.models import ModelSpec, load_model
from hbf.util import write_table


MODEL = ModelSpec("event-timing", 2, 256, 4, 2, 64, 512, 1024)
GPU = load_gpu("b200")
META = {"batch": 4, "stacks": 4, "analysis_batch": 4, "all_stacks": True, "selection": "static"}


def row(step, layer, *, burst_bytes=4096, est_ns=100000, bound_ns=50000):
    return {"group": 1, "step": step, "layer": layer, "est_ns": est_ns, "bound_ns": bound_ns,
            "burst_bytes": burst_bytes, "attended_tokens": 0}


@pytest.mark.parametrize(("read_unit", "submitted_unit"), [("page", "page"), ("wanted", "burst")])
def test_snapshot_read_unit_reaches_simulator_and_system(tmp_path, monkeypatch, read_unit, submitted_unit):
    import csv
    from pathlib import Path

    from hbf.backends.hbfsim.convert import convert_trace
    from hbf.cli import build_run_parser, configure
    from hbf.snapshot import pipeline

    sent = []

    def simulate(cfg, trace, directory, **kwargs):
        assert kwargs["read_bytes"] == submitted_unit
        converted = convert_trace(cfg, trace, read_bytes=kwargs["read_bytes"])
        sent.extend(request.bytes for batch in converted.batches for request in batch.requests)
        return None, [], [], {"wall_seconds": 0.0}

    monkeypatch.setattr("hbf.backends.hbfsim.run.simulate_trace", simulate)
    run = configure(build_run_parser().parse_args([
        "--backend", "hbfsim", "--model", json.dumps(vars(MODEL)), "--format", "int4:group=64",
        "--context", "128", "--mode", "uniform_tokens", "--select-tokens", "1", "--fraction", ".05",
        "--read-unit", read_unit, "--read-burst", "--ucie-grade", "2", "--kv-consume", "staged",
        "--shared-link-gb-s", ".01", "--read-ns", "1024",
    ]))
    out = tmp_path / "snapshot"
    pipeline(directory=out, binary=Path("simulator"), **run)
    assert sent and (all(n == 4096 for n in sent) if read_unit == "page" else max(sent) < 4096)
    with (out / "system_steps.csv").open() as stream:
        (step,) = csv.DictReader(stream)
    assert float(step["hbf_kv_transfer_bytes"]) == sum(sent)
    assert float(step["hbm_staging_read_bytes"]) == sum(sent)
    assert float(step["hbm_staging_write_bytes"]) == sum(sent)
    assert float(step["hbf_read_est_ns"]) == pytest.approx(sum(sent) / .01)
    meta = json.loads((out / "meta.json").read_text())["system"]
    cfg = run["cfg"]
    assert [meta[key] for key in ("hbf_read_ns", "hbf_banks", "hbf_page_bytes", "host_channels", "ucie_grade")] == [
        cfg.read_ns, cfg.units, cfg.page_bytes, cfg.host_channels, 2,
    ]


def test_rounds_replay_rejects_a_weight_placement_change(tmp_path, capsys):
    from hbf.cli import main as run

    out = tmp_path / "weights"
    run(["run", "--analysis-only", "--model", json.dumps(vars(MODEL)), "--context", "16",
         "--weights", "hbf", "--output", str(out)])
    assert main([str(out)]).steps
    for args in (["--weights", "hbm"], ["--weights", "split", "--weight-hbf-frac", ".5"]):
        with pytest.raises(SystemExit):
            main([str(out), *args])
        assert "Weight placement must match the recorded trace" in capsys.readouterr().err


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
    step = event.steps[0]
    assert step["hbm_staging_write_lm_head_bytes"] == weights.lm_head_hbf_bytes
    assert step["hbm_staging_write_bytes"] == weights.decode_hbf_bytes + 8192
    assert step["hbm_read_bytes"] == weights.decode_hbf_bytes + 8192
    assert event.steps[0]["tpot_hbf_est_ns"] - analytic.steps[0]["tpot_hbf_est_ns"] == pytest.approx(600000)
    assert event.steps[0]["tpot_hbf_bound_ns"] == analytic.steps[0]["tpot_hbf_bound_ns"]


def test_event_read_phases_reject_zero_time_and_keep_cold_kv_bound(tmp_path):
    options = SystemOptions(weights="split", weight_hbf_layers=1)
    weights = resolve_weight_split(MODEL, "split", weight_hbf_layers=1).layer_hbf_bytes[0]
    mixed = row(0, 0, burst_bytes=weights + 4096) | {
        "pages": int(weights // 4096) + 1, "weight_burst_bytes": weights,
        "weight_est_ns": 5000, "weight_bound_ns": 4096, "kv_est_ns": 5000, "kv_bound_ns": 4096,
    }
    data = [mixed, row(0, 1, burst_bytes=0, est_ns=0, bound_ns=0)]
    meta = META | {"weights_in_trace": True}
    for weight_ns, phase in ((5000, "KV"), (0, "weight")):
        with pytest.raises(ValueError, match=f"step 0, layer 0 {phase} phase must be positive"):
            evaluate(data, MODEL, GPU, options, meta, event_layer_times={(0, 0): EventLayerTime(5000, weight_ns)})

    measured = evaluate(data, MODEL, GPU, options, meta, event_layer_times={(0, 0): EventLayerTime(5500, 5000)})
    first = measured.layers[0]
    assert first["hbf_kv_read_est_ns"] == first["hbf_kv_read_bound_ns"] == 500
    assert first["hbf_kv_read_cold_bound_ns"] == 4096
    assert first["hbf_bound_cap_source"] == "event"
    assert measured.context["hbf_bound_capped"]
    analytic = evaluate([mixed | {"kv_est_ns": 500}, data[1]], MODEL, GPU, options, meta)
    assert analytic.layers[0]["hbf_bound_cap_source"] == "estimate"
    write_outputs(measured, tmp_path)
    with (tmp_path / "system_layers.csv").open() as stream:
        import csv
        saved = next(csv.DictReader(stream))
    assert float(saved["hbf_kv_read_cold_bound_ns"]) == 4096
    assert saved["hbf_bound_cap_source"] == "event"

    # Pure-KV and pure-weight layers (including LM head) must reject contradictory split timings.
    pure_kv_data = [row(0, 0), row(0, 1, burst_bytes=0, est_ns=0, bound_ns=0)]
    assert evaluate(pure_kv_data, MODEL, GPU, SystemOptions(), META,
                    event_layer_times={(0, 0): EventLayerTime(5000, 0)}).layers[0]["hbf_kv_read_est_ns"] == 5000
    with pytest.raises(ValueError, match="weight phase must be zero"):
        evaluate(pure_kv_data, MODEL, GPU, SystemOptions(), META,
                 event_layer_times={(0, 0): EventLayerTime(5000, 2000)})

    pure_w_row = row(0, 0, burst_bytes=weights) | {
        "pages": int(weights // 4096), "weight_burst_bytes": weights,
        "weight_est_ns": 5000, "weight_bound_ns": 4096, "kv_est_ns": 0, "kv_bound_ns": 0,
    }
    pure_w_data = [pure_w_row, row(0, 1, burst_bytes=0, est_ns=0, bound_ns=0)]
    assert evaluate(pure_w_data, MODEL, GPU, options, meta,
                    event_layer_times={(0, 0): EventLayerTime(5000, 5000)}).layers[0]["hbf_pre_read_est_ns"] == 5000
    with pytest.raises(ValueError, match="KV phase must be zero"):
        evaluate(pure_w_data, MODEL, GPU, options, meta,
                 event_layer_times={(0, 0): EventLayerTime(5000, 2000)})

    full_weights = resolve_weight_split(MODEL, "hbf")
    lm_data = [
        row(0, layer, burst_bytes=nbytes) | {"weight_burst_bytes": nbytes, "kv_bound_ns": 0}
        for layer, nbytes in enumerate(full_weights.layer_hbf_bytes)
    ] + [row(0, MODEL.layers, burst_bytes=full_weights.lm_head_hbf_bytes)]
    with pytest.raises(ValueError, match="KV phase must be zero"):
        evaluate(lm_data, MODEL, GPU, SystemOptions(weights="hbf"), meta, event_layer_times={
            (0, 0): EventLayerTime(5000, 5000),
            (0, 1): EventLayerTime(5000, 5000),
            (0, MODEL.layers): EventLayerTime(5000, 2000),
        })


@pytest.mark.parametrize("overlap", ["serial", "prefetch:1"])
def test_traced_weight_phase_gates_projection_and_legacy_waits_for_combined_read(tmp_path, overlap):
    options = SystemOptions(weights="split", weight_hbf_layers=1, overlap=overlap)
    weights = resolve_weight_split(MODEL, "split", weight_hbf_layers=1)
    w_bytes = weights.layer_hbf_bytes[0]
    data = [
        row(0, 0, burst_bytes=4096 + w_bytes, est_ns=170_000, bound_ns=170_000)
        | {"attended_elements": 10**11, "weight_burst_bytes": w_bytes, "weight_est_ns": 70_000,
           "weight_bound_ns": 70_000, "kv_est_ns": 100_000, "kv_bound_ns": 100_000},
        row(0, 1, burst_bytes=0, est_ns=0, bound_ns=0),
    ]
    saved = tmp_path / "layers.csv"
    write_table(saved, [{"step": 0, "layer": 0, "hbfsim_ns": 170_000, "hbfsim_weight_ns": 70_000}])
    times = read_event_layer_times(saved, data)
    assert times == {(0, 0): EventLayerTime(170_000, 70_000)}
    meta = META | {"weights_in_trace": True}
    measured = evaluate(data, MODEL, GPU, options, meta, event_layer_times=times)
    legacy = evaluate(data, MODEL, GPU, options, meta, event_layer_times={(0, 0): 170_000})
    first, merged = measured.layers[0], legacy.layers[0]
    assert (first["hbf_pre_read_est_ns"], first["hbf_kv_read_est_ns"]) == (70_000, 100_000)
    assert (merged["hbf_pre_read_est_ns"], merged["hbf_kv_read_est_ns"]) == (170_000, 0)
    assert (first["hbf_pre_read_bound_ns"], first["hbf_kv_read_bound_ns"]) == (70_000, 100_000)
    assert (merged["hbf_pre_read_bound_ns"], merged["hbf_kv_read_bound_ns"]) == (170_000, 0)
    assert measured.steps[0]["tpot_hbf_bound_ns"] == measured.steps[0]["tpot_hbf_est_ns"]
    assert legacy.context["hbf_timing_merged"]
    if overlap == "serial":
        dynamic = meta | {"selection": "dynamic"}
        with pytest.raises(ValueError, match="must be split"):
            evaluate(data, MODEL, GPU, options, dynamic, event_layer_times={(0, 0): 170_000})
        direct = evaluate(data, MODEL, GPU, options, dynamic)
        assert direct.layers == measured.layers
        assert evaluate(data, MODEL, GPU, options, dynamic, event_layer_times=times).layers == measured.layers
        legacy_rows = [{key: value for key, value in item.items()
                        if key not in ("weight_est_ns", "kv_est_ns", "weight_bound_ns", "kv_bound_ns")}
                       for item in data]
        assert evaluate(legacy_rows, MODEL, GPU, options, dynamic, event_layer_times=times).layers[0][
            "hbf_kv_read_est_ns"] == 100_000
        with pytest.raises(ValueError, match="must be split"):
            evaluate(legacy_rows, MODEL, GPU, options, dynamic)
        ambiguous = [row(0, 0, burst_bytes=4096), data[1]]
        with pytest.raises(ValueError, match="must be split"):
            evaluate(ambiguous, MODEL, GPU, options, dynamic)
    assert measured.steps[0]["hbf_read_est_ns"] == legacy.steps[0]["hbf_read_est_ns"] == 170_000
    if overlap == "serial":
        assert first["wait_est_ns"] == 70_000 and merged["wait_est_ns"] == 170_000
        assert measured.steps[0]["hbm_staging_write_bytes"] == 0
    else:
        write_ns = (w_bytes + 4096) / GPU.bandwidth * 1e9
        assert first["wait_est_ns"] == pytest.approx(170_000 + write_ns - first["pre_ns"])
        assert merged["wait_est_ns"] == pytest.approx(170_000 + write_ns)
        assert measured.steps[0]["hbm_staging_write_bytes"] == w_bytes + 4096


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
