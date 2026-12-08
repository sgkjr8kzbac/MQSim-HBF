"""Parity checks for the batch, layer and step reports of a completed MQSim run."""
from collections import defaultdict

import numpy as np
import pytest

from hbf.backends.mqsim.parse import aggregate, replay_rows
from hbf.backends.mqsim.schedule import metrics
from hbf.device.config import load
from hbf.frontend.pages import Batch, Request


@pytest.mark.parametrize("topology", ["ocp", "2x2"])
@pytest.mark.parametrize("large", [10**16, 1e16, np.int64(10**16)])
def test_replay_reports_share_counts_and_keep_original_order(topology, large, monkeypatch):
    cfg = load(topology)
    requests = (
        (Request(0, "W"),),
        (Request(0, "R", large),),
        (Request(1, "R", 151),),
        (Request(2, "R", 1), Request(3, "R", 1)),
        (Request(0, "R", 0),),
    )
    labels = [(-1, -1), (0, 1), (1, 0), (np.int64(0), False), (np.int64(0), True)]
    batches = [Batch(step, layer, i, 100 * i, reqs)
               for i, ((step, layer), reqs) in enumerate(zip(labels, requests, strict=True))]
    finished = [batch.arrival_ns + 10 + batch.subbatch for batch in batches]

    expected_batches = []
    layer_groups, step_groups = defaultdict(list), defaultdict(list)
    for batch, done in zip(batches, finished, strict=True):
        row = {"step": batch.step, "layer": batch.layer, "subbatch": batch.subbatch,
               "arrival_ns": batch.arrival_ns, "complete_ns": done, "mqsim_ns": done - batch.arrival_ns,
               **metrics(cfg, batch.requests)}
        row["mqsim_over_est"] = row["mqsim_ns"] / row["mq_est_ns"] if row["mq_est_ns"] else None
        expected_batches.append(row)
        layer_groups[batch.step, batch.layer].append((batch, row))
        step_groups[batch.step].append((batch, row))
    expected_layers = [aggregate(cfg, group, {"step": step, "layer": layer})
                       for (step, layer), group in layer_groups.items()]
    expected_steps = [aggregate(cfg, group, {"step": step},
                                layer_rows=[row for row in expected_layers if row["step"] == step])
                      for step, group in step_groups.items()]

    mapped = []
    device_lpa = type(cfg).device_lpa

    def count_mapping(self, lpa):
        mapped.append(lpa)
        return device_lpa(self, lpa)

    monkeypatch.setattr(type(cfg), "device_lpa", count_mapping)
    rows, layers, steps = replay_rows(cfg, batches, finished)

    assert sorted(mapped) == [0, 0, 1, 2, 3]
    assert (rows, layers, steps) == (expected_batches, expected_layers, expected_steps)
    assert [list(row) for row in (*rows, *layers, *steps)] == [
        list(row) for row in (*expected_batches, *expected_layers, *expected_steps)
    ]
    assert [tuple(map(type, row.values())) for row in (*rows, *layers, *steps)] == [
        tuple(map(type, row.values())) for row in (*expected_batches, *expected_layers, *expected_steps)
    ]
    assert steps[1]["useful_bytes"] == (large + 1) + 1


def test_replay_reports_accept_a_non_indexable_batch_collection():
    cfg = load("2x2")
    batches = {0: Batch(0, 0, 0, 100, (Request(0),)),
               1: Batch(0, 0, 1, 200, (Request(1),))}
    assert replay_rows(cfg, batches.values(), [150, 250]) == replay_rows(cfg, list(batches.values()), [150, 250])


def test_replay_reports_merge_overlapping_batch_intervals():
    cfg = load("2x2")
    batches = [Batch(0, layer, i, start, (Request(i),))
               for i, (layer, start) in enumerate([(0, 0), (0, 20), (1, 70), (1, 200)])]
    _, layers, (step,) = replay_rows(cfg, batches, [100, 120, 140, 210])

    assert [(row["mqsim_ns"], row["mqsim_work_ns"], row["mqsim_wall_ns"]) for row in layers] == [
        (120, 200, 120), (80, 80, 140),
    ]
    assert (step["mqsim_ns"], step["mqsim_work_ns"], step["mqsim_wall_ns"]) == (150, 280, 210)
