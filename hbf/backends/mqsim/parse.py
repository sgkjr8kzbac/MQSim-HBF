"""Parse MQSim completions, XML statistics, and aggregate per-layer/step rows."""
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from xml.etree import ElementTree as ET

from .schedule import _metrics_from_counts, metrics


@dataclass(frozen=True)
class Completion:
    arrival_ns: int
    enqueue_ns: int
    complete_ns: int
    start_lba: int
    lba_count: int
    op: str


def completions(path):
    with path.open(newline="") as stream:
        for arrival, enqueue, done, lba, size, op in csv.reader(stream):
            yield Completion(int(arrival), int(enqueue), int(done), int(lba), int(size), op)


def block_counts(path):
    """Read T-HBFW4 per-block counts CSV into {(ch, chip, die, plane, block): (reads, programs, erases)}."""
    counts = {}
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            key = (int(row["channel"]), int(row["chip"]), int(row["die"]), int(row["plane"]), int(row["block"]))
            counts[key] = (int(row["reads"]), int(row["programs"]), int(row["erases"]))
    return counts


def flash_stats(path):
    tree = ET.parse(path)
    ftl = tree.find(".//SSDDevice.FTL")
    if ftl is None:
        raise ValueError("MQSim output is missing FTL statistics")
    stats = {key: int(val) for key, val in ftl.attrib.items() if key.startswith("Issued_Flash")}
    for key in ("Total_GC_Executions", "Total_WL_Executions"):
        if key in ftl.attrib:
            stats[key] = int(ftl.attrib[key])
    stats["request_count"] = int(tree.findtext(".//Request_Count"))
    stats["gc_enqueued"] = sum(
        int(el.get("No_Of_Transactions_Enqueued"))
        for el in tree.iter() if ".GC_" in el.tag and el.get("No_Of_Transactions_Enqueued") is not None
    )
    stats["gc_read_write_enqueued"] = sum(
        int(el.get("No_Of_Transactions_Enqueued"))
        for el in tree.iter()
        if (".GC_Read_" in el.tag or ".GC_Write_" in el.tag) and el.get("No_Of_Transactions_Enqueued") is not None
    )
    return stats


def aggregate(cfg, group, keys, *, layer_rows=None, read_metrics=None):
    """Report active time, raw batch work, and elapsed wall span for a layer or step."""
    work_ns = sum(row["mqsim_ns"] for _, row in group)
    intervals = sorted((batch.arrival_ns, batch.arrival_ns + row["mqsim_ns"]) for batch, row in group)
    active_ns = wall_ns = 0
    if intervals:
        first, end = intervals[0]
        active_ns = end - first
        for start, finish in intervals[1:]:
            active_ns += max(0, finish - max(start, end))
            end = max(end, finish)
        wall_ns = end - first
    if read_metrics is None:
        read_metrics = metrics(cfg, (req for batch, _ in group for req in batch.requests))
    result = {**keys, "mqsim_ns": active_ns, **read_metrics}
    result["mq_est_unsplit_ns"] = result["mq_est_ns"]
    result["ideal_unsplit_ns"] = result["ideal_ns"]
    estimates = [row["mq_est_ns"] for _, row in group]
    result["mq_est_ns"] = None if None in estimates else sum(estimates)
    result["ideal_ns"] = sum(row["ideal_ns"] for _, row in group)
    result["estimate_gap_ns"] = None if result["mq_est_ns"] is None else result["mq_est_ns"] - result["ideal_ns"]
    result["mqsim_over_est"] = result["mqsim_ns"] / result["mq_est_ns"] if result["mq_est_ns"] else None
    if layer_rows is not None:
        # The analytical unsplit step bound still uses serial layers.
        estimates = [layer["mq_est_unsplit_ns"] for layer in layer_rows]
        result["mq_est_unsplit_ns"] = None if None in estimates else sum(estimates)
        result["ideal_unsplit_ns"] = sum(layer["ideal_unsplit_ns"] for layer in layer_rows)
    result.update(mqsim_work_ns=work_ns, mqsim_wall_ns=wall_ns)
    return result


def _single_stack_metrics(cfg, units, useful):
    channels = Counter()
    for unit, count in units.items():
        channels[unit % cfg.channels] += count
    return _metrics_from_counts(cfg, units, channels, useful)


def _batch_read_counts(cfg, batch):
    units = Counter()
    useful = 0
    integers = True
    units_per_stack = cfg.units
    for req in batch.requests:
        if req.op == "R":
            units[cfg.device_lpa(req.lpa) % units_per_stack] += 1
            useful += req.useful_bytes
            integers &= type(req.useful_bytes) is int
    return units, useful, integers


def _aggregate_counts(cfg, batches, rows, indices, keys, units, integers, *, layer_rows=None):
    group = [(batches[i], rows[i]) for i in indices]
    if integers:
        useful = sum(row["useful_bytes"] for _, row in group)
    else:
        # Direct callers can supply non-integers. Keep their original addition order.
        useful = 0
        for batch, _ in group:
            for req in batch.requests:
                if req.op == "R":
                    useful += req.useful_bytes
    return aggregate(cfg, group, keys, layer_rows=layer_rows,
                     read_metrics=_single_stack_metrics(cfg, units, useful))


def replay_rows(cfg, batches, completion_times):
    """Summarize a validated single-stack replay, mapping each read address once."""
    if type(batches) not in (list, tuple):
        batches = tuple(batches)
    rows = [None] * len(batches)
    steps, layers = [], {}
    by_step = defaultdict(list)
    layers_by_step = defaultdict(lambda: defaultdict(list))
    for index, batch in enumerate(batches):
        by_step[batch.step].append(index)
        layers_by_step[batch.step][batch.layer].append(index)
        layers.setdefault((batch.step, batch.layer), None)

    for step, group in layers_by_step.items():
        step_units = Counter()
        step_integers = True
        step_layers = []
        for indices in group.values():
            layer_units = Counter()
            layer_integers = True
            for index in indices:
                batch, done = batches[index], completion_times[index]
                units, useful, integers = _batch_read_counts(cfg, batch)
                timing = done - batch.arrival_ns
                row = {"step": batch.step, "layer": batch.layer, "subbatch": batch.subbatch,
                       "arrival_ns": batch.arrival_ns,
                       "complete_ns": done, "mqsim_ns": timing, **_single_stack_metrics(cfg, units, useful)}
                row["mqsim_over_est"] = timing / row["mq_est_ns"] if row["mq_est_ns"] else None
                rows[index] = row
                layer_units.update(units)
                layer_integers &= integers
            first = batches[indices[0]]
            layer_row = _aggregate_counts(cfg, batches, rows, indices, {"step": first.step, "layer": first.layer},
                                          layer_units, layer_integers)
            layers[first.step, first.layer] = layer_row
            step_layers.append(layer_row)
            step_units.update(layer_units)
            step_integers &= layer_integers
        steps.append(_aggregate_counts(cfg, batches, rows, by_step[step], {"step": step}, step_units,
                                       step_integers, layer_rows=step_layers))
    return rows, list(layers.values()), steps
