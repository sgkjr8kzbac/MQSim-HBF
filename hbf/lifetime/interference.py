"""Write, erase and refresh interference with decode reads (module M5), analytic.

A program (tPROG) or erase (tBERS) blocks reads of the unit it runs on. The OCP HBF spec v0.7.0
has no program or erase suspend ("suspend" and "resume" do not occur in it); its only rule is
section 11.5: when refresh is interleaved with work, "refresh commands and read commands are not
issued to the same die at the same time". The default blocking unit is therefore the die
(16 banks, section 4.6 Figure 4), which is also what MQSim does on ``ocp`` (a chip is a die).

Inputs are per decode step (averages, so counts may be fractional):

* ``programs`` - pages programmed; ``erases`` - blocks erased;
* ``wave_banks`` - banks one write wave covers (s): 1,024 for row-striped writes, 64 or 16 under
  channel or die partitions, 1 for a single-bank replay;
* ``gaps_ns`` - continuous HBF-idle windows, or ``gap_ns`` and ``layers``;
  ``gap_layers`` maps each window to the layer of its following read when a layer has multiple reads;
* ``step_ns`` - the step time (TPOT), needed by the ``random`` and ``correlated`` modes;
* ``burst_programs`` - pages that land in one step without being spread (an unspread refresh),
  used only for ``max_step_extra_ns``.

Every layer of a striped layout reads every die, so the busiest unit sets the delay. With waves
spread evenly, a unit sees K = (programs / s) x (units per wave) / units operations per step:
K = programs / 1,024 for any s >= 16 under die blocking, and programs / 64 for single-bank waves.

Modes (extra read time per step):

* ``fifo`` - writes run when issued, reads queue behind them: W = K tPROG + M tBERS.
* ``gaps`` (default) - the host defers non-preemptive operations to HBF-idle gaps (what section
  11.5 asks for). A gap g holds c = floor(g / t) operations for free; the first extra operation in
  a gap costs (c + 1) t - g, further ones t. Extra operations go to the cheapest gaps first.
  Erases are placed first, programs into what is left.
* ``suspend`` - product specific, not in OCP v0.7.0: reads preempt and operations progress only
  in gaps. Extra = N_s t_s + max(0, W - G), N_s = min(L, ceil(W / g)) layers that start with a
  suspended operation (for under one operation per step, the expected count of one operation).
* ``random`` - uncoordinated operations, independent per unit with busy fraction u: the expected
  largest residual over D units, T - T / (u (D + 1)) (1 - (1 - u)^(D + 1)), per layer.
* ``correlated`` - striped waves keep all units busy together: u T / 2 per layer.

``python -m hbf interference RUN_DIR --write-gb-s X --erases-per-s Y --mode gaps`` re-times a
finished phase A run (system_layers.csv) and writes interference_steps.csv with TPOT'.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

MODES = ("fifo", "gaps", "suspend", "random", "correlated")
BLOCK_UNITS = ("die", "bank")
WRITE_MODELS = ("average", "arrival")
from ..device.config import PARAMETERS


def blocking_units(dies=64, banks_per_die=16, block_unit="die"):
    """(units that block reads, banks per unit): dies (default) or single banks (optimistic ablation)."""
    if block_unit not in BLOCK_UNITS:
        raise ValueError(f"block_unit must be one of {', '.join(BLOCK_UNITS)}")
    if type(dies) is not int or type(banks_per_die) is not int or dies < 1 or banks_per_die < 1:
        raise ValueError("dies and banks_per_die must be positive integers")
    return (dies, banks_per_die) if block_unit == "die" else (dies * banks_per_die, 1)


def unit_ops(count, wave_banks, units, banks_per_unit):
    """Operations per blocking unit for ``count`` page programs (or block erases) in waves of ``wave_banks``."""
    if count <= 0:
        return 0.0
    if wave_banks < 1:
        raise ValueError("wave_banks must be at least 1")
    per_wave = min(units, max(1, math.ceil(wave_banks / banks_per_unit)))
    return count / wave_banks * per_wave / units


def _gaps(step):
    if step.get("gaps_ns") is not None:
        gaps = np.asarray(step["gaps_ns"], dtype=float)
    else:
        layers = step.get("layers")
        if type(layers) is not int or layers < 1 or step.get("gap_ns") is None:
            raise ValueError("Give gaps_ns (one per layer) or gap_ns and layers")
        gaps = np.full(layers, float(step["gap_ns"]))
    if gaps.ndim != 1 or not len(gaps) or (gaps < 0).any() or not np.isfinite(gaps).all():
        raise ValueError("Gaps must be finite and non-negative, one per layer")
    return gaps


def pack(gaps, count, t_op):
    """Place ``count`` operations of ``t_op`` into idle gaps (continuous counts).

    Returns (extra read time per layer, idle time left per layer). Free operations take the
    largest gaps first; extra ones overflow the gaps with the cheapest overflow first, then cost
    t_op each, spread evenly over the layers.
    """
    gaps = np.asarray(gaps, dtype=float)
    left, extra = gaps.copy(), np.zeros(len(gaps))
    if count <= 0 or t_op <= 0:
        return extra, left
    free = np.floor(gaps / t_op)
    placed = min(count, float(free.sum()))
    remaining = placed
    for layer in np.argsort(-gaps, kind="stable"):
        if remaining <= 0:
            break
        take = min(free[layer], remaining)
        left[layer] -= take * t_op
        remaining -= take
    over = count - placed
    if over <= 0:
        return extra, left
    cost = t_op - left  # every free slot is used, so left holds g mod t_op
    order = np.argsort(cost, kind="stable")
    first = min(over, len(gaps))
    whole = int(first)
    extra[order[:whole]] += cost[order[:whole]]
    left[order[:whole]] = 0
    if first > whole:
        part = first - whole
        extra[order[whole]] += part * cost[order[whole]]
        left[order[whole]] *= 1 - part
    rest = over - first
    if rest > 0:
        extra += rest * t_op / len(gaps)
        left[:] = 0
    return extra, left


def residual_max(u, t_op, units):
    """Expected largest residual busy time over ``units`` independent units, each busy with probability u."""
    u = min(max(float(u), 0.0), 1.0)
    if u <= 0 or t_op <= 0:
        return 0.0
    n = units + 1
    return t_op - t_op / (u * n) * (1 - (1 - u) ** n)


def _extra(mode, gaps, k, m, t_prog, t_bers, suspend_ns, step_ns, units):
    """(extra per layer array, overflow ns) for k program and m erase operations per unit and step."""
    layers, idle = len(gaps), float(gaps.sum())
    busy = k * t_prog + m * t_bers
    if mode == "fifo":
        return np.full(layers, busy / layers), 0.0
    if mode == "gaps":
        extra_e, left = pack(gaps, m, t_bers)
        extra_p, _ = pack(left, k, t_prog)
        return extra_e + extra_p, 0.0
    if mode == "suspend":
        if suspend_ns is None or suspend_ns < 0:
            raise ValueError("suspend mode needs suspend_ns (product specific; OCP v0.7.0 has no suspend)")
        extra = np.zeros(layers)
        if busy <= 0:
            return extra, 0.0
        mean_gap = idle / layers
        ops = k + m
        if mean_gap <= 0:
            suspended = min(1.0, ops) * layers
        elif ops >= 1:
            suspended = float(min(layers, math.ceil(busy / mean_gap - 1e-9)))
        else:
            suspended = ops * min(layers, math.ceil(busy / ops / mean_gap - 1e-9))
        order = np.argsort(-gaps, kind="stable")
        whole = int(suspended)
        extra[order[:whole]] += suspend_ns
        if suspended > whole:
            extra[order[whole]] += (suspended - whole) * suspend_ns
        overflow = max(0.0, busy - idle)
        return extra + overflow / layers, overflow
    if mode in ("random", "correlated"):
        if step_ns is None or step_ns <= 0:
            raise ValueError(f"{mode} mode needs step_ns (the step time) for the busy fraction")
        if busy >= step_ns:
            return np.full(layers, math.inf), busy - step_ns
        u_p, u_e = k * t_prog / step_ns, m * t_bers / step_ns
        if mode == "random":
            delay = residual_max(u_p, t_prog, units) + residual_max(u_e, t_bers, units)
        else:
            delay = u_p * t_prog / 2 + u_e * t_bers / 2
        return np.full(layers, delay), 0.0
    raise ValueError(f"mode must be one of {', '.join(MODES)}")


def _eval_unit(mode, gaps, programs, erases, burst, wave, t_prog, t_bers, suspend_ns, step_ns,
               dies, banks_per_die, block_unit):
    units, per_unit = blocking_units(dies, banks_per_die, block_unit)
    k = unit_ops(programs, wave, units, per_unit)
    m = unit_ops(erases, wave, units, per_unit)
    extra, overflow = _extra(mode, gaps, k, m, t_prog, t_bers, suspend_ns, step_ns, units)
    k_max = (math.ceil(k - 1e-12) if k > 0 else 0) + unit_ops(burst, wave, units, per_unit)
    m_max = math.ceil(m - 1e-12) if m > 0 else 0
    if mode in ("random", "correlated"):
        worst = t_bers if m > 0 else t_prog if k > 0 or burst > 0 else 0.0
    else:
        worst = float(_extra(mode, gaps, k_max, m_max, t_prog, t_bers, suspend_ns, step_ns, units)[0].sum())
    total = float(extra.sum())
    return total, extra, max(worst, total), k, m, overflow


def _layer_delays(extra, owners, count):
    if owners is not None:
        return np.bincount(owners, weights=extra, minlength=count).tolist()
    return extra.tolist()


def interference(step_inputs, mode, t_prog, t_bers, suspend_ns=None, dies=64, banks_per_die=16, block_unit="die",
                 *, write_model="average"):
    """Extra read time per decode step caused by programs and erases (see the module docstring).

    ``write_model`` selects how prefill writes are distributed across steps:
    * ``"average"`` (default): smooth steady-state average ``programs`` per step.
    * ``"arrival"``: arrival-process two-state model splitting ``prefill_programs`` (subset of
      ``programs``) onto active prefill transfer steps of duty cycle ``prefill_duty`` in ``(0, 1]``
      (rate ``prefill_programs / prefill_duty`` while active, 0 while idle), alongside steady
      background ``programs - prefill_programs``. By convexity of ``gaps`` overflow, bursty
      arrivals (``prefill_duty < 1``) yield ``extra_step_ns >= average``; when ``prefill_duty == 1``
      or ``prefill_programs == 0`` it equals ``"average"``.

    Returns a dict: ``extra_step_ns``, ``extra_layer_ns`` (list, one per layer), ``max_step_extra_ns``
    (a step that carries whole operations plus any unspread burst; an approximate p99), companion
    both-blocking-unit metrics (``extra_step_die_ns``, ``max_step_extra_die_ns``,
    ``extra_step_bank_ns``, ``max_step_extra_bank_ns``), and the derived inputs: ``program_ops`` and
    ``erase_ops`` per unit and step, ``busy_ns`` (W), ``idle_ns`` (G), ``overflow_ns``.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}")
    if write_model not in WRITE_MODELS:
        raise ValueError(f"write_model must be one of {', '.join(WRITE_MODELS)}")
    if t_prog < 0 or t_bers < 0:
        raise ValueError("t_prog and t_bers must be non-negative")
    step = dict(step_inputs)
    blocking_units(dies, banks_per_die, block_unit)
    gaps = _gaps(step)
    owners = step.get("gap_layers")
    layer_count = step.get("gap_layer_count")
    if owners is not None:
        owners = np.asarray(owners)
        if owners.shape != gaps.shape or owners.dtype.kind not in "iu" or (owners < 0).any():
            raise ValueError("gap_layers must give one nonnegative layer index per idle window")
        layer_count = int(owners.max()) + 1 if layer_count is None else layer_count
        if owners.max() >= layer_count:
            raise ValueError("gap_layers contains an out-of-range layer index")
    wave = step.get("wave_banks", dies * banks_per_die)
    programs, erases = float(step.get("programs", 0) or 0), float(step.get("erases", 0) or 0)
    burst = float(step.get("burst_programs", 0) or 0)
    if programs < 0 or erases < 0 or burst < 0:
        raise ValueError("programs, erases and burst_programs must be non-negative")
    step_ns = step.get("step_ns")

    if write_model == "arrival":
        pf_prog = min(programs, max(0.0, float(step.get("prefill_programs", programs) or 0.0)))
        duty = step.get("prefill_duty")
        if duty is None:
            pf_dur = float(step.get("prefill_dur_s", 0.0) or 0.0)
            arr_rate = float(step.get("arrival_rate", 0.0) or 0.0)
            duty = min(1.0, pf_dur * arr_rate) if (pf_dur > 0 and arr_rate > 0) else 1.0
        else:
            duty = float(duty)
        if not (0.0 < duty <= 1.0):
            raise ValueError("prefill_duty must be in (0, 1]")
        if pf_prog > 0.0 and duty < 1.0 - 1e-12:
            bg = max(0.0, programs - pf_prog)
            active_prog = bg + pf_prog / duty

            def _eval_arrival(unit_name):
                a = _eval_unit(mode, gaps, active_prog, erases, burst, wave, t_prog, t_bers,
                               suspend_ns, step_ns, dies, banks_per_die, unit_name)
                b = _eval_unit(mode, gaps, bg, erases, burst, wave, t_prog, t_bers,
                               suspend_ns, step_ns, dies, banks_per_die, unit_name)
                tot = duty * a[0] + (1.0 - duty) * b[0]
                ext = duty * a[1] + (1.0 - duty) * b[1]
                worst = max(a[2], b[2])
                k_avg = duty * a[3] + (1.0 - duty) * b[3]
                m_avg = duty * a[4] + (1.0 - duty) * b[4]
                ovf = duty * a[5] + (1.0 - duty) * b[5]
                return tot, ext, worst, k_avg, m_avg, ovf

            die_res = _eval_arrival("die")
            bank_res = _eval_arrival("bank")
            total, extra, max_extra, k, m, overflow = die_res if block_unit == "die" else bank_res
            return {"extra_step_ns": total, "extra_layer_ns": _layer_delays(extra, owners, layer_count),
                    "max_step_extra_ns": max_extra,
                    "extra_step_die_ns": die_res[0], "max_step_extra_die_ns": die_res[2],
                    "extra_step_bank_ns": bank_res[0], "max_step_extra_bank_ns": bank_res[2],
                    "program_ops": k, "erase_ops": m,
                    "busy_ns": k * t_prog + m * t_bers, "idle_ns": float(gaps.sum()), "overflow_ns": overflow,
                    "write_model": "arrival", "prefill_duty": duty, "stable": math.isfinite(total)}

    die_res = _eval_unit(mode, gaps, programs, erases, burst, wave, t_prog, t_bers, suspend_ns, step_ns,
                         dies, banks_per_die, "die")
    bank_res = _eval_unit(mode, gaps, programs, erases, burst, wave, t_prog, t_bers, suspend_ns, step_ns,
                          dies, banks_per_die, "bank")
    total, extra, max_extra, k, m, overflow = die_res if block_unit == "die" else bank_res
    return {"extra_step_ns": total, "extra_layer_ns": _layer_delays(extra, owners, layer_count),
            "max_step_extra_ns": max_extra,
            "extra_step_die_ns": die_res[0], "max_step_extra_die_ns": die_res[2],
            "extra_step_bank_ns": bank_res[0], "max_step_extra_bank_ns": bank_res[2],
            "program_ops": k, "erase_ops": m,
            "busy_ns": k * t_prog + m * t_bers, "idle_ns": float(gaps.sum()), "overflow_ns": overflow,
            "stable": math.isfinite(total)}


def targeted_interference(step, operations, readers, mode, t_prog, t_bers, suspend_ns, steps):
    """Merge per-unit delay on the read path across the windows of one decode step.

    Operations are queued, so a transient burst can drain by extending this step.
    Independent units with equal load use the random residual maximum of their group.
    """
    active = operations[readers & operations.any(axis=1)]
    if not len(active):
        return 0.0
    if mode == "fifo":
        return float((active @ (t_prog, t_bers)).max()) / steps
    gaps = _gaps(step)
    delays = np.zeros_like(gaps)
    for (programs, erases), units in zip(*np.unique(active, axis=0, return_counts=True)):
        k, m = programs / steps, erases / steps
        step_ns = step["step_ns"]
        busy = k * t_prog + m * t_bers
        service = max(step_ns, math.nextafter(busy, math.inf)) if mode in ("random", "correlated") else step_ns
        extra, _ = _extra(mode, gaps, k, m, t_prog, t_bers, suspend_ns, service, int(units))
        drain = max(0.0, busy - step_ns) if mode in ("random", "correlated") else 0.0
        extra += drain / len(gaps)
        np.maximum(delays, extra, out=delays)
    return float(delays.sum())


def prefill_step_pages(prefill_events, duration_s, step_s, *, steps=None):
    """Clip the interval stream to the observation window and accumulate pages in decode steps."""
    if not (math.isfinite(duration_s) and math.isfinite(step_s) and duration_s > 0 and step_s > 0):
        raise ValueError("duration_s and step_s must be finite and positive")
    n_steps = steps if steps is not None else max(1, math.ceil(math.nextafter(duration_s / step_s, -math.inf)))
    prefill_per_step = np.zeros(n_steps)
    for start_s, end_s, pages in prefill_events:
        if not all(math.isfinite(value) for value in (start_s, end_s, pages)) or end_s < start_s or pages < 0:
            raise ValueError("prefill events require finite times in order and non-negative pages")
        if start_s == end_s:
            if 0.0 <= start_s < duration_s:
                idx = min(n_steps - 1, math.floor(start_s / step_s))
                prefill_per_step[idx] += pages
            continue
        start, end = max(0.0, start_s), min(duration_s, end_s)
        if start >= end or pages == 0:
            continue
        lo_i = math.floor(start / step_s)
        hi_i = min(n_steps - 1, math.floor(math.nextafter(end / step_s, -math.inf)))
        # Array arithmetic can promote narrower scalar dtypes differently. Keep those on the
        # scalar path, and vectorize only when there are enough double-precision steps to benefit.
        if (hi_i - lo_i >= 95
                and all(type(value) in (float, np.float64) for value in (start_s, end_s, duration_s, step_s))
                and type(pages) in (int, float, np.int64, np.float64)):
            span = end_s - start_s
            page_count = float(pages)
            for first in range(lo_i, hi_i + 1, 4096):
                stop = min(first + 4096, hi_i + 1)
                indices = np.arange(first, stop, dtype=np.float64)
                a = np.maximum(start, indices * step_s)
                b = np.minimum(end, (indices + 1) * step_s)
                overlap = b - a
                active = overlap > 0
                slots = prefill_per_step[first:stop]
                slots[active] += page_count * (overlap[active] / span)
            continue
        for i in range(lo_i, hi_i + 1):
            a = max(start, i * step_s)
            b = min(end, (i + 1) * step_s)
            if b > a:
                prefill_per_step[i] += pages * ((b - a) / (end_s - start_s))
    return prefill_per_step


# Columns used by the lifetime and page-level summaries. The first three are expected delays.
STEP_DELAY_KEYS = (
    "extra_step_ns", "extra_step_die_ns", "extra_step_bank_ns",
    "max_step_extra_ns", "max_step_extra_die_ns", "max_step_extra_bank_ns",
)


def interference_step_series(programs, step_inputs, mode, t_prog, t_bers, suspend_ns=None,
                             dies=64, banks_per_die=16, block_unit="die"):
    """Return per-step M5 delays and the equivalent constant-rate control."""
    unique, inverse = np.unique(programs, return_inverse=True)
    args = (mode, t_prog, t_bers, suspend_ns, dies, banks_per_die, block_unit)
    rows = [interference(dict(step_inputs, programs=pages), *args) for pages in unique]
    values = np.array([[row[key] for key in STEP_DELAY_KEYS] for row in rows])
    average = interference(dict(step_inputs, programs=float(np.mean(programs))), *args)
    return values[inverse, :], average


def interference_arrival_process(prefill_events, duration_s, step_s, step_inputs, mode, t_prog, t_bers,
                                 suspend_ns=None, dies=64, banks_per_die=16, block_unit="die",
                                 *, bg_programs_per_step=0.0, erases_per_step=0.0):
    """Evaluate timed prefill writes against a control with the same observed page count.

    The event bounds are half-open intervals (start, end, pages) from the page-level timeline.
    """
    if not all(math.isfinite(value) and value >= 0 for value in (bg_programs_per_step, erases_per_step)):
        raise ValueError("background programs and erases must be finite and non-negative")
    prefill_per_step = prefill_step_pages(prefill_events, duration_s, step_s)
    per_step = prefill_per_step + bg_programs_per_step
    load = {"step_ns": step_s * 1e9} | dict(step_inputs) | {"erases": erases_per_step}
    values, average = interference_step_series(per_step, load, mode, t_prog, t_bers, suspend_ns,
                                               dies, banks_per_die, block_unit)
    extra = values[:, 0]
    return {
        "steps": len(values),
        "extra_step_ns": float(extra.mean()),
        "p90_step_extra_ns": float(np.percentile(extra, 90)),
        "p99_step_extra_ns": float(np.percentile(extra, 99)),
        "max_step_extra_ns": float(values[:, 3].max()),
        "extra_step_die_ns": float(values[:, 1].mean()),
        "max_step_extra_die_ns": float(values[:, 4].max()),
        "extra_step_bank_ns": float(values[:, 2].mean()),
        "max_step_extra_bank_ns": float(values[:, 5].max()),
        "average_extra_step_ns": average["extra_step_ns"],
        "average_extra_step_die_ns": average["extra_step_die_ns"],
        "average_extra_step_bank_ns": average["extra_step_bank_ns"],
        "active_step_frac": float(np.count_nonzero(prefill_per_step > 1e-12)) / len(values),
        "prefill_programs_total": float(prefill_per_step.sum()),
        "mean_programs_per_step": float(per_step.mean()),
        "peak_programs_per_step": float(per_step.max()),
    }


def hbf_gaps(h, pre, attn, post, overlap="serial", staged=False, tail_ns=0.0):
    """HBF-idle time before each layer's read in one step, from the system model's timeline.

    ``tail_ns`` is time after the last layer (lm_head, layer overheads); it is idle for HBF and
    is added to layer 0's gap (the wrap-around to the next step). The gaps sum to TPOT - sum(h).
    """
    from ..util import parse_overlap
    mode, depth = parse_overlap(overlap)
    layers = len(h)
    if not layers:
        return []
    positive = [l for l in range(layers) if h[l] > 0]
    if mode == "ideal":
        work = sum(pre[l] + attn[l] + post[l] for l in range(layers))
        idle = max(0.0, work - sum(h)) + tail_ns
        count = max(1, len(positive))
        return [idle / count] * count
    if mode == "serial":
        # Accumulate work until a positive-length HBF read interrupts the idle window.
        gaps, idle = [], 0.0
        for l in range(layers):
            idle += pre[l]
            if h[l] > 0:
                gaps.append(idle)
                idle = 0.0
            idle += post[l] + (attn[l] if staged else max(0.0, attn[l] - h[l]))
        if gaps:
            gaps[0] += idle + tail_ns
        return gaps or [idle + tail_ns]
    r_end, c_end, gaps = 0.0, [], []
    for l in range(layers):
        before = c_end[l - 1] if l else 0.0
        start = max(r_end, c_end[l - 1 - depth] if l - 1 - depth >= 0 else 0.0)
        read_end = start + h[l]
        if h[l] > 0:
            gaps.append(start - r_end)
            r_end = read_end
        c_end.append(max(before + pre[l], read_end) + attn[l] + post[l])
    if gaps:
        gaps[0] += c_end[-1] - r_end + tail_ns
    return gaps or [c_end[-1] + tail_ns]


def _rows(path):
    with open(path, newline="") as stream:
        return list(csv.DictReader(stream))


def _float(text):
    return None if text in (None, "") else float(text)


def _infer_geometry(run_dir, topology=None, dies=None, banks_per_die=None, wave_banks=None, page_bytes=None):
    """Resolve ``(dies, banks_per_die, wave_banks, page_bytes)`` from explicit args, topology, or run_dir."""
    from ..device.config import load as load_cfg
    d_def, bpd_def, pb_def = 64, 16, 4096
    if topology is not None:
        cfg = load_cfg(topology)
        d_def, bpd_def, pb_def = cfg.hbf_dies, cfg.banks_per_die, cfg.page_bytes
    else:
        p_path = Path(run_dir) / "parameters.json"
        if p_path.is_file():
            p = json.loads(p_path.read_text())
            ch, chips = int(p.get("channels", 32)), int(p.get("chips", 2))
            d_cnt, pl = int(p.get("dies", 1)), int(p.get("planes", 16))
            pb_def = int(p.get("page_bytes", 4096))
            if d_cnt == 1 and pl == 1:
                d_def, bpd_def = ch, chips
            else:
                d_def, bpd_def = ch * chips * d_cnt, pl
    d_val = d_def if dies is None else dies
    bpd_val = bpd_def if banks_per_die is None else banks_per_die
    wb_val = d_val * bpd_val if wave_banks is None else wave_banks
    pb_val = pb_def if page_bytes is None else page_bytes
    return d_val, bpd_val, wb_val, pb_val


def _fixed_point(tpot, idle, *, mode, write_gb_s, erases_per_s, programs_per_step, erases_per_step,
                 t_prog, t_bers, suspend_ns, wave_banks, page_bytes, dies, banks_per_die, block_unit, iterations):
    minimum = 0.0
    if mode in ("random", "correlated"):
        units, width = blocking_units(dies, banks_per_die, block_unit)
        rate = (unit_ops(write_gb_s / page_bytes, wave_banks, units, width) * t_prog
                + unit_ops(erases_per_s / 1e9, wave_banks, units, width) * t_bers)
        fixed = (unit_ops(programs_per_step, wave_banks, units, width) * t_prog
                 + unit_ops(erases_per_step, wave_banks, units, width) * t_bers)
        minimum = math.nextafter(fixed / (1 - rate), math.inf) if rate < 1 else math.inf
    current, result, converged = max(tpot, minimum) if math.isfinite(minimum) else tpot, None, False
    for _ in range(iterations):
        load = {"programs": programs_per_step + write_gb_s / page_bytes * current,
                "erases": erases_per_step + erases_per_s * current / 1e9,
                "wave_banks": wave_banks, "step_ns": current, **idle}
        result = interference(load, mode, t_prog, t_bers, suspend_ns, dies, banks_per_die, block_unit)
        following = tpot + result["extra_step_ns"]
        if following < minimum - 1e-6 * tpot or not math.isfinite(following):
            break
        if abs(following - current) <= 1e-6 * tpot:
            current, converged = following, True
            break
        if following > 1e3 * tpot:
            break
        current = max(following, minimum)
    return (current if converged else math.inf), converged, load, result


def retime(run_dir, *, mode="gaps", write_gb_s=0.0, erases_per_s=0.0, programs_per_step=0.0,
           erases_per_step=0.0, t_prog=None, t_bers=None, suspend_ns=None, wave_banks=None, page_bytes=None,
           dies=None, banks_per_die=None, topology=None, block_unit="die", iterations=500):
    """interference_steps rows for a finished phase A run with the system model.

    Reports both conservative die-level blocking (OCP §11.5) and optimistic bank/plane-level
    blocking alongside tail latency ``max_step_extra_ns``. Primary columns (``tpot_m5_ns``,
    ``extra_step_ns``, ``max_step_extra_ns``) reflect ``block_unit`` (default ``die``).
    Time-driven loads (``write_gb_s``, ``erases_per_s``) scale with TPOT', so TPOT' is a fixed point
    TPOT' = TPOT + extra(load x TPOT'); step-driven loads (``*_per_step``) do not. A load that
    the idle time cannot absorb has no fixed point and gets an infinite TPOT'.
    """
    run_dir = Path(run_dir)
    params = json.loads(PARAMETERS.read_text())
    t_prog = params["program_ns"] if t_prog is None else t_prog
    t_bers = params["erase_ns"] if t_bers is None else t_bers
    dies, banks_per_die, wave_banks, page_bytes = _infer_geometry(
        run_dir, topology=topology, dies=dies, banks_per_die=banks_per_die,
        wave_banks=wave_banks, page_bytes=page_bytes)
    meta = json.loads((run_dir / "meta.json").read_text())
    system = meta.get("system") or {}
    overlap = system.get("overlap") or "serial"
    staged = overlap.startswith("prefetch") or system.get("kv_consume") == "staged"
    layers_by_step = {}
    for row in _rows(run_dir / "system_layers.csv"):
        layers_by_step.setdefault(int(row["step"]), []).append(row)
    out = []
    for step_row in _rows(run_dir / "system_steps.csv"):
        step = int(step_row["step"])
        rows = sorted(layers_by_step[step], key=lambda row: int(row["layer"]))
        kind = "est" if step_row.get("tpot_hbf_est_ns") not in (None, "") else "bound"
        tpot = float(step_row[f"tpot_hbf_{kind}_ns"])
        windows = step_row.get(f"hbf_idle_windows_{kind}")
        if windows:
            phases, gaps = zip(*json.loads(windows))
            idle = {"gaps_ns": gaps, "gap_layers": [min(p // 3, len(rows) - 1) for p in phases],
                    "gap_layer_count": len(rows)}
        else:
            gaps = [_float(row.get(f"hbf_gap_{kind}_ns")) for row in rows]
            if None in gaps:  # Legacy system reports have no scheduled gaps.
                h = [_float(row[f"hbf_{kind}_ns"]) for row in rows]
                pre, post = [float(row["pre_ns"]) for row in rows], [float(row["post_ns"]) for row in rows]
                attn = [float(row["attn_staged_ns" if staged else "attn_ns"]) for row in rows]
                gaps = hbf_gaps(h, pre, attn, post, overlap, staged)
                gaps[0] += max(0.0, tpot - sum(h) - sum(gaps))
            idle = {"gaps_ns": gaps}
        by_unit = {}
        for unit in BLOCK_UNITS:
            by_unit[unit] = _fixed_point(
                tpot, idle, mode=mode, write_gb_s=write_gb_s, erases_per_s=erases_per_s,
                programs_per_step=programs_per_step, erases_per_step=erases_per_step,
                t_prog=t_prog, t_bers=t_bers, suspend_ns=suspend_ns, wave_banks=wave_banks,
                page_bytes=page_bytes, dies=dies, banks_per_die=banks_per_die,
                block_unit=unit, iterations=iterations)
        current, converged, load, result = by_unit[block_unit]
        t_die, c_die, _, r_die = by_unit["die"]
        t_bank, c_bank, _, r_bank = by_unit["bank"]
        out.append({"step": step, "mode": mode, "tpot_ns": tpot,
                    "tpot_m5_ns": current,
                    "extra_step_ns": result["extra_step_ns"] if converged else math.inf,
                    "max_step_extra_ns": result["max_step_extra_ns"] if converged else math.inf,
                    "tpot_m5_die_ns": t_die,
                    "extra_step_die_ns": r_die["extra_step_ns"] if c_die else math.inf,
                    "max_step_extra_die_ns": r_die["max_step_extra_ns"] if c_die else math.inf,
                    "tpot_m5_bank_ns": t_bank,
                    "extra_step_bank_ns": r_bank["extra_step_ns"] if c_bank else math.inf,
                    "max_step_extra_bank_ns": r_bank["max_step_extra_ns"] if c_bank else math.inf,
                    "programs_per_step": load["programs"],
                    "erases_per_step": load["erases"], "busy_ns": result["busy_ns"], "idle_ns": result["idle_ns"],
                    "overflow_ns": result["overflow_ns"], "t_prog_ns": t_prog, "t_bers_ns": t_bers,
                    "suspend_ns": suspend_ns, "dies": dies, "banks_per_die": banks_per_die,
                    "wave_banks": wave_banks, "block_unit": block_unit, "converged": converged})
    return out


def report_lines(rows, mode, write_gb_s, erases_per_s):
    first = rows[0] if rows else {}
    dies = first.get("dies", 64)
    bpd = first.get("banks_per_die", 16)
    total_banks = dies * bpd
    lines = ["# 写入与擦除对读的干扰（M5）", "",
             f"模式 `{mode}`，写入 {write_gb_s:g} GB/s，擦除 {erases_per_s:g} 块/s，"
             f"几何 {dies} die × {bpd} bank = {total_banks:,} bank。"
             "OCP v0.7.0 没有编程或擦除挂起（suspend）；第 11.5 节要求刷新命令与读命令不同时发往同一个 die，"
             "以下同时给出按 die 阻塞（保守端）与按 bank/plane 阻塞（乐观端）两种口径的均值和单步最大额外时延。", "",
             "| Step | TPOT ms | TPOT′(die) ms | 每步额外(die) µs | 单步最大(die) µs | "
             "TPOT′(bank) ms | 每步额外(bank) µs | 单步最大(bank) µs | 每步编程页 | 每步擦除块 |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(
            f"| {row['step']} | {row['tpot_ns'] / 1e6:.3f} | "
            f"{row.get('tpot_m5_die_ns', row['tpot_m5_ns']) / 1e6:.3f} | "
            f"{row.get('extra_step_die_ns', row['extra_step_ns']) / 1e3:.1f} | "
            f"{row.get('max_step_extra_die_ns', row['max_step_extra_ns']) / 1e3:.1f} | "
            f"{row.get('tpot_m5_bank_ns', row['tpot_m5_ns']) / 1e6:.3f} | "
            f"{row.get('extra_step_bank_ns', row['extra_step_ns']) / 1e3:.1f} | "
            f"{row.get('max_step_extra_bank_ns', row['max_step_extra_ns']) / 1e3:.1f} | "
            f"{row['programs_per_step']:.1f} | {row['erases_per_step']:.3f} |"
        )
    lines += ["", "假设：", "",
              f"- 编程、擦除按波次进行；条带化写入一个波次覆盖全部 {total_banks:,} 个 bank，按 die 阻塞时每 die 阻塞一次 tPROG（或 tBERS）。",
              "- 每层读都覆盖所有 die，所以最忙的阻塞单元决定延迟。",
              "- 时间驱动的负载（GB/s、块/s）随 TPOT′ 增长，取不动点；不动点不存在时 TPOT′ 记为无穷大。",
              "- random 和 correlated 还要求每个阻塞单元的平均编程与擦除负载低于其服务容量。",
              "- tPROG、tBERS 默认值取自 hbf/configs/parameters.json（SPLASH 表 1：100 µs、1 ms）。"]
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m hbf interference",
                                     description="Re-time a finished phase A run with write/erase interference (M5).")
    parser.add_argument("run_dir", type=Path, help="run directory with system_layers.csv and system_steps.csv")
    parser.add_argument("--mode", choices=MODES, default="gaps")
    parser.add_argument("--write-gb-s", type=float, default=0.0, help="programmed bytes per second (1e9 B/s)")
    parser.add_argument("--erases-per-s", type=float, default=0.0, help="block erases per second")
    parser.add_argument("--programs-per-step", type=float, default=0.0, help="step-driven pages per step")
    parser.add_argument("--erases-per-step", type=float, default=0.0, help="step-driven block erases per step")
    parser.add_argument("--suspend-ns", type=float, help="suspend latency (suspend mode; product specific)")
    parser.add_argument("--program-ns", type=float, help="tPROG (default from hbf/configs/parameters.json)")
    parser.add_argument("--erase-ns", type=float, help="tBERS (default from hbf/configs/parameters.json)")
    parser.add_argument("--topology", help="optional topology preset (default: inferred from RUN_DIR/parameters.json)")
    parser.add_argument("--dies", type=int, help="override HBF die count")
    parser.add_argument("--banks-per-die", type=int, help="override HBF banks per die")
    parser.add_argument("--wave-banks", type=int, help="banks per write wave (default: dies * banks_per_die)")
    parser.add_argument("--block-unit", choices=BLOCK_UNITS, default="die",
                        help="primary blocking unit for tpot_m5_ns (both die and bank are always reported)")
    parser.add_argument("--output", type=Path, help="output directory (default: RUN_DIR)")
    args = parser.parse_args(argv)
    try:
        rows = retime(args.run_dir, mode=args.mode, write_gb_s=args.write_gb_s, erases_per_s=args.erases_per_s,
                      programs_per_step=args.programs_per_step, erases_per_step=args.erases_per_step,
                      t_prog=args.program_ns, t_bers=args.erase_ns, suspend_ns=args.suspend_ns,
                      wave_banks=args.wave_banks, dies=args.dies, banks_per_die=args.banks_per_die,
                      topology=args.topology, block_unit=args.block_unit)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
    output = args.output or args.run_dir
    output.mkdir(parents=True, exist_ok=True)
    with (output / "interference_steps.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "interference_report.md").write_text(
        "\n".join(report_lines(rows, args.mode, args.write_gb_s, args.erases_per_s)) + "\n")
    print((output / "interference_steps.csv").resolve())
    return rows


if __name__ == "__main__":
    main()
