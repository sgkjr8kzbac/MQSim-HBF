"""Closed-form steady-state endurance model (M4a)."""
import math

import numpy as np

from .geometry import (CAUSES, DAY, POLICIES, Device, erase_amp,
                       sci, threshold_steps, validate_lifetime_policy)
from .interference import MODES as M5_MODES, interference

def _pages(geometry, tokens):
    return float(geometry.stored_pages(np.array([int(round(tokens))]))[0])


def _written(geometry, c0, c1):
    c0_i, c1_i = int(round(c0)), int(round(c1))
    if hasattr(geometry, "written_pages"):
        return float(geometry.written_pages(np.array([c0_i]), np.array([c1_i]))[0])
    return max(0.0, _pages(geometry, c1_i) - _pages(geometry, c0_i))


def _dead(geometry, c0, c1):
    if not hasattr(geometry, "dead_pages"):
        return 0.0
    return float(geometry.dead_pages(np.array([int(round(c0))]), np.array([int(round(c1))]))[0])


def _request_chunks(geometry, w, *, sessions, calls, h0, n_in, n_out, prefix, rho, ppb, read_mult, call_s,
                    hbm_out):
    """Chunks of one request (or session) and its dead pages.

    A chunk is (pages, cause, block reads over the chunk's life, life in s). Session data written in
    call k is read in every later call; a request's pages are read for its whole output.
    """
    chunks = []
    dead_total = 0.0
    if sessions:
        history = 0.0
        for k in range(calls):
            fresh = h0 + n_in if k == 0 else n_in
            pre = (min(_written(geometry, history, history + fresh), _pages(geometry, history + fresh))
                   if history > 0 else _written(geometry, 0, fresh))
            dec = _written(geometry, history + fresh, history + fresh + n_out)
            if history > 0:
                dead_total += _dead(geometry, history, history + fresh)
            dead_total += _dead(geometry, history + fresh, history + fresh + n_out)
            later = calls - 1 - k
            reads = (later + 1) * n_out * rho + later * ppb * read_mult
            life = (later + 1) * (call_s + w.think_s) + w.retain_s
            chunks.append((pre, "prefill", reads, life))
            if not hbm_out:
                chunks.append((dec, "decode", reads - n_out / 2 * rho, life))
            history += fresh + n_out
    else:
        hit = w.prefix_share
        pre_hit = (min(_written(geometry, prefix, prefix + n_in), _pages(geometry, prefix + n_in))
                   if hit else 0.0)
        own = hit * pre_hit + (1 - hit) * _written(geometry, 0, n_in)
        dec_hit = _written(geometry, prefix + n_in, prefix + n_in + n_out) if hit else 0.0
        dec = hit * dec_hit + (1 - hit) * _written(geometry, n_in, n_in + n_out)
        dead_hit = _dead(geometry, prefix + n_in, prefix + n_in + n_out) if hit else 0.0
        dead_total = hit * dead_hit + (1 - hit) * _dead(geometry, n_in, n_in + n_out)
        life = call_s + w.retain_s
        chunks.append((own, "prefill", n_out * rho, life))
        if not hbm_out and dec > 0:
            chunks.append((dec, "decode", n_out * rho, life))
        if hbm_out:
            dead_total = min(dead_total, own)
    return chunks, dead_total


def validate_analytic_workload(workload):
    if workload.arrival == "closed":
        return
    rate = workload.rate
    if rate is None or not math.isfinite(rate) or rate <= 0:
        raise ValueError("The analytic model needs a finite, positive arrival rate. "
                         "Use the event simulation for a request trace with zero time span.")


def analytic(geometry, clock, workload, device=None, *, policy="packed", x_values=(1e6,), pe_limits=(1e4, 1e5, 1e6),
             share=1.0, hot=1.0, retention_s=86400.0, prefix_reads="per_request", t_prog=100000.0,
             t_bers=1000000.0, m5="gaps", suspend_ns=None, block_unit="die", stacks=1, align="row"):
    """Steady-state rows per stack, one per X, for a closed-loop or Poisson workload (design-B section 3).

    * Rate: closed loop keeps ``concurrency / stacks`` requests (sessions for an agentic workload)
      in flight per stack; lambda = B / (out x T), T = Clock TPOT at the mean decode context.
    * Pages per request P_r = L H sum_t floor(w_t / tpp_t) (full pages; partial pages die in HBM).
    * Read disturb: rho = ppb x share x hot block reads per decode step; a page read for s steps is
      refreshed floor(s rho / X) times. For a request all its pages get its own s = out
      (conservative: generated pages are counted as if present from the start). Session data
      written in call k is read in every later call (out steps each, plus one prefill read).
    * Retention: data alive longer than T_ret is rewritten floor(life / T_ret) times.
    * P/E per block per day = programs x erase amplification x 86,400 / C (ideal wear levelling,
      the spec's AVGPEC, section 5.9.2.18).
    """
    device = device or Device()
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {', '.join(POLICIES)}")
    validate_lifetime_policy(geometry, policy)
    validate_analytic_workload(workload)
    if m5 not in M5_MODES + ("off",):
        raise ValueError(f"m5 must be one of {', '.join(M5_MODES + ('off',))}")
    page, ppb = device.page_bytes, device.pages_per_block
    seg_banks, seg_pages, capacity = device.segment_banks, device.segment_pages, device.capacity_pages
    read_mult = float(getattr(geometry, "read_multiplier", 1.0))
    rho = ppb * share * hot * read_mult
    w = workload
    n_in, n_out = w.input.mean(), w.output.mean()
    sessions = w.sessions
    calls = w.calls if sessions else 1
    h0 = w.history.mean() if sessions and w.history is not None else 0.0
    prefix = w.prefix_tokens if w.prefix_share else 0
    hbm_out = policy == "hbm_decode"
    if sessions:
        ctx = h0 + n_in + (calls - 1) / 2 * (n_in + n_out) + n_out / 2
    else:
        ctx = w.prefix_share * prefix + n_in + n_out / 2
    active = w.concurrency / stacks if w.arrival == "closed" else None
    b = max(1, math.ceil(active - 1e-9)) if active is not None else 1

    def step_of(batch):
        parts = (np.arange(batch) % device.parts) if device.parts > 1 else None
        return clock.step(np.full(batch, int(round(ctx))), parts, seg_banks if parts is not None else None,
                          np.full(batch, int(n_out / 2)) if hbm_out else None)

    for _ in range(40):
        step = step_of(b)
        tpot = step.tpot_ns / 1e9
        call_s = n_out * tpot
        if active is not None:
            new_b = max(1, round(active * call_s / (call_s + w.think_s))) if sessions else b
        else:  # at most max_batch decode at once, as in the event simulation
            new_b = min(w.max_batch, max(1, round(w.rate / stacks * calls * call_s)))
        if new_b == b:
            break
        b = new_b
    else:  # no fixed point in 40 rounds (e.g. b alternates): time the batch that is reported
        step = step_of(b)
        tpot = step.tpot_ns / 1e9
        call_s = n_out * tpot
    if active is not None:
        calls_per_s = active / (call_s + w.think_s) if sessions else b / call_s
    elif w.rate / stacks * calls * call_s > w.max_batch:  # overloaded: max_batch slots set the served rate
        calls_per_s = b / call_s
    else:
        calls_per_s = w.rate / stacks * calls
    entry_rate = calls_per_s / calls
    tokens_per_s = calls_per_s * n_out

    # Chunks of one request (or session): (pages, cause, block reads over the chunk's life, life in s).
    chunks, dead_total = _request_chunks(geometry, w, sessions=sessions, calls=calls, h0=h0, n_in=n_in, n_out=n_out,
                                         prefix=prefix, rho=rho, ppb=ppb, read_mult=read_mult, call_s=call_s,
                                         hbm_out=hbm_out)
    host_pages = sum(chunk[0] for chunk in chunks)
    rows = []
    for x in x_values:
        rd = ret = numerator = 0.0
        for pages, _, reads, life in chunks:
            rd += math.floor(reads / x + 1e-9) * pages
            numerator += reads * pages
            ret += math.floor(life / retention_s + 1e-9) * pages if retention_s else 0.0
        prefix_rd = prefix_ret = 0.0
        if prefix and w.prefix_groups:
            p_pages = _pages(geometry, prefix)
            weights = 1.0 / np.arange(1, w.prefix_groups + 1) ** w.zipf
            for p in weights / weights.sum():
                readers = b * w.prefix_share * p
                k = readers if prefix_reads == "per_request" else min(1.0, readers)
                per_s = k * rho / tpot + calls_per_s * w.prefix_share * p * ppb * read_mult  # decode + prefill reads
                prefix_rd += p_pages * per_s / x
                numerator += p_pages * per_s / entry_rate
            prefix_ret = w.prefix_groups * p_pages / retention_s if retention_s else 0.0
        rates = dict.fromkeys(CAUSES, 0.0)
        rates["prefill"] = entry_rate * sum(c[0] for c in chunks if c[1] == "prefill")
        rates["decode"] = entry_rate * sum(c[0] for c in chunks if c[1] == "decode")
        rates["refresh_rd"] = entry_rate * rd + prefix_rd
        rates["refresh_ret"] = entry_rate * ret + prefix_ret
        if align == "row" and policy in ("packed", "hbm_decode", "vllm_pool"):
            rates["padding"] = entry_rate * (seg_banks - 1) / 2  # prompts start on a row
        amp = erase_amp(host_pages, seg_pages) if policy == "dedicated" else 1.0
        refreshes = rd / host_pages if host_pages else 0.0
        programs = sum(rates.values())
        pe_day = programs * amp * DAY / capacity
        kv = rates["prefill"] + rates["decode"]
        m5_row = {"extra_step_ns": 0.0, "max_step_extra_ns": 0.0,
                  "extra_step_die_ns": 0.0, "max_step_extra_die_ns": 0.0,
                  "extra_step_bank_ns": 0.0, "max_step_extra_bank_ns": 0.0}
        if m5 != "off":
            m5_row = interference({"programs": programs * tpot, "erases": programs * amp / ppb * tpot,
                                   "wave_banks": seg_banks, **step.interference_gaps, "step_ns": step.tpot_ns},
                                  m5, t_prog, t_bers, suspend_ns,
                                  dies=device.effective_dies, banks_per_die=device.effective_banks_per_die,
                                  block_unit=block_unit)
        row = {"workload": w.name, "policy": policy, "partition": device.partition, "pages_per_block": ppb,
               "x": x, "stacks": stacks, "mean_batch": b, "mean_context": ctx, "mean_tpot_ms": tpot * 1e3,
               "tpot_m5_ms": (step.tpot_ns + m5_row["extra_step_ns"]) / 1e6,
               "max_step_extra_ms": m5_row["max_step_extra_ns"] / 1e6,
               "tpot_m5_die_ms": (step.tpot_ns + m5_row["extra_step_die_ns"]) / 1e6,
               "max_step_extra_die_ms": m5_row["max_step_extra_die_ns"] / 1e6,
               "tpot_m5_bank_ms": (step.tpot_ns + m5_row["extra_step_bank_ns"]) / 1e6,
               "max_step_extra_bank_ms": m5_row["max_step_extra_bank_ns"] / 1e6,
               "req_per_s": calls_per_s,
               "tokens_per_s": tokens_per_s, "pages_per_request": host_pages / calls,
               "dead_pages_per_request": dead_total / calls,
               "kv_bytes_per_token": geometry.hbf_token_bytes,
               "hbm_bytes_per_request": float(geometry.hbm_bytes(np.array([int(round(ctx))]))[0]),
               "threshold_steps": threshold_steps(x, ppb, share, hot * read_mult),
               "refreshes_per_request": refreshes, "kv_write_gb_s": kv * page / 1e9}
        row |= {f"{cause}_gb_s": rates[cause] * page / 1e9 for cause in CAUSES}
        refresh = rates["refresh_rd"] + rates["refresh_ret"] + rates["replay"]
        row |= {"program_gb_s": programs * page / 1e9,
                "program_bw_share": programs * page / (device.banks * page / (t_prog / 1e9)),
                "wa": programs / kv if kv else None, "erase_amp": amp,
                "erase_wa": programs * amp / kv if kv else None,
                "refresh_to_kv": refresh / kv if kv else None, "erases_per_s": programs * amp / ppb,
                "avg_pec_per_day": pe_day, "max_pec_per_day": pe_day}
        for limit in pe_limits:
            row[f"days_to_limit_avg@{sci(limit)}"] = limit / pe_day if pe_day else math.inf
        for limit in pe_limits:
            row[f"days_to_limit_max@{sci(limit)}"] = limit / pe_day if pe_day else math.inf
        row["pe_per_mtok"] = pe_day / (tokens_per_s * DAY / 1e6) if tokens_per_s else None
        row["break_even_x"] = numerator * entry_rate / kv if kv else None
        partial = geometry.partial_pages() * page
        row["staging_peak_mib"] = (b * partial + seg_banks * page
                                   + (b * n_out * geometry.token_bytes if hbm_out else 0)) / 2 ** 20
        row["pending_units_per_channel"] = b * geometry.partial_pages() / device.effective_host_channels
        row["unit_open_s"] = max(geometry.tpp) * tpot
        row["replay_buffer_mib"] = 0.0
        row["legal"] = policy != "vllm_pool"
        rows.append(row)
    return rows
