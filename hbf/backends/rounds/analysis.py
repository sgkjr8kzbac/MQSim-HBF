"""Mechanism analysis: read rounds and plane utilization of each layer, without running MQSim.

A decode step reads its layers one after another, so every (step, layer) group of reads is
treated as an independent burst. In one *read round* each plane senses one page. The number of
rounds a group needs depends on how its pages land on the planes and on the plane organization:

* ``group = 1`` - independent planes. Every plane senses any block and page in a round, as the
  OCP HBF spec (per-bank sense ordering) and SPLASH assume. A plane holding ``L`` wanted pages
  needs ``L`` rounds.
* ``group = g > 1`` - lock-step groups of ``g`` planes in one die (FlashAccel's megaplanes;
  MQSim's upstream same-page rule behaves the same after a prefill). All planes of a group sense the same offset in a round, so
  a group needs one round per distinct offset it must read, and every plane of the group senses
  in that round whether it holds a wanted page or not.

Pages are placed on planes by MQSim's CWDP static mapping (``Config.physical``). The *offset* of
a page inside its plane has two models:

* ``static`` (default) - the OCP HBF spec: the address alone decides bank, die, block and page
  (section 4.6, Figure 4; consecutive writes without skipping, section 5.4.1; no page-level FTL,
  section 11.4), so the offset is ``lpa // units``. The data is assumed to be resident.
* ``mqsim`` - MQSim's allocation (``placement``): each plane fills its pages in trace order, at
  every write and at the first read of an LPA that was never written. With ``--prefill`` (whole
  span in address order) it equals ``static``; without it, sparse reads get compact first-touch
  offsets that the spec does not allow (it answers such reads with error 0x7).

A layer larger than ``Config.batch_pages`` is split into sub-batches that MQSim serves one after
another; ``batch_rounds`` sums the rounds of the sub-batches and is the figure to compare with
MQSim, while ``rounds`` treats the whole layer as one burst.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import ceil, isfinite

from ...frontend.pages import BURST_BYTES


def plane_geometry(cfg):
    """HBF dies and planes per die of a topology.

    With one die and one plane per MQSim chip (the chip-as-plane setup), a channel is one HBF die
    and its chips are that die's planes. Otherwise MQSim's own (channel, chip, die) is the die.
    """
    if cfg.dies == cfg.planes == 1:
        return cfg.channels, cfg.chips
    return cfg.channels * cfg.chips * cfg.dies, cfg.planes


def locate(cfg, lpa, offsets=None):
    """(die, plane in die, offset in plane) of an LPA.

    ``offsets`` maps LPAs to their offset in the plane (see ``placement``). Without it the offset
    is ``lpa // units``, the rank of the LPA among its plane's LPAs when a layout that starts at
    LPA 0 is written in LPA order.
    """
    channel, chip, die, plane = cfg.physical(lpa)
    offset = lpa // cfg.units if offsets is None else offsets[lpa]
    if cfg.dies == cfg.planes == 1:
        return channel, chip, offset
    return (channel * cfg.chips + chip) * cfg.dies + die, plane, offset


def placement(cfg, batches):
    """Offset of every LPA in its plane as MQSim allocates it.

    MQSim takes the next page of the plane's write frontier at every write (out of place) and at
    the first read of an unwritten LPA (online_create_entry_for_reads), in trace order. The
    schedule only accepts prefill writes, which precede the reads of their layer, so these final
    offsets are also the ones that every read sees.
    """
    offsets, used = {}, Counter()
    for batch in batches:
        for req in batch.requests:
            if req.op == "W" or req.lpa not in offsets:
                unit = cfg.unit(req.lpa)
                offsets[req.lpa] = used[unit]
                used[unit] += 1
    return offsets


def check_group(cfg, group):
    _, per_die = plane_geometry(cfg)
    if type(group) is not int or group < 1 or per_die % group:
        raise ValueError(f"Lock-step group of {group} planes must divide {per_die} planes per die")


MOCS_VALUES = (1,) + tuple(2 ** k for k in range(8, 15))  # OCP register: 1 or 256 ... 16,384
READ_UNITS = ("page", "wanted")
HOST_ORDERS = ("fcfs", "trigger")
GROUP_SENSES = ("arrived", "whole")
# System read throughput per UCIe module and direction, OCP sections 5.1.2.1-5.1.2.3 (GB/s).
UCIE_GRADES = {1: 48, 2: 94, 3: 188}  # grade 1 allows at most 8 modules (0.384 TB/s), 2 and 3 up to 16
UCIE_MAX_HOST_CHANNELS = {1: 8, 2: 16, 3: 16}


def check_protocol(cfg, protocol):
    """Validate host protocol options against the device topology (OCP section 5.1.2.1-5.1.2.3)."""
    if protocol is None or protocol.ucie_grade is None:
        return
    limit = UCIE_MAX_HOST_CHANNELS[protocol.ucie_grade]
    if cfg.host_channels > limit:
        raise ValueError(f"UCIe speed grade {protocol.ucie_grade} supports at most {limit} host channels "
                         f"(OCP section 5.1.2.1); topology has {cfg.host_channels}")


@dataclass(frozen=True)
class Protocol:
    """Host protocol limits on read concurrency (OCP HBF v0.7.0).

    * ``mocs`` - Maximum Outstanding Commands Selected of a host channel's base-die command queue
      (MOCS Selected in the BUCC register, section 5.9.2.3; the supported values in section 5.9.2.1
      are 1 or a power of two from 256 to 16,384). ``None`` (the default) sets no credit limit, so
      the link bound or the other options can be studied alone.
    * ``read_burst`` - burst reads supported (product option, BCS bit). Without them every read is
      one 64 B command, so a whole 4 KiB page takes 64 commands (section 5.3.1, item 1); with them
      one command reads a contiguous run of up to 64 units of 64 B inside one page (section 4.1).
    * ``read_unit`` - ``page`` reads the whole 4 KiB page; ``wanted`` reads only the 64 B units
      that hold wanted tokens.
    * ``host_order`` - ``fcfs`` queues all commands of a page at once, as HBF-EventLab's default
      host does, so the admitted ones hold credits while the page is sensed (commands that did not
      fit follow as cache hits); ``trigger`` first sends one 64 B
      read per page to start the sense and the rest after the data reached the bank's cache
      buffer, where they are served at once as cache hits (section 5.3.1, items 5a, 7 and 8).
      The spec allows both; ``trigger`` needs only one credit per page during the sense.
    * ``group_sense`` - lock-step groups only (``group > 1``), a modelling assumption that neither
      the spec nor HBF-EventLab settles: ``arrived`` (default) senses the pages of an offset whose
      commands have arrived, so pages whose commands did not fit wait for another group sense of
      that offset; ``whole`` senses every plane of the group at that offset as soon as one command
      arrives (a megaplane), so the other pages are cache hits and a ``trigger`` host needs one
      command per offset. With independent planes both give the same rounds.
    * ``ucie_grade`` - optional speed grade 1-3 for a per-stack link bound: each host channel moves
      at most 48, 94 or 188 GB/s of read data, so a round of tR carries at most that much.
    * ``shared_link_gb_s`` - optional aggregate link bandwidth cap (GB/s) shared across all stacks
      (e.g. HBF stacks daisy-chained behind HBM).
    """
    mocs: int | None = None
    read_burst: bool = False
    read_unit: str = "page"
    host_order: str = "fcfs"
    ucie_grade: int | None = None
    group_sense: str = "arrived"
    shared_link_gb_s: float | None = None

    def __post_init__(self):
        if self.mocs is not None and self.mocs not in MOCS_VALUES:
            raise ValueError(f"MOCS must be one of {MOCS_VALUES} (OCP capability register)")
        if self.read_unit not in READ_UNITS or type(self.read_burst) is not bool:
            raise ValueError(f"read_unit must be one of {READ_UNITS}")
        if self.host_order not in HOST_ORDERS:
            raise ValueError(f"host_order must be one of {HOST_ORDERS}")
        if self.group_sense not in GROUP_SENSES:
            raise ValueError(f"group_sense must be one of {GROUP_SENSES}")
        if self.ucie_grade is not None and self.ucie_grade not in UCIE_GRADES:
            raise ValueError("ucie_grade must be 1, 2 or 3 (OCP section 5.1.2)")
        if self.shared_link_gb_s is not None and (
            type(self.shared_link_gb_s) not in (int, float)
            or not isfinite(self.shared_link_gb_s) or self.shared_link_gb_s <= 0
        ):
            raise ValueError("shared_link_gb_s must be a positive finite number")

    def commands(self, cfg, req):
        """Read commands one page request needs in total."""
        if self.read_unit == "page":
            return 1 if self.read_burst else cfg.page_bytes // BURST_BYTES
        return req.burst_runs if self.read_burst else req.burst_bytes // BURST_BYTES

    def sensing_credits(self, cfg, req):
        """Credits the page holds while its sense is pending."""
        return 1 if self.host_order == "trigger" else self.commands(cfg, req)

    def read_bytes(self, cfg, req):
        return cfg.page_bytes if self.read_unit == "page" else req.burst_bytes


def protocol_rounds(cfg, reads, group, offsets, protocol):
    """Read rounds when each host channel can hold at most ``mocs`` outstanding commands.

    A round senses at most one offset per lock-step group (one page per bank for ``group = 1``) and,
    per host channel, admits at most ``mocs`` credits. A page whose commands are admitted, even only
    some of them, is sensed in that round and takes min(its sensing credits, credits left); the
    commands that did not fit enter after the sense and are served from the bank's cache buffer
    (section 5.3.1, items 5a and 7), which takes no sensing round. HBF-EventLab confirms it for
    single pages: with MOCS = 1, eight pages of one host channel took eight senses and 504 cache
    hits (33.2 us), not 512 rounds; with MOCS 256, seven pages of 40 commands each took one wave.
    Lock-step groups follow ``Protocol.group_sense``. Cache hits are taken as free: their round
    trips (63 per page at MOCS 1) are not counted.

    Rounds are scheduled greedily per host channel, longest group queue first: with equal credits
    ``c`` per item this reaches max(longest queue, ceil(items / ceil(MOCS / c))); otherwise it is an
    achievable upper bound. The model treats a round as one tR and releases all credits at its end,
    so it is approximate: HBF-EventLab, which frees each credit when its response is delivered,
    fits slightly more pages per wave under ``fcfs``.

    Returns (rounds, credit-bound rounds, total commands, link-bound rounds). The credit bound is
    ceil(units / k) for the units a credit admits (pages, or whole offsets with ``whole``), where k
    is one more than the number of the cheapest units whose credits sum to less than MOCS.
    """
    check_protocol(cfg, protocol)
    whole = group > 1 and protocol.group_sense == "whole"
    queues = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    commands = 0
    data = defaultdict(int)
    total_data = 0
    for req in reads:
        stack_idx, _ = cfg.stack_and_local(req.lpa)
        die, plane, offset = locate(cfg, req.lpa, offsets)
        host = stack_idx * cfg.host_channels + cfg.host_channel(req.lpa)
        queues[host][die, plane // group][offset].append(
            protocol.commands(cfg, req) if whole else protocol.sensing_credits(cfg, req))
        commands += protocol.commands(cfg, req)
        rb = protocol.read_bytes(cfg, req)
        data[host] += rb
        total_data += rb
    rounds = credit = 0
    for groups in queues.values():
        for items in groups.values():
            for offset, pages in items.items():
                if whole:  # one sense covers the offset: a single unit (one trigger command)
                    items[offset] = [1 if protocol.host_order == "trigger" else sum(pages)]
        costs = sorted(cost for items in groups.values() for pages in items.values() for cost in pages)
        spent = per_round = 0
        limit = float("inf") if protocol.mocs is None else protocol.mocs
        while per_round < len(costs) and spent < limit:
            spent += costs[per_round]
            per_round += 1
        credit = max(credit, -(-len(costs) // per_round))
        pending = {key: [list(pages) for _, pages in sorted(items.items())] for key, items in groups.items()}
        count = 0
        while pending:
            budget = limit
            for key in sorted(pending, key=lambda k: -len(pending[k])):
                if budget == 0:
                    break
                pages = pending[key][0]  # this round senses the head offset of the group
                while pages and budget:
                    budget -= min(pages.pop(0), budget)  # sensed; commands that did not fit are cache hits
                if not pages:
                    pending[key].pop(0)
                    if not pending[key]:
                        del pending[key]
            count += 1
        rounds = max(rounds, count)
    link = 0
    if protocol.ucie_grade is not None and data:
        per_round = UCIE_GRADES[protocol.ucie_grade] * cfg.read_ns  # GB/s x ns = bytes
        link = -(-max(data.values()) // per_round)
    if protocol.shared_link_gb_s is not None and total_data:
        link = max(link, ceil(total_data / (protocol.shared_link_gb_s * cfg.read_ns)))
    return rounds, credit, commands, link


STEP_KEYS = ("pages", "rounds", "batch_rounds", "min_rounds", "channel_rounds", "sensed_pages", "useful_bytes",
             "burst_bytes")
PROTOCOL_KEYS = ("commands", "credit_rounds", "link_rounds", "protocol_rounds")


TIMING_KEYS = ("est_ns", "est_batches_ns", "bound_ns", "t_balanced_ns", "t_imbalance_ns", "t_protocol_ns",
               "t_channel_ns", "t_overhead_ns", "attended_tokens", "attended_elements", "hbf_elements", "hbm_bytes",
               "dequant_ops")


def summarize(layers, protocol=None, timing=False):
    """Per-step totals of layer rows ordered by plane organization, then (step, layer).

    Timing columns sum over layers (a step reads its layers one after another); an estimate that
    is missing for any layer leaves the step's estimate empty.
    """
    keys = STEP_KEYS + (PROTOCOL_KEYS if protocol is not None else ()) + (TIMING_KEYS if timing else ())
    totals = {}
    for row in layers:
        total = totals.setdefault((row["group"], row["step"]), {
            "group": row["group"], "step": row["step"], "planes": row["planes"], "layers": 0, **dict.fromkeys(keys, 0)})
        total["layers"] += 1
        for key in keys:
            total[key] = None if total[key] is None or row[key] is None else total[key] + row[key]
    steps = list(totals.values())
    for total in steps:
        # A step with HBM-tier reads only has no HBF pages (numpy engine with tiered tensors).
        total["utilization"] = total["pages"] / (total["rounds"] * total["planes"]) if total["rounds"] else None
        total["balance_loss"] = total["rounds"] / total["min_rounds"] if total["min_rounds"] else None
        total["sense_amplification"] = total["sensed_pages"] / total["pages"] if total["pages"] else None
        if protocol is not None:
            total["protocol_utilization"] = (total["pages"] / (total["protocol_rounds"] * total["planes"])
                                             if total["protocol_rounds"] else None)
    return steps


def _group_rounds(cfg, placed, group, part=slice(None)):
    """(rounds, sensed pages, active planes) of the pages ``part`` of a layer, as ``analyze_group``."""
    np = _numpy()
    dies, per_die = plane_geometry(cfg)
    die, plane, offset = placed.die[part], placed.plane[part], placed.offset[part]
    if not len(die):
        return 0, 0, 0
    if cfg.stacks > 1 and placed.stack is not None:
        die = placed.stack[part] * dies + die
    if group == 1:
        counts = np.bincount(die * per_die + plane)
        return int(counts.max()), len(die), int(np.count_nonzero(counts))
    span = int(offset.max()) + 1
    needed = np.unique((die * (per_die // group) + plane // group) * span + offset)
    active = int(np.unique(die * per_die + plane).size)
    return int(np.bincount(needed // span).max()), group * len(needed), active


def _protocol_part(cfg, pages, placed, group, protocol, part):
    """``protocol_rounds`` of one sub-batch: closed form for independent planes with equal credits
    per host channel (greedy longest-queue-first reaches max(longest bank queue, ceil(n / k))),
    otherwise the reference scheduler on rebuilt requests."""
    check_protocol(cfg, protocol)
    np = _numpy()
    from ...frontend.pages import Request
    useful, burst, runs = pages.useful[part], pages.burst[part], pages.runs[part]
    if not len(useful):
        return 0, 0, 0, 0
    if protocol.read_unit == "page":
        commands = np.full(len(useful), 1 if protocol.read_burst else cfg.page_bytes // BURST_BYTES, dtype=np.int64)
        data = np.full(len(useful), cfg.page_bytes, dtype=np.int64)
    else:
        commands = runs if protocol.read_burst else burst // BURST_BYTES
        data = burst
    credits = np.ones_like(commands) if protocol.host_order == "trigger" else commands
    host = placed.host[part]
    if cfg.stacks > 1 and placed.stack is not None:
        host = placed.stack[part] * cfg.host_channels + host
    link = 0
    if protocol.ucie_grade is not None and len(host):
        per_round = UCIE_GRADES[protocol.ucie_grade] * cfg.read_ns
        link = -(-int(np.bincount(host, data).max()) // per_round)
    if protocol.shared_link_gb_s is not None and len(data):
        link = max(link, ceil(int(data.sum()) / (protocol.shared_link_gb_s * cfg.read_ns)))
    total = int(commands.sum())
    order = np.argsort(host, kind="stable")
    _, starts = np.unique(host[order], return_index=True)
    low = np.minimum.reduceat(credits[order], starts)
    high = np.maximum.reduceat(credits[order], starts)
    if group != 1 or (low != high).any():
        reads = [Request(int(lpa), "R", int(u), int(b), int(r))
                 for lpa, u, b, r in zip(pages.lpa[part], useful, burst, runs)]
        rounds, credit, _, _ = protocol_rounds(cfg, reads, group, None, protocol)
        return rounds, credit, total, link
    dies, per_die = plane_geometry(cfg)
    die = placed.die[part]
    if cfg.stacks > 1 and placed.stack is not None:
        die = placed.stack[part] * dies + die
    bank = die * per_die + placed.plane[part]
    sizes = np.diff(np.append(starts, len(order)))
    rounds = credit = 0
    for start, size, cost in zip(starts.tolist(), sizes.tolist(), low.tolist()):
        longest = int(np.bincount(bank[order[start:start + size]]).max())
        per_round = size if protocol.mocs is None else min(size, -(-protocol.mocs // cost))
        needed = -(-size // per_round)
        rounds, credit = max(rounds, longest, needed), max(credit, needed)
    return rounds, credit, total, link


def analyze_pages(cfg, pages, groups=(1,), protocol=None, timing=True):
    """``analyze`` on ``LayerPages`` (numpy engine, static placement): identical rows and totals.

    A layer whose reads are all HBM-tier has no HBF pages and no row, as in ``analyze``; with
    ``timing`` it keeps a zero row so that the system model sees every layer.

    ``timing`` appends the read-time columns of ``hbf.backends.rounds.timing`` to every row (device view: the
    whole layer as one burst; ``est_batches_ns`` sums MQSim's sub-batches instead), the demand
    columns that the system model reads, and each step's largest per-block read count.
    """
    from ...device.address import block_ids, check_host_channels, place
    from ...frontend.pages import group_subbatches
    np = _numpy()
    for group in groups:
        check_group(cfg, group)
    if protocol is not None:
        check_host_channels(cfg)
        check_protocol(cfg, protocol)
    dies, per_die = plane_geometry(cfg)
    total_planes = dies * per_die * cfg.stacks
    limit = cfg.batch_pages
    rows = {group: [] for group in groups}
    block_reads, reads, current = {}, None, None
    for layer in pages:
        if not len(layer) and not timing:
            continue  # HBM-tier reads only: no HBF row, as the reference engine (timing rows keep it)
        placed = place(cfg, layer.lpa)
        if timing:
            if layer.step != current:  # pages arrive in step order: keep only each step's maximum
                if reads is not None:
                    block_reads[current] = int(reads.max())
                current, reads = layer.step, np.zeros(cfg.total_units * cfg.blocks_per_plane, dtype=np.int64)
            np.add.at(reads, block_ids(cfg, placed), 1)
        count = len(layer)
        if layer.subbatch is None:
            parts = [slice(start, start + limit) for start in range(0, count, limit)]
        else:
            _, parts = group_subbatches(layer.subbatch)
        if count:
            ch_idx = (placed.stack * cfg.channels + placed.channel
                      if cfg.stacks > 1 and placed.stack is not None else placed.channel)
            channel_max = int(np.bincount(ch_idx).max())
        else:
            channel_max = 0
        useful, bursts = int(layer.useful.sum()), int(layer.burst.sum())
        for group in groups:
            rounds, senses, active = _group_rounds(cfg, placed, group)
            best = -(-count // total_planes)
            row = {
                "step": layer.step, "layer": layer.layer, "group": group, "planes": total_planes, "pages": count,
                "active_planes": active, "rounds": rounds, "min_rounds": best,
                "channel_rounds": -(-channel_max * cfg.transfer_ns // cfg.read_ns),
                "utilization": count / (rounds * total_planes) if rounds else None,
                "balance_loss": rounds / best if rounds else None,
                "sensed_pages": senses, "sense_amplification": senses / count if count else None,
                "useful_bytes": useful, "page_bytes": count * cfg.page_bytes, "burst_bytes": bursts,
                "read_amplification": count * cfg.page_bytes / useful if useful else None,
                "transfer_amplification": bursts / useful if useful else None,
                "subbatches": len(parts),
                "batch_rounds": sum(_group_rounds(cfg, placed, group, part)[0] for part in parts),
            }
            protocol_parts = None
            if protocol is not None:
                protocol_parts = [_protocol_part(cfg, layer, placed, group, protocol, part) for part in parts]
                row["commands"] = sum(item[2] for item in protocol_parts)
                row["credit_rounds"] = sum(item[1] for item in protocol_parts)
                row["link_rounds"] = sum(item[3] for item in protocol_parts)
                row["protocol_rounds"] = sum(max(item[0], item[3]) for item in protocol_parts)
                row["protocol_utilization"] = (row["pages"] / (row["protocol_rounds"] * row["planes"])
                                               if row["protocol_rounds"] else None)
            if timing:
                row.update(_timing_columns(cfg, layer, placed, group, protocol, parts, protocol_parts,
                                           row, channel_max))
            rows[group].append(row)
    layers = [row for group in groups for row in rows[group]]
    if reads is not None:
        block_reads[current] = int(reads.max())
    steps = summarize(layers, protocol, timing)
    if timing:
        for total in steps:
            total["max_block_reads"] = block_reads[total["step"]]
    return layers, steps


def _timing_columns(cfg, layer, placed, group, protocol, parts, protocol_parts, row, channel_max):
    """Read-time columns of one layer row (see ``hbf.backends.rounds.timing``)."""
    from .timing import command_ns, estimate_ns
    np = _numpy()
    rounds = row["rounds"]
    effective, bottleneck, link_ns = rounds, "bank", 0
    if protocol is not None:
        sensed, _, _, link = _protocol_part(cfg, layer, placed, group, protocol, slice(None))
        effective = max(sensed, link)
        if effective > rounds:
            bottleneck = "link" if link >= sensed else "credit"
        if (protocol.ucie_grade is not None or protocol.shared_link_gb_s is not None) and len(layer):
            data = (np.full(len(layer), cfg.page_bytes, dtype=np.int64) if protocol.read_unit == "page"
                    else layer.burst)
            if protocol.ucie_grade is not None:
                host_idx = (placed.stack * cfg.host_channels + placed.host
                            if cfg.stacks > 1 and placed.stack is not None else placed.host)
                link_ns = -(-int(np.bincount(host_idx, data).max()) // UCIE_GRADES[protocol.ucie_grade])
            if protocol.shared_link_gb_s is not None:
                shared_ns = ceil(int(data.sum()) / protocol.shared_link_gb_s)
                link_ns = max(link_ns, shared_ns)
    channel_ns = channel_max * cfg.transfer_ns
    if channel_ns > effective * cfg.read_ns:
        bottleneck = "channel"
    if not len(layer):
        bottleneck = "none"
    bound = max(effective * cfg.read_ns, channel_ns, link_ns)
    single = int(command_ns(cfg, 1)) + cfg.read_ns + cfg.rb_ns
    floor = (cfg.coalesce_ns or 0) + cfg.host_ns + cfg.transfer_ns

    def limited(estimate, protocol_rounds):
        # Credit or link limits stretch the rounds; not MQSim-validated (MQSim has no MOCS).
        return estimate if protocol is None or estimate is None else max(estimate, floor + protocol_rounds * single)

    estimate = limited(estimate_ns(cfg, placed, group), effective) if len(layer) else 0
    if estimate is None:
        batches = None
    elif protocol is None:
        batches = sum(estimate_ns(cfg, placed, group, part) for part in parts)
    else:
        batches = 0
        for part, (sensed, _, _, link) in zip(parts, protocol_parts):
            batches += limited(estimate_ns(cfg, placed, group, part), max(sensed, link))
    return {
        "est_ns": estimate, "est_batches_ns": batches, "bound_ns": bound,
        "t_balanced_ns": row["min_rounds"] * cfg.read_ns, "t_imbalance_ns": (rounds - row["min_rounds"]) * cfg.read_ns,
        "t_protocol_ns": (effective - rounds) * cfg.read_ns,
        "t_channel_ns": max(0, channel_ns - effective * cfg.read_ns),
        "t_overhead_ns": None if estimate is None else estimate - bound, "bottleneck": bottleneck,
        "attended_tokens": layer.attended_tokens, "attended_elements": layer.attended_elements,
        "hbf_elements": layer.hbf_elements,
        "hbm_bytes": layer.hbm_bytes, "dequant_ops": layer.dequant_ops,
    }


def _read_phase_timing(cfg, pages, groups, protocol):
    from ...device.address import place
    from ...frontend.pages import group_subbatches
    np = _numpy()
    if not len(pages):
        return {group: (0, 0) for group in groups}
    placed = place(cfg, pages.lpa)
    channels = placed.stack * cfg.channels + placed.channel
    channel_max = int(np.bincount(channels).max())
    parts = (group_subbatches(pages.subbatch)[1] if pages.subbatch is not None else
             [slice(i, i + cfg.batch_pages) for i in range(0, len(pages), cfg.batch_pages)])
    by_group = {}
    for group in groups:
        rounds = _group_rounds(cfg, placed, group)[0]
        minimum = -(-len(pages) // cfg.total_units)
        protocol_parts = (None if protocol is None else
                          [_protocol_part(cfg, pages, placed, group, protocol, part) for part in parts])
        times = _timing_columns(cfg, pages, placed, group, protocol, parts, protocol_parts,
                                {"rounds": rounds, "min_rounds": minimum}, channel_max)
        by_group[group] = times["est_ns"], times["bound_ns"]
    return by_group


def analyze_trace(cfg, chunks, groups=(1,), protocol=None, timing=True):
    """Mechanism analysis directly from address-trace ``LayerChunk``s (step >= 0).

    Every ``(step, layer)`` chunk with ``step >= 0`` produces a row, including layers with zero
    HBF pages (carried by ``layers.npz``), so callers do not need post-hoc zero-row padding.
    """
    groups = tuple(groups)
    weight_bytes, phase_times = {}, {}

    def pages():
        for chunk in chunks:
            if chunk.step < 0:
                continue
            weights = (chunk.cls == "weight") & (chunk.op == "R")
            if weights.any():
                key = (chunk.step, chunk.layer)
                weight_bytes[key] = int(chunk.burst_bytes[weights].sum())
                if timing:
                    phase_times[key] = (
                        _read_phase_timing(cfg, chunk.read_pages(weights), groups, protocol),
                        _read_phase_timing(cfg, chunk.read_pages(~weights), groups, protocol),
                    )
            yield chunk.read_pages()

    layers, steps = analyze_pages(cfg, pages(), groups, protocol, timing)
    if weight_bytes:
        for row in layers:
            key = (row["step"], row["layer"])
            row["weight_burst_bytes"] = weight_bytes.get(key, 0)
            if timing:
                if key in phase_times:
                    weight, kv = phase_times[key]
                    w_est, w_bound = weight[row["group"]]
                    kv_est, kv_bound = kv[row["group"]]
                else:
                    w_est = w_bound = 0
                    kv_est, kv_bound = row["est_ns"], row["bound_ns"]
                row.update(weight_est_ns=w_est, weight_bound_ns=w_bound, kv_est_ns=kv_est, kv_bound_ns=kv_bound)
    return layers, steps


def analyze_accesses(cfg, layout, accesses, groups=(1,), protocol=None, timing=True):
    """Mechanism analysis straight from logical accesses (numpy engine, OCP static placement)."""
    from ...frontend.pages import iter_layer_pages
    return analyze_pages(cfg, iter_layer_pages(cfg, layout, accesses), groups, protocol, timing)


def _numpy():
    import numpy
    return numpy
