"""Static HBF address mapping (OCP HBF v0.7.0 section 4.6, Figure 3 & Figure 4) and CWDP mapping.

Single source of truth for LPA <-> (channel, chip, die, plane, block, page), used by Config,
rounds analysis, timing, placement, and MQSim scheduling.
"""
from dataclasses import dataclass
from functools import lru_cache


@dataclass
class Placed:
    """Static physical coordinates of an array of host LPAs.

    * ``die``, ``plane`` - HBF die and plane/bank indices within the stack (matching ``analysis.locate``).
    * ``offset`` - static page offset inside the plane (``local_lpa // cfg.units``).
    * ``channel`` - core-die (MQSim) channel within the stack (``device_lpa % cfg.channels``).
    * ``host`` - host (UCIe) channel within the stack (callers
      relying on it must call ``check_host_channels(cfg)``).
    * ``unit`` - MQSim (channel, chip, die, plane) unit index within the stack (``device_lpa % cfg.units``).
    * ``stack`` - HBF stack index in ``[0, cfg.stacks)`` (zeros for single-stack configs).
    """
    die: object
    plane: object
    offset: object
    channel: object
    host: object
    unit: object
    stack: object = None


def _row_tail(cfg):
    """Return the start and width of a stack's final partial row."""
    capacity = cfg.stack_capacity_pages
    tail = capacity % cfg.units
    return capacity - tail, tail


def split_stack(cfg, lpa):
    """Map a host LPA to its stack and local LPA, packing partial rows at the end."""
    n = cfg.stacks
    if n == 1:
        return 0, lpa
    mode = cfg.stack_interleave
    if mode == "page":
        return lpa % n, lpa // n
    if mode == "row":
        tail_start, tail = _row_tail(cfg)
        if tail and lpa >= tail_start * n:
            stack, offset = divmod(lpa - tail_start * n, tail)
            return stack, tail_start + offset
        u = cfg.units
        row, in_row = divmod(lpa, u)
        return row % n, (row // n) * u + in_row
    if mode == "request":
        cap = cfg.stack_capacity_pages
        return divmod(lpa, cap)
    raise ValueError(f"Unsupported stack_interleave {mode!r}")


def join_stack(cfg, stack, local_lpa):
    """Scalar inverse of ``split_stack``: ``(stack, local_lpa)`` -> global host LPA."""
    n = cfg.stacks
    if not 0 <= stack < n:
        raise ValueError(f"Stack index {stack} out of range [0, {n})")
    if n == 1:
        return local_lpa
    mode = cfg.stack_interleave
    if mode == "page":
        return local_lpa * n + stack
    if mode == "row":
        tail_start, tail = _row_tail(cfg)
        if local_lpa >= tail_start + tail:
            raise ValueError(f"Local LPA {local_lpa} exceeds stack capacity")
        if tail and local_lpa >= tail_start:
            return tail_start * n + stack * tail + local_lpa - tail_start
        u = cfg.units
        local_row, in_row = divmod(local_lpa, u)
        return (local_row * n + stack) * u + in_row
    if mode == "request":
        return stack * cfg.stack_capacity_pages + local_lpa
    raise ValueError(f"Unsupported stack_interleave {mode!r}")


def split_stacks(cfg, lpa):
    """Vectorised ``split_stack`` for an array of global host LPAs."""
    import numpy as np
    lpa = np.asarray(lpa, dtype=np.int64)
    n = cfg.stacks
    if n == 1:
        return np.zeros_like(lpa), lpa
    mode = cfg.stack_interleave
    if mode == "page":
        return lpa % n, lpa // n
    if mode == "row":
        u = cfg.units
        row = lpa // u
        in_row = lpa % u
        stack, local = row % n, (row // n) * u + in_row
        tail_start, tail = _row_tail(cfg)
        if tail:
            in_tail = lpa >= tail_start * n
            offset = lpa - tail_start * n
            stack = np.where(in_tail, offset // tail, stack)
            local = np.where(in_tail, tail_start + offset % tail, local)
        return stack, local
    if mode == "request":
        cap = cfg.stack_capacity_pages
        return lpa // cap, lpa % cap
    raise ValueError(f"Unsupported stack_interleave {mode!r}")


def join_stacks(cfg, stack, local_lpa):
    """Vectorised inverse of ``split_stacks``."""
    import numpy as np
    stack = np.asarray(stack, dtype=np.int64)
    local_lpa = np.asarray(local_lpa, dtype=np.int64)
    n = cfg.stacks
    if n == 1:
        return local_lpa
    mode = cfg.stack_interleave
    if mode == "page":
        return local_lpa * n + stack
    if mode == "row":
        tail_start, tail = _row_tail(cfg)
        if np.any(local_lpa >= tail_start + tail):
            raise ValueError("Local LPA exceeds stack capacity")
        u = cfg.units
        local_row = local_lpa // u
        in_row = local_lpa % u
        lpa = (local_row * n + stack) * u + in_row
        if tail:
            lpa = np.where(local_lpa >= tail_start, tail_start * n + stack * tail + local_lpa - tail_start, lpa)
        return lpa
    if mode == "request":
        return stack * cfg.stack_capacity_pages + local_lpa
    raise ValueError(f"Unsupported stack_interleave {mode!r}")


def _ocp_device_lpa(lpa, channels, chips, banks):
    # OCP supports one core channel per host channel with one chip, or two
    # core channels per host channel with two chips.
    cph = chips
    hosts, dph = channels // cph, cph * chips
    host, local = lpa % hosts, lpa // hosts
    bank = local % banks
    die = local // banks % dph
    offset = local // (banks * dph)
    channel, chip = cph * host + die % cph, die // cph
    return channel + channels * (chip + chips * (bank + banks * offset))


def _ocp_host_lpa(cfg, device):
    hosts, banks = cfg.host_channels, cfg.planes
    cph, dph = cfg.core_channels_per_host, cfg.dies_per_host_channel
    channel, rest = device % cfg.channels, device // cfg.channels
    chip, rest = rest % cfg.chips, rest // cfg.chips
    bank, offset = rest % banks, rest // banks
    host, die = channel // cph, channel % cph + cph * chip
    local = bank + banks * (die + dph * offset)
    return host + hosts * local


@lru_cache(maxsize=64)
def _ocp_tail_permutation(channels, chips, banks, tail):
    """Swap out-of-capacity targets with the available targets in the partial row."""
    units = channels * chips * banks
    forward = [_ocp_device_lpa(i, channels, chips, banks) for i in range(units)]
    holes = [i for i in range(tail) if forward[i] >= tail]
    spare = [i for i in range(tail, units) if forward[i] < tail]
    for i, j in zip(holes, spare, strict=True):
        forward[i], forward[j] = forward[j], forward[i]
    reverse = [0] * units
    for i, j in enumerate(forward):
        reverse[j] = i
    return tuple(forward), tuple(reverse)


def _ocp_lpa(cfg, lpa, *, inverse=False):
    tail_start, tail = _row_tail(cfg)
    if tail and tail_start <= lpa < tail_start + cfg.units:
        forward, reverse = _ocp_tail_permutation(cfg.channels, cfg.chips, cfg.planes, tail)
        return tail_start + (reverse if inverse else forward)[lpa - tail_start]
    return _ocp_host_lpa(cfg, lpa) if inverse else _ocp_device_lpa(lpa, cfg.channels, cfg.chips, cfg.planes)


def device_lpa(cfg, lpa):
    """Scalar host LPA -> MQSim device LPA so CWDP placement realises ``cfg.address_map``."""
    return lpa if cfg.address_map == "cwdp" else _ocp_lpa(cfg, lpa)


def host_lpa(cfg, device):
    """Scalar inverse of ``device_lpa``."""
    return device if cfg.address_map == "cwdp" else _ocp_lpa(cfg, device, inverse=True)


def check_host_channels(cfg):
    if cfg.address_map == "cwdp" and cfg.channels % cfg.host_channels:
        raise ValueError("Host channels need a channel count that is a multiple of 16")


def stack_block_page(cfg, lpa):
    """Scalar ``(stack, unit_in_stack, block_in_plane, page_in_block)`` of a global host LPA."""
    stack, local = split_stack(cfg, lpa)
    unit = device_lpa(cfg, local) % cfg.units
    block, page = divmod(local // cfg.units, cfg.pages_per_block)
    return stack, unit, block, page


def block_page(cfg, lpa):
    """Scalar ``(global_unit, block_in_plane, page_in_block)`` of a host LPA (section 4.6 & 5.4.1)."""
    stack, unit, block, page = stack_block_page(cfg, lpa)
    return stack * cfg.units + unit, block, page


def _mapped_lpas(cfg, lpa, *, inverse=False):
    import numpy as np
    lpa = np.asarray(lpa, dtype=np.int64)
    if cfg.address_map == "cwdp":
        return lpa
    mapped = _ocp_host_lpa(cfg, lpa) if inverse else _ocp_device_lpa(lpa, cfg.channels, cfg.chips, cfg.planes)
    tail_start, tail = _row_tail(cfg)
    if tail:
        in_tail = (lpa >= tail_start) & (lpa < tail_start + cfg.units)
        if np.any(in_tail):
            forward, reverse = _ocp_tail_permutation(cfg.channels, cfg.chips, cfg.planes, tail)
            permutation = np.asarray(reverse if inverse else forward, dtype=np.int64)
            mapped = np.asarray(mapped)
            mapped[in_tail] = tail_start + permutation[lpa[in_tail] - tail_start]
    return mapped


def device_lpas(cfg, lpa):
    """Vectorised ``device_lpa`` for an array of host LPAs."""
    return _mapped_lpas(cfg, lpa)


def host_lpas(cfg, device):
    """Vectorised inverse of ``device_lpas``."""
    return _mapped_lpas(cfg, device, inverse=True)


def place(cfg, lpa):
    """Static physical locations of an array of global host LPAs (stack interleave + §4.6 intra-stack)."""
    import numpy as np
    lpa = np.asarray(lpa, dtype=np.int64)
    cap = cfg.total_capacity_pages
    if len(lpa) and (lpa.min() < 0 or lpa.max() >= cap):
        bad = lpa[(lpa < 0) | (lpa >= cap)][0]
        raise ValueError(f"LPA {bad} exceeds logical capacity")
    stack, local = split_stacks(cfg, lpa)
    device = device_lpas(cfg, local)
    channels, chips, dies, planes = cfg.geometry
    channel, rest = device % channels, device // channels
    chip, rest = rest % chips, rest // chips
    die, rest = rest % dies, rest // dies
    plane = rest % planes
    if dies == planes == 1:
        hbf_die, hbf_plane = channel, chip
    else:
        hbf_die, hbf_plane = (channel * chips + chip) * dies + die, plane
    host = channel // cfg.core_channels_per_host if cfg.address_map == "ocp" else local % cfg.host_channels
    return Placed(hbf_die, hbf_plane, local // cfg.units, channel, host, device % cfg.units, stack=stack)


def block_ids(cfg, placed):
    """Global erase-block ID of each page across all stacks."""
    if placed.stack is None or cfg.stacks == 1:
        return placed.unit + cfg.units * (placed.offset // cfg.pages_per_block)
    global_unit = placed.stack * cfg.units + placed.unit
    return global_unit + cfg.total_units * (placed.offset // cfg.pages_per_block)


def block_and_page(cfg, placed):
    """Global erase-block ID and in-block page index arrays for ``placed``."""
    import numpy as np
    return block_ids(cfg, placed), (placed.offset % cfg.pages_per_block).astype(np.int64)
