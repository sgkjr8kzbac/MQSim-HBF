"""Static HBF address mapping (OCP HBF v0.7.0 section 4.6, Figure 3 & Figure 4) and CWDP mapping.

Single source of truth for LPA <-> (channel, chip, die, plane, block, page), used by Config,
rounds analysis, timing, placement, and MQSim scheduling.
"""
from dataclasses import dataclass

OCP_DIES_PER_HOST_CHANNEL = 4  # Figure 4: 2 core-die channels x 2 dies per host channel


@dataclass
class Placed:
    """Static physical coordinates of an array of host LPAs.

    * ``die``, ``plane`` - HBF die and plane/bank indices within the stack (matching ``analysis.locate``).
    * ``offset`` - static page offset inside the plane (``local_lpa // cfg.units``).
    * ``channel`` - core-die (MQSim) channel within the stack (``device_lpa % cfg.channels``).
    * ``host`` - host (UCIe) channel within the stack (``local_lpa % cfg.host_channels``; callers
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


def split_stack(cfg, lpa):
    """Scalar global host LPA -> ``(stack, local_lpa)`` according to ``cfg.stack_interleave``."""
    n = cfg.stacks
    if n == 1:
        return 0, lpa
    mode = cfg.stack_interleave
    if mode == "page":
        return lpa % n, lpa // n
    if mode == "row":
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
        return row % n, (row // n) * u + in_row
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
        u = cfg.units
        local_row = local_lpa // u
        in_row = local_lpa % u
        return (local_row * n + stack) * u + in_row
    if mode == "request":
        return stack * cfg.stack_capacity_pages + local_lpa
    raise ValueError(f"Unsupported stack_interleave {mode!r}")


def device_lpa(cfg, lpa):
    """Scalar host LPA -> MQSim device LPA so CWDP placement realises ``cfg.address_map``."""
    if cfg.address_map == "cwdp":
        return lpa
    hosts, banks = cfg.host_channels, cfg.planes
    cph, dph = cfg.core_channels_per_host, cfg.dies_per_host_channel
    host, local = lpa % hosts, lpa // hosts
    bank = local % banks
    die = local // banks % dph
    offset = local // (banks * dph)
    channel, chip = cph * host + die % cph, die // cph
    return channel + cfg.channels * (chip + cfg.chips * (bank + banks * offset))


def host_lpa(cfg, device):
    """Scalar inverse of ``device_lpa``."""
    if cfg.address_map == "cwdp":
        return device
    hosts, banks = cfg.host_channels, cfg.planes
    cph, dph = cfg.core_channels_per_host, cfg.dies_per_host_channel
    channel, rest = device % cfg.channels, device // cfg.channels
    chip, rest = rest % cfg.chips, rest // cfg.chips
    bank, offset = rest % banks, rest // banks
    host, die = channel // cph, channel % cph + cph * chip
    local = bank + banks * (die + dph * offset)
    return host + hosts * local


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


def device_lpas(cfg, lpa):
    """Vectorised ``device_lpa`` for an array of host LPAs."""
    import numpy as np
    lpa = np.asarray(lpa, dtype=np.int64)
    if cfg.address_map == "cwdp":
        return lpa
    hosts, banks = cfg.host_channels, cfg.planes
    cph, dph = cfg.core_channels_per_host, cfg.dies_per_host_channel
    host, local = lpa % hosts, lpa // hosts
    bank = local % banks
    die = local // banks % dph
    offset = local // (banks * dph)
    channel, chip = cph * host + die % cph, die // cph
    return channel + cfg.channels * (chip + cfg.chips * (bank + banks * offset))


def host_lpas(cfg, device):
    """Vectorised inverse of ``device_lpas``."""
    import numpy as np
    device = np.asarray(device, dtype=np.int64)
    if cfg.address_map == "cwdp":
        return device
    hosts, banks = cfg.host_channels, cfg.planes
    cph, dph = cfg.core_channels_per_host, cfg.dies_per_host_channel
    channel, rest = device % cfg.channels, device // cfg.channels
    chip, rest = rest % cfg.chips, rest // cfg.chips
    bank, offset = rest % banks, rest // banks
    host, die = channel // cph, channel % cph + cph * chip
    local = bank + banks * (die + dph * offset)
    return host + hosts * local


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
    return Placed(hbf_die, hbf_plane, local // cfg.units, channel, local % cfg.host_channels,
                  device % cfg.units, stack=stack)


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
