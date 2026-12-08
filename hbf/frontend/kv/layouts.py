"""KV cache layouts: map (layer, head, tensor, block) to host LPAs."""
from bisect import bisect_right
from itertools import accumulate
from math import gcd

from ...device.config import Config
from ..trace.tokens import Access
from .tensors import Shape, default_tensors


def numpy():
    """numpy, imported on first use so the reference (pure-Python) path does not need it."""
    import numpy as np
    return np


def decode_region(layout, lpa):
    """(layer, head, tensor, block) of ``lpa`` in a layout of sorted regions ``(start, layer, tensor, head)``."""
    offset = lpa - layout.base
    index = bisect_right(layout.regions, (offset, float("inf"))) - 1
    if index < 0 or not 0 <= offset - layout.regions[index][0] < layout.block_counts[layout.regions[index][2]]:
        raise ValueError(f"LPA {lpa} is padding, not a page of the layout")
    start, layer, t, head = layout.regions[index]
    return layer, head, t, offset - start


class Layout:
    """Maps (layer, tensor index, head, block) to LPAs. A block is one page of one tensor.

    ``tensors`` are the HBF-tier tensors, the ones with pages; ``all_tensors`` adds the HBM tier.
    A tensor's block b holds the tokens ``window_lo + b * tokens_per_page`` onwards.
    """

    def __init__(self, cfg: Config, shape: Shape, base=0, tensors=None):
        self.shape, self.base = shape, base
        self.all_tensors = tuple(tensors) if tensors is not None else default_tensors(shape)
        names = [spec.name for spec in self.all_tensors]
        if not self.all_tensors or len(set(names)) != len(names):
            raise ValueError("Tensor names must be unique and nonempty")
        self.tensors = tuple(spec for spec in self.all_tensors if spec.tier == "hbf")
        self.hbm_tensors = tuple(spec for spec in self.all_tensors if spec.tier == "hbm")
        if not self.tensors:
            raise ValueError("At least one tensor must be stored on HBF")
        self.specs = {spec.name: spec for spec in self.all_tensors}
        self.windows = {spec.name: spec.tokens(shape.context) for spec in self.all_tensors}
        self.index = {spec.name: t for t, spec in enumerate(self.tensors)}
        self.tokens_per_page = tuple(cfg.page_bytes // spec.token_bytes for spec in self.tensors)
        if base < 0 or 0 in self.tokens_per_page:
            raise ValueError("A token row must fit in one page and base must be nonnegative")
        self.window_starts = tuple(self.windows[spec.name][0] for spec in self.tensors)
        self.block_counts = tuple(spec.blocks(shape.context, cfg.page_bytes) for spec in self.tensors)
        self.pages = shape.layers * shape.kv_heads * sum(self.block_counts)
        self.span = self.pages  # LPAs [base, base + span) belong to the layout, padding included
        cfg.lba(base + self.pages - 1)

    def tensor_index(self, name):
        return self.index[name]

    def tokens(self, t):
        return self.tokens_per_page[t]

    def blocks(self, t):
        return self.block_counts[t]

    def token_bytes(self, t):
        return self.tensors[t].token_bytes

    def lpa(self, layer, head, t, block):
        raise NotImplementedError

    def decode(self, lpa):
        raise NotImplementedError

    def page_access(self, lpa, step=0, op="R"):
        layer, head, t, block = self.decode(lpa)
        spec = self.tensors[t]
        tpp = self.tokens(t)
        origin = self.window_starts[t]
        end = self.windows[spec.name][1]
        if spec.density == 1:
            lo = origin + block * tpp
            hi = min(lo + tpp, end)
        else:
            num, den = spec.density.numerator, spec.density.denominator
            lo = origin + -(-(block * tpp * den) // num)
            hi = min(origin + -(-((block + 1) * tpp * den) // num), end)
        return Access(step, layer, head, spec.name, op, lo, hi, spec.bits)

    def token_blocks(self, t, lo, hi):
        """Blocks of HBF tensor ``t`` that hold tokens [lo, hi), and the first token of block 0."""
        start, tokens = self.window_starts[t], self.tokens(t)
        return range((lo - start) // tokens, (hi - 1 - start) // tokens + 1), start


class LayerContiguous(Layout):
    """Regions ordered (layer, tensor, head), each holding that tensor's blocks contiguously.

    With the default K/V specs this is ((layer*2 + kind)*H + head)*blocks + block.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        heads = self.shape.kv_heads
        self.offsets, offset = [], 0
        for count in self.block_counts:
            self.offsets.append(offset)
            offset += heads * count
        self.layer_pages = offset

    def lpa(self, layer, head, t, block):
        if not 0 <= block < self.block_counts[t]:
            raise ValueError("Block outside the tensor's reserved region")
        return (self.base + layer * self.layer_pages + self.offsets[t]
                + head * self.block_counts[t] + block)

    def lpa_array(self, layer, head, t, block):
        """``lpa`` for numpy arrays of heads, tensor indices and blocks (blocks assumed in range)."""
        np = numpy()
        counts = np.asarray(self.block_counts, dtype=np.int64)[t]
        return (self.base + layer * self.layer_pages + np.asarray(self.offsets, dtype=np.int64)[t]
                + head * counts + block)

    def decode(self, lpa):
        layer, rest = divmod(lpa - self.base, self.layer_pages)
        t = max(i for i, offset in enumerate(self.offsets) if offset <= rest)
        head, block = divmod(rest - self.offsets[t], self.block_counts[t])
        return layer, head, t, block


class VllmInterleaved(Layout):
    """vLLM-style block table: one block index shared by all tensors, layers and heads."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if (len(set(self.tokens_per_page)) != 1
                or len({(self.windows[spec.name], spec.density) for spec in self.tensors}) != 1):
            raise ValueError("vllm_interleaved requires the same tokens per page, window and density for every tensor")

    def lpa(self, layer, head, t, block):
        if not 0 <= block < self.block_counts[t]:
            raise ValueError("Block outside the block table")
        count = len(self.tensors)
        return self.base + (((block * self.shape.layers + layer) * self.shape.kv_heads + head) * count + t)

    def lpa_array(self, layer, head, t, block):
        return self.base + (((block * self.shape.layers + layer) * self.shape.kv_heads + head) * len(self.tensors) + t)

    def decode(self, lpa):
        group, t = divmod(lpa - self.base, len(self.tensors))
        group, head = divmod(group, self.shape.kv_heads)
        block, layer = divmod(group, self.shape.layers)
        return layer, head, t, block


def _plane_stripe_offsets(cfg, blocks):
    """Place one layer on evenly spaced phases of the global plane cycle."""
    regions, period = len(blocks), cfg.total_units
    stacks = cfg.stacks
    phases = [i * cfg.units // regions * stacks for i in range(regions)]
    # If equal regions end exactly on another slot, shift both ends by the
    # same number of pages. This keeps dense coverage unchanged at that seam.
    phase_cycle = None
    if cfg.units % regions == 0 and len(set(blocks)) == 1:
        slots, remainder = divmod(blocks[0], period // regions)
        if not remainder:
            phase_cycle = gcd(slots, regions)

    offsets, used = [], set()
    cursor = slot = 0
    for i, pages in enumerate(blocks):
        slot = max(slot, cursor // period * regions)
        while True:
            row, phase = divmod(slot, regions)
            stack = (i if phase_cycle is None else phase % phase_cycle) % stacks
            start = row * period + phases[phase] + stack
            if start >= cursor and phase not in used:
                break
            slot += 1
        offsets.append(start)
        used.add(phase)
        cursor = start + pages
    return offsets


def _page_stripes(cfg, blocks, layers, base):
    """Return the first layer offset, layer stride and region offsets."""
    period = cfg.total_units
    available = cfg.total_capacity_pages - base
    if len(blocks) <= cfg.units and max(blocks) * len(blocks) >= period:
        offsets = _plane_stripe_offsets(cfg, blocks)
        span = offsets[-1] + blocks[-1]
        first = -base % period
        stride = span + (-span % period)
        if first + (layers - 1) * stride + span <= available:
            return first, stride, offsets
        # Translating a whole layer rotates its stack and plane phases together.
        if layers * span <= available:
            return 0, span, offsets

    # Short regions can share a plane cycle. Advance by the shortest stride
    # that visits every stack phase for successive regions of the same size.
    strides = []
    for pages in blocks:
        stride = pages
        while gcd(stride, cfg.stacks) != 1:
            stride += 1
        strides.append(stride)
    stride = sum(strides)
    span = (layers - 1) * stride + stride - strides[-1] + blocks[-1]
    if span > available:
        strides = blocks
        stride = sum(strides)
    return 0, stride, list(accumulate(strides[:-1], initial=0))


class StripedContiguous(Layout):
    """Contiguous tensor regions with padded starts distributed across planes."""
    stagger = False

    def __init__(self, cfg, shape, base=0, tensors=None):
        Layout.__init__(self, cfg, shape, base, tensors)
        units = cfg.total_units if getattr(cfg, "stack_interleave", None) == "page" else cfg.units
        count, heads = len(self.tensors), shape.kv_heads
        blocks = [pages for pages in self.block_counts for _ in range(heads)]
        if units != cfg.units and not self.stagger:
            first, stride, offsets = _page_stripes(cfg, blocks, shape.layers, base)
            self.gap = 0
        else:
            # Single-stack, row and request interleaving, and partition views.
            gap = max(units // len(blocks), 1)
            self.gap = gap | 1 if self.stagger else gap
            offsets = list(accumulate((pages + self.gap for pages in blocks[:-1]), initial=0))
            span = offsets[-1] + blocks[-1]
            first, stride = -base % units, span + (-span % units)
        self.starts, self.regions = {}, []
        for layer in range(shape.layers):
            for t in range(count):
                for head in range(heads):
                    start = first + layer * stride + offsets[t * heads + head]
                    self.starts[layer, t, head] = start
                    self.regions.append((start, layer, t, head))
        self.span = first + (shape.layers - 1) * stride + offsets[-1] + blocks[-1]
        self._start_table = None
        cfg.lba(base + self.span - 1)

    def lpa(self, layer, head, t, block):
        if not 0 <= block < self.block_counts[t]:
            raise ValueError("Block outside the tensor's reserved region")
        return self.base + self.starts[layer, t, head] + block

    def lpa_array(self, layer, head, t, block):
        np = numpy()
        if self._start_table is None:
            table = np.zeros((self.shape.layers, len(self.tensors), self.shape.kv_heads), dtype=np.int64)
            for (row_layer, row_t, row_head), start in self.starts.items():
                table[row_layer, row_t, row_head] = start
            self._start_table = table
        return self.base + self._start_table[layer][t, head] + block

    def decode(self, lpa):
        return decode_region(self, lpa)


class StripedStaggered(StripedContiguous):
    """``striped_contiguous`` with an odd gap, so neighbouring regions start on different host channels."""
    stagger = True


LAYOUTS = {"layer_contiguous": LayerContiguous, "vllm_interleaved": VllmInterleaved,
           "striped_contiguous": StripedContiguous, "striped_staggered": StripedStaggered}
