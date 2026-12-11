"""Seeded synthetic access generators (dense, sparse selection, stage-0 probes, grouped & registered modes)."""
from dataclasses import replace
from math import ceil
from random import Random

from .tokens import Access

CORE_MODES = (
    "dense", "uniform_pages", "uniform_tokens", "sink_recent", "same_unit", "distinct_units",
    "same_channel_distinct_units", "hot_unit", "write_then_read",
)
MODES = CORE_MODES


def share(count, fraction):
    """ceil(count * fraction), ignoring float noise (100 * 0.07 is 7.000000000000001)."""
    return ceil(round(count * fraction, 9))


def _core_select_blocks(rng, blocks, pick_n):
    return sorted(rng.sample(range(blocks), pick_n)), ()


def query_selection(picked, blocks, fraction, seed, step, key):
    """A representative query head selects its own block budget within the KV union."""
    return set(Random(f"{seed}:{step}:{key}").sample(picked, share(blocks, fraction)))


def validate_sampling(steps, fraction, count, select_tokens):
    problems = [message for ok, message in (
        (type(steps) is int and steps > 0, "--steps must be a positive integer"),
        (type(fraction) in (int, float) and 0 < fraction <= 1, "--fraction must be in (0, 1]"),
        (type(count) is int and count > 0, "--count must be a positive integer"),
        (type(select_tokens) is int and select_tokens > 0, "--select-tokens must be a positive integer"),
    ) if not ok]
    if problems:
        raise ValueError("Invalid generator parameters: " + "; ".join(problems))


def generate(cfg, layout, mode, *, steps=1, seed=1, fraction=.1, count=4, unit=0,
             hot_fraction=.5, hot_units=1, select_tokens=16,
             select_static=False, reuse=0.0, query_groups=1, full_tensors=(),
             channels=None, channel_groups=()):
    """Seeded accesses of one workload mode (plain or grouped layout, built-in or registered mode)."""
    from ...registry import REGISTRY, ensure_loaded
    ensure_loaded()
    grouped_hook = REGISTRY.get_hook("grouped_access")
    is_grouped = grouped_hook is not None and grouped_hook.is_grouped(layout)
    if is_grouped and mode not in grouped_hook.supported_modes:
        raise ValueError(f"--kv-spec supports the modes {', '.join(grouped_hook.supported_modes)}")
    if mode not in REGISTRY.modes:
        if mode in ("channel_select",):
            raise REGISTRY.missing_error("mode", mode)
        raise ValueError(f"Invalid generator parameters: unknown mode {mode!r}")
    validate_sampling(steps, fraction, count, select_tokens)
    shape = layout.shape
    problems = [message for ok, message in (
        (0 <= hot_fraction <= 1, "--hot-fraction must be in [0, 1]"),
        (1 <= hot_units <= cfg.units, f"--hot-units must be in [1, {cfg.units}]"),
        (0 <= unit < cfg.units, f"--unit must be in [0, {cfg.units})"),
        (type(select_static) is bool, "select_static must be True or False"),
        (not isinstance(reuse, bool) and isinstance(reuse, (int, float)) and 0 <= reuse <= 1,
         "--reuse must be a number in [0, 1]"),
        (type(query_groups) is int and query_groups >= 1, "--query-groups must be a positive integer"),
    ) if not ok]
    if problems:
        raise ValueError("Invalid generator parameters: " + "; ".join(problems))
    if (select_static or reuse or query_groups != 1) and mode not in ("uniform_tokens", "uniform_pages", "channel_select"):
        raise ValueError("select_static, reuse and query_groups apply to uniform_tokens, uniform_pages and channel_select only")
    if (channels is not None or channel_groups) and mode != "channel_select":
        raise ValueError("channels and channel_groups apply to channel_select only")
    full = frozenset(full_tensors)
    if any(not isinstance(name, str) or name not in layout.specs for name in full):
        raise ValueError(f"full_tensors must name tensors of the layout, not {sorted(full - set(layout.specs))}")

    has_k5 = bool(select_static or reuse or query_groups != 1 or full)
    k5 = REGISTRY.get_hook("selection_k5", required=has_k5) if has_k5 else None
    rng = Random(seed)
    eff_fraction = fraction if query_groups == 1 else max(fraction, 1.0 - (1.0 - fraction) ** query_groups)

    ext_handler = REGISTRY.modes.get(mode)
    if ext_handler is not None:
        query = {} if query_groups == 1 else {"query_fraction": fraction, "query_seed": seed}
        yield from ext_handler(
            cfg, layout, rng=rng, steps=steps, eff_fraction=eff_fraction,
            select_tokens=select_tokens, select_static=select_static, reuse=reuse,
            full=full, channels=channels, channel_groups=channel_groups, **query,
        )
        return

    windows = layout.windows

    def iter_head_specs(layer):
        if is_grouped:
            return grouped_hook.layer_head_specs(layout, layer)
        return ((head, layout.all_tensors) for head in range(shape.kv_heads))

    def pick_blocks(blocks, pick_n, step, key, prev):
        if k5 is not None:
            return k5.select_blocks(rng, blocks, pick_n, step, key, prev, select_static, reuse)
        return _core_select_blocks(rng, blocks, pick_n)

    def whole(step, layer, head, spec):
        return Access(step, layer, head, spec.name, "R", *windows[spec.name], spec.bits)

    def clipped(step, layer, head, spec, lo, hi, op="R", attend=True):
        lo, hi = max(lo, windows[spec.name][0]), min(hi, windows[spec.name][1])
        return [Access(step, layer, head, spec.name, op, lo, hi, spec.bits, attend)] if lo < hi else []

    if mode == "uniform_tokens":
        blocks = -(-shape.context // select_tokens)
        pick_n = share(blocks, eff_fraction)
        prev = {}
        for step in range(steps):
            for layer in range(shape.layers):
                for head, specs in iter_head_specs(layer):
                    always = [s for s in specs if s.role == "meta" or s.tier == "hbm" or s.name in full]
                    always_set = set(always)
                    selective = [s for s in specs if s not in always_set]
                    key = (layer, head)
                    picked, reused = pick_blocks(blocks, pick_n, step, key, prev)
                    selected = (None if query_groups == 1 else
                                query_selection(picked, blocks, fraction, seed, 0 if select_static else step, key))
                    for block in picked:
                        lo, hi = block * select_tokens, min((block + 1) * select_tokens, shape.context)
                        op = "H" if block in reused else "R"
                        for spec in selective:
                            yield from clipped(step, layer, head, spec, lo, hi, op,
                                               selected is None or block in selected)
                    for spec in always:
                        yield whole(step, layer, head, spec)
                    if is_grouped:
                        for spec in selective:
                            if layout.copies_to_hbm(layer, spec.name):
                                yield replace(whole(step, layer, head, spec), attend=False)
        return

    if mode == "sink_recent":
        recent = max(1, round(shape.context * fraction))
        for step in range(steps):
            for layer in range(shape.layers):
                for head, specs in iter_head_specs(layer):
                    always = [s for s in specs if s.role == "meta" or s.tier == "hbm" or s.name in full]
                    always_set = set(always)
                    sink = min(count, shape.context - recent)
                    for spec in specs:
                        if spec in always_set:
                            yield whole(step, layer, head, spec)
                            continue
                        if sink > 0:
                            yield from clipped(step, layer, head, spec, 0, sink)
                        yield from clipped(step, layer, head, spec, shape.context - recent, shape.context)
                        if is_grouped and layout.copies_to_hbm(layer, spec.name):
                            yield replace(whole(step, layer, head, spec), attend=False)
        return

    if mode == "dense":
        for step in range(steps):
            for layer in range(shape.layers):
                for head, specs in iter_head_specs(layer):
                    for spec in specs:
                        yield whole(step, layer, head, spec)
        return

    if mode == "uniform_pages":
        prev = {}
        for step in range(steps):
            for layer in range(shape.layers):
                for head in range(shape.kv_heads):
                    for t, spec in enumerate(layout.tensors):
                        if spec.role == "meta" or spec.name in full:
                            yield whole(step, layer, head, spec)
                            continue
                        blocks = layout.blocks(t)
                        pick_n = share(blocks, eff_fraction)
                        key = (layer, head, t)
                        picked, reused = pick_blocks(blocks, pick_n, step, key, prev)
                        selected = (None if query_groups == 1 else
                                    query_selection(picked, blocks, fraction, seed, 0 if select_static else step, key))
                        for block in picked:
                            op = "H" if block in reused else "R"
                            access = layout.page_access(layout.lpa(layer, head, t, block), step, op)
                            yield replace(access, attend=False) if selected is not None and block not in selected else access
                    for spec in layout.hbm_tensors:
                        yield whole(step, layer, head, spec)
        return

    if mode == "same_unit":
        targets = [unit] * count
    elif mode == "distinct_units":
        if count > cfg.units:
            raise ValueError("Too many pages for distinct units")
        targets = list(range(count))
    elif mode == "same_channel_distinct_units":
        if count > cfg.units // cfg.channels:
            raise ValueError("Too many pages for one channel")
        targets = [unit % cfg.channels + n * cfg.channels for n in range(count)]
    else:
        targets = [n % cfg.units for n in range(count)]
        rng.shuffle(targets)
        if mode == "hot_unit":
            hot = [(unit + n) % cfg.units for n in range(hot_units)]
            for n in range(round(count * hot_fraction)):
                targets[n] = rng.choice(hot)

    used = {}
    addresses = []
    for target in targets:
        k = used.get(target, 0)
        while True:  # the unit's next page that belongs to the layout (striped layouts have padding)
            pa = cfg.unit_lpa(target, k, layout.base)
            if pa >= layout.base + layout.span:
                raise ValueError(f"{mode}: unit {target} needs its page {k}, beyond the layout's {layout.span} "
                                 "pages; use fewer pages per unit or a larger shape")
            k += 1
            try:
                access = layout.page_access(pa)
                break
            except ValueError:  # a padding page
                continue
        used[target] = k
        access.validate(layout)
        addresses.append(pa)
    if mode == "write_then_read":
        for pa in addresses:
            yield layout.page_access(pa, -1, "W")
    for step in range(steps):
        for pa in addresses:
            yield layout.page_access(pa, step)
