"""Optional HBM footprint observer of scheduled decode steps."""

import numpy as np


class HbmObserver:
    def __init__(self, sim):
        from ...registry import REGISTRY

        if sim.model is None or sim.gpu is None:
            raise ValueError("HBM observation requires a model and GPU")
        evaluator = REGISTRY.get_evaluator("system", required=True)
        options = getattr(sim.clock, "options", None) or evaluator.SystemOptions()
        split = sim.weight_split
        budget = evaluator.check_hbm_capacity(
            sim.model, sim.gpu, batch=1, options=options, hbf_stacks=sim.opt.stacks,
            weights_on_hbm_frac=1.0 if split is None else split.hbm_frac, strict=False,
        )
        self.capacity = budget.effective_hbm_bytes
        self.weights = budget.weights_bytes
        self.workspace_per_request = budget.activation_workspace_bytes
        self.hbm_workspace = budget.attach != "hbf_only"
        self.staging_layers = options.staging_layers
        self.staged_weight_bytes = max(split.layer_hbf_bytes, default=0.0) if split is not None else 0.0
        self.read_burst_scale = getattr(sim.clock, "ratios", {}).get("burst", 1.0)
        self.stack_scale = 1 if sim.multi_stack else sim.opt.stacks
        self.warmup_s = sim.opt.warmup_h * 3600
        self.horizon_s = sim.opt.hours * 3600
        self.decode_s = self.over_s = 0.0
        self.peak = None

    def observe(self, sim, decoding, steps, step_s):
        """Measure each scheduled step without asking the clock to recompute it."""
        start = sim.t
        if start + steps * step_s <= self.warmup_s or start >= self.horizon_s:
            return
        geo = sim.geo
        admitted = np.flatnonzero(sim.sl_on)
        decoder_ctx = sim.sl_ctx[decoding]
        resident_ctx = sim.sl_ctx[admitted]
        if sim.hbm_out:
            decoder_ctx = decoder_ctx - sim.sl_gen[decoding]
            resident_ctx = resident_ctx - sim.sl_gen[admitted]
        decoder_kv = geo.hbm_bytes(decoder_ctx).sum()
        pinned = geo.hbm_bytes(resident_ctx).sum()
        write_pages = sim.sl_staged[admitted].sum() + len(admitted) * geo.partial_pages()
        batch = len(decoding) * self.stack_scale
        workspace = batch * self.workspace_per_request if self.hbm_workspace else 0.0
        held_tokens = sim.sl_gen[admitted].sum() if sim.hbm_out else 0

        # With generated KV kept in HBM, each of these steps reads the same HBF prompt.
        fixed_read_buffer = 0.0
        if sim.hbm_out and self.hbm_workspace and self.staging_layers:
            max_burst = geo.per_request_burst_bytes(decoder_ctx).sum(axis=1).max()
            layer_max = max_burst * self.stack_scale * self.read_burst_scale
            fixed_read_buffer = self.staging_layers * (layer_max + self.staged_weight_bytes)

        # Bounded vector batches preserve the simulator's existing quantum size.
        tile = max(1, 16384 // len(decoding))
        for first in range(1, steps + 1, tile):
            offsets = np.arange(first, min(first + tile, steps + 1))
            end = start + offsets * step_s
            seconds = np.maximum(0.0, np.minimum(end, self.horizon_s) - np.maximum(end - step_s, self.warmup_s))
            keep = seconds > 0
            if not keep.any():
                continue
            offsets, end, seconds = offsets[keep], end[keep], seconds[keep]
            if sim.hbm_out:
                generated_per_step = len(decoding) * geo.hbf_token_bytes
                resident_start = pinned + held_tokens * geo.hbf_token_bytes + (offsets - 1) * generated_per_step
                resident_end = resident_start + generated_per_step
            else:
                contexts = decoder_ctx + offsets[:, None]
                read_ctx = contexts - 1
                resident_start = pinned - decoder_kv + geo.hbm_bytes(read_ctx).sum(axis=1)
                resident_end = pinned - decoder_kv + geo.hbm_bytes(contexts).sum(axis=1)
            resident_start = resident_start * self.stack_scale
            resident_end = resident_end * self.stack_scale

            write_start = write_end = read_buffer = np.zeros(len(offsets))
            if self.hbm_workspace:
                page_bytes = sim.dev.page_bytes * self.stack_scale
                write_start = write_end = np.full(len(offsets), write_pages * page_bytes)
                if sim.writes_decode:
                    write_start = (write_pages + geo.written_pages(decoder_ctx, read_ctx).sum(axis=1)) * page_bytes
                    write_end = (write_pages + geo.written_pages(decoder_ctx, contexts).sum(axis=1)) * page_bytes
                if self.staging_layers:
                    if sim.hbm_out:
                        read_buffer.fill(fixed_read_buffer)
                    else:
                        bursts = geo.per_request_burst_bytes(read_ctx.ravel()).reshape(-1, *read_ctx.shape)
                        layer_max = bursts.sum(axis=2).max(axis=0) * self.stack_scale * self.read_burst_scale
                        read_buffer = self.staging_layers * (layer_max + self.staged_weight_bytes)

            required_start = self.weights + resident_start + workspace + write_start + read_buffer
            required_end = self.weights + resident_end + workspace + write_end + read_buffer
            required = np.maximum(required_start, required_end)
            self.decode_s += float(seconds.sum())
            self.over_s += float(seconds[required > self.capacity].sum())
            i = int(required.argmax())
            if self.peak is None or required[i] > self.peak[0]:
                if required_start[i] > required_end[i]:
                    time_s = max(start + (int(offsets[i]) - 1) * step_s, self.warmup_s)
                    resident, write_buffer = resident_start[i], write_start[i]
                else:
                    time_s = min(float(end[i]), self.horizon_s)
                    resident, write_buffer = resident_end[i], write_end[i]
                self.peak = (float(required[i]), time_s, batch, float(resident),
                             workspace, float(write_buffer), float(read_buffer[i]))

    def summary(self):
        if self.peak is None:
            required = time_s = batch = resident = workspace = write_buffer = read_buffer = None
        else:
            required, time_s, batch, resident, workspace, write_buffer, read_buffer = self.peak
        return {
            "hbm_capacity_gb": self.capacity / 1e9,
            "hbm_required_peak_gb": None if required is None else required / 1e9,
            "hbm_peak_t_s": time_s,
            "hbm_peak_batch": batch,
            "hbm_peak_weights_gb": self.weights / 1e9,
            "hbm_peak_kv_gb": None if resident is None else resident / 1e9,
            "hbm_peak_workspace_gb": None if workspace is None else workspace / 1e9,
            "hbm_peak_write_staging_gb": None if write_buffer is None else write_buffer / 1e9,
            "hbm_peak_read_staging_gb": None if read_buffer is None else read_buffer / 1e9,
            "hbm_peak_fits": None if required is None else required <= self.capacity,
            "hbm_observed_decode_s": self.decode_s,
            "hbm_over_capacity_s": self.over_s,
            "hbm_over_capacity_decode_share": self.over_s / self.decode_s if self.decode_s else None,
        }
