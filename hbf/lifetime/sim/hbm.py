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
        self.evaluator, self.options = evaluator, options
        self.capacity = budget.effective_hbm_bytes
        self.sram_capacity = budget.base_die_sram_bytes
        self.weights_fraction = 1.0 if split is None else split.hbm_frac
        self.weights = budget.weights_bytes
        self.workspace_per_request = budget.activation_workspace_bytes
        self.hbm_workspace = budget.attach != "hbf_only"
        self.staging_layers = options.staging_layers
        self.staged_weight_bytes = max(split.layer_hbf_bytes, default=0.0) if split is not None else 0.0
        self.head_staging_bytes = split.lm_head_hbf_bytes if split is not None else 0.0
        self.read_burst_scale = getattr(sim.clock, "ratios", {}).get("burst", 1.0)
        self.stack_scale = 1 if sim.multi_stack else sim.opt.stacks
        self.warmup_s = sim.opt.warmup_h * 3600
        self.horizon_s = sim.opt.hours * 3600
        self.decode_s = self.over_s = 0.0
        self.peak = None
        self.sram_peak = None
        self.reservations = {}
        self.read_buffer_cache = {}

    def _request_bound(self, sim, start, end):
        key = (start, end)
        if key not in self.reservations:
            geo = sim.geo
            contexts = np.arange(start, end + 1)
            if sim.hbm_out:
                resident = float(geo.hbm_bytes(start)) + (end - start) * geo.hbf_token_bytes
                read = geo.per_request_burst_bytes(contexts[:1])[:, 0]
                write = 0
            else:
                resident = float(geo.hbm_bytes(contexts).max())
                read = geo.per_request_burst_bytes(contexts[:-1]).max(axis=1) if end > start else 0
                write = float(geo.written_pages(contexts[:-1], contexts[1:]).max(initial=0))
            if len(self.reservations) >= 1024:
                self.reservations.clear()
            self.reservations[key] = (resident, read, write)
        return self.reservations[key]

    def admits(self, sim, start, end, *, include_admitted=True):
        """Reserve future KV growth and space for the minimum decode write flush."""
        bounds = [self._request_bound(sim, start, end)]
        if include_admitted:
            admitted = sim.sl_on
            prompts = sim.sl_ctx[admitted] - sim.sl_gen[admitted]
            bounds.extend(self._request_bound(sim, int(lo), int(hi)) for lo, hi in zip(prompts, sim.sl_end[admitted]))
        resident = sum(row[0] for row in bounds) * self.stack_scale
        batch = len(bounds) * self.stack_scale
        workspace = self.workspace_per_request * batch
        write = (len(bounds) * sim.geo.partial_pages() + sum(row[2] for row in bounds))
        write *= self.stack_scale * sim.dev.page_bytes
        layer_max = float(np.max(sum(row[1] for row in bounds))) * self.stack_scale * self.read_burst_scale
        read = self._read_staging(layer_max)
        return bool(self._fits(resident, workspace + write + read))

    def _read_staging(self, kv_bytes):
        if not self.staging_layers:
            return 0.0
        return np.maximum(self.staging_layers * (kv_bytes + self.staged_weight_bytes), self.head_staging_bytes)

    def _fits(self, resident, working):
        if self.hbm_workspace:
            return self.weights + resident + working <= self.capacity
        return (self.weights + resident <= self.capacity) & (working <= self.sram_capacity)

    def _footprints(self, sim, decoding, offsets):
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
        workspace = batch * self.workspace_per_request
        held_tokens = sim.sl_gen[admitted].sum() if sim.hbm_out else 0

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

        page_bytes = sim.dev.page_bytes * self.stack_scale
        write_start = write_end = np.full(len(offsets), write_pages * page_bytes)
        if sim.writes_decode:
            write_start = (write_pages + geo.written_pages(decoder_ctx, read_ctx).sum(axis=1)) * page_bytes
            write_end = (write_pages + geo.written_pages(decoder_ctx, contexts).sum(axis=1)) * page_bytes
        read_buffer = np.zeros(len(offsets))
        if self.staging_layers:
            if sim.hbm_out:
                key = tuple(decoder_ctx.tolist())
                if key not in self.read_buffer_cache:
                    max_burst = geo.per_request_burst_bytes(decoder_ctx).sum(axis=1).max()
                    if len(self.read_buffer_cache) >= 256:
                        self.read_buffer_cache.clear()
                    self.read_buffer_cache[key] = max_burst
                layer_max = self.read_buffer_cache[key]
            else:
                bursts = geo.per_request_burst_bytes(read_ctx.ravel()).reshape(-1, *read_ctx.shape)
                layer_max = bursts.sum(axis=2).max(axis=0)
            read_buffer[:] = self._read_staging(layer_max * self.stack_scale * self.read_burst_scale)
        return batch, workspace, resident_start, resident_end, write_start, write_end, read_buffer

    def step_limit(self, sim, decoding, steps):
        """Return the longest prefix of the proposed steps fitting before the next flush."""
        tile = max(1, 16384 // len(decoding))
        for first in range(1, steps + 1, tile):
            offsets = np.arange(first, min(first + tile, steps + 1))
            _, ws, kv0, kv1, write0, write1, read = self._footprints(sim, decoding, offsets)
            fail = np.flatnonzero(~(self._fits(kv0, ws + write0 + read) & self._fits(kv1, ws + write1 + read)))
            if fail.size:
                return first + int(fail[0]) - 1
        return steps

    def observe(self, sim, decoding, steps, step_s):
        """Measure each scheduled step using the admission and stepping ledger."""
        start = sim.t
        end = min(start + steps * step_s, self.horizon_s)
        if end <= self.warmup_s or start >= self.horizon_s:
            return
        tile = max(1, 16384 // len(decoding))
        for first in range(1, steps + 1, tile):
            offsets = np.arange(first, min(first + tile, steps + 1))
            times = start + offsets * step_s
            seconds = np.maximum(0, np.minimum(times, end) - np.maximum(times - step_s, self.warmup_s))
            keep = seconds > 0
            if not keep.any():
                continue
            times, seconds, offsets = times[keep], seconds[keep], offsets[keep]
            batch, ws, kv0, kv1, write0, write1, read = self._footprints(sim, decoding, offsets)
            work0, work1 = ws + write0 + read, ws + write1 + read
            req0 = self.weights + kv0 + (work0 if self.hbm_workspace else 0)
            req1 = self.weights + kv1 + (work1 if self.hbm_workspace else 0)
            required = np.maximum(req0, req1)
            self.decode_s += float(seconds.sum())
            fit = self._fits(kv0, work0) & self._fits(kv1, work1)
            self.over_s += float(seconds[~fit].sum())
            i = int(required.argmax())
            if self.peak is None or required[i] > self.peak[0]:
                if req0[i] > req1[i]:
                    time_s = max(times[i] - step_s, self.warmup_s)
                    resident, write_buffer = kv0[i], write0[i]
                else:
                    time_s = min(float(times[i]), self.horizon_s)
                    resident, write_buffer = kv1[i], write1[i]
                self.peak = (float(required[i]), time_s, batch, float(resident),
                             ws if self.hbm_workspace else 0.0, float(write_buffer) if self.hbm_workspace else 0.0,
                             float(read[i]) if self.hbm_workspace else 0.0)
            if not self.hbm_workspace:
                working = np.maximum(work0, work1)
                j = int(working.argmax())
                if self.sram_peak is None or working[j] > self.sram_peak[0]:
                    self.sram_peak = (float(working[j]), batch, float(max(write0[j], write1[j]) + read[j]))

    def fit_summary(self, sim):
        peak = self.peak
        batch, resident, staging = (peak[2], peak[3], peak[5] + peak[6]) if peak else (0, 0.0, 0.0)
        capacity = self.evaluator.check_hbm_capacity(
            sim.model, sim.gpu, batch=max(1, batch), include_activations=bool(batch),
            options=self.options, hbf_stacks=sim.opt.stacks, weights_on_hbm_frac=self.weights_fraction,
            hbm_kv_bytes=resident, staging_bytes=staging, strict=False,
        )
        reports = [capacity]
        if self.sram_peak is not None:
            _, batch, staging = self.sram_peak
            reports.append(self.evaluator.check_hbm_capacity(
                sim.model, sim.gpu, batch=batch, options=self.options, hbf_stacks=sim.opt.stacks,
                weights_on_hbm_frac=self.weights_fraction, staging_bytes=staging, strict=False,
            ))
        blocked = sim.hbm_blocked_request
        stalled = blocked is not None and not self.admits(sim, *blocked, include_admitted=False)
        messages = [cap.message for cap in reports if cap.message]
        if stalled:
            messages.append("The head-of-line request cannot be admitted under strict HBM capacity "
                            "even with no other requests running.")
        return {"hbm_fits": not stalled and all(cap.fits for cap in reports),
                "hbm_fit_message": " ".join(messages)}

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
