"""Timed prefill writes for the event simulator. Storage reserves pages at admission."""
from collections import deque
import math

import numpy as np

from ..interference import STEP_DELAY_KEYS, interference_step_series, prefill_step_pages


class PrefillArrivals:
    def __init__(self, slots, stacks):
        self.ready_s = np.zeros(slots)
        self.written = np.zeros(stacks)
        self.mark = np.zeros(stacks)
        self.busy_until = 0.0
        self.events = deque()
        self.mean_control = 0.0
        self.max_control = 0.0
        self.write_step_fraction = 0.0
        self.samples = np.array([], dtype=float)

    def schedule(self, slot, now, duration, pages):
        start = max(now, self.busy_until)
        end = start + duration
        if not math.isfinite(end):
            raise ValueError("prefill duration exceeds the simulation's time range")
        self.busy_until = self.ready_s[slot] = end
        if pages.any():
            self.events.append((start, end, pages))

    def _window(self, start, end, steps):
        while self.events and self.events[0][1] < start:
            self.events.popleft()
        overlapping = []
        for lo, hi, pages in self.events:
            if lo >= end:
                break
            overlapping.append((lo - start, hi - start, pages))
        return np.array([
            prefill_step_pages(((lo, hi, pages[st]) for lo, hi, pages in overlapping),
                               end - start, (end - start) / steps, steps=steps)
            for st in range(len(self.written))
        ])

    def interference(self, sim, step, start, steps, reader_stacks, read_stacks):
        options = sim.opt
        prefill = self._window(start, sim.t, steps)
        background = np.maximum(0, sim.stack_programs - sim.stack_m5_mark[0] - (self.written - self.mark))
        programs = prefill + background[:, None] / steps
        erases = sim.stack_erases - sim.stack_m5_mark[1]
        self.mark = self.written.copy()
        active = (programs > 1e-6) | (erases[:, None] > 0)
        any_writes = active.any(axis=0)
        sim.m5_any_write = bool(any_writes.any())
        self.write_step_fraction = float(any_writes.mean())
        sim.m5_affected_frac = (self.write_step_fraction if sim.striped_stacks else
                                float(active[reader_stacks].mean()))
        sim.acc["prefill_decode_pages"] += float(prefill.sum())
        values = np.zeros((steps, len(STEP_DELAY_KEYS)))
        control = np.zeros(len(STEP_DELAY_KEYS))
        if options.m5 != "off":
            device = sim.dev
            for stack in np.flatnonzero(active.any(axis=1)):
                if read_stacks is not None and stack not in read_stacks:
                    continue
                load = {"erases": erases[stack] / steps, "wave_banks": sim.row,
                        **step.interference_gaps, "step_ns": step.tpot_ns}
                profile, average = interference_step_series(
                    programs[stack], load, options.m5, options.t_prog, options.t_bers, options.suspend_ns,
                    device.effective_dies, device.effective_banks_per_die, options.block_unit,
                )
                np.maximum(values, profile, out=values)
                np.maximum(control, [average[key] for key in STEP_DELAY_KEYS], out=control)
        sim.m5_extra, sim.m5_extra_die, sim.m5_extra_bank = values[:, :3].mean(axis=0)
        self.samples = values[:, 0]
        self.mean_control = float(control[0])
        if sim.warm is not None:
            peak, die, bank = values[:, 3:].max(axis=0)
            sim.max_step_extra = max(sim.max_step_extra, peak)
            sim.max_step_extra_die = max(sim.max_step_extra_die, die)
            sim.max_step_extra_bank = max(sim.max_step_extra_bank, bank)
            self.max_control = max(self.max_control, float(control[3]))
