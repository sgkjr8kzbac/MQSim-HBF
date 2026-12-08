"""FIFO prefill work and transfer completion events."""
from collections import deque
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class PrefillWrite:
    entry: int
    pages: float
    lo: int
    hi: int
    align: bool
    prefix: bool
    bucket: int
    epoch: int


@dataclass(frozen=True)
class Prefill:
    slot: int
    ready: float
    writes: tuple
    cached: tuple
    retire: float
    read_weights: bool


class PrefillQueue:
    def __init__(self):
        self.pending = deque()
        self.busy_until = 0.0

    def schedule(self, slot, earliest, duration, writes, cached, retire, read_weights):
        ready = max(earliest, self.busy_until) + duration
        if not math.isfinite(ready):
            raise ValueError("prefill duration exceeds the simulation's time range")
        self.pending.append(Prefill(slot, ready, writes, cached, retire, read_weights))
        self.busy_until = ready

    def next_ready(self):
        return self.pending[0].ready if self.pending else math.inf
