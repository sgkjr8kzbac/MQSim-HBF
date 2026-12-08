"""Structural and liveness checks for address traces used in verification."""
import numpy as np

from ..frontend.addrtrace import TraceValidator as _TraceValidator
from ..frontend.pages import BURST_BYTES


class TraceValidator(_TraceValidator):
    """Validate per-record columns and explicit burst bitmaps before replaying liveness."""

    def feed(self, chunk):
        if not isinstance(chunk.lpa, np.ndarray) or chunk.lpa.ndim != 1:
            raise ValueError("Address trace lpa must be a one-dimensional array")
        shape = (len(chunk),)
        for name in ("subbatch", "request", "op", "useful_bytes", "burst_bytes", "burst_runs", "cls"):
            column = getattr(chunk, name)
            if not isinstance(column, np.ndarray) or column.shape != shape:
                raise ValueError(f"Address trace {name} must contain one value per record")

        masks = chunk.burst_mask
        if masks is not None:
            if not isinstance(masks, np.ndarray) or masks.shape != shape or masks.dtype != np.uint64:
                raise ValueError("Burst masks must contain one unsigned 64-bit value per record")
            specified = masks != 0
            full_mask = (1 << min(self.cfg.page_bytes // BURST_BYTES, 64)) - 1
            if np.any(specified & ((masks > full_mask) | (chunk.op != "R"))):
                raise ValueError("Burst mask selects units outside the page or belongs to a non-read record")
            full = specified & (masks == full_mask)
            if np.any(full & ((chunk.burst_bytes != full_mask.bit_count() * BURST_BYTES) |
                              (chunk.burst_runs != 1))):
                raise ValueError("Burst mask does not match the record's burst byte and run counts")
            for i in np.flatnonzero(specified & ~full):
                mask = int(masks[i])
                runs = (mask & ~(mask << 1)).bit_count()
                if chunk.burst_bytes[i] != mask.bit_count() * BURST_BYTES or chunk.burst_runs[i] != runs:
                    raise ValueError("Burst mask does not match the record's burst byte and run counts")

        super().feed(chunk)


def validate(cfg, trace):
    """Validate the record structure and page liveness of an address trace."""
    validator = TraceValidator(cfg, trace.meta.get("resident", ()))
    for chunk in trace.chunks:
        validator.feed(chunk)
