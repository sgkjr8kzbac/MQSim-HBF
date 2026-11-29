"""Placement choices shared by the snapshot, segment, and page-level models."""
from bisect import bisect_left
import hashlib
import math

import numpy as np


STACK_POLICIES = ("striped", "per_request")
STACK_ASSIGNMENTS = ("least_loaded", "hash")
PREFIX_SCOPES = ("stack", "global")
LIFETIME_BUCKETS = ("none", "start_time", "output_len")


def hash_stack(key, stacks):
    digest = hashlib.blake2b(str(key).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % stacks


def request_stack_key(req, kind):
    if kind == "session":
        session = req.session if req.session >= 0 else req.session_id
        if session >= 0:
            return f"session:{session}"
    elif kind == "prefix" and req.prefix >= 0:
        return f"prefix:{req.prefix}"
    return f"request:{req.id}"


def choose_partition(load, *, stacks=1, stack_policy=None, hash_key=None, wear=None,
                     running_parts=(), tolerance=0):
    """Choose a stack first for per-request placement, then its lowest-load partition.

    Striped placement returns a local partition index using the aggregate load across stacks.
    A snapshot may already hold aggregate loads and pass a single virtual stack.
    """
    if len(load) == 1:
        return 0
    loads = np.asarray(load)
    pec = np.asarray(wear) if wear is not None else None
    offset = 0
    if stacks > 1:
        loads = loads.reshape(stacks, -1)
        if pec is not None:
            pec = pec.reshape(loads.shape)
        if stack_policy == "striped":
            loads = loads.sum(axis=0)
            pec = pec.sum(axis=0) if pec is not None else None
        else:
            parts = loads.shape[1]
            if hash_key is not None:
                stack = hash_stack(hash_key, stacks)
            else:
                totals = loads.sum(axis=1)
                lowest = np.flatnonzero(totals <= totals.min() + tolerance)
                if len(lowest) > 1 and len(running_parts):
                    running = np.bincount(np.asarray(running_parts) // parts, minlength=stacks)
                    lowest = lowest[running[lowest] == running[lowest].min()]
                stack = lowest[0] if pec is None or len(lowest) == 1 else lowest[np.argmin(pec[lowest].sum(axis=1))]
            offset = int(stack) * parts
            loads = loads[stack]
            pec = pec[stack] if pec is not None else None
    lowest = np.flatnonzero(loads <= loads.min() + tolerance)
    return offset + int(lowest[0] if pec is None or len(lowest) == 1 else lowest[np.argmin(pec[lowest])])


def prefix_key(key, stack, stacks, stack_policy, scope):
    """A prefix is replicated only for per-request placement with stack scope."""
    return (stack, key) if stacks > 1 and stack_policy == "per_request" and scope == "stack" else key


def frontier_bucket(mode, *, start=0, output=0, bounds=(), window=1, slots=None, prefix=False,
                    separate_prefix=False):
    """Select a lifetime bucket and epoch. A separate prefix frontier uses bucket zero."""
    if mode == "none" or (prefix and separate_prefix):
        return 0, -1
    if prefix:
        return slots - 1, -1
    if mode == "output_len":
        return bisect_left(bounds, output), -1
    epoch = math.floor(start / window + 1e-12)
    return (epoch if slots is None else epoch % slots), epoch
