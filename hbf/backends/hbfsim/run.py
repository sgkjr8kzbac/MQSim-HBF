"""Run HBFSim persistent sessions (`hbfsim`) and reference replay (`hbfsim-reference`)."""
from __future__ import annotations

import csv
import hashlib
import heapq
import json
import math
import os
import select
import subprocess
import tempfile
import time
from contextlib import suppress
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ...device.config import CONFIG_DIR, DEFAULT_READ_COMMAND_NS
from ...frontend.pages import BURST_BYTES
from ...util import dump, write_table
from .build import build, patch_series, sha256, version
from .convert import (
    ConvertedTrace,
    HbfSimGeometry,
    _TraceConversion,
    _check_page_geometry,
    hbfsim_geometry,
    write_replay_trace,
)
from .parse import (
    HBF_ACCOUNTING_FIELDS,
    aggregate_layer_rows,
    aggregate_step_rows,
    extract_hbf_delta,
    extract_hbf_stop,
    parse_wear_snapshot,
)

HBFSIM_OCP_CFG = CONFIG_DIR / "hbfsim-ocp.cfg"
DEFAULT_OOB_BYTES = 224
# These settings describe the converted addresses or the host's replay semantics.
RESOLVED_REPLAY_SETTINGS = frozenset({
    "hbf-stacks", "hbf-channels", "hbf-dies-per-channel", "hbf-planes-per-die",
    "hbf-blocks-per-plane", "hbf-pages-per-block", "hbf-page-size", "hbf-speed-grade",
    "hbf-capacity-gb", "hbf-capacity-bytes", "hbf-capacity-ratio",
    "hbf-mapping-mode", "hbf-zone-size-blocks", "hbf-die-blocking", "hbf-initial-free-blocks-erased",
})
# Frozen HBFSim fine-v1 frontend overlay (configs/overlays/hbf/frontend/fine-v1.cfg).
FINE_V1_OVERLAY: dict[str, object] = {
    "hbf-mapping-compute-workers": 64,
    "hbf-read-buffer-coalescing": "true",
    "hbf-read-mshr-entries-per-stack": "auto",
    "hbf-read-mshr-targets-per-entry": 64,
    "hbf-read-mshr-check-ns": 0.03125,
    "hbf-read-mshr-admission-timed": "true",
    "hbf-ingress-buffer-tags": "true",
    "hbf-write-buffer-shared-hbm": "true",
}


def _channel_raw_bw_gb_s(cfg, geom: HbfSimGeometry, oob_bytes: int = DEFAULT_OOB_BYTES) -> float:
    """Internal per-channel raw codeword bandwidth (payload + OOB) matching ``cfg.aggregate_gb_s`` per stack."""
    payload_per_ch = cfg.aggregate_gb_s / geom.channels_per_stack
    return payload_per_ch * (cfg.page_bytes + oob_bytes) / cfg.page_bytes


def write_config(
    cfg,
    path: Path,
    *,
    geom: HbfSimGeometry | None = None,
    speed_grade: int | None = None,
    die_blocking: bool = False,
    match_core_bw: bool = True,
    initial_free_blocks_erased: bool = False,
    fine_v1: bool = False,
    overrides: dict[str, object] | None = None,
) -> HbfSimGeometry:
    """Generate a matching raw-physical config with optional device timing overrides."""
    _check_page_geometry(cfg, geom)
    expected = hbfsim_geometry(cfg, speed_grade=speed_grade)
    if geom is not None and geom != expected:
        raise ValueError(f"HBFSim geometry {geom!r} differs from the configured {expected!r}")
    geom = expected
    settings = {}
    for raw_key, raw_value in (overrides or {}).items():
        key = raw_key.strip()
        value = str(raw_value).lower() if isinstance(raw_value, bool) else str(raw_value)
        if not key or any(c.isspace() or c in "=#" for c in key) or "\n" in value or "\r" in value:
            raise ValueError(f"Expected one HBFSim config setting for {raw_key!r}")
        if key in settings:
            raise ValueError(f"Duplicate HBFSim config override for {key!r}")
        settings[key] = value
    oob = int(settings.get("hbf-oob-bytes", DEFAULT_OOB_BYTES))
    # Default HBFSim ECC raw bandwidth is 101.25 GB/s; ensure ecc_decode_latency_ns covers II.
    chan_bw = _channel_raw_bw_gb_s(cfg, geom, oob) if match_core_bw else 101.25
    ecc_bw = max(101.25, chan_bw)

    kv: dict[str, object] = {
        "hbf-standard": "OCP-HBF-0.7.0-2026-08-03",
        "hbm-standard": "JEDEC-JESD270-4-2025-04",
        "hbf-processor-interconnect": "ucie",
        "hbf-speed-grade": geom.speed_grade,
        "hbf-stacks": geom.stacks,
        "hbf-channels": geom.channels_per_stack,
        "hbf-dies-per-channel": geom.dies_per_channel,
        "hbf-planes-per-die": geom.planes_per_die,
        "hbf-blocks-per-plane": geom.blocks_per_plane,
        "hbf-pages-per-block": geom.pages_per_block,
        "hbf-page-size": geom.page_bytes,
        "hbf-oob-bytes": oob,
        "hbf-media-lanes-per-plane": 1,
        "hbf-page-buffer-banks-per-plane": 2,
        # Disjoint bursts from one source page share its pending decoded fill.
        # Raw-physical reads do not use the logical read MSHR.
        "hbf-read-buffer-coalescing": "true",
        "hbf-read-ns": cfg.read_ns,
        "hbf-program-ns": cfg.program_ns,
        "hbf-erase-ns": cfg.erase_ns,
        "hbf-ecc-decode-latency-ns": 500,
        "hbf-ecc-encode-latency-ns": 500,
        "hbf-ecc-decode-raw-bw": f"{ecc_bw:.6g}",
        "hbf-ecc-encode-raw-bw": f"{ecc_bw:.6g}",
        "hbf-channel-bw": f"{chan_bw:.6g}",
        "hbf-tsv-bw": 1644,
        "hbf-media-lane-bw": 2048,
        "hbf-logic-sram-bw": 2048,
        "hbf-page-buffer-bw": 2048,
        "hbf-mapping-mode": "raw-physical",
        "hbf-write-coalescing": "false",
        "hbf-write-buffer-pages": 0,
        "hbf-write-buffer-flush-threshold-pages": 0,
        "hbf-auto-gc-enabled": "false",
        "hbf-gc-reserved-free-blocks-per-plane": 0,
        "hbf-zone-size-blocks": 1,
        "hbf-thermal-enable": "false",
        "hbf-initial-free-blocks-erased": "true" if initial_free_blocks_erased else "false",
        "hbf-die-blocking": "true" if die_blocking else "false",
    }
    if fine_v1:
        kv.update(FINE_V1_OVERLAY)
    for key, value in settings.items():
        if key in RESOLVED_REPLAY_SETTINGS and (key not in kv or value.strip() != str(kv[key])):
            raise ValueError(f"Cannot override {key}={value!r}: replay resolved {kv.get(key, 'device geometry')!r}. "
                             "Set the device geometry or the corresponding replay option before conversion.")
        kv[key] = value
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Auto-generated HBFSim raw-physical configuration\n"]
    lines.extend(f"{k}={v}\n" for k, v in kv.items())
    path.write_text("".join(lines), encoding="utf-8")
    return geom


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class HbfSimError(RuntimeError):
    """Raised when the HBFSim engine returns an error receipt or terminates abnormally."""


def _wait_for_pipe(fd: int, event: int, deadline: float) -> None:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("deadline exceeded")
    poller = select.poll()
    poller.register(fd, event)
    if not poller.poll(math.ceil(remaining * 1000)):
        raise TimeoutError("deadline exceeded")


class HbfSimSession:
    """Interactive wrapper around the compiled ``hbfsim`` transaction engine.

    ``timeout_s`` bounds startup and each command's write and reply together.
    Shutdown shares the same limit, capped at 30 seconds.
    """

    def __init__(
        self,
        config_path: Path,
        work_dir: Path,
        *,
        binary: Path | None = None,
        enable_hbm: bool = False,
        enable_hbf: bool = True,
        static_blocks_per_plane: int = 0,
        published_blocks_per_plane: int = 0,
        heatmap_path: Path | None = None,
        heatmap_bins: int = 0,
        cli_overrides: dict[str, str] | None = None,
        timeout_s: float = 1200,
    ):
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("HBFSim session timeout must be positive and finite")
        self._timeout_s = timeout_s
        self.binary = Path(binary or build(target="hbfsim")).resolve()
        self.config_path = Path(config_path).resolve()
        self.work_dir = Path(work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.wear_prefix = self.work_dir / "wear"

        cmd = [
            str(self.binary),
            "--system-config", str(self.config_path),
            "--enable-hbm", "true" if enable_hbm else "false",
            "--enable-hbf", "true" if enable_hbf else "false",
            "--hbf-wear-output-prefix", str(self.wear_prefix),
        ]
        if static_blocks_per_plane:
            cmd.extend(["--static-hbf-blocks-per-plane", str(static_blocks_per_plane)])
        if published_blocks_per_plane:
            cmd.extend(["--published-hbf-blocks-per-plane", str(published_blocks_per_plane)])
        if heatmap_path is not None and heatmap_bins > 0:
            cmd.extend([
                "--hbf-physical-heatmap", str(Path(heatmap_path).resolve()),
                "--hbf-physical-heatmap-bins", str(heatmap_bins),
            ])
        if cli_overrides:
            for k, v in cli_overrides.items():
                cmd.extend([f"--{k}", str(v)])

        self.command = cmd
        # A child writing diagnostics must make progress even when the parent is reading stdout.
        self._stderr = tempfile.TemporaryFile()
        try:
            self._proc = subprocess.Popen(
                cmd,
                cwd=str(self.work_dir),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._stderr,
                bufsize=0,
            )
        except BaseException:
            self._stderr.close()
            raise
        self._stdout_pending = bytearray()
        try:
            os.set_blocking(self._proc.stdin.fileno(), False)
            self.ready_receipt = self._exchange(None, time.monotonic() + self._timeout_s, "startup")
            if self.ready_receipt.get("result") != "ready":
                raise HbfSimError(f"HBFSim failed to start: {self.ready_receipt}")
        except BaseException:
            self._dispose()
            raise

    def _read_json(self, deadline: float) -> dict:
        fd = self._proc.stdout.fileno()
        pending = self._stdout_pending
        end = pending.find(b"\n")
        while end < 0:
            _wait_for_pipe(fd, select.POLLIN, deadline)
            chunk = os.read(fd, 65536)
            if not chunk:
                raise EOFError("closed stdout before a complete receipt")
            end = chunk.find(b"\n")
            if end >= 0:
                end += len(pending)
            pending.extend(chunk)
        receipt = json.loads(pending[:end])
        del pending[:end + 1]
        if not isinstance(receipt, dict):
            raise ValueError("expected a JSON object as a receipt")
        return receipt

    def _exchange(self, text: str | None, deadline: float, operation: str) -> dict:
        if self._stderr.closed:
            raise HbfSimError("HBFSim session is closed")
        try:
            if text is not None:
                fd = self._proc.stdin.fileno()
                data = memoryview(text.encode("utf-8"))
                while data:
                    _wait_for_pipe(fd, select.POLLOUT, deadline)
                    try:
                        data = data[os.write(fd, data):]
                    except BlockingIOError:
                        continue
            return self._read_json(deadline)
        except (OSError, EOFError, ValueError) as error:
            details = self._dispose(read_stderr=True)
            suffix = f": {details}" if details else ""
            raise HbfSimError(f"HBFSim {operation} failed ({error}, rc={self._proc.returncode}){suffix}") from error
        except BaseException:
            self._dispose()
            raise

    def _send(self, text: str) -> dict:
        return self._exchange(text, time.monotonic() + self._timeout_s, "command")

    def _send_batch_body(self, batch_id: str, body: str, *, completions: bool = False) -> dict:
        digest = _digest(body)
        comp_flag = 1 if completions else 0
        msg = f"BEGIN {batch_id} {digest} {digest} completions={comp_flag}\n{body}END {batch_id}\n"
        receipt = self._send(msg)
        if receipt.get("result") == "error":
            raise HbfSimError(receipt.get("message", str(receipt)))
        return receipt

    def run_batch(
        self,
        batch_id: str,
        transactions: list[tuple[str, str, str, int, int, float]],
        *,
        completions: bool = False,
    ) -> dict:
        """Submit a ``BEGIN ... TX ... END`` batch.

        Each tuple is ``(tx_id, target, op, addr, bytes, issue_ns)``.
        """
        body = "".join(
            f"TX id={tx_id} target={target} op={op} addr={addr} bytes={nbytes} "
            f"issue_ns={issue_ns:.6f} duration_ns=0 deps=- stack=-\n"
            for tx_id, target, op, addr, nbytes, issue_ns in transactions
        )
        return self._send_batch_body(batch_id, body, completions=completions)

    def run_physical_batch(
        self,
        batch_id: str,
        tx_prefix: str,
        ops,
        addrs,
        nbytes,
        *,
        issue_ns: float = 0.0,
        completions: bool = False,
    ) -> dict:
        """Submit a columnar raw-physical ``HBF_PHYSICAL`` batch without per-request Python objects."""
        tail = f" issue_ns={float(issue_ns):.6f} duration_ns=0 deps=- stack=-\n"
        ops_l = ops.tolist() if hasattr(ops, "tolist") else ops
        addrs_l = addrs.tolist() if hasattr(addrs, "tolist") else addrs
        bytes_l = nbytes.tolist() if hasattr(nbytes, "tolist") else nbytes
        body = "".join(
            f"TX id={tx_prefix}/{i} target=HBF_PHYSICAL op={op} addr={addr} bytes={nb}{tail}"
            for i, (op, addr, nb) in enumerate(zip(ops_l, addrs_l, bytes_l, strict=True))
        )
        return self._send_batch_body(batch_id, body, completions=completions)

    def zone_command(
        self,
        command: str,
        op_id: str,
        *,
        stack: int = 0,
        channel: int = 0,
        zone: int = 0,
        argument: int = 0,
    ) -> dict:
        """Execute a ``ZONE_*`` command (e.g. ``ZONE_POPULATE``, ``ZONE_INVALIDATE``, ``ZONE_RESET``)."""
        receipt = self._send(f"{command} {op_id} {stack} {channel} {zone} {argument}\n")
        if receipt.get("result") == "error":
            raise HbfSimError(receipt.get("message", str(receipt)))
        return receipt

    def zone_write_batch(
        self,
        batch_id: str,
        fragments: list[tuple[str, float, int, int]],
    ) -> dict:
        """Execute ``ZONE_WRITE_BATCH`` with ``(frag_id, arrival_offset_ns, byte_addr, bytes)``."""
        lines = [f"ZONE_WRITE_BATCH {batch_id} {len(fragments)}"]
        for frag_id, arr_ns, addr, nbytes in fragments:
            lines.append(f"{frag_id} {arr_ns:.6f} {addr} {nbytes}")
        receipt = self._send("\n".join(lines) + "\n")
        if receipt.get("result") == "error":
            raise HbfSimError(receipt.get("message", str(receipt)))
        return receipt

    def wear_snapshot(self, snap_id: str = "final") -> dict:
        receipt = self._send(f"WEAR_SNAPSHOT {snap_id}\n")
        if receipt.get("result") == "error":
            raise HbfSimError(receipt.get("message", str(receipt)))
        return parse_wear_snapshot(receipt)

    def _dispose(self, *, read_stderr: bool = False) -> str:
        if self._stderr.closed:
            return ""
        try:
            if self._proc.poll() is None:
                with suppress(ProcessLookupError):
                    self._proc.kill()
                self._proc.wait()
            if read_stderr:
                # Keep the end of large stderr reports where the failure is usually logged.
                size = self._stderr.seek(0, os.SEEK_END)
                self._stderr.seek(max(0, size - 8192))
                return self._stderr.read().decode("utf-8", errors="replace").strip()
            return ""
        finally:
            self._proc.stdin.close()
            self._proc.stdout.close()
            self._stderr.close()

    def close(self) -> dict | None:
        if self._stderr.closed:
            return None
        try:
            if (rc := self._proc.poll()) is not None:
                details = self._dispose(read_stderr=True)
                suffix = f": {details}" if details else ""
                raise HbfSimError(f"HBFSim exited before QUIT (rc={rc}){suffix}")
            deadline = time.monotonic() + min(30, self._timeout_s)
            receipt = self._exchange("QUIT\n", deadline, "shutdown")
            try:
                rc = self._proc.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired as error:
                raise HbfSimError("HBFSim did not exit after its shutdown receipt") from error
            if rc or receipt.get("result") != "stopped":
                raise HbfSimError(f"HBFSim failed to stop (rc={rc}): {receipt}")
            self.stop_receipt = receipt
            return receipt
        finally:
            self._dispose()

    def __enter__(self) -> HbfSimSession:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            self.close()
        except HbfSimError as error:
            if exc is None:
                raise
            exc.add_note(str(error))


def _unpack_wear_erases(geom: HbfSimGeometry, static_blocks: int, wear: dict) -> np.ndarray:
    """Map ``WEAR_SNAPSHOT`` ``block_erase_counts`` onto flat ``(stack, ch, die, plane, block)`` indices.

    Matches HBFSim's ``HbfController::block_erase_counts()`` (``src/host/hbf_controller.cpp:3098``),
    which iterates ``blocks_`` in ``block_index`` order ``((((stack * C + ch) * D + die) * P + plane) * B + block)``
    and omits ``BlockRole::StaticReadOnly`` blocks ``[0, static_blocks)`` on each plane (whose erase count is 0).
    """
    erases = np.zeros(geom.total_blocks, dtype=np.int64)
    writable_per_plane = geom.blocks_per_plane - static_blocks
    raw = wear.get("block_erase_counts") or []
    if writable_per_plane <= 0:
        return erases
    expected = geom.total_planes * writable_per_plane
    if len(raw) != expected:
        raise HbfSimError(
            f"WEAR_SNAPSHOT block_erase_counts length {len(raw)} != expected {expected} "
            f"(planes={geom.total_planes}, writable_blocks_per_plane={writable_per_plane})"
        )
    if raw:
        w_arr = np.asarray(raw, dtype=np.int64).reshape(geom.total_planes, writable_per_plane)
        erases.reshape(geom.total_planes, geom.blocks_per_plane)[:, static_blocks:] = w_arr
    return erases


def _write_block_counts_csv(
    path: Path,
    geom: HbfSimGeometry,
    reads: np.ndarray,
    programs: np.ndarray,
    erases: np.ndarray,
) -> int:
    """Write blocks with a positive counter to ``block_counts.csv`` in physical order."""
    rows = 0
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["stack", "channel", "die", "plane", "block", "reads", "programs", "erases"])
        chunk_blocks = 8192
        for start in range(0, len(reads), chunk_blocks):
            chunk = slice(start, start + chunk_blocks)
            selected = (reads[chunk] > 0) | (programs[chunk] > 0) | (erases[chunk] > 0)
            indices = np.flatnonzero(selected) + start
            if not indices.size:
                continue
            unit, block = np.divmod(indices, geom.blocks_per_plane)
            unit, plane = np.divmod(unit, geom.planes_per_die)
            unit, die = np.divmod(unit, geom.dies_per_channel)
            stack, channel = np.divmod(unit, geom.channels_per_stack)
            columns = (stack, channel, die, plane, block, reads[indices], programs[indices], erases[indices])
            writer.writerows(zip(*(column.tolist() for column in columns), strict=True))
            rows += len(indices)
    return rows


def validate_hbfsim_options(
    cfg,
    *,
    cache_read: bool = False,
    read_plane_ns: int | None = None,
    coalesce_ns: int | None = None,
    plane_rule: str | None = None,
    hbf_write: bool = False,
    physical: bool = False,
) -> HbfSimGeometry:
    """Validate that ``cfg`` and CLI options are meaningful under the HBFSim backend.

    Rejects MQSim-only flags (T-CACHE, T-CMD, T-PLANE, T-HBFW, T-ONFI, T-SUSP, I2) and
    unmappable topologies with clear explanations rather than silently ignoring them.
    """
    rejected: list[str] = []
    if cache_read:
        rejected.append("--cache-read (MQSim T-CACHE patch; HBFSim natively models 2 page-buffer banks per plane)")
    if read_plane_ns is not None:
        rejected.append("--read-plane-ns (MQSim T-CMD ONFI multi-plane command step; not used by HBFSim)")
    if coalesce_ns is not None:
        rejected.append("--coalesce-ns (MQSim T-CMD batch coalescing window; HBFSim issues raw-physical transactions directly)")
    if plane_rule is not None:
        rejected.append("--plane-rule (MQSim T-PLANE grouping rule; HBFSim models independent planes natively)")
    if hbf_write:
        rejected.append("--hbf-write (MQSim T-HBFW1..T-HBFW4 switch; HBFSim supports raw-physical writes natively)")
    if physical:
        rejected.append("--physical (MQSim I2 physical.csv log; HBFSim runs raw-physical directly and writes block_counts.csv)")
    if cfg.onfi is not None:
        rejected.append("ONFI timing override cfg.onfi (MQSim T-ONFI; HBFSim does not model ONFI half-duplex buses)")
    if cfg.dbsy_ns is not None:
        rejected.append("ONFI t_DBSY override cfg.dbsy_ns (MQSim T-PLANE/ONFI; not used by HBFSim)")
    if cfg.cmd_ns != DEFAULT_READ_COMMAND_NS:
        rejected.append(f"ONFI read command latency cfg.cmd_ns={cfg.cmd_ns} (MQSim-only; not used by HBFSim)")
    if cfg.rb_ns != 20:
        rejected.append(f"ONFI R/B polling latency cfg.rb_ns={cfg.rb_ns} (MQSim-only; not used by HBFSim)")
    if cfg.host_ns != 1:
        rejected.append(f"MQSim host calibration cfg.host_ns={cfg.host_ns} (not used by HBFSim)")
    if cfg.suspend != "NONE":
        rejected.append(f"program suspension cfg.suspend={cfg.suspend!r} (MQSim T-SUSP; not modeled by HBFSim)")
    if cfg.scheduler != "PRIORITY_OUT_OF_ORDER":
        rejected.append(f"MQSim transaction scheduler cfg.scheduler={cfg.scheduler!r} (not used by HBFSim)")
    if rejected:
        raise ValueError(
            "Options not applicable to --backend hbfsim: " + "; ".join(rejected)
        )
    return hbfsim_geometry(cfg)


def reorder_read_first(ops: np.ndarray, addrs: np.ndarray) -> tuple[np.ndarray | None, bool]:
    """Host-side stable read-first ordering within one sub-batch.

    Returns ``(order, fell_back)``:
    - If the sub-batch is all reads or all writes, returns ``(None, False)`` (unchanged).
    - If any read hits an address written earlier in the same sub-batch (read-after-write hazard),
      keeps original order and returns ``(None, True)``.
    - Otherwise returns ``(order, False)`` with all reads stably before all writes.
    """
    is_write = ops == "W"
    n_writes = int(is_write.sum())
    if n_writes == 0 or n_writes == len(ops):
        return None, False
    w_idx = np.flatnonzero(is_write)
    r_idx = np.flatnonzero(~is_write)
    r_addrs = addrs[r_idx]
    w_addrs = addrs[w_idx]
    # Fast check: disjoint addresses cannot have a read-after-write hazard.
    if np.any(np.isin(r_addrs, w_addrs)):
        first_write: dict[int, int] = {}
        for pos, addr in zip(w_idx.tolist(), w_addrs.tolist()):
            if addr not in first_write:
                first_write[addr] = pos
        for pos, addr in zip(r_idx.tolist(), r_addrs.tolist()):
            w_pos = first_write.get(addr)
            if w_pos is not None and w_pos < pos:
                return None, True
    return np.concatenate((r_idx, w_idx)), False


SUBMIT_MODES = ("fence", "refill")
_DELTA_KEYS = ("page_reads", "read_buffer_hits", "read_buffer_misses", "page_programs", "block_erases",
               "hb_io_transfer_work_ns", *HBF_ACCOUNTING_FIELDS)


def resolve_submit(geom: HbfSimGeometry, submit: str, inflight_pages: int | None, refill_pages: int | None):
    """Validate the host submission policy; return ``(submit, inflight_pages, refill_pages)``.

    ``fence`` issues each sub-batch whole and waits for all of it before the next one.
    ``refill`` keeps at most ``inflight_pages`` reads outstanding (default two per plane on every
    stack, the two cache buffers per bank of OCP section 5.3.1 item 7) and tops the window up
    whenever ``refill_pages`` of them have completed (default an eighth of the window).
    """
    if submit not in SUBMIT_MODES:
        raise ValueError(f"submit must be one of {SUBMIT_MODES}, got {submit!r}")
    if submit == "fence":
        if inflight_pages is not None or refill_pages is not None:
            raise ValueError("inflight_pages and refill_pages apply only to submit='refill'")
        return submit, None, None
    inflight = 2 * geom.total_planes if inflight_pages is None else inflight_pages
    if type(inflight) is not int or inflight < 1:
        raise ValueError(f"inflight_pages must be a positive integer, got {inflight_pages!r}")
    refill = max(1, inflight // 8) if refill_pages is None else refill_pages
    if type(refill) is not int or not 1 <= refill <= inflight:
        raise ValueError(f"refill_pages must be an integer in 1..{inflight}, got {refill_pages!r}")
    return submit, inflight, refill


class _RefillWindow:
    """Completion-driven host submission on one HBFSim session (``submit='refill'``).

    At most ``inflight`` reads are outstanding. Whenever ``refill`` of them have completed, the host
    tops the window up at the native HBFSim completion time of the read that freed the last needed
    slot. A read phase (consecutive read-only sub-batches of one step, layer and request class)
    starts once the previous phase has completed; a sub-batch with writes is issued whole and
    drained, as under ``submit='fence'``.

    Every submission uses ``frontier=-``: earlier reads keep executing while later ones arrive, and
    only a submission's arrival advances the session origin (HBFSim observability reference,
    ``BEGIN`` options). Each submission stays inside one sub-batch, so device deltas are attributed
    to sub-batches exactly; a sub-batch's time is the advance of the phase's completion front while
    it was the latest to finish, so the times of a phase sum to its elapsed time.
    """

    def __init__(self, session: HbfSimSession, inflight: int, refill: int):
        self.session, self.inflight, self.refill = session, inflight, refill
        self.origin = 0.0  # session batch origin: the last submission's arrival
        self.finish = 0.0  # completion time of all work issued so far
        self.sequence = 0
        self.peak = 0

    def _submit(self, ops, addrs, nbytes, earliest: float) -> tuple[list[float], dict]:
        names = [f"s{self.sequence}/{i}" for i in range(len(addrs))]
        # The protocol prints issue_ns with six decimals: round up so no read starts early.
        delay = math.ceil(max(0.0, earliest - self.origin) * 1e6) / 1e6
        tail = f" issue_ns={delay:.6f} duration_ns=0 deps=- stack=-\n"
        body = "".join(
            f"TX id={name} target=HBF_PHYSICAL op={op} addr={addr} bytes={nb}{tail}"
            for name, op, addr, nb in zip(names, ops.tolist(), addrs.tolist(), nbytes.tolist(), strict=True)
        )
        digest = _digest(body)
        batch_id = f"s{self.sequence}"
        receipt = self.session._send(
            f"BEGIN {batch_id} {digest} {digest} frontier=- completions=0 observe={','.join(names)}\n"
            f"{body}END {batch_id}\n"
        )
        if receipt.get("result") == "error":
            raise HbfSimError(receipt.get("message", str(receipt)))
        if abs(float(receipt.get("batch_origin_ns", 0.0)) - self.origin) > 1e-6:
            raise HbfSimError(f"Unexpected batch origin {receipt.get('batch_origin_ns')} (expected {self.origin})")
        self.sequence += 1
        self.origin = float(receipt["first_issue_ns"])
        finish = {entry["id"]: float(entry["finish_ns"]) for entry in receipt.get("observed_timings") or ()}
        if len(finish) != len(names):
            raise HbfSimError(f"Expected {len(names)} observed timings, got {len(finish)}")
        return [finish[name] for name in names], extract_hbf_delta(receipt)

    def read_phase(self, batches) -> list[tuple[float, dict]]:
        """Issue one read phase; return ``(attributed ns, device deltas)`` for each sub-batch."""
        # A window slot belongs to a source page until all its bursts finish.
        page_starts = [None if b.page_first is None else np.flatnonzero(b.page_first) for b in batches]
        remaining = sum(len(b) if starts is None else len(starts) for b, starts in zip(batches, page_starts))
        start = self.finish
        latest = np.full(len(batches), start)
        deltas = [dict.fromkeys(_DELTA_KEYS, 0) for _ in batches]
        pending: list[float] = []
        ready = start
        credit = min(self.inflight, remaining)
        for owner, (batch, starts) in enumerate(zip(batches, page_starts)):
            pages = len(batch) if starts is None else len(starts)
            pos = 0
            while pos < pages:
                if not credit:
                    for _ in range(min(self.refill, remaining, len(pending))):
                        ready = heapq.heappop(pending)
                    while pending and pending[0] <= ready:
                        heapq.heappop(pending)
                    credit = min(self.inflight - len(pending), remaining)
                # Carry free slots across sub-batches, preserving attribution
                # without copying all addresses and byte counts of the phase.
                n = min(credit, pages - pos)
                end = pos + n
                first_tx = pos if starts is None else starts[pos]
                end_tx = end if starts is None else starts[end] if end < pages else len(batch)
                tx = slice(first_tx, end_tx)
                finish, delta = self._submit(batch.op[tx], batch.addr[tx], batch.bytes[tx], ready)
                latest[owner] = max(latest[owner], max(finish))
                for key in _DELTA_KEYS:
                    deltas[owner][key] += delta[key]
                page_finish = finish if starts is None else np.maximum.reduceat(finish, starts[pos:end] - first_tx)
                for t in page_finish:
                    heapq.heappush(pending, t)
                pos = end
                credit -= n
                remaining -= n
                if not credit:
                    while pending and pending[0] <= self.origin:
                        heapq.heappop(pending)
                    self.peak = max(self.peak, len(pending))
        rows, front = [], start
        for k in range(len(batches)):
            advanced = max(front, float(latest[k]))
            rows.append((advanced - front, deltas[k]))
            front = advanced
        self.finish = front
        return rows

    def host_command(self, finish_ns: float) -> None:
        """A zone command runs after all issued work and becomes the session origin (HBFSim
        ``SimulationSession::hbf_zone_operation``); later submissions start from it."""
        self.origin = finish_ns
        self.finish = max(self.finish, finish_ns)

    def drain(self, ops, addrs, nbytes, pages) -> tuple[float, dict]:
        """Issue one sub-batch whole after all earlier work; return its elapsed ns and deltas."""
        start = self.finish
        finish, delta = self._submit(ops, addrs, nbytes, start)
        self.finish = max(start, max(finish))
        self.peak = max(self.peak, pages)
        return self.finish - start, delta


def _phase_key(batch) -> tuple:
    """Reads of one step, layer and request class form one phase under ``submit='refill'``."""
    labels = batch.cls
    if labels.ndim == 1 and labels.dtype.kind == "U" and len(labels) and np.all(labels == labels[0]):
        return batch.step, batch.layer, (str(labels[0]),)
    return batch.step, batch.layer, tuple(np.unique(labels).tolist())


def _batch_row(batch, hbfsim_ns: float, read_pages: int, write_pages: int, delta: dict) -> dict:
    """One ``batches.csv`` row."""
    weight_ns = None
    if not write_pages:
        if np.all(batch.cls == "weight"):
            weight_ns = hbfsim_ns
        elif np.all(batch.cls == "kv"):
            weight_ns = 0.0
    reads = batch.op == "R"
    read_payload = batch.bytes[reads] + batch.addr[reads] % BURST_BYTES
    source_reads = reads if batch.page_first is None else reads & batch.page_first
    return {
        "step": batch.step,
        "layer": batch.layer,
        "subbatch": batch.subbatch,
        "arrival_ns": batch.arrival_ns,
        "hbfsim_ns": hbfsim_ns,
        "hbfsim_weight_ns": weight_ns,
        "read_pages": read_pages,
        "write_pages": write_pages,
        "media_page_reads": delta["page_reads"],
        "hb_io_transfer_work_ns": delta["hb_io_transfer_work_ns"],
        "read_buffer_hits": delta["read_buffer_hits"],
        "read_buffer_misses": delta["read_buffer_misses"],
        "page_programs": delta["page_programs"],
        "block_erases": delta["block_erases"],
        "useful_read_bytes": int(batch.useful_bytes[source_reads].sum()),
        "host_read_payload_bytes": int(((read_payload + BURST_BYTES - 1) // BURST_BYTES).sum()) * BURST_BYTES,
        "host_write_payload_bytes": int(batch.bytes[~reads].sum()),
        **{key: delta[key] for key in HBF_ACCOUNTING_FIELDS},
    }


def simulate_batches(
    cfg,
    converted: ConvertedTrace | _TraceConversion,
    directory: Path,
    *,
    binary: Path | None = None,
    die_blocking: bool = False,
    match_core_bw: bool = True,
    initial_free_blocks_erased: bool = False,
    fine_v1: bool = False,
    static_blocks: int | None = None,
    published_blocks: int | None = None,
    heatmap_bins: int = 0,
    collect_completions: bool = False,
    write_replay: bool = False,
    write_order: str | None = None,
    overrides: dict[str, object] | None = None,
    submit: str = "fence",
    inflight_pages: int | None = None,
    refill_pages: int | None = None,
) -> tuple[list[dict], list[dict], list[dict], dict]:
    """Run a ``ConvertedTrace`` through ``hbfsim`` sub-batch by sub-batch.

    ``submit='fence'`` (the library default, kept for the archived cross-checks) issues each
    sub-batch whole and waits for it, as MQSim's sub-batches do; ``submit='refill'`` keeps reads
    flowing under a page window (``resolve_submit``, ``_RefillWindow``). Returns
    ``(batch_rows, layer_rows, step_rows, stats)``.
    """
    if write_order not in (None, "fifo", "read_first"):
        raise ValueError(f"write_order must be None, 'fifo', or 'read_first', got {write_order!r}")
    streaming = isinstance(converted, _TraceConversion)
    if streaming and (write_replay or collect_completions):
        raise ValueError("HBFSim streaming does not support replay trace export or collecting all completions")
    submit, inflight_pages, refill_pages = resolve_submit(converted.geometry, submit, inflight_pages, refill_pages)
    if submit == "refill" and (write_replay or collect_completions):
        raise ValueError("submit='refill' does not support replay trace export or collecting all completions")

    geom = converted.geometry
    # Streaming conversion checks for writes as it consumes each layer.
    has_writes = not streaming and any(np.any(batch.op == "W") for batch in converted.batches)
    resident_blocks = converted.resident_blocks_per_plane
    if static_blocks is None:
        static_blocks = resident_blocks or (0 if has_writes else geom.blocks_per_plane)
    if not resident_blocks <= static_blocks <= geom.blocks_per_plane:
        raise ValueError("HBFSim static blocks must cover the resident image and fit within each plane")
    if published_blocks is None:
        published_blocks = (geom.blocks_per_plane - static_blocks) if has_writes else 0
    if not 0 <= published_blocks <= geom.blocks_per_plane - static_blocks:
        raise ValueError("HBFSim published blocks must fit after the static prefix on each plane")

    block_stride_bytes = geom.page_bytes * geom.pages_per_block
    if has_writes and static_blocks:
        for batch in converted.batches:
            write_addrs = batch.addr[batch.op == "W"]
            blocks = (write_addrs // block_stride_bytes) % geom.blocks_per_plane
            if np.any(blocks < static_blocks):
                raise ValueError("HBFSim cannot replay writes into the static block prefix used for the "
                                 "initial resident image. Use a trace that initializes those pages with writes.")

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    binary = Path(binary or build(target="hbfsim")).resolve()
    cfg_path = directory / "hbfsim.cfg"
    write_config(
        cfg,
        cfg_path,
        geom=geom,
        speed_grade=geom.speed_grade,
        die_blocking=die_blocking,
        match_core_bw=match_core_bw,
        initial_free_blocks_erased=initial_free_blocks_erased,
        fine_v1=fine_v1,
        overrides=overrides,
    )
    if write_replay:
        write_replay_trace(directory / "replay.trace", converted)

    heatmap_path = (directory / "heatmap.jsonl") if heatmap_bins > 0 else None

    t0 = time.perf_counter()
    batch_rows: list[dict] = []
    all_completions: list[dict] = []
    reads_by_block = np.zeros(geom.total_blocks, dtype=np.int64)
    progs_by_block = np.zeros(geom.total_blocks, dtype=np.int64)
    blocks_per_ch = geom.dies_per_channel * geom.planes_per_die * geom.blocks_per_plane
    read_first_fallback_batches = 0

    with HbfSimSession(
        cfg_path,
        directory,
        binary=binary,
        enable_hbm=False,
        enable_hbf=True,
        static_blocks_per_plane=static_blocks,
        published_blocks_per_plane=published_blocks,
        heatmap_path=heatmap_path,
        heatmap_bins=heatmap_bins,
    ) as session:
        written_zones: set[tuple[int, int, int]] = set()
        reset_seq = 0
        window = _RefillWindow(session, inflight_pages, refill_pages) if submit == "refill" else None
        phase: list = []
        last_phase_key = None

        def flush_phase():
            for item, (ns, item_delta) in zip(phase, window.read_phase(phase)):
                pages = len(item) if item.page_first is None else int(item.page_first.sum())
                batch_rows.append(_batch_row(item, ns, pages, 0, item_delta))
            phase.clear()

        for b_idx, batch in enumerate(converted.batches):
            is_write = batch.op == "W"
            write_pages = int(is_write.sum())
            pages = len(batch) if batch.page_first is None else int(batch.page_first.sum())
            read_pages = pages - write_pages

            block_idx = batch.addr // block_stride_bytes
            # Count repeated block indices without allocating a histogram up to the
            # highest physical block on every sub-batch.
            if not write_pages:
                read_blocks = block_idx if batch.page_first is None else block_idx[batch.page_first]
                np.add.at(reads_by_block, read_blocks, 1)
            else:
                read_mask = ~is_write if batch.page_first is None else ~is_write & batch.page_first
                np.add.at(reads_by_block, block_idx[read_mask], 1)
                np.add.at(progs_by_block, block_idx[is_write], 1)

            if window is not None:
                if not write_pages:  # reads join the current phase
                    key = _phase_key(batch)
                    if phase and last_phase_key != key:
                        flush_phase()
                    last_phase_key = key
                    phase.append(batch)
                    continue
                if phase:  # earlier reads go first, before any zone reset of this write
                    flush_phase()

            # HBFSim raw-physical requires host ZONE_INVALIDATE + ZONE_RESET before rewriting
            # page 0 of a previously-written block (triggering page-0 auto-erase on program).
            touched_zones: list[tuple[int, int, int]] = []
            if write_pages:
                w_unit = batch.addr[is_write] // geom.page_bytes
                w_pg = w_unit % geom.pages_per_block
                w_blk = w_unit // geom.pages_per_block
                if written_zones:
                    p0_mask = w_pg == 0
                    if np.any(p0_mask):
                        p0_blk = w_blk[p0_mask]
                        p0_z = (p0_blk % blocks_per_ch).tolist()
                        p0_cg = p0_blk // blocks_per_ch
                        p0_ch = (p0_cg % geom.channels_per_stack).tolist()
                        p0_s = (p0_cg // geom.channels_per_stack).tolist()
                        seen_reset: set[tuple[int, int, int]] = set()
                        for s, ch, z in zip(p0_s, p0_ch, p0_z):
                            zkey = (s, ch, z)
                            if zkey in written_zones and zkey not in seen_reset:
                                seen_reset.add(zkey)
                                for command, prefix in (("ZONE_INVALIDATE", "zi"), ("ZONE_RESET", "zr")):
                                    zone_receipt = session.zone_command(
                                        command, f"{prefix}_{reset_seq}", stack=s, channel=ch, zone=z)
                                    if window is not None:
                                        window.host_command(float(zone_receipt["finish_ns"]))
                                reset_seq += 1
                uniq_blk = np.unique(w_blk)
                u_z = (uniq_blk % blocks_per_ch).tolist()
                u_cg = uniq_blk // blocks_per_ch
                u_ch = (u_cg % geom.channels_per_stack).tolist()
                u_s = (u_cg // geom.channels_per_stack).tolist()
                touched_zones = list(zip(u_s, u_ch, u_z))

            send_op, send_addr, send_bytes = batch.op, batch.addr, batch.bytes
            if write_order == "read_first" and write_pages and read_pages:
                order, fell_back = reorder_read_first(batch.op, batch.addr // geom.page_bytes)
                if fell_back:
                    read_first_fallback_batches += 1
                elif order is not None:
                    send_op = batch.op[order]
                    send_addr = batch.addr[order]
                    send_bytes = batch.bytes[order]

            if window is None:
                receipt = session.run_physical_batch(
                    f"batch_{b_idx}",
                    f"b{b_idx}",
                    send_op,
                    send_addr,
                    send_bytes,
                    completions=collect_completions,
                )
                delta = extract_hbf_delta(receipt)
                elapsed = delta["elapsed_ns"]
            else:
                elapsed, delta = window.drain(send_op, send_addr, send_bytes, pages)
            if touched_zones:
                written_zones.update(touched_zones)
            batch_rows.append(_batch_row(batch, elapsed, read_pages, write_pages, delta))
            if collect_completions:
                all_completions.extend(receipt.get("transaction_completions", []))
        if phase:
            flush_phase()
        wear = session.wear_snapshot("final")
    wall_s = time.perf_counter() - t0

    erases_by_block = _unpack_wear_erases(geom, static_blocks, wear)
    bc_blocks = _write_block_counts_csv(
        directory / "block_counts.csv", geom, reads_by_block, progs_by_block, erases_by_block
    )

    layer_rows = aggregate_layer_rows(batch_rows)
    step_rows = aggregate_step_rows(batch_rows)
    stop = session.stop_receipt
    stats = {
        "wall_seconds": wall_s,
        "geometry": asdict(geom),
        "die_blocking": die_blocking,
        "match_core_bw": match_core_bw,
        "static_blocks_per_plane": static_blocks,
        "published_blocks_per_plane": published_blocks,
        "dropped_releases": converted.dropped_releases,
        "cls_counts": dict(converted.cls_counts or {}),
        "total_read_pages": sum(r["read_pages"] for r in batch_rows),
        "total_write_pages": sum(r["write_pages"] for r in batch_rows),
        "total_media_page_reads": sum(r["media_page_reads"] for r in batch_rows),
        "total_read_buffer_hits": sum(r["read_buffer_hits"] for r in batch_rows),
        "total_page_programs": sum(r["page_programs"] for r in batch_rows),
        "total_block_erases": sum(r["block_erases"] for r in batch_rows),
        "wear_erases": wear["workload_erases"],
        "block_counts_reads": int(reads_by_block.sum()),
        "block_counts_programs": int(progs_by_block.sum()),
        "block_counts_erases": int(erases_by_block.sum()),
        "block_counts_blocks": bc_blocks,
        "submit": submit,
        "serving_elapsed_ns": float(stop.get("end_of_session_drain", {}).get(
            "serving_frontier_ns", stop.get("completed_frontier_ns", 0)
        )),
        **{key: sum(row[key] for row in batch_rows) for key in (
            "useful_read_bytes", "host_read_payload_bytes", "host_write_payload_bytes"
        )},
        **extract_hbf_stop(stop),
    }
    if window is not None:
        stats.update(inflight_pages=inflight_pages, refill_pages=refill_pages,
                     peak_inflight_pages=window.peak, submissions=window.sequence)
    if write_order == "read_first":
        stats["read_first_fallback_batches"] = read_first_fallback_batches
    if collect_completions:
        stats["completions"] = all_completions

    enabled_patches = [patch.name for patch in patch_series()
                       if die_blocking or patch.name != "0001-die-blocking.patch"]
    ver = version(patches=enabled_patches)
    hbfsim_meta = {
        "backend": "hbfsim",
        "hbfsim_commit": ver["hbfsim_commit"],
        "version": ver,
        "binary_sha256": sha256(binary),
        "hbfsim_source_sha256": session.ready_receipt.get("source", {}).get("source_sha256"),
        "geometry": asdict(geom),
        "die_blocking": die_blocking,
        "fine_v1": fine_v1,
        "cls_counts": stats["cls_counts"],
        "submit": submit,
        "inflight_pages": inflight_pages,
        "refill_pages": refill_pages,
    }
    meta_path = directory / "meta.json"
    if meta_path.is_file():
        existing_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        existing_meta.update(hbfsim_meta)
        dump(meta_path, existing_meta)
    else:
        dump(meta_path, hbfsim_meta)
    dump(directory / "statistics.json", {k: v for k, v in stats.items() if k != "completions"})
    write_table(directory / "batches.csv", batch_rows)
    write_table(directory / "layers.csv", layer_rows)
    write_table(directory / "steps.csv", step_rows)
    return batch_rows, layer_rows, step_rows, stats


def simulate_trace(cfg, trace, directory: Path, *, streaming: bool = False, **kwargs):
    """Replay an ``AddressTrace`` in one persistent HBFSim session.

    With ``streaming=True``, chunks may be a one-shot iterable. The resident
    ranges must be known up front and the trace can only contain reads and
    release records. Refill submission buffers one read phase at a time.
    """
    from .convert import convert_trace

    speed_grade = kwargs.pop("speed_grade", None)
    read_bytes = kwargs.pop("read_bytes", "burst")
    geom = hbfsim_geometry(cfg, speed_grade=speed_grade)
    if streaming:
        converted = _TraceConversion(cfg, trace, geom, None, read_bytes, read_only=True)
    else:
        converted = convert_trace(cfg, trace, geom=geom, read_bytes=read_bytes)
    return simulate_batches(cfg, converted, directory, **kwargs)
