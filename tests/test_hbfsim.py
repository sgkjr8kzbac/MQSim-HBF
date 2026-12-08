"""Acceptance and unit tests for the HBFSim backend (Milestone R9).

Covers:
1. Build provenance & config loading (`hbfsim.commit`, `hbfsim-ocp.cfg`, `meta.json`).
2. Step 4a: Read from initial physical image succeeds; read of unwritten page fails with status 0x7.
3. Step 4b: Sequential fill of a block + rewrite of page 0 increments P/E count by 1;
   out-of-order write returns status 0x6.
4. Step 4c: Random LPAs match `hbf/device/address.py` coordinates page-for-page via both
   HBFSim's HBF-physical address heatmap and decoded physical paths.
5. Step 4d: `hbf/backends/hbfsim` never cross-imports `mqsim` or `rounds`.
6. Step 6: Die-blocking switch (`hbf-die-blocking=false` vs `true`):
   - OFF: read to another plane on the same die is NOT blocked by program/erase.
   - ON: read to another plane on the same die IS blocked by `tPROG` and `tBERS`.
"""
from __future__ import annotations

import ast
import json
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from hbf.backends.hbfsim import (
    HBFSIM_OCP_CFG,
    PIN,
    HbfSimSession,
    build,
    convert_trace,
    decode_physical_address,
    encode_physical_address,
    hbfsim_geometry,
    parse_live_heatmap,
    physical_coords,
    physical_coords_array,
    simulate_trace,
    write_config,
)
from hbf.backends.hbfsim.convert import batches_to_converted
from hbf.backends.hbfsim.run import HbfSimError, _phase_key, _write_block_counts_csv, simulate_batches
from hbf.device.address import place
from hbf.device.config import ROOT, load
from hbf.frontend.addrtrace import AddressTrace, LayerChunk, iter_trace, make_meta, page_chunk, read_trace, write_trace
from hbf.frontend.kv.layouts import LayerContiguous
from hbf.frontend.kv.tensors import Shape, TensorSpec
from hbf.frontend.pages import Batch, Request, schedule
from hbf.frontend.trace.tokens import Access


@pytest.fixture(scope="module")
def hbfsim_bin() -> Path:
    return build(target="hbfsim")


@pytest.fixture(scope="module")
def small_ocp_cfg():
    # 1 host channel x 4 dies x 16 planes = 64 planes, 8 blocks/plane, 8 pages/block
    return load(
        "ocp",
        channels=2,
        chips=2,
        dies=1,
        planes=16,
        blocks_per_plane=8,
        pages_per_block=8,
        aggregate_gb_s=100,
        read_ns=4096,
        program_ns=100_000,
        erase_ns=1_000_000,
    )


def test_block_counts_csv_orders_rows_across_chunks_and_keeps_original_counts(tmp_path):
    geom = hbfsim_geometry(load("ocp", stacks=4, blocks_per_plane=3, pages_per_block=8))
    reads, programs, erases = (np.zeros(geom.total_blocks, dtype=np.int64) for _ in range(3))
    entries = {
        0: (1, 0, 0),
        8191: (-3, 7, 0),
        8192: (0, 0, 9),
        geom.total_blocks - 1: (0, 1, 2),
    }
    for block, counts in entries.items():
        reads[block], programs[block], erases[block] = counts
    reads[1] = -2  # A row with no positive counters stays absent.
    header = b"stack,channel,die,plane,block,reads,programs,erases\r\n"
    expected = bytearray(header)
    for block, counts in entries.items():
        coords = decode_physical_address(geom, block * geom.pages_per_block * geom.page_bytes)[:-1]
        expected.extend((",".join(map(str, coords + counts)) + "\r\n").encode())

    path = tmp_path / "block_counts.csv"
    assert _write_block_counts_csv(path, geom, reads, programs, erases) == len(entries)
    assert path.read_bytes() == expected
    reads.fill(0)
    programs.fill(0)
    erases.fill(0)
    assert _write_block_counts_csv(path, geom, reads, programs, erases) == 0
    assert path.read_bytes() == header


def test_hbfsim_ocp_cfg_parses_with_describe_system(hbfsim_bin):
    """`hbf/configs/hbfsim-ocp.cfg` resolves cleanly via `hbfsim --describe-system`."""
    import subprocess

    assert HBFSIM_OCP_CFG.is_file()
    assert len(PIN) == 40
    proc = subprocess.run(
        [
            str(hbfsim_bin),
            "--describe-system",
            "--system-config",
            str(HBFSIM_OCP_CFG),
            "--enable-hbm",
            "false",
            "--enable-hbf",
            "true",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(proc.stdout.strip())
    vals = info["values"]
    assert info["schema"]["name"] == "hbfsim.resolved_system"
    assert vals["hbf-mapping-mode"] == "raw-physical"
    assert info["frontend"]["hbf-read-buffer-coalescing"] is True
    assert int(vals["hbf-stacks"]) == 1
    assert int(vals["hbf-channels"]) == 16
    assert int(vals["hbf-dies-per-channel"]) == 4
    assert int(vals["hbf-planes-per-die"]) == 16
    total_planes = (
        int(vals["hbf-stacks"])
        * int(vals["hbf-channels"])
        * int(vals["hbf-dies-per-channel"])
        * int(vals["hbf-planes-per-die"])
    )
    assert total_planes == 1024
    assert int(vals["hbf-blocks-per-plane"]) == 512
    assert int(vals["hbf-pages-per-block"]) == 256
    assert int(vals["hbf-page-size"]) == 4096


@pytest.mark.parametrize("submit", ["fence", "refill"])
def test_only_media_misses_consume_thermal_budget(hbfsim_bin, small_ocp_cfg, tmp_path, submit):
    cfg = small_ocp_cfg
    converted = batches_to_converted(cfg, [
        Batch(0, 0, 0, 0, (Request(0, "R", 96, 128, 2, 0b101),)),
        Batch(0, 1, 0, 0, (Request(0, "R", 64, 64, 1, 0b1),)),
    ], resident=[(0, 1)])

    (cold, warm), _, _, stats = simulate_batches(
        cfg, converted, tmp_path, binary=hbfsim_bin, submit=submit,
        overrides={"hbf-thermal-enable": True, "hbf-thermal-start-state": "throttle-ceiling",
                   "hbf-thermal-throttle-power-w": 1.0},
    )
    assert [row["media_page_reads"] for row in (cold, warm)] == [1, 0]
    assert [row["physical_read_bytes"] for row in (cold, warm)] == [4096, 0]
    assert [row["useful_read_bytes"] for row in (cold, warm)] == [96, 64]
    assert [row["host_read_payload_bytes"] for row in (cold, warm)] == [128, 64]
    assert [row["thermal_throttled_media_ops"] for row in (cold, warm)] == [1, 0]
    assert [row["thermal_pacing_busy_ns"] for row in (cold, warm)] == pytest.approx([262.144, 0])
    assert [row["thermal_media_energy_j"] for row in (cold, warm)] == pytest.approx([262.144e-9, 0])
    assert warm["read_buffer_hits"] == 1 and warm["thermal_throttle_wait_work_ns"] == 0
    assert stats["thermal_pacing_busy_ns"] == pytest.approx(262.144)
    assert stats["serving_elapsed_ns"] == pytest.approx(cold["hbfsim_ns"] + warm["hbfsim_ns"])
    assert stats["thermal_peak_temperature_c"] >= stats["thermal_final_temperature_c"] > 0
    assert stats["thermal_throttled_stacks"] == 1
    assert json.loads((tmp_path / "statistics.json").read_text())["thermal_peak_temperature_c"] == (
        stats["thermal_peak_temperature_c"]
    )
    assert json.loads((tmp_path / "meta.json").read_text())["hbfsim_source_sha256"]


def test_mixed_replay_initializes_resident_blocks(hbfsim_bin, small_ocp_cfg, tmp_path):
    cfg = small_ocp_cfg
    writable = cfg.units * cfg.pages_per_block
    converted = batches_to_converted(cfg, [
        Batch(0, 0, 0, 0, (Request(0),)),
        Batch(0, 1, 0, 0, (Request(writable, "W"),)),
        Batch(0, 2, 0, 0, (Request(writable),)),
    ], resident=[(0, 1)])

    rows, _, _, stats = simulate_batches(cfg, converted, tmp_path, binary=hbfsim_bin)

    assert stats["static_blocks_per_plane"] == 1
    assert [row["media_page_reads"] for row in rows] == [1, 0, 1]
    assert [row["page_programs"] for row in rows] == [0, 1, 0]


def test_mixed_replay_rejects_unrepresentable_resident_image_before_launch(small_ocp_cfg, tmp_path):
    cfg = small_ocp_cfg
    converted = batches_to_converted(cfg, [
        Batch(0, 0, 0, 0, (Request(0, "W"),)),
    ], resident=[(0, 1)])
    directory = tmp_path / "no-launch"

    with pytest.raises(ValueError, match="writes into the static block prefix"):
        simulate_batches(cfg, converted, directory, binary=Path("unused"))
    with pytest.raises(ValueError, match="cover the resident image"):
        simulate_batches(cfg, converted, directory, binary=Path("unused"), static_blocks=0)
    assert not directory.exists()


def test_initial_image_read_and_unwritten_page_error(hbfsim_bin, small_ocp_cfg, tmp_path):
    """Step 4a: pre-populated physical page reads cleanly; unwritten page fails with status 0x7."""
    cfg_path = tmp_path / "small.cfg"
    geom = write_config(small_ocp_cfg, cfg_path)

    # Block 0 on every plane is static pre-populated; blocks 1..7 are raw-physical (erased).
    page_in_static = encode_physical_address(geom, 0, 0, 0, 0, block=0, page=0)
    page_unwritten = encode_physical_address(geom, 0, 0, 0, 0, block=1, page=0)

    with HbfSimSession(
        cfg_path,
        tmp_path / "run",
        binary=hbfsim_bin,
        enable_hbm=False,
        enable_hbf=True,
        static_blocks_per_plane=1,
        published_blocks_per_plane=geom.blocks_per_plane - 1,
    ) as session:
        ok = session.run_batch(
            "read-static",
            [("r0", "HBF_PHYSICAL", "R", page_in_static, 4096, 0.0)],
            completions=True,
        )
        assert ok["result"] == "pass"
        assert ok["device_delta"]["hbf"]["page_reads"] == 1
        assert ok["elapsed_ns"] > small_ocp_cfg.read_ns

        with pytest.raises(HbfSimError, match="0x7"):
            session.run_batch(
                "read-unwritten",
                [("r1", "HBF_PHYSICAL", "R", page_unwritten, 4096, 0.0)],
            )


def test_sequential_fill_rewrite_pe_and_out_of_order_0x6(hbfsim_bin, small_ocp_cfg, tmp_path):
    """Step 4b: filling pages 0..PPB-1 then rewriting page 0 increments P/E by 1;
    out-of-order write returns status 0x6."""
    cfg_path = tmp_path / "seq.cfg"
    geom = write_config(small_ocp_cfg, cfg_path, initial_free_blocks_erased=True)
    ppb = geom.pages_per_block

    with HbfSimSession(
        cfg_path,
        tmp_path / "run",
        binary=hbfsim_bin,
        enable_hbm=False,
        enable_hbf=True,
        published_blocks_per_plane=geom.blocks_per_plane,
    ) as session:
        # 1. Out-of-order write (page 2 before page 0) via ZONE_WRITE_BATCH -> exact OCP status 0x6!
        bad_addr = encode_physical_address(geom, 0, 0, 0, 0, block=0, page=2)
        ooo = session.zone_write_batch("ooo-test", [("bad0", 0.0, bad_addr, 4096)])
        assert ooo["commands"][0]["status"] == 0x6
        assert ooo["commands"][0]["additional_status"] == 0x1

        # 2. Sequentially write all pages 0..PPB-1 of block 0 on (stack=0, ch=0, die=0, plane=0).
        # With initial_free_blocks_erased=True, the initial fill incurs 0 erases.
        fill_txs = [
            (
                f"w{p}",
                "HBF_PHYSICAL",
                "W",
                encode_physical_address(geom, 0, 0, 0, 0, block=0, page=p),
                4096,
                float(p * 200_000),
            )
            for p in range(ppb)
        ]
        fill_res = session.run_batch("fill-block0", fill_txs)
        assert fill_res["device_delta"]["hbf"]["raw_physical_programs"] == ppb
        wear_before = session.wear_snapshot("after-fill")
        assert wear_before["block_erase_counts"][0] == 0
        assert wear_before["workload_erases"] == 0

        # 3. Host invalidates and resets zone 0 (no media erase yet), then rewrites page 0 ->
        # triggers page-0 auto-erase and increments P/E count of block 0 by exactly 1!
        session.zone_command("ZONE_INVALIDATE", "inv0", stack=0, channel=0, zone=0)
        session.zone_command("ZONE_RESET", "rst0", stack=0, channel=0, zone=0)
        wear_after_reset = session.wear_snapshot("after-reset")
        assert wear_after_reset["block_erase_counts"][0] == 0

        p0_addr = encode_physical_address(geom, 0, 0, 0, 0, block=0, page=0)
        rewrite = session.run_batch(
            "rewrite-p0",
            [("rw0", "HBF_PHYSICAL", "W", p0_addr, 4096, 0.0)],
        )
        assert rewrite["device_delta"]["hbf"]["block_erases"] == 1
        assert rewrite["elapsed_ns"] >= small_ocp_cfg.erase_ns + small_ocp_cfg.program_ns

        wear_after = session.wear_snapshot("after-rewrite")
        assert wear_after["block_erase_counts"][0] == 1
        assert wear_after["workload_erases"] == 1


def test_random_lpas_match_address_py_via_heatmap_and_paths(hbfsim_bin, small_ocp_cfg, tmp_path):
    """Step 4c: random LPAs match `hbf/device/address.py` page-for-page via HBFSim's
    HBF-physical address heatmap and decoded physical resource paths."""
    rng = random.Random(2026)
    geom = hbfsim_geometry(small_ocp_cfg)
    max_lpa = small_ocp_cfg.capacity_sectors // small_ocp_cfg.spp
    sample_lpas = sorted(rng.sample(range(max_lpa), 128))
    lpa_arr = np.array(sample_lpas, dtype=np.int64)

    # Verify scalar vs vectorized coordinate agreement with hbf/device/address.py.
    placed = place(small_ocp_cfg, lpa_arr)
    s_arr, c_arr, d_arr, p_arr, b_arr, pg_arr, addr_arr = physical_coords_array(
        small_ocp_cfg, lpa_arr, geom=geom
    )
    expected_block_bytes = [0] * geom.total_blocks
    expected_paths = []
    for i, lpa in enumerate(sample_lpas):
        coords = physical_coords(small_ocp_cfg, lpa, geom=geom)
        assert coords == (
            int(s_arr[i]),
            int(c_arr[i]),
            int(d_arr[i]),
            int(p_arr[i]),
            int(b_arr[i]),
            int(pg_arr[i]),
        )
        assert decode_physical_address(geom, int(addr_arr[i])) == coords
        # Cross-check against device/address.py Placed directly:
        s, c, d, p, b, pg = coords
        assert s * geom.channels_per_stack + c == int(placed.host[i])
        assert p == int(placed.plane[i])
        assert b * small_ocp_cfg.pages_per_block + pg == int(placed.offset[i])

        global_block = (
            (((s * geom.channels_per_stack + c) * geom.dies_per_channel + d)
             * geom.planes_per_die + p)
            * geom.blocks_per_plane + b
        )
        expected_block_bytes[global_block] += small_ocp_cfg.page_bytes
        expected_paths.append(f"stack{s}/ch{c}/die{d}/plane{p}/block{b}/page{pg}")

    # Build an AddressTrace with resident full capacity and run through simulate_trace
    # with 1 heatmap bin per physical block (bins == geom.total_blocks)!
    n = len(sample_lpas)
    chunk = LayerChunk(
        step=0,
        layer=0,
        subbatch=np.zeros(n, dtype=np.int64),
        request=np.zeros(n, dtype=np.int64),
        op=np.full(n, "R", dtype="U1"),
        lpa=lpa_arr,
        useful_bytes=np.full(n, 4096, dtype=np.int64),
        burst_bytes=np.full(n, 4096, dtype=np.int64),
        burst_runs=np.ones(n, dtype=np.int64),
        cls=np.full(n, "kv", dtype="U8"),
    )
    trace = AddressTrace(
        meta=make_meta(small_ocp_cfg, resident=((0, max_lpa),)),
        chunks=[chunk],
    )

    run_dir = tmp_path / "heatmap-run"
    batch_rows, _, _, stats = simulate_trace(
        small_ocp_cfg,
        trace,
        run_dir,
        binary=hbfsim_bin,
        heatmap_bins=geom.total_blocks,
        collect_completions=True,
    )
    assert len(batch_rows) == 1
    assert batch_rows[0]["media_page_reads"] == n

    # 1. Verify HBF-physical address heatmap matches expected_block_bytes bin-for-bin!
    header, events = parse_live_heatmap(run_dir / "heatmap.jsonl")
    assert header["bins"] == geom.total_blocks
    batch_events = [e for e in events if e["kind"] == "batch"]
    assert len(batch_events) == 1
    assert batch_events[0]["read"] == expected_block_bytes

    # 2. Verify exact page-in-block coordinate on a sample of random LPAs:
    # writing pages 0..pg of each LPA's block makes that exact LPA readable while
    # pg+1 (if < PPB) fails with erased-page status 0x7.
    cfg_p = tmp_path / "page_check.cfg"
    write_config(small_ocp_cfg, cfg_p, initial_free_blocks_erased=True)
    probe_lpas = [lpa for lpa in sample_lpas if (lpa // small_ocp_cfg.units) % small_ocp_cfg.pages_per_block < small_ocp_cfg.pages_per_block - 1][:16]
    # Keep distinct physical blocks so writes don't collide.
    seen_blocks = set()
    distinct_probes = []
    for lpa in probe_lpas:
        coords = physical_coords(small_ocp_cfg, lpa, geom=geom)
        if coords[:5] not in seen_blocks:
            seen_blocks.add(coords[:5])
            distinct_probes.append((lpa, coords))
    with HbfSimSession(
        cfg_p,
        tmp_path / "page-check-run",
        binary=hbfsim_bin,
        enable_hbm=False,
        enable_hbf=True,
        published_blocks_per_plane=geom.blocks_per_plane,
    ) as session:
        for idx, (lpa, (s, c, d, p, b, pg)) in enumerate(distinct_probes):
            w_txs = [
                (
                    f"w{idx}_{k}",
                    "HBF_PHYSICAL",
                    "W",
                    encode_physical_address(geom, s, c, d, p, b, k),
                    4096,
                    float(k * 200_000),
                )
                for k in range(pg + 1)
            ]
            session.run_batch(f"fill_{idx}", w_txs)
            # Reading the exact LPA's encoded address succeeds:
            target_addr = encode_physical_address(geom, s, c, d, p, b, pg)
            ok = session.run_batch(
                f"rd_ok_{idx}", [(f"rok_{idx}", "HBF_PHYSICAL", "R", target_addr, 4096, 0.0)]
            )
            assert ok["device_delta"]["hbf"]["page_reads"] == 1
        # Reading the very next page (pg + 1) fails closed with erased-page status 0x7:
        s, c, d, p, b, pg = distinct_probes[0][1]
        next_addr = encode_physical_address(geom, s, c, d, p, b, pg + 1)
        with pytest.raises(HbfSimError, match="0x7"):
            session.run_batch("rd_bad_0", [("rbad_0", "HBF_PHYSICAL", "R", next_addr, 4096, 0.0)])

    # 3. Verify meta.json recorded hbfsim_commit.
    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["hbfsim_commit"] == PIN


def test_die_blocking_switch_program_and_erase(hbfsim_bin, small_ocp_cfg, tmp_path):
    """Step 6: with hbf-die-blocking=false, a read on plane 1 of die 0 is NOT blocked by
    a program/erase on plane 0 of die 0; with hbf-die-blocking=true, it IS blocked by tPROG/tBERS."""
    geom = hbfsim_geometry(small_ocp_cfg)
    p0_blk1_pg0 = encode_physical_address(geom, 0, 0, 0, 0, block=1, page=0)
    p1_blk0_pg0 = encode_physical_address(geom, 0, 0, 0, 1, block=0, page=0)
    die1_p0_blk0_pg0 = encode_physical_address(geom, 0, 0, 1, 0, block=0, page=0)

    def _run_case(die_blocking: bool, trigger_erase: bool, tag: str):
        cfg_path = tmp_path / f"{tag}.cfg"
        write_config(
            small_ocp_cfg,
            cfg_path,
            die_blocking=die_blocking,
            initial_free_blocks_erased=not trigger_erase,
        )
        with HbfSimSession(
            cfg_path,
            tmp_path / tag,
            binary=hbfsim_bin,
            enable_hbm=False,
            enable_hbf=True,
            static_blocks_per_plane=1,
            published_blocks_per_plane=geom.blocks_per_plane - 1,
        ) as session:
            # Write on die 0 plane 0 at t=0; read die 0 plane 1 and die 1 plane 0 at t=1000 ns.
            res = session.run_batch(
                "interference",
                [
                    ("w0", "HBF_PHYSICAL", "W", p0_blk1_pg0, 4096, 0.0),
                    ("r_same_die", "HBF_PHYSICAL", "R", p1_blk0_pg0, 4096, 1000.0),
                    ("r_other_die", "HBF_PHYSICAL", "R", die1_p0_blk0_pg0, 4096, 1000.0),
                ],
                completions=True,
            )
            by_id = {c["id"]: c for c in res["transaction_completions"]}
            return (
                by_id["r_same_die"]["finish_ns"] - 1000.0,
                by_id["r_other_die"]["finish_ns"] - 1000.0,
                res["device_delta"]["hbf"]["block_erases"],
            )

    # Program-only case (tPROG = 100 us, 0 erases)
    same_off, other_off, er_off = _run_case(False, False, "prog-off")
    same_on, other_on, er_on = _run_case(True, False, "prog-on")
    assert er_off == 0 and er_on == 0
    assert same_off < 10_000.0, f"Expected unblocked read (<10 us), got {same_off}"
    assert same_on > small_ocp_cfg.program_ns, f"Expected die-blocked read (>tPROG), got {same_on}"
    assert other_on < 10_000.0, f"Other die should never be blocked, got {other_on}"

    # Auto-erase + program case (tBERS = 1 ms + tPROG = 100 us)
    same_e_off, _, er_e_off = _run_case(False, True, "erase-off")
    same_e_on, other_e_on, er_e_on = _run_case(True, True, "erase-on")
    assert er_e_off == 1 and er_e_on == 1
    assert same_e_off < 10_000.0
    assert same_e_on > small_ocp_cfg.erase_ns + small_ocp_cfg.program_ns
    assert other_e_on < 10_000.0


def test_convert_drops_d_and_preserves_cls(small_ocp_cfg, tmp_path):
    """Step 2: D records emit no device commands; cls metadata is preserved for attribution."""
    from hbf.backends.hbfsim import write_replay_trace

    chunk = LayerChunk(
        step=0,
        layer=0,
        subbatch=np.array([0, 0, 0, 1], dtype=np.int64),
        request=np.zeros(4, dtype=np.int64),
        op=np.array(["W", "R", "D", "W"], dtype="U1"),
        lpa=np.array([0, 0, 0, 1], dtype=np.int64),
        useful_bytes=np.full(4, 4096, dtype=np.int64),
        burst_bytes=np.full(4, 4096, dtype=np.int64),
        burst_runs=np.ones(4, dtype=np.int64),
        cls=np.array(["prefill", "kv", "kv", "flush"], dtype="U8"),
    )
    trace = AddressTrace(meta=make_meta(small_ocp_cfg, resident=()), chunks=[chunk])
    conv = convert_trace(small_ocp_cfg, trace)
    assert conv.dropped_releases == 1
    assert len(conv.batches) == 2
    assert conv.batches[0].arrival_ns == 0
    assert conv.batches[1].arrival_ns == small_ocp_cfg.interval_ns
    assert [(r.op, r.cls) for r in conv.batches[0].requests] == [("W", "prefill"), ("R", "kv")]
    assert [(r.op, r.cls) for r in conv.batches[1].requests] == [("W", "flush")]
    assert conv.cls_counts == {"prefill": 1, "kv": 1, "flush": 1}

    replay = write_replay_trace(tmp_path / "replay.trace", conv)
    lines = [ln for ln in replay.read_text().splitlines() if ln and not ln.startswith("#")]
    assert len(lines) == 3
    assert " W " in lines[0] and " R " in lines[1] and " W " in lines[2]


@pytest.mark.parametrize(("labels", "expected"), [
    (["kv"] * 4, [("kv", 4)]),
    (["weight"] * 3 + ["kv"], [("kv", 1), ("weight", 3)]),
    (["weight", "kv", "meta", "kv", "weight"], [("kv", 2), ("meta", 1), ("weight", 2)]),
])
def test_class_counts_preserve_sorted_keys_and_refill_phase(small_ocp_cfg, labels, expected):
    cls = np.asarray(labels, dtype="U8")
    chunk = page_chunk(small_ocp_cfg, 2, 3, np.arange(len(cls)), "R", cls)
    converted = convert_trace(small_ocp_cfg, AddressTrace(make_meta(small_ocp_cfg), [chunk]))
    batch, = converted.batches

    assert list(converted.cls_counts.items()) == expected
    assert _phase_key(batch) == (2, 3, tuple(name for name, _ in expected))
    assert batch.cls.tolist() == labels


def test_convert_accepts_list_of_request_classes(small_ocp_cfg):
    chunk = page_chunk(small_ocp_cfg, 0, 0, np.arange(2), "R", ["weight", "kv"])
    converted = convert_trace(small_ocp_cfg, AddressTrace(make_meta(small_ocp_cfg), [chunk]))

    assert list(converted.cls_counts.items()) == [("kv", 1), ("weight", 1)]
    assert converted.batches[0].cls.tolist() == ["weight", "kv"]


@pytest.mark.parametrize(("topology", "planes", "interleave"), [
    ("ocp", 16, "page"), ("ocp", 1, "row"), ("4x2", 4, "request"),
])
def test_converters_preserve_physical_addresses_with_explicit_geometry(topology, planes, interleave):
    cfg = load(topology, channels=4, chips=2, dies=1, planes=planes, stacks=2,
               stack_interleave=interleave, pages_per_block=8, blocks_per_plane=16)
    geom = hbfsim_geometry(cfg)
    lpas = np.r_[np.arange(3 * cfg.total_units), cfg.total_capacity_pages - 1]
    trace = AddressTrace(make_meta(cfg), [page_chunk(cfg, 0, 0, lpas, "R", "kv")])
    batches = [Batch(0, 0, 0, 0, tuple(Request(int(lpa), "R") for lpa in lpas))]

    expected = physical_coords_array(cfg, lpas, geom=geom)[-1]
    from_trace, = convert_trace(cfg, trace, geom=geom).batches
    from_batches, = batches_to_converted(cfg, batches, geom=geom).batches
    np.testing.assert_array_equal(from_trace.addr, expected)
    np.testing.assert_array_equal(from_batches.addr, expected)


def test_hbfsim_backend_does_not_cross_import():
    """hbf/backends/hbfsim must never import from hbf.backends.mqsim or hbf.backends.rounds."""
    hbfsim_dir = ROOT / "hbf" / "backends" / "hbfsim"
    for path in sorted(hbfsim_dir.rglob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                parts = (node.module or "").split(".")
                assert "mqsim" not in parts and "rounds" not in parts, f"{path} cross-imports {node.module}"
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    parts = alias.name.split(".")
                    assert "mqsim" not in parts and "rounds" not in parts, f"{path} cross-imports {alias.name}"


@pytest.mark.parametrize("preset,exp_ch,exp_dies,exp_planes", [
    ("ocp", 16, 4, 16),
    ("ocp-8ch", 8, 4, 16),
    ("ocp-16x64", 16, 1, 64),
    ("ocp-16x32", 16, 1, 32),
])
def test_single_stack_geometry_presets_in_hbfsim(hbfsim_bin, tmp_path, preset, exp_ch, exp_dies, exp_planes):
    """R10.4: 0002-relax-geometry-limits.patch lets every OCP preset map directly to stacks=1."""
    cfg = load(preset, blocks_per_plane=4, pages_per_block=8)
    geom = hbfsim_geometry(cfg)
    assert (geom.stacks, geom.channels_per_stack, geom.dies_per_channel, geom.planes_per_die) == (
        1, exp_ch, exp_dies, exp_planes
    )
    cfg_path = tmp_path / f"{preset}.cfg"
    write_config(cfg, cfg_path, geom=geom)
    with HbfSimSession(cfg_path, tmp_path / f"run-{preset}", binary=hbfsim_bin,
                       enable_hbm=False, enable_hbf=True, static_blocks_per_plane=1) as session:
        lpas = np.arange(cfg.units, dtype=np.int64)
        _, _, _, _, _, _, addrs = physical_coords_array(cfg, lpas, geom=geom)
        txs = [(f"r{i}", "HBF_PHYSICAL", "R", int(a), 4096, 0.0) for i, a in enumerate(addrs)]
        rec = session.run_batch("all_planes", txs)
        assert rec["device_delta"]["hbf"]["page_reads"] == cfg.units


def test_partial_page_reads_preserve_burst_and_useful_bytes(hbfsim_bin, small_ocp_cfg, tmp_path):
    """R10.4: converter emits burst_bytes / useful_bytes on reads (keeping writes at page_bytes),
    and HBFSim scales external HBIO transfer work while sensing whole 4 KiB NAND pages."""
    n = 64
    lpas = np.arange(n, dtype=np.int64)
    chunk = LayerChunk(
        step=0,
        layer=0,
        subbatch=np.zeros(n, dtype=np.int64),
        request=np.zeros(n, dtype=np.int64),
        op=np.full(n, "R", dtype="U1"),
        lpa=lpas,
        useful_bytes=np.full(n, 48, dtype=np.int64),
        burst_bytes=np.full(n, 64, dtype=np.int64),
        burst_runs=np.ones(n, dtype=np.int64),
        cls=np.full(n, "kv", dtype="U8"),
    )
    trace = AddressTrace(meta=make_meta(small_ocp_cfg, resident=((0, n),)), chunks=[chunk])
    conv_burst = convert_trace(small_ocp_cfg, trace, read_bytes="burst")
    conv_useful = convert_trace(small_ocp_cfg, trace, read_bytes="useful")
    conv_page = convert_trace(small_ocp_cfg, trace, read_bytes="page")
    assert all(r.bytes == 64 for r in conv_burst.batches[0].requests)
    assert all(r.bytes == 48 for r in conv_useful.batches[0].requests)
    assert all(r.bytes == 4096 for r in conv_page.batches[0].requests)

    # Writes always stay at cfg.page_bytes even when useful_bytes < page_bytes.
    w_chunk = LayerChunk(
        step=0, layer=0, subbatch=np.zeros(1, dtype=np.int64), request=np.zeros(1, dtype=np.int64),
        op=np.array(["W"], dtype="U1"), lpa=np.array([0], dtype=np.int64),
        useful_bytes=np.array([128], dtype=np.int64), burst_bytes=np.array([128], dtype=np.int64),
        burst_runs=np.ones(1, dtype=np.int64), cls=np.array(["prefill"], dtype="U8"),
    )
    conv_w = convert_trace(small_ocp_cfg, AddressTrace(meta=make_meta(small_ocp_cfg), chunks=[w_chunk]))
    assert conv_w.batches[0].requests[0].bytes == small_ocp_cfg.page_bytes

    # Execute 64 B vs 4096 B reads in HBFSim: media page_reads identical, HBIO transfer work 64x smaller.
    geom = hbfsim_geometry(small_ocp_cfg)
    work = {}
    for label, conv in (("burst64", conv_burst), ("page4096", conv_page)):
        cfg_path = tmp_path / f"{label}.cfg"
        write_config(small_ocp_cfg, cfg_path, geom=geom)
        with HbfSimSession(cfg_path, tmp_path / f"run-{label}", binary=hbfsim_bin,
                           enable_hbm=False, enable_hbf=True, static_blocks_per_plane=1) as session:
            txs = [(f"r{i}", "HBF_PHYSICAL", r.op, r.addr, r.bytes, 0.0)
                   for i, r in enumerate(conv.batches[0].requests)]
            rec = session.run_batch("b0", txs)
            hd = rec["device_delta"]["hbf"]
            assert hd["page_reads"] == n
            work[label] = (rec["elapsed_ns"], hd["stage_work"]["hb_io_transfer_work_ns"])
    # HBIO transfer work = command (64 B/req) + data egress (bytes/req) at Grade-1 48 GB/s:
    # shrinking data egress from 4096 B to 64 B saves exactly n * (4096 - 64) / 48 ns.
    saved_ns = n * (4096 - 64) / 48.0
    assert work["page4096"][1] - work["burst64"][1] == pytest.approx(saved_ns, rel=1e-6)
    assert work["burst64"][0] < work["page4096"][0]


def test_sparse_page_burst_offsets_survive_lowering_and_simulation(hbfsim_bin, small_ocp_cfg, tmp_path):
    cfg = small_ocp_cfg
    layout = LayerContiguous(cfg, Shape(1, 1, 32, 128), tensors=(TensorSpec("K", 16, 32),))
    accesses = [Access(0, 0, 0, "K", "R", lo, hi) for lo, hi in [(2, 3), (3, 4), (63, 64), (71, 72)]]
    meta, chunks = iter_trace(cfg, layout, accesses)
    write_trace(tmp_path, meta, chunks)
    trace = read_trace(tmp_path)
    expected = [(0, 128, 128), (0, 4032, 64), (1, 448, 64)]

    for converted in (convert_trace(cfg, trace), batches_to_converted(cfg, schedule(cfg, layout, accesses))):
        batch, = converted.batches
        assert [(req.lpa, req.addr % cfg.page_bytes, req.bytes) for req in batch.requests] == expected
        assert batch.page_first.tolist() == [True, False, True]
        assert converted.cls_counts == {"kv": 2}

    _, layers, _, stats = simulate_trace(cfg, trace, tmp_path / "run", binary=hbfsim_bin, collect_completions=True)
    assert layers[0]["read_pages"] == stats["block_counts_reads"] == 2
    assert layers[0]["media_page_reads"] == 2
    assert [item["logical_bytes"] for item in stats["completions"]] == [128, 64, 64]


def test_raw_physical_with_fine_v1_coalesces_same_page_reads(hbfsim_bin, small_ocp_cfg, tmp_path):
    """R10.4: raw-physical + fine-v1 keeps distinct-page timing identical, activates read-buffer
    coalescing on concurrent same-page reads (8 -> 1 media sense), and leaves logical MSHR inactive."""
    geom = hbfsim_geometry(small_ocp_cfg)
    results = {}
    for fine in (False, True):
        cfg_path = tmp_path / f"fine_{fine}.cfg"
        overrides = None if fine else {"hbf-read-buffer-coalescing": False}
        write_config(small_ocp_cfg, cfg_path, geom=geom, fine_v1=fine, overrides=overrides)
        with HbfSimSession(cfg_path, tmp_path / f"run-fine-{fine}", binary=hbfsim_bin,
                           enable_hbm=False, enable_hbf=True, static_blocks_per_plane=1) as session:
            txs_dist = [
                (f"d_{d}_{p}", "HBF_PHYSICAL", "R", encode_physical_address(geom, 0, 0, d, p, 0, 0), 256, 0.0)
                for d in range(4) for p in range(16)
            ]
            r_dist = session.run_batch("dist", txs_dist)
            same_addr = encode_physical_address(geom, 0, 0, 0, 0, 0, 1)
            txs_same = [(f"s_{i}", "HBF_PHYSICAL", "R", same_addr, 64, float(i)) for i in range(8)]
            r_same = session.run_batch("same", txs_same)
            results[fine] = (r_dist, r_same)

    # Distinct pages: identical timing and media reads.
    assert results[True][0]["elapsed_ns"] == pytest.approx(results[False][0]["elapsed_ns"], rel=1e-9)
    assert results[True][0]["device_delta"]["hbf"]["page_reads"] == 64

    # Concurrent 8x same-page reads: fine-v1 coalesces into 1 media sense + 7 coalesced hits.
    hd_off = results[False][1]["device_delta"]["hbf"]
    hd_on = results[True][1]["device_delta"]["hbf"]
    assert hd_off["page_reads"] == 8 and hd_off["read_buffer_coalesced_reads"] == 0
    assert hd_on["page_reads"] == 1 and hd_on["read_buffer_coalesced_reads"] == 7
    assert hd_on["read_mshr_allocations"] == 0  # MSHR is logical-address-space only in HBFSim
    assert results[True][1]["elapsed_ns"] < results[False][1]["elapsed_ns"] / 5.0


@pytest.mark.parametrize(("submit", "window"), [("fence", {}), ("refill", {}),
                                                ("refill", {"inflight_pages": 1, "refill_pages": 1})])
def test_sparse_bursts_share_one_media_read(hbfsim_bin, small_ocp_cfg, tmp_path, submit, window):
    cfg = small_ocp_cfg
    layout = LayerContiguous(cfg, Shape(1, 1, 32, 64), tensors=(TensorSpec("K", 16, 32),))
    for offsets in ((2,), (2, 63)):
        reads = [Access(0, 0, 0, "K", "R", offset, offset + 1) for offset in offsets]
        meta, chunks = iter_trace(cfg, layout, reads)
        trace = AddressTrace(meta, list(chunks))
        batch, = convert_trace(cfg, trace).batches
        assert [(r.addr % cfg.page_bytes, r.bytes) for r in batch.requests] == [(64 * x, 64) for x in offsets]
        batches, layers, _, stats = simulate_trace(
            cfg, trace, tmp_path / str(len(offsets)), binary=hbfsim_bin, submit=submit, **window,
        )
        assert layers[0]["media_page_reads"] == stats["total_media_page_reads"] == 1
        assert layers[0]["read_pages"] == 1
        if submit == "refill":
            assert stats["submissions"] == stats["peak_inflight_pages"] == 1
        if len(offsets) == 1:
            single_burst_work = batches[0]["hb_io_transfer_work_ns"]
            assert single_burst_work > 0
        else:
            assert batches[0]["hb_io_transfer_work_ns"] == pytest.approx(2 * single_burst_work)


@pytest.mark.parametrize("mode", ["burst", "page", "useful"])
@pytest.mark.parametrize(("mask", "burst", "runs"), [(1 << 63, 4096, 1), (5, 128, 1), (2**64 - 1, 4096, 2)])
def test_bitmap_metadata_validated_in_all_read_modes(small_ocp_cfg, mode, mask, burst, runs):
    cfg = small_ocp_cfg
    chunk = replace(page_chunk(cfg, 0, 0, np.array([0]), "R", "kv"),
                    burst_bytes=np.array([burst]), burst_runs=np.array([runs]),
                    burst_mask=np.array([mask], dtype=np.uint64))
    with pytest.raises(ValueError, match="burst byte and run counts"):
        convert_trace(cfg, AddressTrace(make_meta(cfg), [chunk]), read_bytes=mode)
    batch = Batch(0, 0, 0, 0, (Request(0, burst_bytes=burst, burst_runs=runs, burst_mask=mask),))
    with pytest.raises(ValueError, match="burst byte and run counts"):
        batches_to_converted(cfg, [batch], read_bytes=mode)


def test_explicit_geometry_and_bitmap_range_validated(small_ocp_cfg):
    cfg = small_ocp_cfg
    geom = hbfsim_geometry(cfg)
    large = replace(cfg, page_bytes=8192)
    for config, geometry in ((large, geom), (cfg, replace(geom, page_bytes=8192))):
        with pytest.raises(ValueError, match="4096"):
            convert_trace(config, AddressTrace(make_meta(config), []), geom=geometry)
        with pytest.raises(ValueError, match="4096"):
            batches_to_converted(config, [], geom=geometry)
    batch = Batch(0, 0, 0, 0, (Request(0, burst_mask=1 << 64),))
    with pytest.raises(ValueError, match="outside the unsigned 64-bit"):
        batches_to_converted(cfg, [batch], geom=geom)


@pytest.mark.parametrize("field", [
    "pages_per_block", "channels_per_stack", "dies_per_channel", "planes_per_die", "blocks_per_plane", "stacks",
])
def test_explicit_geometry_rejects_mismatched_address_strides(small_ocp_cfg, field):
    cfg = replace(small_ocp_cfg, pages_per_block=8)
    geom = hbfsim_geometry(cfg)
    invalid = replace(geom, **{field: 4 if field == "pages_per_block" else getattr(geom, field) + 1})
    # With four pages per block, block 0/page 4 and block 1/page 0 alias.
    lpas = np.array([4, 8]) * cfg.total_units
    trace = AddressTrace(make_meta(cfg), [page_chunk(cfg, 0, 0, lpas, "R", "kv")])
    batches = [Batch(0, 0, 0, 0, tuple(Request(int(lpa)) for lpa in lpas))]
    with pytest.raises(ValueError, match=field):
        convert_trace(cfg, trace, geom=invalid)
    with pytest.raises(ValueError, match=field):
        batches_to_converted(cfg, batches, geom=invalid)
    with pytest.raises(ValueError, match=field):
        physical_coords(cfg, int(lpas[0]), geom=invalid)
    with pytest.raises(ValueError, match=field):
        physical_coords_array(cfg, lpas, geom=invalid)


@pytest.mark.parametrize("mask", [1.5, 1.0, True, np.bool_(False), "1"])
def test_explicit_batch_rejects_noninteger_burst_masks(small_ocp_cfg, mask):
    batch = Batch(0, 0, 0, 0, (Request(0, useful_bytes=64, burst_bytes=64, burst_mask=mask),))
    with pytest.raises(ValueError, match="Burst mask must be an integer"):
        batches_to_converted(small_ocp_cfg, [batch])


def test_columnar_converted_batch_noncontiguous_and_compat(small_ocp_cfg, tmp_path):
    """R15: ConvertedBatch stores numpy columns, groups non-contiguous subbatches in first-appearance order,
    exposes identical .requests tuples, and supports legacy 5-arg construction."""
    from hbf.backends.hbfsim import ConvertedBatch, ConvertedRequest, write_replay_trace

    chunk = LayerChunk(
        step=0,
        layer=2,
        subbatch=np.array([5, 2, 5, 2, 9], dtype=np.int64),
        request=np.zeros(5, dtype=np.int64),
        op=np.array(["R", "W", "D", "R", "R"], dtype="U1"),
        lpa=np.array([10, 11, 12, 13, 14], dtype=np.int64),
        useful_bytes=np.array([64, 4096, 64, 128, 256], dtype=np.int64),
        burst_bytes=np.array([64, 4096, 64, 192, 256], dtype=np.int64),
        burst_runs=np.array([1, 1, 1, 2, 1], dtype=np.int64),
        cls=np.array(["kv", "prefill", "kv", "kv", "kv"], dtype="U8"),
    )
    conv = convert_trace(small_ocp_cfg, AddressTrace(meta=make_meta(small_ocp_cfg), chunks=[chunk]))
    assert conv.dropped_releases == 1
    assert [b.subbatch for b in conv.batches] == [5, 2, 9]
    assert [len(b) for b in conv.batches] == [1, 2, 1]
    assert isinstance(conv.batches[1].lpa, np.ndarray)
    assert isinstance(conv.batches[1].addr, np.ndarray)
    assert conv.batches[1].lpa.tolist() == [11, 13]
    assert conv.batches[1].op.tolist() == ["W", "R"]
    assert conv.batches[1].bytes.tolist() == [4096, 192]
    reqs = conv.batches[1].requests
    assert len(reqs) == 2 and all(isinstance(r, ConvertedRequest) for r in reqs)
    assert reqs[0].lpa == 11 and reqs[0].op == "W" and reqs[0].bytes == 4096 and reqs[0].cls == "prefill"
    assert reqs[1].lpa == 13 and reqs[1].op == "R" and reqs[1].bytes == 192 and reqs[1].burst_runs == 2

    # Legacy 5-arg constructor rebuilds identical columnar batch.
    rebuilt = ConvertedBatch(0, 2, 2, conv.batches[1].arrival_ns, reqs)
    assert rebuilt.requests == reqs
    assert rebuilt.lpa.tolist() == [11, 13]

    # Replay trace writes from columns without materializing ConvertedRequest.
    replay = write_replay_trace(tmp_path / "r15.trace", conv)
    lines = [ln for ln in replay.read_text(encoding="utf-8").splitlines() if ln and not ln.startswith("#")]
    assert len(lines) == 4
    assert "bytes=64" in lines[0] and "bytes=4096" in lines[1] and "bytes=192" in lines[2] and "bytes=256" in lines[3]


def test_r15_block_counts_match_mqsim_and_address_py(hbfsim_bin, small_ocp_cfg, tmp_path):
    """R15 acceptance #2: mixed read+write+erase trace produces identical per-block reads, programs,
    and erases in HBFSim block_counts.csv and MQSim T-HBFW4 block_counts.csv when aligned via address.py."""
    from hbf.backends.hbfsim import batches_to_converted, parse_block_counts, simulate_batches
    from hbf.backends.mqsim.build import build as build_mqsim
    from hbf.backends.mqsim.parse import block_counts as mqsim_block_counts
    from hbf.backends.mqsim.run import simulate as mqsim_simulate
    from hbf.frontend.pages import Batch, Request

    cfg = small_ocp_cfg  # 1 host ch x 4 dies x 16 planes = 64 planes, 8 blocks/plane, 8 pages/block
    geom = hbfsim_geometry(cfg)
    units = cfg.units
    ppb = cfg.pages_per_block
    cph = cfg.core_channels_per_host

    # Build a small mixed trace touching multiple planes, blocks, reads, writes, and page-0 auto-erases:
    # - Batch 0: write block 0 pages 0..3 on units 0..19 (80 programs, 0 erases)
    # - Batch 1: write block 1 pages 0..ppb-1 on units 0..7 (64 programs, 0 erases)
    # - Batch 2: read block 0 pages 0..3 on units 0..19 (80 reads, plus extra repeat reads on units 0..3)
    # - Batch 3: rewrite block 1 page 0 on units 0..3 (4 programs + 4 page-0 auto-erases!)
    # - Batch 4: read block 1 page 0 on units 0..3 and block 1 page 2 on units 4..7 (8 reads)
    b0_lpas = [u + units * pg for pg in range(4) for u in range(20)]
    b1_lpas = [u + units * (ppb + pg) for pg in range(ppb) for u in range(8)]
    # MQSim forbids duplicate (arrival_ns, lba) in the same batch, so put repeat reads in a separate batch.
    b2a_lpas = [u + units * pg for pg in range(4) for u in range(20)]
    b2b_lpas = [u + units * 0 for u in range(4)]
    b3_lpas = [u + units * (ppb + 0) for u in range(4)]
    b4_lpas = [u + units * (ppb + 0) for u in range(4)] + [u + units * (ppb + 2) for u in range(4, 8)]

    batches = [
        Batch(-1, -1, 0, 0, tuple(Request(lpa, "W") for lpa in b0_lpas)),
        Batch(-1, -1, 1, 10_000_000, tuple(Request(lpa, "W") for lpa in b1_lpas)),
        Batch(0, 0, 0, 20_000_000, tuple(Request(lpa, "R") for lpa in b2a_lpas)),
        Batch(0, 0, 1, 30_000_000, tuple(Request(lpa, "R") for lpa in b2b_lpas)),
        Batch(0, 1, 0, 40_000_000, tuple(Request(lpa, "W") for lpa in b3_lpas)),
        Batch(0, 2, 0, 50_000_000, tuple(Request(lpa, "R") for lpa in b4_lpas)),
    ]

    # Run MQSim with --hbf-write (T-HBFW4 exports block_counts.csv keyed by (core_ch, chip, die, plane, block)).
    mq_dir = tmp_path / "mqsim"
    mqsim_simulate(cfg, batches, mq_dir, build_mqsim(), hbf_write=True)
    mq_raw = mqsim_block_counts(mq_dir / "block_counts.csv")

    # Convert MQSim (core_ch, chip, die, plane, block) -> HBFSim (stack, host_ch, hbf_die, plane, block)
    # using the exact OCP §4.6 mapping from device/address.py.
    mq_aligned = {}
    for (core_ch, chip, _die, plane, block), vals in mq_raw.items():
        host_ch = core_ch // cph
        hbf_die = (core_ch % cph) + cph * chip
        mq_aligned[(0, host_ch, hbf_die, plane, block)] = vals

    # Run HBFSim on the exact same batches.
    hbf_dir = tmp_path / "hbfsim"
    conv = batches_to_converted(cfg, batches, geom=geom)
    _, _, _, stats = simulate_batches(
        cfg, conv, hbf_dir, binary=hbfsim_bin, die_blocking=True, initial_free_blocks_erased=True,
    )
    hbf_counts = parse_block_counts(hbf_dir / "block_counts.csv")

    # Expected counts derived purely from hbf/device/address.py via physical_coords.
    expected: dict[tuple[int, int, int, int, int], list[int]] = {}
    written_blocks: set[tuple[int, int, int, int, int]] = set()
    for batch in batches:
        for req in batch.requests:
            s, ch, d, p, b, pg = physical_coords(cfg, req.lpa, geom=geom)
            key = (s, ch, d, p, b)
            entry = expected.setdefault(key, [0, 0, 0])
            if req.op == "R":
                entry[0] += 1
            else:
                if pg == 0 and key in written_blocks:
                    entry[2] += 1
                entry[1] += 1
                written_blocks.add(key)
    expected_t = {k: tuple(v) for k, v in expected.items()}

    assert hbf_counts == expected_t
    assert mq_aligned == expected_t
    assert stats["block_counts_reads"] == sum(v[0] for v in expected_t.values())
    assert stats["block_counts_programs"] == sum(v[1] for v in expected_t.values())
    assert stats["block_counts_erases"] == 4
    assert stats["wear_erases"] == 4
    assert stats["block_counts_blocks"] == len(expected_t)


def test_r15_block_counts_erases_with_static_blocks_offset(hbfsim_bin, small_ocp_cfg, tmp_path):
    """Verify per-block erase mapping when static_blocks > 0 shifts WEAR_SNAPSHOT indices."""
    from hbf.backends.hbfsim import batches_to_converted, parse_block_counts, simulate_batches
    from hbf.frontend.pages import Batch, Request

    cfg = small_ocp_cfg
    geom = hbfsim_geometry(cfg)
    units = cfg.units
    ppb = cfg.pages_per_block
    # Block 0 is static (pre-populated); write block 2 pages 0..ppb-1 on unit 3, then rewrite block 2 page 0.
    target_unit = 3
    b0 = Batch(0, 0, 0, 0, (Request(target_unit, "R"),))
    b1 = Batch(0, 1, 0, 10_000_000, tuple(Request(target_unit + units * (2 * ppb + pg), "W") for pg in range(ppb)))
    b2 = Batch(0, 2, 0, 20_000_000, (Request(target_unit + units * (2 * ppb + 0), "W"),))
    conv = batches_to_converted(cfg, [b0, b1, b2], geom=geom)
    hbf_dir = tmp_path / "static-offset"
    _, _, _, stats = simulate_batches(
        cfg, conv, hbf_dir, binary=hbfsim_bin,
        static_blocks=1, published_blocks=geom.blocks_per_plane - 1,
        initial_free_blocks_erased=True,
    )
    counts = parse_block_counts(hbf_dir / "block_counts.csv")
    s0, ch0, d0, p0, blk0, _ = physical_coords(cfg, target_unit, geom=geom)
    s2, ch2, d2, p2, blk2, _ = physical_coords(cfg, target_unit + units * (2 * ppb), geom=geom)
    assert counts[(s0, ch0, d0, p0, blk0)] == (1, 0, 0)
    assert counts[(s2, ch2, d2, p2, blk2)] == (0, ppb + 1, 1)
    assert stats["block_counts_erases"] == 1

