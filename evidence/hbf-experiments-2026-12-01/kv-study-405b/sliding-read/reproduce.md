# Completion-driven HBF read replay

Run the commands from the existing HBF-Stage0 checkout. This experiment uses the locally available pinned HBFSim binary and the same dense 405B configuration, address generator, GPU and NCCL model as the previous performance experiment.

```bash
cd "$(git rev-parse --show-toplevel)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$PWD"
archive="$PWD/evidence/hbf-experiments-2026-12-01"
scratch="$(mktemp -d)"
cp -a "$archive/kv-study-405b" "$scratch/"
study="$scratch/kv-study-405b/sliding-read"
py="$PWD/.venv/bin/python"
# Each replay needs a fresh result directory. Move the two archived results aside in the scratch copy.
mv "$study/full-1024-b8-refill1024" "$scratch/saved-full"
mv "$study/sample-1024-b8-fence" "$scratch/saved-fence"
timeout 900s "$py" "$study/replay.py" 1024 8 1024
timeout 100s "$py" "$study/replay.py" 1024 8 0 --sample
```

The arguments select NAND GB/s per stack, sequence batch and number of completed pages before refilling. A refill value of zero selects the original completion fence. Omit the sample option for all 126 layers. Each completed run protects its result directory. The historical data and the full-rate runs required by analyze.py are identified in the script. The prior table supplies the full replay baseline. The newly replayed fence cases independently match its timings.

The host submits up to 8,192 reads across the four stacks and tops up when at least 1,024 completions have freed credits. It retires each request at its native HBFSim completion time. HBFSim's detached session frontier preserves in-flight work across consecutive submissions. Each layer's KV and weight phases remain separate, with a drain at each phase boundary. Both policies use identical physical address order, configuration and staged system-model calculations.

The experimental in-flight cap is in physical page requests per GPU. The device-level read replay does not calibrate it to a product's AXI command credit or staging implementation. No per-refill software delay, prefill traffic or concurrent writes are injected. Larger-context or higher-occupancy estimates should state whether every layer was replayed.
