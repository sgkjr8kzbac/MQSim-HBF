#!/usr/bin/env bash
# Use the same pinned build cache as the HBFSim Python backend.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 "$ROOT/hbf/backends/hbfsim/build.py"
