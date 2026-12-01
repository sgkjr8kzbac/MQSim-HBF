# Analytical HBF Media/HBIO Phase Diagram

Each cell is `bottleneck / observed steady-state II (ns)`. `M` is media, `H` is HBIO data, and `C` is the exact crossover.

| read ns \\ HBIO GB/s | 48 | 96 | 192 |
|---:|---:|---:|---:|
| 21.3333 | H / 85.3333 | H / 42.6667 | C / 21.3333 |
| 42.6667 | H / 85.3333 | C / 42.6667 | M / 42.6667 |
| 85.3333 | C / 85.3333 | M / 85.3333 | M / 85.3333 |
| 128 | M / 128 | M / 128 | M / 128 |
| 256 | M / 256 | M / 256 | M / 256 |

This is an isolated one-resource-per-stage validation grid, not an application performance result or hardware calibration.
