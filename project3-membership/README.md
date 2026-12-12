# Project A3 — Approximate membership filters

- [Report PDF](report.pdf) — 8 pages, 5 figures.
- The study compares space, false positives and lookup performance for blocked Bloom, XOR and Cuckoo filters. The Cuckoo study also measures insertion failures and deletion costs.

## Requirements

- Tested on Windows 11 with GCC 16.2.0 (C++20), Make, Python 3.12, NumPy and Matplotlib.
- One pinned worker runs each trial. The reported latency measurements used an invariant timestamp counter with RDTSCP. The timer falls back to the steady clock when necessary.

## Commands

- Run from this project directory after [workspace setup](../README.md#setup). Run benchmarks one at a time.
- The [report study](experiments/README.md) uses 21 repetitions. The Make targets below run the earlier filter benchmark.
- Use `PYTHON=/absolute/path/to/python`, `REPS=5` or `RUN_DIR=/absolute/path/to/run` as Make variables.

| Command | Result |
|---|---|
| `make build` | Compile the native benchmark |
| `make test` | Compile and execute correctness tests |
| `make benchmark` | Collect five fresh repetitions |
| `make plots` | Verify and plot the latest complete acquisition |
| `make reproduce` | Rebuild the earlier PDF in its pinned run directory |
| `make all` | Build, test, acquire and plot |

## Studies and evidence

| Study | Guide or evidence |
|---|---|
| Report methods | [Experiment guide](experiments/README.md) · [Dataset paths and hashes](../shared/report-coverage.json) |
| Space and false positives | [305 builds per repetition](output/fine-20261211T233232.085176Z/design.tsv) · [Raw repetitions](output/fine-20261211T233232.085176Z/raw/) |
| Query mix, set size and occupancy | [710 cases across 21 repetitions](output/fine-20261211T233232.085176Z/processed/summary.csv) · [Per-repetition values](output/fine-20261211T233232.085176Z/processed/per-repetition.csv) · [Combined figure](output/fine-20261211T233232.085176Z/a3-learning-goals.png) |
| Correctness | [Membership, packed fields, rollback and deletion tests](tests/checks.hpp) · [Run validation](experiments/collect-fine.py) |
| Timer resolution | [Steady-clock pilot](output/20261210T033528.978130Z/report.pdf) · [Calibrated timer](../shared/latency.hpp) |
| Earlier pinned run | [Report](output/20261210T034114.004974Z/report.pdf) · [Data and figures](output/20261210T034114.004974Z/) · [Hashes](output/20261210T034114.004974Z/manifest.json) |

## Limits

- The p95 and p99 latencies include timer overhead. Throughput comes from a separate batch.
- Memory per key excludes temporary construction storage and allocator overhead. Deletions use known members because a false positive can match another key's fingerprint.
