# Project A4 — Concurrent data structures and memory coherence

- [Report PDF](report.pdf) — 8 pages, 5 figures.
- The hash table uses either a single mutex or a set of locks shared across buckets. A separate experiment varies the distance between counters to measure false sharing.

## Requirements

- Tested on Windows 11 with GCC 16.2.0 (C++20), Make, Python 3.12, NumPy and Matplotlib.
- The recorded runs used one worker per physical core, up to 14 workers. Per-operation timing used a calibrated timestamp counter.

## Commands

- Run from this project directory after [workspace setup](../README.md#setup). Run benchmarks one at a time.
- The [report study](experiments/README.md#report-study) uses 25 repetitions. The Make targets below run the earlier concurrency benchmark.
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
| Locking, table size and workload | [Design](output/fine-20261212T002142.297522Z/design.tsv) · [78,800 timing rows](output/fine-20261212T002142.297522Z/raw/) · [3,152 settings](output/fine-20261212T002142.297522Z/processed/summary.csv) |
| Scaling and counter spacing | [Paired measurements](output/fine-20261212T002142.297522Z/processed/per-repetition.csv) · [Combined figure](output/fine-20261212T002142.297522Z/a4-learning-goals.png) |
| Correctness | [Reference-map tests](tests/checks.hpp) · [700 stress trials](output/fine-20261212T002142.297522Z/stress/) |
| Timing and validation | [Calibrations](output/fine-20261212T002142.297522Z/clock/) · [Coverage](output/fine-20261212T002142.297522Z/coverage.json) · [Run metadata](output/fine-20261212T002142.297522Z/metadata.json) |
| Earlier workload sweep | [140 settings](output/20261212T001234.086389Z/) |
| Earlier pinned run | [Report](output/20261210T033549.290606Z/report.pdf) · [Data and figures](output/20261210T033549.290606Z/) · [Hashes](output/20261210T033549.290606Z/manifest.json) |

## Limits

- The seventh worker used the first efficiency core. Core type and contention both changed at that point.
- The timer includes lock wait and sampling overhead. Hardware cache misses and coherence transfers were unmeasured.
- ThreadSanitizer was unavailable on the recorded Windows build. The stress tests exercised many schedules but cannot rule out every race.
