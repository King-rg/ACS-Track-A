# Project A1 — CPU affinity and cache performance

- [Report PDF](report.pdf) — 6 pages, 3 figures.
- A single worker either stayed on its warm-up core, moved to another core or ran under Windows scheduling. The thread study compared separate cores, sibling threads and Windows scheduling.

## Requirements

- Tested on Windows 11 with GCC 16.2.0 (C++20), Make, Python 3.12, NumPy and Matplotlib.
- The affinity benchmark requires 4 KiB pages and two Intel performance cores. The thread sweep expects 14 physical cores with two logical processors on each of the first six cores.
- The checks use the recorded Windows processor numbering and unrestricted access to all 20 logical processors.

## Commands

- Run from this project directory after [workspace setup](../README.md#setup). Run benchmarks one at a time.
- The Make targets run the earlier prefetch experiment. The [affinity and thread studies](experiments/README.md) use separate benchmarks.
- Use `PYTHON=/absolute/path/to/python`, `REPS=8` or `RUN_DIR=/absolute/path/to/run` as Make variables.

| Command | Result |
|---|---|
| `make test` | Build and check ring coverage, page order, chunk contiguity and closure |
| `make benchmark` | Collect eight fresh repetitions using normal user privileges |
| `make plots` | Verify and plot the latest complete campaign |
| `make reproduce` | Rebuild the prefetch PDF in its pinned run directory |
| `make all` | Build, test, acquire and plot |

## Studies and evidence

| Study | Guide or evidence |
|---|---|
| Report methods | [Experiment guide](experiments/README.md) · [Dataset paths and hashes](../shared/report-coverage.json) |
| Working set and page layout | [Benchmark](experiments/affinity.cpp) · [3,312 timed passes](output/affinity-baseline-20261210T210210Z/raw/trials.csv) · [Paired differences](output/affinity-baseline-20261210T210210Z/processed/paired-differences.csv) |
| Concurrent workers | [Benchmark](experiments/thread-sweep.cpp) · [9,072 worker records](output/threads-20261210T211618Z/raw/workers.csv) · [1,764 trials](output/threads-20261210T211618Z/processed/trials.csv) |
| Placement and timing | [Single-worker settings](output/affinity-baseline-20261210T210210Z/metadata.json) · [Multiworker settings](output/threads-20261210T211618Z/metadata.json) |
| Earlier prefetch experiment | [Pointer walk](src/main.cpp) · [Ring checks](tests/checks.hpp) · [Driver assessment](output/20261210T081531.639865Z/supplement/mlc/assessment.json) |
| Earlier SMT experiment | [Report](output/20261210T033400.499848Z/report.pdf) |
| Earlier pinned run | [Report](output/20261210T081531.639865Z/report.pdf) · [Data and figures](output/20261210T081531.639865Z/) · [Hashes](output/20261210T081531.639865Z/manifest.json) |

## Limits

- Timing began after placement. The reported penalty covers subsequent reads and excludes the time Windows spent moving the thread.
- Sampling can miss a move between checks. The measurements cannot isolate cache misses, address translation or contention for execution resources.
