# CPU affinity and cache performance

- Run from `project1-os-cpu/` after [workspace setup](../../README.md#setup).
- [Project guide](../README.md) · [Report PDF](../report.pdf)

## Report study

- The [single-worker benchmark](affinity.cpp) compares three placements over 24 repetitions. The [thread benchmark](thread-sweep.cpp) tests three scheduling policies over 12 repetitions.

## Method and outputs

| Study | Design | Saved results |
|---|---|---|
| Core placement | Sixteen working sets from 16 KiB to 64 MiB. Stay on the warm-up core, switch cores or let Windows schedule the thread. | [Latency by pass](../output/affinity-baseline-20261210T210210Z/processed/summary.csv) |
| Page layout | Spread 2,048 cache lines across 32 to 2,048 pages while keeping 128 KiB active. | [Paired differences](../output/affinity-baseline-20261210T210210Z/processed/paired-differences.csv) |
| Cache sharing | Compare separate cores, sibling threads and Windows scheduling at seven worker counts and seven buffer sizes. | [Latency and throughput](../output/threads-20261210T211618Z/processed/summary.csv) |

- [Single-worker analysis](plot-affinity.py) reads [3,312 timed passes](../output/affinity-baseline-20261210T210210Z/raw/trials.csv) and pairs placements by seed and pass.
- [Thread analysis](plot-thread-sweep.py) groups [9,072 worker records](../output/threads-20261210T211618Z/raw/workers.csv) into 1,764 trials of 32 ms each.
- Both scripts write tables to `processed/` and plots to `figures/` inside the selected run. The [single-worker plots](../output/affinity-baseline-20261210T210210Z/figures/) and [thread plots](../output/threads-20261210T211618Z/figures/) accompany the data.

## Predictions and checks

- A move should cost most on the first pass while the original core still holds the data. More pages may increase the work of rebuilding address translations.
- Separate cores should help most when one buffer fits in L2 but two together exceed it.
- The benchmarks check pointer-chain closure and processor placement. Sampling at pass boundaries or every 2,048 loads can miss intermediate moves.
- The initial two pinned placements measured the effect of moving. Adding the Windows baseline tested whether pinning improved on normal scheduling.

## Earlier prefetch study

- The [pinned run](../output/20261210T081531.639865Z/) compared chunks of 1, 4, 16 and 64 cache lines at ten footprints over eight repetitions. A 64-line chunk covered a full 4 KiB page.
- We expected shuffled reads to cost more beyond L1 and longer contiguous chunks to reduce that cost. Holding page order fixed limited changes in address translation.
- Each trial warmed the ring twice, then timed 8,388,608 dependent loads. Chunk widths rotated through every slot. The [tests](../tests/checks.hpp) checked order, coverage and closure.
- The [optional Intel MLC script](run-mlc.ps1) uses MLC 3.13 in elevated PowerShell 7. The [driver logs](../output/20261210T081531.639865Z/supplement/mlc/) show that none of the 12 control requests succeeded. All 24 diagnostic trials were excluded.
- The access-order comparison cannot isolate hardware prefetching. See the [Intel Memory Latency Checker guide](https://www.intel.com/content/www/us/en/developer/articles/tool/intelr-memory-latency-checker.html).
