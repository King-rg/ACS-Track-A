# Concurrent data structures and memory coherence

- Run from `project4-concurrency/` after [workspace setup](../../README.md#setup).
- [Project guide](../README.md) · [Report PDF](../report.pdf)

## Report study

```sh
python experiments/collect-fine.py --reps 25
python experiments/plot-fine.py
```

- The collector validates each repetition against the [design](../output/fine-20261212T002142.297522Z/design.tsv) before updating `output/FINE_LATEST`. Use `--run-dir` to select the [saved report run](../output/fine-20261212T002142.297522Z/).
- The plotter verifies the [manifest](../output/fine-20261212T002142.297522Z/manifest.json) and writes [per-repetition values](../output/fine-20261212T002142.297522Z/processed/per-repetition.csv), [medians and quartiles](../output/fine-20261212T002142.297522Z/processed/summary.csv), a [combined figure](../output/fine-20261212T002142.297522Z/a4-learning-goals.png) and [coverage counts](../output/fine-20261212T002142.297522Z/coverage.json).

## Method and outputs

| Study | Design |
|---|---|
| Table size and workers | Cross 41 sizes from 10,000 to one million keys with 1–14 workers and either one or 64 locks. Use 70% lookups and 30% updates. |
| Lookup, insertion and erase | Test every worker count at 10,000, 100,000 and one million keys. Test all sizes at one and 14 workers. Insert unique keys or erase distinct keys on four of every five requests. |
| Update share | Vary updates from 0% to 100% in one-point steps with 100,000 uniformly selected keys, one or 14 workers and one or 64 locks. |
| Key concentration | Direct 0% to 100% of requests to one key with 30% updates. Exclude that key from the remaining requests. |
| Lock count | Vary the number of locks from 1 to 128. Each bucket uses its index modulo the number of locks. |
| Counter spacing | Vary the stride from 8 to 128 bytes in 8-byte steps from a 64-byte boundary. Each worker performs one million relaxed atomic increments. |

- Each of the 25 processes shuffles table sizes and cases. Matching configurations use the same operation stream. Setup, preloading, restoring table contents and final checks occur outside timing.
- Read/update batches contain 200,000 operations. Structural batches are capped by key count. Every eighth operation is timed at a seed-specific offset. Samples include the lock wait and [timer overhead](../output/fine-20261212T002142.297522Z/clock/).
- Pair each throughput with its one-worker result within the same repetition. Compute lock and spacing ratios before taking medians across repetitions.

## Predictions and checks

- Striping should help uniform requests, while requests for a single key share one lock. The effective serial fraction can also reflect scheduling and different core speeds.
- Counters on the same line should interfere. A 64-byte stride gives each writer its own line on this machine.
- Each operation holds one mutex and copies values before unlocking. Returning a reference could leave a caller using storage invalidated by an erase or reallocation.
- The [700 stress trials](../output/fine-20261212T002142.297522Z/stress/) compare disjoint operations with sequential maps and contest 512 shared keys. Each shared key must have exactly one successful insert and erase.

## Earlier workload sweep

```sh
python ../shared/pipeline.py project4-concurrency benchmark --reps 21
python experiments/plot-learning-goals.py
```

- The earlier sweep sampled every 64th operation. Its [saved results](../output/20261212T001234.086389Z/) use ratios of median rates for the lock and spacing comparisons.
- Use `--run-dir output/<run-id>` to select a run. The plotter writes `a4-learning-goals.png`, `processed/per-repetition.csv` and `processed/summary.csv`.
