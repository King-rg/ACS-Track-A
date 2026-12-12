# Dense and sparse matrix multiplication

- Run from `project2-dense-sparse/` after [workspace setup](../../README.md#setup).
- [Project guide](../README.md) · [Report PDF](../report.pdf)

## Report study

- Run `python experiments/collect-fine.py --reps 21` to collect a new sweep.
- Pass the printed run directory to `python experiments/plot-learning-goals.py` as its positional argument. To reuse the report data, select the [saved run](../output/fine-20261211T221913.300501Z/).
- The plotter checks the [manifest](../output/fine-20261211T221913.300501Z/manifest.json), rebuilds the [per-repetition values](../output/fine-20261211T221913.300501Z/processed/per-repetition.csv) and [summary](../output/fine-20261211T221913.300501Z/processed/summary.csv), and draws a [combined figure](../output/fine-20261211T221913.300501Z/a2-learning-goals.png). The [A2 package](../../output/A2-Reproducibility.zip) reproduces the five separate report figures.

## Method and outputs

| Study | Design |
|---|---|
| Scaling | Compare scalar and SIMD code on 25 square sizes. Vary the worker count from 1 to 14 on 512 × 512 matrices with 10% nonzeros. |
| Density | Test 116 densities for both random and banded 384 × 384 matrices. Above 92%, the step is 0.25 percentage points. Record the realized nonzero count. |
| Layout | Vary the tile width across 22 settings with row-major and column-major B. Keep C row-major. |
| Working set | Test 25 square and 27 rectangular shapes. For rectangular products, hold M at 64 and K at 1,024 while varying N. |
| Conversion and reuse | Time one conversion and up to 32 products at 75%, 90% and 97% density. Each cumulative time includes the earlier products in its batch. |

- Match dense and CSR inputs. Shuffle pairs and alternate which format runs first. Start the worker team before timing.
- The kernel timer excludes conversion. The single-product comparison includes scanning A and allocating CSR storage. Repeated kernel timings target 24 ms with a 2,000-product cap.
- The [design](../output/fine-20261211T221913.300501Z/design.tsv) and [source snapshot](../output/fine-20261211T221913.300501Z/source.zip) accompany the raw trials. Each repetition contains 1,235 records.

## Predictions and checks

- Skipping zeros should favor CSR at low density. Index reads and conversion can offset that advantage as density rises.
- Consecutive values in a row of B should help SIMD. Short tiles require more scans of A. Small workloads leave less work to offset thread dispatch.
- The [reference tests](../tests/checks.hpp) compare FP32 products with FP64 results, including empty rows, odd dimensions and partial SIMD vectors. The collector checks paired output checksums and nonzero counts.
- The roofline counts 2MKN operations for dense and 2 × nnz × N for CSR. It assumes one read of each input and one write of C, including CSR indices. The 80 GFLOP/s ceiling assumes two 256-bit FMAs per cycle at 2.5 GHz. A 96 MiB streaming triad supplies the bandwidth estimate.

## Earlier density sweep

- Run `make benchmark REPS=7` for a new sweep or use the [saved measurements](../output/20261211T221132.833806Z/).
- Run `python experiments/plot-learning-goals.py output/<run-id>` to verify the hashes and generate the summary and combined plot. This earlier study estimated reuse from separate conversion and kernel timings.
