# Project A2 — Dense and sparse matrix multiplication

- [Report PDF](report.pdf) — 8 pages, 5 figures.
- The benchmarks compare dense and compressed sparse row (CSR) multiplication with scalar and SIMD code. They measure both kernel time and the cost of converting and reusing a matrix.

## Requirements

- Tested on Windows 11 with GCC 16.2.0 (C++20), Make, Python 3.12, NumPy and Matplotlib.
- Native runs require x86-64 with AVX2 and FMA. The build disables automatic vectorization and implicit floating-point contraction.

## Commands

- Run from this project directory after [workspace setup](../README.md#setup). Run benchmarks one at a time.
- The [report study](experiments/README.md) uses 21 repetitions. The Make targets below run the earlier matrix benchmark.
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
| Density, layout, scaling and reuse | [Design](output/fine-20261211T221913.300501Z/design.tsv) · [Raw repetitions](output/fine-20261211T221913.300501Z/raw/) · [Summary](output/fine-20261211T221913.300501Z/processed/summary.csv) |
| Paired timings | [25,935 records across 21 repetitions](output/fine-20261211T221913.300501Z/processed/per-repetition.csv) · [Combined figure](output/fine-20261211T221913.300501Z/a2-learning-goals.png) |
| Correctness | [FP64 reference tests](tests/checks.hpp) · [Pair validation](experiments/collect-fine.py) |
| Report figures | [Reproducibility package](../output/A2-Reproducibility.zip) with the source, data and scripts for all five figures |
| Earlier pinned run | [Report](output/20261210T033502.853609Z/report.pdf) · [Data and figures](output/20261210T033502.853609Z/) · [Hashes](output/20261210T033502.853609Z/manifest.json) |

## Limits

- The crossover depends on density, sparsity pattern and whether conversion is included. The density sweep used 384 × 384 matrices.
- The roofline uses modeled traffic and an estimated compute ceiling. The 32 reuse timings share earlier products in each batch.
