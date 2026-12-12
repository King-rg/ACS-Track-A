# Approximate membership filters

- Run from `project3-membership/` after [workspace setup](../../README.md#setup).
- [Project guide](../README.md) · [Report PDF](../report.pdf)

## Report study

- Run `python experiments/collect-fine.py --reps 21` to collect a new sweep. The collector updates `output/FINE_LATEST` after validating every repetition.
- Run `python experiments/plot-learning-goals.py` to regenerate the [combined figure](../output/fine-20261211T233232.085176Z/a3-learning-goals.png), [per-repetition values](../output/fine-20261211T233232.085176Z/processed/per-repetition.csv) and [summary](../output/fine-20261211T233232.085176Z/processed/summary.csv).
- Use `--run-dir` to select a specific directory, such as the [saved report run](../output/fine-20261211T233232.085176Z/).

## Method and outputs

| Study | Design |
|---|---|
| Space and accuracy | Build each filter with one million keys. Test 50 Bloom targets from 0.01% to 10% and fingerprint widths from 4 to 18 bits for XOR and Cuckoo. Probe five million absent keys per build. |
| Query mix | Vary the absent share from 0% to 100% in one-point steps. Use a 1% Bloom target, 12-bit fingerprints and 90% target occupancy for Cuckoo. |
| Set size | Test 41 sizes from 16,000 to 16 million keys with 90% absent queries. |
| Cuckoo updates | Attempt 400,000 insertions. Vary target occupancy from 50% to 94% in one-point steps, then to 100% in 0.1-point steps. Time the last 20,000 attempts and delete 5% of admitted keys. |

- Each repetition randomizes the order of [305 builds](../output/fine-20261211T233232.085176Z/design.tsv) and their query mixes. The 710 cases share some builds. Count each build only once when analyzing construction or accuracy.
- Each lookup case times one million queries in a batch and samples 125,000 individual latencies in a separate pass.
- Resident bytes exclude the key list, allocator metadata and temporary XOR construction storage.

The filter implementations follow [Graf and Lemire](https://arxiv.org/abs/1912.08258) for XOR and [Fan et al.](https://www.cs.cmu.edu/~dga/papers/cuckoo-conext2014.pdf) for Cuckoo.

## Predictions and checks

- Wider fingerprints should reduce false positives at a cost in bits per key. XOR always probes three positions, so its throughput should vary less with the query mix.
- Cuckoo insertions should require more evictions near capacity. Each key has two candidate buckets with four slots each. After 256 unsuccessful evictions the implementation restores displaced fingerprints.
- Disjoint key ranges separate members from absent probes. The [tests](../tests/checks.hpp) cover packed fields crossing byte boundaries, failed insertions and deletion of known members.
- Each filter must find every admitted key. After deletion, Cuckoo must still find all surviving keys.

## Earlier timing study

- The [steady-clock pilot](../output/20261210T033528.978130Z/report.pdf) rounded many latency measurements to 100 ns. The [follow-up run](../output/20261210T034114.004974Z/) used an invariant timestamp counter.
- The [timer](../../shared/latency.hpp) uses five 20 ms calibration intervals and records the median of 2,048 empty timing brackets. Reported latencies retain that overhead.
- The earlier lookup trials used one million absent probes per seed and batches of 250,000 queries. The report uses the larger samples listed above.
