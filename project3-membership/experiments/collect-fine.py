"""Collect and validate fine A3 sweeps. Run one single-threaded process at a time."""

import argparse
import csv
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT.parent / "shared"))
from pipeline import atomic_text, build, digest, host, snapshot, test, utc


def design():
    # Round sizes to actual key counts and include the assignment's anchor sizes.
    sizes = {round(16_000 * 1000 ** (i / 36) / 1000) * 1000 for i in range(37)}
    sizes.update((100_000, 1_000_000, 5_000_000, 10_000_000))
    targets_ppm = {round(100_000 * 10 ** (-i / 16)) for i in range(49)}
    targets_ppm.add(50_000)
    widths = range(4, 19)
    loads_per_mille = [*range(500, 941, 10), *range(941, 1001)]
    for n in sorted(sizes):
        at_anchor = n == 1_000_000
        for ppm in sorted(targets_ppm) if at_anchor else (10_000,):
            yield ("bloom", n, 0, ppm / 1e6, 0, 0, int(at_anchor and ppm == 10_000))
        for kind in ("xor", "cuckoo"):
            for width in widths if at_anchor else (12,):
                yield (kind, n, width, 0, .9, 0, int(at_anchor and width == 12))
    for load in loads_per_mille:
        yield ("cuckoo", 400_000, 12, 0, load / 1000, 1, 0)


def expected_rows(plan):
    for kind, n, width, target, load, updates, all_shares in plan:
        if updates:
            for study in ("insert_window", "delete_window"):
                yield study, kind, n, width, target, load, 0
        else:
            for share in range(101) if all_shares else (90,):
                yield "lookup", kind, n, width, target, load, share


def validate(path, expected, rep):
    seen = set()
    with path.open(newline="") as stream:
        for r in csv.DictReader(stream):
            key = (r["study"], r["filter"], int(r["requested"]), int(r["width"]),
                   float(r["target_fpr"]), float(r["requested_load"]), int(r["negative_pct"]))
            if key in seen or key not in expected:
                raise ValueError(f"Unexpected or duplicated case {key}")
            seen.add(key)
            if int(r["rep"]) != rep or not (math.isfinite(float(r["seconds"])) and float(r["seconds"]) > 0):
                raise ValueError(f"Invalid timed row {key}")
            if key[0] == "lookup":
                if not (int(r["negative_trials"]) == 5_000_000 and int(r["operations"]) == 1_000_000
                        and int(r["tail_samples"]) == 125_000 and 0 < int(r["p95_ns"]) <= int(r["p99_ns"])
                        and 0 <= int(r["false_positives"]) <= int(r["negative_trials"])):
                    raise ValueError(f"Incomplete lookup evidence {key}")
            elif key[0] == "insert_window" and int(r["operations"]) != 20_000:
                raise ValueError(f"Incomplete insertion window {key}")
            elif key[0] == "delete_window" and (int(r["failures"]) or int(r["operations"]) != int(r["admitted"]) // 20):
                raise ValueError(f"Incomplete deletion window {key}")
    if seen != expected:
        raise ValueError(f"Missing {len(expected - seen)} cases in {path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=21)
    args = parser.parse_args()
    if args.reps <= 0:
        parser.error("reps must be positive")
    plan = list(design())
    expected = set(expected_rows(plan))
    exe, command = build(PROJECT)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    run = PROJECT / "output" / ("fine-" + stamp)
    raw = run / "raw"
    raw.mkdir(parents=True)
    meta = host(exe, command, args.reps)
    meta.update(correctness=test(exe), cases_per_rep=len(expected), negative_probes=5_000_000,
                lookup_batch=1_000_000, tail_stride=8, update_attempts=400_000,
                protocol="Randomized build order per seed. One-factor sweeps intersect at 1M keys, "
                         "90% absent, 1% Bloom target and 12-bit fingerprints. "
                         "Accuracy and build observations are shared across query mixes for one built table.")
    (run / "metadata.json").write_text(json.dumps(meta, indent=2))
    with (run / "design.tsv").open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow("filter requested width target_fpr requested_load updates all_shares".split())
        writer.writerows(plan)
    snapshot(PROJECT, run)
    print(f"{run.name}: {len(plan)} builds, {len(expected)} cases per repetition", flush=True)
    for rep in range(1, args.reps + 1):
        path = raw / f"rep-{rep:02d}.csv"
        partial = path.with_suffix(".partial")
        with partial.open("w", newline="") as stream:
            subprocess.run([exe, "fine-sweep", run / "design.tsv", str(rep)], stdout=stream, check=True)
        validate(partial, expected, rep)
        partial.replace(path)
        print(f"{utc()} validated repetition {rep}/{args.reps}", flush=True)
    meta["end_utc"] = utc()
    (run / "metadata.json").write_text(json.dumps(meta, indent=2))
    evidence = [*raw.glob("*.csv"), run / "metadata.json", run / "design.tsv", run / "source.zip"]
    (run / "manifest.json").write_text(json.dumps(
        {p.relative_to(run).as_posix(): digest(p) for p in sorted(evidence)}, indent=2))
    atomic_text(PROJECT / "output" / "FINE_LATEST", run.name + "\n")


if __name__ == "__main__":
    main()
