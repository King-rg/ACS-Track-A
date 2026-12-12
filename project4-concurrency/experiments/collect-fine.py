"""Collect the dense A4 benchmark design, one pinned native process at a time."""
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
from pipeline import atomic_text, build, digest, host, race_check, snapshot, test, utc

FIELDS = "kind keys threads locks write_pct hot_pct stride".split()
TAILS = "p50_ns p90_ns p95_ns p99_ns p999_ns".split()


def design(cores):
    sizes = sorted({round(10_000 * 100 ** (i / 40)) for i in range(41)})
    cases = set()
    for n in sizes:
        for t in range(1, cores + 1):
            for locks in (1, 64):
                cases.add(("rw", n, t, locks, 30, 0, 0))
                if n in (10_000, 100_000, 1_000_000) or t in (1, cores):
                    for kind, writes in (("rw", 0), ("insert", 100), ("erase", 80)):
                        cases.add((kind, n, t, locks, writes, 0, 0))
    for t in range(1, cores + 1):
        for stride in range(8, 129, 8):
            cases.add(("spacing", 0, t, 0, 0, 0, stride))
        for locks in (1, 64):
            cases.add(("rw", 100_000, t, locks, 30, 100, 0))
    for t in {1, cores}:
        for locks in (1, 64):
            for pct in range(101):
                cases.add(("rw", 100_000, t, locks, pct, 0, 0))
                cases.add(("rw", 100_000, t, locks, 30, pct, 0))
        for locks in range(1, 129):
            cases.add(("rw", 100_000, t, locks, 30, 0, 0))
    return sorted(cases)


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def check_numbers(path, cases, rep):
    rows = read_csv(path)
    seen = set()
    for r in rows:
        k = (r["kind"], *(int(r[f]) for f in FIELDS[1:]))
        kind, size, threads, locks, writes, hot, stride = k
        if k in seen or k not in cases or int(r["rep"]) != rep:
            raise ValueError(f"Unexpected {k} at repetition {rep}")
        seen.add(k)
        count = int(r["operations"])
        if not math.isfinite(float(r["seconds"])) or float(r["seconds"]) <= 0:
            raise ValueError(f"Invalid timing {k}")
        if kind == "spacing":
            if count != threads * 1_000_000 or int(r["checksum"]) != count:
                raise ValueError(f"Counter sum failed {k}")
            continue
        expected = 200_000 if kind == "rw" else min(size, 200_000)
        samples = ((expected - 1 - (-rep % 8)) // 8) + 1
        tails = [float(r[f]) for f in TAILS]
        if (count != expected or int(r["samples"]) != samples or not all(math.isfinite(v) and v > 0 for v in tails)
                or sorted(tails) != tails or (sys.platform == "win32" and int(r["cycles"]) <= 0)):
            raise ValueError(f"Invalid sample counts or percentiles {k}")
        if kind == "rw" and (int(r["write_ops"]) != count*writes//100 or int(r["hot_ops"]) != count*hot//100):
            raise ValueError(f"Wrong realized write or hot-key percentage {k}")
        if kind != "erase" and int(r["hits"]) != count:
            raise ValueError(f"Unexpected failed operation {k}")
    if seen != cases:
        raise ValueError(f"Incomplete design in {path}")


def validate_stress(path, cores, rep):
    rows = read_csv(path)
    if len(rows) != 2*cores or {(int(r["threads"]), int(r["locks"])) for r in rows} != {
            (t, s) for t in range(1, cores+1) for s in (1, 64)}:
        raise ValueError("Incomplete stress matrix")
    for r in rows:
        t = int(r["threads"])
        if (int(r["rep"]) != rep or r["status"] != "PASS" or int(r["random_ops"]) != 3000*t
                or int(r["final_keys"]) != 256*t or any(int(r[f]) != 512 for f in ("shared_keys", "insert_winners", "erase_winners"))):
            raise ValueError(f"Invalid stress result {r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=25)
    args = parser.parse_args()
    if args.reps < 1:
        parser.error("Repetitions must be positive")
    exe, command = build(PROJECT)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    run = PROJECT / "output" / ("fine-" + stamp)
    for folder in ("raw", "stress", "clock"):
        (run / folder).mkdir(parents=True)
    meta = host(exe, command, args.reps)
    cores = len(meta["topology"].splitlines()) - 1
    cases = set(design(cores))
    meta.update(correctness=test(exe), thread_sanitizer=race_check(PROJECT, exe, command),
                cases_per_rep=len(cases), latency_stride=8, operation_batch=200_000,
                protocol="Seeded process repetitions. Size blocks and cases within each block shuffled. "
                         "The same streams are reused for matching core and lock designs. Groups share preloaded "
                         "membership. Structural changes are verified and the original chains and capacities restored. "
                         "All fine table cases use bucket modulo the runtime lock count. Worker cycles and elapsed time "
                         "include sampled timing, and per-operation percentiles retain the bracket overhead.")
    (run / "metadata.json").write_text(json.dumps(meta, indent=2))
    with (run / "design.tsv").open("w", newline="") as fp:
        writer = csv.writer(fp, delimiter="\t")
        writer.writerow(FIELDS)
        writer.writerows(sorted(cases))
    snapshot(PROJECT, run)
    print(f"{run.name}: {len(cases):,} timing cases and {2*cores} stress cases per repetition", flush=True)
    for rep in range(1, args.reps+1):
        name = f"rep-{rep:02d}.csv"
        partial = run / "raw" / (name + ".partial")
        stress = run / "stress" / name
        calibration = run / "clock" / name
        with partial.open("w", newline="") as out:
            subprocess.run([exe, "fine-sweep", run/"design.tsv", str(rep), stress, calibration], stdout=out, check=True)
        check_numbers(partial, cases, rep)
        validate_stress(stress, cores, rep)
        timer = read_csv(calibration)
        if len(timer) != 1 or int(timer[0]["rep"]) != rep or float(timer[0]["ticks_per_ns"]) <= 0:
            raise ValueError("Invalid cycle clock calibration")
        partial.replace(run/"raw"/name)
        print(f"{utc()} validated repetition {rep}/{args.reps}", flush=True)
    meta["end_utc"] = utc()
    (run/"metadata.json").write_text(json.dumps(meta, indent=2))
    evidence = [run/"design.tsv", run/"metadata.json", run/"source.zip", *run.glob("*/*.csv")]
    (run/"manifest.json").write_text(json.dumps({f.relative_to(run).as_posix():digest(f) for f in sorted(evidence)}, indent=2))
    atomic_text(PROJECT/"output"/"FINE_LATEST", run.name+"\n")


if __name__ == "__main__":
    main()
