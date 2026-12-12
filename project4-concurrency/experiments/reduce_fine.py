"""Validate a completed A4 campaign and reduce per-run measurements to quartiles."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

FIELDS = ["kind", "keys", "threads", "locks", "write_pct", "hot_pct", "stride"]
LATENCIES = ["p50_ns", "p90_ns", "p95_ns", "p99_ns", "p999_ns"]


def read_rows(path, delimiter=","):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def case_key(row):
    return (row["kind"], *(int(row[f]) for f in FIELDS[1:]))


def write_rows(path, rows):
    fields = dict.fromkeys(f for r in rows for f in r)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def process(run):
    manifest = json.loads((run/"manifest.json").read_text())
    for name, expected in manifest.items():
        if hashlib.sha256((run/name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Evidence hash mismatch: {name}")
    meta = json.loads((run/"metadata.json").read_text())
    reps = meta["repetitions"]
    planned = {case_key(r) for r in read_rows(run/"design.tsv", "\t")}
    core_count = max(k[2] for k in planned)
    groups = defaultdict(list)
    all_rows, stress, calibration = [], [], []
    total_ops, latency_samples = 0, 0
    for rep in range(1, reps+1):
        filename = f"rep-{rep:02d}.csv"
        raw = read_rows(run/"raw"/filename)
        if {case_key(r) for r in raw} != planned or len(raw) != len(planned):
            raise ValueError(f"Design mismatch in {filename}")
        rates = {case_key(r):int(r["operations"])/float(r["seconds"])/1e6 for r in raw}
        for r in raw:
            k = case_key(r)
            kind, n, t, locks, writes, hot, stride = k
            ops, samples = int(r["operations"]), int(r["samples"])
            total_ops += ops
            latency_samples += samples
            rate = rates[k]
            speed = rate/rates[(kind,n,1,locks,writes,hot,stride)]
            values = {"mops":rate, "speedup":speed}
            if kind == "spacing":
                values["vs_packed"] = rate/rates[(kind,0,t,0,0,0,8)]
            else:
                values["cycles_op"] = int(r["cycles"])/ops
                values["vs_global"] = rate/rates[(kind,n,t,1,writes,hot,0)]
                values.update({m:float(r[m]) for m in LATENCIES})
                if t > 1:
                    values["effective_fraction"] = (1/speed-1/t)/(1-1/t)
            groups[k].append(values)
            all_rows.append({**dict(zip(FIELDS,k)), "rep":rep, "operations":ops, "latency_samples":samples, **values})
        stress_rows = read_rows(run/"stress"/filename)
        if len(stress_rows)!=2*core_count or any(r["status"]!="PASS" for r in stress_rows):
            raise ValueError(f"Incomplete correctness evidence in {filename}")
        stress.extend(stress_rows)
        calibration.extend(read_rows(run/"clock"/filename))
    summary = []
    for k, series in sorted(groups.items()):
        fields = list(series[0])
        values = np.array([[r[f] for f in fields] for r in series])
        if values.shape[0] != reps or not np.isfinite(values).all():
            raise ValueError(f"Incomplete or non-finite observations: {k}")
        lo, mid, hi = np.percentile(values, [25, 50, 75], axis=0)
        row = dict(zip(FIELDS,k))
        row["repetitions"] = reps
        for f, q1, q2, q3 in zip(fields,lo,mid,hi):
            row.update({f:q2,f+"_q25":q1,f+"_q75":q3})
        summary.append(row)
    processed = run/"processed"
    processed.mkdir(exist_ok=True)
    write_rows(processed/"per-repetition.csv", all_rows)
    write_rows(processed/"summary.csv", summary)
    counts = dict(cases=len(planned), repetitions=reps, timing_rows=len(all_rows),
                  timed_operations=total_ops, operation_latency_samples=latency_samples,
                  stress_trials=len(stress), random_stress_operations=sum(int(r["random_ops"]) for r in stress))
    (run/"coverage.json").write_text(json.dumps(counts, indent=2))
    return meta, counts, summary, stress, calibration
