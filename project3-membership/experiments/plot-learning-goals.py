"""Render the four A3 learning goals from one hash-verified benchmark run."""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullLocator

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT.parent / "shared"))
from analysis import one, process_run, select


INK, MUTED, GRID = "#172e44", "#475e6c", "#d8e0e3"
TEAL = "#086b64"
FILTERS = {
    "bloom": ("Blocked Bloom", "#24598a", "o"),
    "xor": ("XOR", "#00806e", "s"),
    "cuckoo": ("Cuckoo", "#ae4b20", "^"),
}
W, H = 16, 18.82
MARGIN = .57


def label(fig, x, y, message, size=12, *, color=INK, weight="normal", ha="left"):
    return fig.text(x / W, 1 - y / H, message, va="top", ha=ha, fontsize=size,
                    color=color, fontweight=weight, linespacing=1.36)


def rule(fig, x1, x2, y, color=GRID):
    fig.add_artist(Line2D([x1 / W, x2 / W], [1 - y / H] * 2,
                          transform=fig.transFigure, lw=1, color=color))


def section(fig, top, number, title, detail):
    rule(fig, MARGIN, W - MARGIN, top)
    label(fig, MARGIN, top + .24, f"GOAL {number}", 12, color=TEAL, weight="bold")
    label(fig, 1.58, top + .12, title, 22, weight="bold")
    label(fig, MARGIN, top + .59, detail, 12.6, color=MUTED)


def panel(fig, column, columns, top, chart_height, title, xlabel, ylabel):
    gap = .50
    width = (W - 2 * MARGIN - (columns - 1) * gap) / columns
    left = MARGIN + column * (width + gap)
    label(fig, left, top, title, 14, weight="bold")
    ax = fig.add_axes([(left + .65) / W, 1 - (top + .45 + chart_height) / H,
                       (width - .87) / W, chart_height / H])
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.tick_params(axis="both", length=3, pad=4, labelsize=10)
    ax.grid(axis="y", color=GRID, linewidth=.7)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
    return ax


def curve(ax, rows, x, y, color, marker, *, scale=1, line="-", name=None):
    rows = sorted(rows, key=lambda r: r[x])
    xs = [r[x] for r in rows]
    values = np.array([[r[y + suffix] * scale for r in rows]
                       for suffix in ("_q25", "", "_q75")])
    ax.fill_between(xs, values[0], values[2], color=color, alpha=.14, lw=0)
    many = len(rows) > 10
    ax.plot(xs, values[1], color=color, marker=marker, lw=1.55 if many else 2,
            markersize=2.9 if many else 5.5, markeredgewidth=.25 if many else .8,
            markeredgecolor="white", ls=line, label=name)


def by_filter(ax, rows, x, y):
    for kind, (_, color, marker) in FILTERS.items():
        curve(ax, select(rows, filter=kind), x, y, color, marker)


def set_size_ticks(ax, rows):
    ax.set_xscale("log")
    counts = {r["requested"] for r in rows}
    ticks = [n for n in (16_000, 100_000, 1_000_000, 5_000_000, 16_000_000) if n in counts]
    if len(ticks) > 4:
        ticks.remove(5_000_000)
    ax.set_xticks(ticks, [f"{n // 1000}K" if n < 1_000_000 else f"{n // 1_000_000}M" for n in ticks])
    ax.xaxis.set_minor_locator(NullLocator())


def percent_axis(ax, axis, values):
    target = ax.xaxis if axis == "x" else ax.yaxis
    target.set_ticks(values)
    target.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    target.set_minor_locator(NullLocator())


def load_axis(ax, rows):
    loads = [r["requested_load"] for r in rows]
    ticks = [v for v in (.5, .6, .7, .8, .9, 1.) if min(loads) <= v <= max(loads)]
    if max(loads) < 1:
        ticks[-1] = max(loads)
    ax.set_xticks(ticks, [f"{v * 100:g}" for v in ticks])


def accuracy(fig, lookup, meta):
    rows = select(lookup, requested=1_000_000, negative_pct=90)
    bloom = select(rows, filter="bloom")
    widths = sorted(r["width"] for r in select(rows, filter="xor"))
    probes = meta.get("negative_probes", 1_000_000)
    section(fig, 1.31, 1, "Space per key and false positives",
            f"At 1M keys, each filter setting faced {probes/1e6:g}M known-absent queries per run. Space counts resident table bytes per admitted key.")
    a = panel(fig, 0, 3, 2.25, 1.64, "Space–accuracy tradeoff",
              "Resident bits per key", "False-positive rate (%)")
    b = panel(fig, 1, 3, 2.25, 1.64, "Blocked Bloom calibration",
              "Target false-positive rate (%)", "Measured rate (%)")
    c = panel(fig, 2, 3, 2.25, 1.64, "Fingerprint precision",
              "Bits per fingerprint", "False-positive rate (%)")
    for kind, (_, color, marker) in FILTERS.items():
        group = select(rows, filter=kind)
        curve(a, group, "bpe", "fpr", color, marker, scale=100)
        if kind != "bloom":
            curve(c, group, "width", "fpr", color, marker, scale=100)
    targets = [{**r, "target_pct": 100*r["target_fpr"]} for r in bloom]
    lo, hi = min(r["target_pct"] for r in targets), max(r["target_pct"] for r in targets)
    b.plot([lo, hi], [lo, hi], color=MUTED, ls="--", lw=1.1, label="Measured = target")
    curve(b, targets, "target_pct", "fpr", *FILTERS["bloom"][1:], scale=100)
    b.set_xscale("log")
    b.legend(loc="upper left", frameon=False, fontsize=9.1, handlelength=1.4)
    for ax in (a, b, c):
        ax.set_yscale("log")
        low, high = ax.get_ylim()
        percent_axis(ax, "y", [v for v in (.0001,.001,.01,.1,1,10,100) if low <= v <= high])
        ax.set_ylim(low, high)
    percent_axis(b, "x", [v for v in (.01,.1,1,10) if lo <= v <= hi])
    c.set_xticks([w for w in widths if w % 2 == 0])
    ref = one(bloom, target_fpr=.01)
    label(fig, MARGIN, 4.94, f"Bloom spans {len(bloom)} targets. The 1% target yielded {100*ref['fpr']:.2f}% measured false positives. "
          f"XOR and Cuckoo each span {len(widths)} widths, from {widths[0]} to {widths[-1]} bits.", 11.5, color=MUTED)


def throughput(fig, mix, sizes, summary, meta):
    batch = meta.get("lookup_batch", 250_000)
    loads = select(summary, study="insert_window")
    section(fig, 5.16, 2, "Lookup, insertion and deletion throughput",
            f"Each lookup batch contains {batch:,} queries. The query-mix sweep uses 1M keys, a 1% Bloom target, and 12-bit XOR and Cuckoo fingerprints.")
    top, height = 6.13, 1.59
    a = panel(fig, 0, 3, top, height, "Lookup rate by query mix",
              "Absent queries in batch (%)", "Million lookups / s")
    by_filter(a, mix, "negative_pct", "mops")
    b = panel(fig, 1, 3, top, height, "Initial build throughput",
              "Requested keys", "Million admitted keys / s")
    by_filter(b, sizes, "requested", "build_mkeys_s")
    set_size_ticks(b, sizes)
    c = panel(fig, 2, 3, top, height, "Cuckoo updates by target load",
              "Requested occupancy (%)", "Million attempts / s")
    for study, name, style, marker in [("insert_window", "Insert", "-", "^"),
                                       ("delete_window", "Delete", "--", "D")]:
        curve(c, select(summary, study=study), "requested_load", "mops",
              FILTERS["cuckoo"][1], marker, line=style, name=name)
    load_axis(c, loads)
    c.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="none",
             framealpha=.94, fontsize=9.5, ncol=2, handlelength=1.4)
    for ax in (a,b,c):
        ax.set_ylim(bottom=0)
    hi = max(loads, key=lambda r:r["requested_load"])
    delete = one(summary, study="delete_window", requested_load=hi["requested_load"])
    label(fig, MARGIN, 8.82, "Bloom accepts inserts. XOR rebuilds its static set. Cuckoo supports inserts and deletes of known members. Build throughput includes table allocation.", 11.5, color=MUTED)
    label(fig, MARGIN, 9.07, f"At each of {len(loads)} loads, Cuckoo timed the last 5% of insert attempts and deleted 5% of known members. "
          f"At the highest target it sustained {hi['mops']:.2f}M insert attempts/s and {delete['mops']:.1f}M deletes/s.", 11.1, color=MUTED)


def tails(fig, mix, sizes, meta):
    batch = meta.get("lookup_batch", 250_000)
    stride = meta.get("tail_stride",17)
    samples = (batch+stride-1)//stride
    section(fig, 9.47, 3, "Tail latency on negative-heavy workloads",
            f"Each run times {samples:,} individual queries per case in a separate pass. p95 and p99 include the timer overhead. Shading shows variation between runs.")
    series = [
        ("p95 by query mix", mix, "negative_pct", "p95_ns"),
        ("p99 by query mix", mix, "negative_pct", "p99_ns"),
        ("p95 by set size", sizes, "requested", "p95_ns"),
        ("p99 by set size", sizes, "requested", "p99_ns"),
    ]
    panels = []
    for col,(title, rows, x, y) in enumerate(series):
        ax = panel(fig, col, 4, 10.44, 1.65, title,
                   "Requested keys" if x=="requested" else "Absent queries (%)", "Lookup time (ns)")
        by_filter(ax, rows, x, y)
        if x == "requested":
            set_size_ticks(ax, sizes)
        ax.set_ylim(bottom=0)
        panels.append(ax)
    for left,right in [(panels[0],panels[1]), (panels[2],panels[3])]:
        top = max(left.get_ylim()[1],right.get_ylim()[1])
        left.set_ylim(0,top)
        right.set_ylim(0,top)
    r = one(mix, filter="xor", negative_pct=90)
    label(fig, MARGIN, 13.16, f"At 1M keys and 90% absent queries, XOR's median p99 was {r['p99_ns']:.0f} ns. "
          f"The middle half of run-level p99 values spanned {r['p99_ns_q25']:g}–{r['p99_ns_q75']:g} ns.", 11.5, color=MUTED)
    label(fig, MARGIN, 13.41, "The mix panels hold set size at 1M keys. The size panels hold the absent share at 90%. Each p95/p99 pair uses the same vertical scale.", 11.5, color=MUTED)


def tradeoffs(fig, sizes, summary, meta):
    section(fig, 13.83, 4, "Static builds, cache locality and eviction pressure",
            "XOR probes three positions in a static table. Blocked Bloom probes one block. Cuckoo checks up to two buckets and can relocate fingerprints during insertion.")
    top, height = 14.83, 1.70
    a = panel(fig, 0, 4, top, height, "Initial build time", "Requested keys", "Build time (ms, log scale)")
    by_filter(a, sizes, "requested", "build_ms")
    set_size_ticks(a, sizes)
    a.set_yscale("log")
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    b = panel(fig, 1, 4, top, height, "Lookup at 90% absent", "Requested keys", "Million lookups / s")
    by_filter(b, sizes, "requested", "mops")
    set_size_ticks(b, sizes)
    b.set_ylim(bottom=0)
    loads = select(summary, study="insert_window")
    c = panel(fig, 2, 4, top, height, "Cuckoo relocations", "Requested occupancy (%)", "Evictions / insert attempt")
    curve(c, loads, "requested_load", "evictions_op", *FILTERS["cuckoo"][1:])
    load_axis(c, loads)
    d = panel(fig, 3, 4, top, height, "Near-capacity failures", "Requested occupancy (%)", "Failed insert attempts (%)")
    zoom = [r for r in loads if r["requested_load"] >= .90]
    curve(d, zoom, "requested_load", "fail_rate", *FILTERS["cuckoo"][1:], scale=100)
    low = int(round(100*min(r["requested_load"] for r in zoom)))
    high = int(round(100*max(r["requested_load"] for r in zoom)))
    ticks = list(range(low, high+1, 2))
    d.set_xticks([v/100 for v in ticks],[str(v) for v in ticks])
    for ax in (c,d):
        ax.set_ylim(bottom=-.025*ax.get_ylim()[1])
    small = min(select(sizes, filter="xor"),key=lambda r:r["requested"])
    big = max(select(sizes, filter="xor"),key=lambda r:r["requested"])
    hi = max(loads,key=lambda r:r["requested_load"])
    window = meta.get("update_attempts",200_000)//20
    ordered = sorted(zoom, key=lambda r:r["requested_load"])
    crossed = next((r for r in ordered if r["fail_rate"] >= .01), None)
    if crossed:
        d.axvline(crossed["requested_load"], ls=":", lw=1.1, color=MUTED)
        d.text(.03, .95, f"First median ≥1% failed\nat {100*crossed['requested_load']:.1f}% target",
               transform=d.transAxes, va="top", fontsize=9.2, color=MUTED)
    caches = meta.get("caches", [])
    l3 = max((c["bytes"] for c in caches if c["level"] == 3 and c["type"] == "unified"),
             default=0) if isinstance(caches, list) else 0
    cache_note = f"Shared L3 is {l3/2**20:g} MiB. " if l3 else ""
    label(fig, MARGIN, 17.66, f"The XOR table grew from {small['bpe']*small['requested']/8/2**20:.2f} to {big['bpe']*big['requested']/8/2**20:.1f} MiB. "
          f"Its lookup rate went from {small['mops']:.0f}M to {big['mops']:.0f}M/s. {cache_note}Cache misses were unmeasured.", 11.5, color=MUTED)
    label(fig, MARGIN, 17.92, f"Cuckoo reached {100*hi['load']:.2f}% occupancy at the {100*hi['requested_load']:g}% target. "
          f"In the final {window:,} attempts it averaged {hi['evictions_op']:.1f} evictions per attempt and rejected {100*hi['fail_rate']:.2f}% of inserts.", 11.5, color=MUTED)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, help="Complete A3 run (defaults to the latest fine sweep if present)")
    args = parser.parse_args()
    output = PROJECT / "output"
    pointer = output / "FINE_LATEST" if (output / "FINE_LATEST").exists() else output / "LATEST"
    run = args.run_dir or output / pointer.read_text().strip()
    meta, derived, summary = process_run(PROJECT, run)
    lookup = select(summary, study="lookup")
    standard = [r for r in lookup if r["target_fpr"] == .01 or r["width"] == 12]
    mix = select(standard, requested=1_000_000)
    sizes = select(standard, negative_pct=90)
    cases = meta.get("cases_per_rep",55)
    if meta["correctness"] != "PASS" or len(summary) != cases or len(derived) != cases * meta["repetitions"]:
        raise ValueError("Expected a complete A3 run with passing correctness checks")

    plt.rcParams.update({"axes.labelsize": 11, "axes.labelpad": 5,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(W, H), facecolor="white")
    label(fig, MARGIN, .17, "A3    /    ADVANCED COMPUTER SYSTEMS", 11, color=TEAL, weight="bold")
    label(fig, MARGIN, .40, "Approximate membership filters", 31, weight="bold")
    cpu_info = meta["cpu"]
    if cpu_info.startswith("{"):
        cpu = json.loads(cpu_info)["Name"].split("Core(TM) ")[-1]
    else:
        cpu = next((line.partition(":")[2].strip() for line in cpu_info.splitlines()
                    if line.startswith("Model name:")), meta["machine"])
    label(fig, MARGIN, 1.01, f"{cpu}   ·   One pinned thread   ·   {meta['repetitions']} runs per case   ·   {len(summary)} cases   ·   {meta['start_utc'][:10]}", 12, color=MUTED)
    handles = [Line2D([], [], color=color, marker=marker, lw=2.2, ms=6, label=name)
               for name, color, marker in FILTERS.values()]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.969, 1 - .51/H),
               frameon=False, ncol=3, fontsize=12, handlelength=1.6, columnspacing=1.2)
    label(fig, W-MARGIN, 1.01, "Points show medians. Shading spans the middle 50% of runs.", 12, color=MUTED, ha="right")
    accuracy(fig, lookup, meta)
    throughput(fig, mix, sizes, summary, meta)
    tails(fig, mix, sizes, meta)
    tradeoffs(fig, sizes, summary, meta)
    rule(fig, MARGIN, W-MARGIN, 18.38)
    label(fig, MARGIN, 18.53, f"Run {run.name}   ·   {len(derived):,} case measurements   ·   "
          f"{len({r['negative_pct'] for r in mix})} query mixes   ·   {len({r['requested'] for r in sizes})} set sizes   ·   All admitted keys passed membership checks.", 10.8, color=MUTED)
    path = run / "a3-learning-goals.png"
    fig.savefig(path, dpi=400, facecolor="white")
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    main()
