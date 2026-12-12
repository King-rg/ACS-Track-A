"""Draw the A4 learning goals from a complete native benchmark campaign."""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, NullLocator

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT.parent / "shared"))
from analysis import one, process_run, select


WIDTH, HEIGHT, MARGIN = 15.6, 20.5, .62
INK, TEXT, TEAL, RULE = "#183247", "#425b6b", "#00695f", "#d3dee2"
LOCKS = {
    "coarse": ("Global mutex", "#a74c28", "s", "--"),
    "striped": ("64 lock stripes", "#00786d", "o", "-"),
}
COUNTERS = {
    "packed": ("Packed", "#6b577e", "s", "--"),
    "padded": ("Padded", "#245a91", "o", "-"),
}
SIZES = [10_000, 100_000, 1_000_000]
SIZE_LABELS = ["10k", "100k", "1M"]
WORKLOADS = [("lookup", "Lookup only"), ("insert", "Insert only"),
             ("erase", "80% erase / 20% lookup"), ("mixed", "70% lookup / 30% update")]


def label(fig, x, y, text, size=12, color=INK, weight="normal", align="left"):
    return fig.text(x / WIDTH, 1 - y / HEIGHT, text, ha=align, va="top",
                    color=color, fontsize=size, weight=weight, linespacing=1.36)


def rule(fig, y, left=MARGIN, right=WIDTH-MARGIN):
    fig.add_artist(Line2D([left / WIDTH, right / WIDTH], [1 - y / HEIGHT] * 2,
                          lw=.9, color=RULE, transform=fig.transFigure))


def heading(fig, top, number, title):
    rule(fig, top)
    label(fig, MARGIN, top + .25, f"GOAL {number}", 10.8, TEAL, "bold")
    label(fig, 1.65, top + .13, title, 21, weight="bold")


def key(fig, styles, x, y, step=1.72):
    for i, (name, color, marker, pattern) in enumerate(styles.values()):
        left = x + i * step
        fig.add_artist(Line2D([(left + d) / WIDTH for d in (0, .17, .34)],
                              [1 - (y + .095) / HEIGHT] * 3, color=color, ls=pattern,
                              lw=1.9, marker=marker, markevery=[1], ms=5,
                              markeredgecolor="white", markeredgewidth=.45,
                              transform=fig.transFigure))
        label(fig, left + .42, y, name, 11.7)


def axes(fig, left, top, width, height):
    ax = fig.add_axes((left / WIDTH, 1 - (top + height) / HEIGHT,
                       width / WIDTH, height / HEIGHT))
    ax.grid(axis="y", color=RULE, lw=.65)
    ax.tick_params(axis="both", length=2.8, pad=4, labelsize=9.8)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
    return ax


def curves(ax, rows, x, metric, styles=LOCKS, unit=1.0):
    for strategy, (_, color, marker, pattern) in styles.items():
        group = sorted(select(rows, strategy=strategy), key=lambda r: r[x])
        if not group:
            raise ValueError(f"Missing {strategy} for {metric}")
        xs = [r[x] for r in group]
        ax.fill_between(xs, [r[metric + "_q25"] * unit for r in group],
                        [r[metric + "_q75"] * unit for r in group],
                        color=color, lw=0, alpha=.14)
        ax.plot(xs, [r[metric] * unit for r in group], color=color,
                lw=1.8, ls=pattern, marker=marker, ms=4.9,
                markeredgecolor="white", markeredgewidth=.5)


def correctness(fig, meta, core_count):
    heading(fig, 1.54, "1", "Verify correctness under concurrent access")
    tests = min(8, core_count) * 4 * 20_000
    label(fig, MARGIN, 2.30, "Randomized operations", 13.4, weight="bold")
    label(fig, MARGIN, 2.63, f"Both designs passed {tests:,} operations each\nagainst reference maps, including final-state checks.", 11.7, TEXT)
    label(fig, 5.64, 2.30, "Competing for the same keys", 13.4, weight="bold")
    label(fig, 5.64, 2.63, "Across four seeds, each of 2,048 keys had one\nsuccessful insert and one successful erase per seed.", 11.7, TEXT)
    label(fig, 10.82, 2.30, "Race detection", 13.4, weight="bold")
    sanitizer = meta["thread_sanitizer"]["status"]
    note = ("ThreadSanitizer passed the stress suite." if sanitizer == "passed" else
            "ThreadSanitizer could not link on this host.\nThe stress tests passed for both designs.")
    label(fig, 10.82, 2.63, note, 11.7, TEXT)
    label(fig, MARGIN, 3.13, "Each operation holds one mutex. A lookup copies its value while the bucket is locked, so a concurrent erase cannot invalidate the returned value.", 10.7, TEXT)


def scaling(fig, data, threads):
    heading(fig, 3.37, "2", "Compare locking strategies across workloads and table sizes")
    key(fig, LOCKS, 10.91, 4.05)
    label(fig, MARGIN, 4.05, "Throughput in millions of operations per second. All 12 panels share one scale.", 12.3, TEXT)
    matrix = [r for r in data if r["workload"] in dict(WORKLOADS)]
    highest = 1.08 * max(r["mops_q75"] for r in matrix)
    columns = [1.81, 5.19, 8.57, 11.95]
    for col, (kind, title) in enumerate(WORKLOADS):
        label(fig, columns[col] + 1.36, 4.56, title, 12.4, weight="bold", align="center")
        for row, (size, size_label) in enumerate(zip(SIZES, SIZE_LABELS)):
            top = 4.99 + 1.39 * row
            ax = axes(fig, columns[col], top, 2.78, 1.05)
            curves(ax, select(matrix, keys=size, workload=kind), "threads", "mops")
            ax.set_ylim(0, highest)
            ax.set_yticks([tick for tick in ax.get_yticks() if 0 <= tick <= highest])
            ax.set_xticks(threads)
            ax.tick_params(labelbottom=row == 2, labelleft=col == 0)
            if col == 0:
                label(fig, MARGIN, top + .32, size_label, 15, weight="bold")
                label(fig, MARGIN, top + .63, "keys", 10.6, TEXT)
    label(fig, WIDTH / 2, 9.19, "Pinned physical cores", 11.7, TEXT, align="center")

    end = max(threads)
    detail = select(data, study="table", threads=end, workload="mixed")
    label(fig, MARGIN, 9.77, f"Table size and the cost of a mixed operation at {end} cores", 16.3, weight="bold")
    stripe_rate = one(detail, keys=100_000, strategy="striped")["mops"]
    global_rate = one(detail, keys=100_000, strategy="coarse")["mops"]
    label(fig, WIDTH - MARGIN, 9.81,
          f"100k keys   ·   striping delivers {stripe_rate/global_rate:.1f}× the throughput",
          12.0, TEAL, "bold", align="right")
    label(fig, MARGIN, 10.15, "Each run uses 180,000 operations. Latency samples include lock acquisition and table access. Every 64th operation is timed.", 11.8, TEXT)
    cost_plots = [("mops", "Throughput (Mops/s)", 1), ("p95_ns", "p95 latency (µs)", .001),
                  ("p99_ns", "p99 latency (µs)", .001), ("cycles_op", "Worker cycles per operation", 1)]
    tail_rows = [r[m + "_q25"] for r in detail for m in ("p95_ns", "p99_ns")]
    tail_hi = max(r[m + "_q75"] for r in detail for m in ("p95_ns", "p99_ns"))
    log_latency = min(tail_rows) > 0
    for col, (metric, title, unit) in enumerate(cost_plots):
        left = .98 + col * 3.64
        label(fig, left + 1.43, 10.64, title, 12.1, weight="bold", align="center")
        ax = axes(fig, left + .10, 11.11, 2.93, 1.13)
        curves(ax, detail, "keys", metric, unit=unit)
        ax.set_xscale("log")
        ax.set_xticks(SIZES, SIZE_LABELS)
        ax.xaxis.set_minor_locator(NullLocator())
        if metric in ("p95_ns", "p99_ns") and log_latency:
            ax.set_yscale("log")
            ax.set_ylim(min(tail_rows) * unit * .75, tail_hi * unit * 1.3)
            ticks = [v for v in (.1, .3, 1, 3, 10, 30, 100, 300, 1000)
                     if ax.get_ylim()[0] < v < ax.get_ylim()[1]]
            ax.set_yticks(ticks, [f"{v:g}" for v in ticks])
            ax.yaxis.set_minor_locator(NullLocator())
        else:
            ax.set_ylim(bottom=0)
    size_note = "Preloaded keys" + ("   ·   Both latency axes use the same logarithmic scale." if log_latency else "")
    label(fig, WIDTH / 2, 12.61, size_note, 11.3, TEXT, align="center")


def contention(fig, data, threads):
    heading(fig, 13.12, "3", "Explain when lock striping stops helping")
    key(fig, LOCKS, 10.91, 13.82)
    label(fig, MARGIN, 13.82, "100k keys, 70% lookups and 30% updates. Only the key distribution changes.", 12, TEXT)
    base = select(data, study="table", keys=100_000)
    matched = [r for r in base if r["workload"] in ("mixed", "hot")]
    upper = max(1.1, max(r["speedup_q75"] for r in matched) * 1.08)
    for i, (workload, title) in enumerate((("mixed", "Uniformly distributed keys"), ("hot", "All operations target one key"))):
        left = 1.08 + 4.76 * i
        label(fig, left, 14.31, title, 13, weight="bold")
        ax = axes(fig, left + .16, 14.76, 3.89, 1.32)
        ax.axhline(1, color="#809198", lw=.8, ls=":")
        curves(ax, select(base, workload=workload), "threads", "speedup")
        ax.set_xticks(threads)
        ax.set_ylim(0, upper)
        ax.set_xlabel("Pinned physical cores", fontsize=11)
        if i == 0:
            ax.set_ylabel("Speedup (×)", fontsize=11)
    end = max(threads)
    uniform = one(base, strategy="striped", workload="mixed", threads=end)
    hot = one(base, strategy="striped", workload="hot", threads=end)
    label(fig, 10.70, 14.31, f"Striped table at {end} cores", 13, weight="bold")
    label(fig, 10.70, 14.76, f"{uniform['speedup']:.2f}× uniform   /   {hot['speedup']:.2f}× hot", 16, TEAL, "bold")
    explanation = ("One hot key maps to one lock. Amdahl’s law\nrequires multiple cores to estimate a serial fraction.")
    if end > 1:
        explanation = (f"Uniform speedup implies an effective serial\nfraction of {uniform['effective_fraction']:.2f} under Amdahl’s law. "
                       "Lock waits,\ndispatch and core differences all enter this\nestimate. One hot key maps to one lock.")
    label(fig, 10.70, 15.25, explanation, 11.6, TEXT)
    label(fig, MARGIN, 16.72, "Speedup uses the matching one-core result from the same run, strategy and workload. The dotted line marks one-core throughput.", 11.5, TEXT)


def sharing(fig, data, threads):
    heading(fig, 17.15, "4", "Isolate false sharing between independent counters")
    key(fig, COUNTERS, 11.25, 17.47, step=1.52)
    base = select(data, study="sharing")
    ax = axes(fig, 1.48, 18.04, 5.21, 1.39)
    curves(ax, base, "threads", "mops", COUNTERS)
    ax.set_xticks(threads)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Pinned physical cores", fontsize=11)
    ax.set_ylabel("Million increments / s", fontsize=11)
    end = max(threads)
    ratio = one(base, threads=end, strategy="padded")["mops"] / one(base, threads=end, strategy="packed")["mops"]
    label(fig, 7.57, 18.02, f"{ratio:.1f}× throughput with padding at {end} cores", 17, weight="bold")
    label(fig, 7.57, 18.49, "Each worker increments its own counter one million times. Padding gives\neach writer a separate 64-byte cache line.", 11.7, TEXT)
    for row, (strategy, stride) in enumerate((("packed", 8), ("padded", 64))):
        name, color, _, _ = COUNTERS[strategy]
        y = 19.00 + .40 * row
        label(fig, 7.57, y, name, 11.6, color, "bold")
        for line in range(2):
            for slot in range(8):
                offset = 8 * line + slot
                used = (offset < 2 if stride == 8 else slot == 0)
                x = 8.51 + line * .98 + slot * .108
                fig.add_artist(Rectangle((x / WIDTH, 1 - (y + .18) / HEIGHT),
                                          .106 / WIDTH, .17 / HEIGHT,
                                          transform=fig.transFigure, lw=.45, edgecolor="#a9b8c1",
                                          facecolor=color if used else "#f1f5f6"))
        label(fig, 10.58, y, f"Two example counters, {stride} bytes apart", 11.2, TEXT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    output = PROJECT / "output"
    run = args.run_dir or output / (output / "LATEST").read_text().strip()
    meta, repetitions, data = process_run(PROJECT, run)
    if meta["correctness"] != "PASS":
        raise ValueError("The concurrent stress checks must pass")
    threads = sorted({r["threads"] for r in data})
    fig = plt.figure(figsize=(WIDTH, HEIGHT), facecolor="white")
    label(fig, MARGIN, .31, "ADVANCED COMPUTER SYSTEMS     /     TRACK A4", 11.2, TEAL, "bold")
    label(fig, MARGIN, .61, "Concurrent hash tables and memory coherence", 29, weight="bold")
    machine = meta["machine"]
    if meta["cpu"].startswith("{"):
        machine = json.loads(meta["cpu"])["Name"].replace("(R)", "").replace("(TM)", "")
    label(fig, MARGIN, 1.19, f"{machine}   ·   {max(threads)} physical cores   ·   {len(data)} configurations   ·   "
          f"{meta['repetitions']} runs per case   ·   Points show medians and bands span the middle 50% of runs.", 11.6, TEXT)
    correctness(fig, meta, max(threads))
    scaling(fig, data, threads)
    contention(fig, data, threads)
    sharing(fig, data, threads)
    rule(fig, 20.04)
    label(fig, MARGIN, 20.18, f"Run {run.name}   ·   {len(repetitions):,} measurements   ·   "
          "Cycles are OS-charged worker cycles. Cache misses and coherence transfers were not measured.", 10.2, TEXT)
    target = run / "a4-learning-goals.png"
    fig.savefig(target, dpi=300, facecolor="white")
    plt.close(fig)
    print(target)


if __name__ == "__main__":
    main()
