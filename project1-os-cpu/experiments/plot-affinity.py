"""Validate the Windows affinity campaign and plot paired comparisons."""
import csv
import sys
from collections import defaultdict
from itertools import permutations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_pairs(run):
    pairs = defaultdict(dict)
    with (run / "raw/trials.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    baseline = any(r["placement"] == "default" for r in rows)
    orders = list(permutations(("stay", "move", "default")))
    for row in rows:
        key = row["experiment"]
        pages, size, active, loads, rep, lap, order = (
            int(row[k]) for k in ("pages", "mapped_bytes", "active_bytes", "loads", "rep", "pass", "order"))
        assert size == pages * 4096 and active == loads * 64
        assert (key == "cache" and size == active) or (key == "pages" and loads == 2048)
        placement = row["placement"]
        source, target = int(row["source"]), int(row["target"])
        if placement == "default":
            assert target == -1 and int(row["initial_affinity_mask"]) == (1 << 20)-1
            assert all(0 <= int(row[k]) < 20 for k in ("source","warm_start","cpu_before","cpu_after"))
        else:
            assert placement in ("move", "stay")
            assert source == (2 if rep % 2 == 0 else 0)
            assert target == (2-source if placement == "move" else source)
            assert int(row["cpu_before"]) == int(row["cpu_after"]) == target
        assert int(row["seed"]) == 910002 + rep
        assert lap in (1, 2) and 1 <= rep <= 24
        if baseline:
            assert 1 <= order <= 3 and placement == orders[((rep-1)//2)%6][order-1]
        else:
            assert order in (1, 2)
            assert int(placement == "move") == (order-1 + (rep-1)//2 + (rep-1)%2) % 2
        latency = float(row["ns_per_load"])
        assert np.isclose(latency, float(row["elapsed_ns"]) / loads) and latency > 0
        pair = pairs[key, pages, lap, rep]
        assert placement not in pair
        pair[placement] = latency
    assert len(pairs) == 23 * 2 * 24
    assert all(len(p) == (3 if baseline else 2) for p in pairs.values())
    return pairs, baseline


def summarize(run):
    groups = defaultdict(list)
    pairs, baseline = read_pairs(run)
    metrics = ["stay","move","penalty"]
    if baseline:
        metrics.extend(["default", "default_minus_stay"])
    with (run / "processed/paired-differences.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["experiment","pages","pass","rep"] +
                        [m+"_ns_per_load" for m in ["stay","move","move_minus_stay",*metrics[3:]]])
        for (experiment, pages, lap, rep), pair in sorted(pairs.items()):
            stay, move = pair["stay"], pair["move"]
            values = (stay, move, move-stay)
            if baseline:
                values += (pair["default"], pair["default"]-stay)
            groups[experiment, pages, lap].append(values)
            writer.writerow([experiment, pages, lap, rep, *values])
    summary = {}
    with (run / "processed/summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["experiment","pages","pass","pairs"] +
                        [m+"_"+q for m in metrics for q in ("q25","median","q75")])
        for key, values in sorted(groups.items()):
            assert len(values) == 24
            stats = np.percentile(values,[25,50,75],axis=0).T
            summary[key] = stats
            writer.writerow([*key, len(values), *stats.flat])
    return summary


def plot(run, experiment, summary):
    cache = experiment == "cache"
    pages = sorted({p for e,p,_ in summary if e == experiment})
    x = np.array(pages) * (4 if cache else 1)
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.8), sharex=True)
    fig.subplots_adjust(left=.13, right=.975, top=.97, bottom=.215, hspace=.20)
    colors = ["#2169aa","#cb720b"]
    baseline = len(summary[experiment,pages[0],1]) == 5
    for panel, ax in enumerate(axes):
        ax.set_xscale("log",base=2)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",color="#e5eaf0",linewidth=.8)
        if panel == 0:
            series = [(1,0,"Stayed on warm-up core"),(1,1,"Switched cores after warm-up")]
            if baseline:
                series.append((1,3,"Windows scheduled (unpinned)"))
        else:
            ax.axhline(0,color="#56606a",lw=1)
            series = [(1,2,"First pass"),(2,2,"Second pass")]
            if baseline:
                series = [(1,2,"Forced switch, pass 1"),(2,2,"Forced switch, pass 2"),
                          (1,4,"Unpinned, pass 1"),(2,4,"Unpinned, pass 2")]
        for n,(lap,metric,label) in enumerate(series):
            low,med,high = np.array([summary[experiment,p,lap][metric] for p in pages]).T
            color = ("#297751" if metric in (3,4) else "#cb720b" if baseline and metric == 2 else colors[n])
            ax.fill_between(x,low,high,color=color,alpha=.10 if baseline else .15,linewidth=0)
            ax.plot(x,med,marker=("o","s","^","D")[n],ms=4,color=color,label=label,
                    linestyle="--" if baseline and lap == 2 else "-")
        ax.set_ylabel("First-pass dependent-load latency (ns)" if panel == 0 else
                      "Difference from staying pinned (ns/load)" if baseline else "Migration penalty (ns/load)")
        if cache:
            for boundary,label in ((48,"L1D"),(1280,"L2"),(24576,"L3")):
                ax.axvline(boundary,color="#74828d",ls=":",lw=.9,zorder=0)
                if panel == 0:
                    ax.text(boundary,.99,label,ha="center",va="top",transform=ax.get_xaxis_transform(),
                            fontsize=8,color="#53616c",bbox=dict(facecolor="white",edgecolor="none",pad=1))
        if baseline and cache and panel == 1:
            ax.legend(loc="lower left",frameon=False,fontsize=9)
        else:
            ax.legend(loc="upper left",bbox_to_anchor=(0,.89 if cache else 1),frameon=False,fontsize=9)
    ticks = [16,64,256,1024,4096,16384,65536] if cache else pages
    labels = ["16 KiB","64 KiB","256 KiB","1 MiB","4 MiB","16 MiB","64 MiB"] if cache else list(map(str,pages))
    axes[-1].set_xticks(ticks, labels)
    axes[-1].set_xlabel("Working-set size" if cache else "Distinct pages touched")
    caption = ("Fig. 1a. Effect of CPU affinity on dependent-load latency across working-set sizes." if cache else
               "Fig. 1b. Effect of page count on dependent-load latency at a fixed 128 KiB active footprint.")
    detail = ("Differences are paired against staying pinned. Windows could use all 20 CPUs in the unpinned trials."
              if baseline else "Migration penalty is the paired increase after switching cores.")
    fig.text(.09,.073,caption+"\n"+detail
             +"\nPinned trials alternated between CPUs 0 and 2. Bands show interquartile ranges over 24 repetitions.",
             va="center",family="serif",style="italic",fontsize=9,linespacing=1.4)
    fig.savefig(run / f"figures/{experiment}.png",dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    run = Path(sys.argv[1])
    data = summarize(run)
    for experiment in ("cache","pages"):
        plot(run,experiment,data)
    from PIL import Image
    figures = run / "figures"
    with Image.open(figures / "cache.png") as left, Image.open(figures / "pages.png") as right:
        combined = Image.new("RGB", (left.width + right.width, max(left.height, right.height)), "white")
        combined.paste(left, (0, 0))
        combined.paste(right, (left.width, 0))
        combined.save(figures / "affinity-side-by-side.png")
