"""Process synchronized Windows pointer-chase trials and draw class-report figures."""
import csv
from collections import defaultdict
from itertools import product
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

THREADS = (1, 2, 3, 4, 6, 8, 12)
SIZES = (16, 256, 512, 768, 1024, 2048, 8192)
POLICIES = ("spread", "packed", "unpinned")
LABELS = ("Spread across P-cores first", "Fill both P-core siblings first", "Windows scheduled")
COLORS = ("#2169aa", "#cb720b", "#297751")


def save(path, rows):
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def analyze(run):
    trials = defaultdict(list)
    workers = []
    with (run / "raw/workers.csv").open(encoding="utf-8-sig") as source:
        for values in csv.DictReader(source):
            r = {k: (v if k == "policy" else int(v)) for k, v in values.items()}
            key = (r["threads"], r["kib_per_thread"], r["policy"], r["rep"])
            trials[key].append(r)
            assert 0 < r["loads"] and r["loads"] % 2048 == 0
            assert r["release_tick"] <= r["begin_tick"] < r["end_tick"]
            assert r["observed_mask"] & ~r["eligible_mask"] == 0
            assert r["seed"] == 9137 + (r["rep"]-1)*101 + r["worker"]
            if r["policy"] == "unpinned":
                assert r["eligible_mask"] == (1<<20)-1 and r["target"] == -1
            else:
                assert r["eligible_mask"] == r["observed_mask"] == 1<<r["target"]
                assert r["target"] < 12
            seconds = (r["end_tick"]-r["begin_tick"]) / r["qpc_hz"]
            r["ns_per_load"] = seconds * 1e9 / r["loads"]
            r["charged_cycles_per_load"] = r["thread_cycles"] / r["loads"]
            workers.append(r)
    assert set(trials) == set(product(THREADS,SIZES,POLICIES,range(1,13)))
    save(run/"processed/workers.csv", workers)
    records = []
    params = defaultdict(list)
    for (n, size, policy, rep), rows in sorted(trials.items()):
        assert sorted(r["worker"] for r in rows) == list(range(n))
        assert len({r["release_tick"] for r in rows}) == len({r["slot"] for r in rows}) == 1
        if policy != "unpinned":
            assert len({r["target"] for r in rows}) == n
            assert len({r["target"]//2 for r in rows}) == (min(n,6) if policy=="spread" else (n+1)//2)
        release = rows[0]["release_tick"]
        frequency = rows[0]["qpc_hz"]
        last_end = max(r["end_tick"] for r in rows)
        latest_start = max(r["begin_tick"] for r in rows)
        first_end = min(r["end_tick"] for r in rows)
        duration = (last_end-release)/frequency
        total_loads = sum(r["loads"] for r in rows)
        latencies = [r["ns_per_load"] for r in rows]
        stats = dict(latency_ns=float(np.median(latencies)),
                     p90_worker_latency_ns=float(np.percentile(latencies,90)),
                     throughput_mloads_s=total_loads/duration/1e6,
                     charged_cycles_per_load=sum(r["thread_cycles"] for r in rows)/total_loads,
                     simultaneous_window_ms=max(0,first_end-latest_start)*1000/frequency,
                     last_start_delay_ms=(latest_start-release)*1000/frequency,
                     sampled_cpu_changes=sum(r["observed_changes"] for r in rows))
        params[n,size,policy].append(stats)
        records.append(dict(threads=n,kib_per_thread=size,policy=policy,rep=rep,**stats))
    save(run/"processed/trials.csv",records)
    summary = {}
    for (n,size,policy), group in params.items():
        row = dict(threads=n,kib_per_thread=size,policy=policy,repetitions=len(group))
        for metric in group[0]:
            for q,v in zip(("q25","median","q75"), np.percentile([r[metric] for r in group],[25,50,75])):
                row[f"{metric}_{q}"] = v
        summary[n,size,policy] = row
    for (n,size,policy), row in summary.items():
        row["throughput_speedup_over_one_thread"] = (row["throughput_mloads_s_median"] /
            summary[1,size,policy]["throughput_mloads_s_median"])
    save(run/"processed/summary.csv",list(summary.values()))
    return summary


def draw(ax, data, size, metric):
    for policy, label, color, marker in zip(POLICIES,LABELS,COLORS,("o","s","^")):
        group = [data[n,size,policy] for n in THREADS]
        lo, med, hi = ([r[f"{metric}_{q}"] for r in group] for q in ("q25","median","q75"))
        ax.fill_between(THREADS,lo,hi,color=color,alpha=.13,linewidth=0)
        ax.plot(THREADS,med,color=color,marker=marker,ms=4,lw=1.6,label=label)
    ax.set_xticks(THREADS)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y",color="#e5eaf0")
    ax.spines[["top","right"]].set_visible(False)


def figures(run,data):
    fig, axes = plt.subplots(2,3,figsize=(13,6.4),sharex=True)
    for c,(size,title) in enumerate(((256,"256 KiB per thread"),(768,"768 KiB per thread"),(8192,"8 MiB per thread"))):
        draw(axes[0,c],data,size,"latency_ns")
        draw(axes[1,c],data,size,"throughput_mloads_s")
        axes[0,c].set_title(title)
        axes[1,c].set_xlabel("Concurrent threads")
    axes[0,0].set_ylabel("Dependent-load latency (ns)")
    axes[1,0].set_ylabel("Total throughput (million loads/s)")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper center",ncol=3,frameon=False)
    fig.subplots_adjust(top=.88,bottom=.18,hspace=.2,wspace=.26)
    fig.text(.08,.045,"Fig. 2a. Concurrent pointer-chase latency and aggregate throughput on private per-thread buffers. "
             "Lines show medians over 12 trials; bands show interquartile ranges.\n"
             "Trial latency is the median worker’s elapsed time per load. Total throughput counts all workers’ reads in the shared measurement window.",
             family="serif",style="italic",fontsize=9)
    fig.savefig(run/"figures/thread-sweep.png",dpi=170)
    plt.close(fig)
    fig,axes=plt.subplots(2,4,figsize=(14,6.4))
    for ax,size in zip(axes.flat,SIZES):
        draw(ax,data,size,"latency_ns")
        ax.set_title(f"{size:,} KiB per thread")
        ax.set_xlabel("Concurrent threads")
        ax.set_ylabel("ns / dependent load")
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(),loc="center",frameon=False)
    fig.tight_layout()
    fig.savefig(run/"figures/all-footprints.png",dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    figures(directory,analyze(directory))
