"""Render the five A2 learning goals in one PNG from an expanded benchmark run."""

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT.parent / "shared"))
from analysis import one, process_run, select


from figure_elements import (DISPLAY, INK, KERNEL, MUTED, PAPER, PATTERN, RULE, axes,
                             first_loss, goal, human_ticks, key, line, rule, sweep_rows, text)

W, H = 15, 20.65


def baselines_and_scaling(fig, summary):
    data = select(summary, study="scaling")
    goal(fig, .48, 1.74, 1, "Compare dense and sparse kernels")
    goal(fig, 7.80, 1.74, 2, "Separate SIMD and threading gains")
    text(fig, .48, 2.18, "Time for one 512 × 512 product at 10% nonzero density.", 12)
    text(fig, 7.80, 2.18, "Same workload, relative to each format’s one-core scalar time.", 12)

    ax = axes(fig, 1.72, 2.70, 5.27, 1.78, "Time per product (ms, log scale)")
    order = [("dense", "scalar"), ("dense", "simd"), ("csr", "scalar"), ("csr", "simd")]
    for i, (fmt, isa) in enumerate(order):
        row = one(data, format=fmt, isa=isa, threads=1)
        ax.plot([row["ms_q25"], row["ms_q75"]], [i, i], color=KERNEL[fmt], lw=4)
        ax.scatter(row["ms"], i, s=75, c=KERNEL[fmt], edgecolor="white", linewidth=1, zorder=3)
        ax.annotate(f"{row['ms']:.2f} ms", (row["ms_q75"], i), (8,0),
                    textcoords="offset points", va="center", size=11, color=KERNEL[fmt])
    ax.set_yticks(range(4), ["Dense · scalar", "Dense · SIMD", "CSR · scalar", "CSR · SIMD"])
    ax.set_xscale("log")
    ax.set_ylim(3.6, -.6)
    bounds = [one(data, format=f, isa=s, threads=1) for f,s in order]
    ax.set_xlim(min(r["ms_q25"] for r in bounds)*.64, max(r["ms_q75"] for r in bounds)*2.4)
    human_ticks(ax, "x", [1, 2, 5, 10, 20, 50, 100])
    ax.grid(False)
    ax.grid(axis="x", color=RULE, lw=.7)
    text(fig, .48, 5.15, "Both kernels passed the FP64 reference checks, including empty rows,\nfull matrices, odd dimensions and SIMD tails.", 11.5, MUTED)

    ax = axes(fig, 8.46, 2.70, 5.95, 1.78, "Pinned physical cores", "Speedup (×)")
    for fmt in KERNEL:
        for isa in ("simd", "scalar"):
            line(ax, select(data, format=fmt, isa=isa), "threads", "speedup", KERNEL[fmt],
                 DISPLAY[fmt]+" · "+isa.upper() if isa=="simd" else DISPLAY[fmt]+" · scalar",
                 dashed=isa=="scalar")
    workers = sorted({r["threads"] for r in data})
    ax.set_xticks(workers)
    ax.set_ylim(bottom=0)
    key(ax, loc="upper left", ncols=2)
    peak = max(select(data, format="csr", isa="simd"), key=lambda r:r["speedup"])
    last = one(data, format="csr", isa="simd", threads=workers[-1])
    text(fig, 7.80, 5.15, f"CSR with SIMD reached {peak['speedup']:.1f}× at {peak['threads']} cores. "
         f"At {last['threads']} cores it reached {last['speedup']:.1f}×.\n"
         "The sweep uses one hardware thread per physical core.", 11.5, MUTED)


def density_and_layout(fig, summary):
    rule(fig, 5.87)
    goal(fig, .48, 6.12, 3, "Find where density and structure change the winner")
    text(fig, .48, 6.56, "Density sweep on one core with SIMD, 384 × 384 matrices. Random inputs start at 0.1% nonzero density and banded inputs at 1%.", 12)
    text(fig, .48, 7.03, "Kernel runtime", 14, weight="bold")
    text(fig, 5.38, 7.03, "Near the crossover", 14, weight="bold")
    text(fig, 9.75, 7.03, "Layout and tile width", 14, weight="bold")
    ax = axes(fig, 1.05, 7.53, 3.63, 1.99, "Requested nonzeros (%)", "Time (ms)")
    for fmt in KERNEL:
        for pat in PATTERN:
            line(ax, sweep_rows(summary, pat, fmt), "density", "ms", KERNEL[fmt],
                 f"{DISPLAY[fmt]} · {DISPLAY[pat].lower()}", xscale=100, dashed=pat=="band", band=False)
    ax.set(xscale="log", yscale="log")
    human_ticks(ax, "x", [.1,1,10,100])
    key(ax, loc="lower right", ncols=1)
    ax = axes(fig, 5.94, 7.53, 3.04, 1.99, "Requested nonzeros (%)", "Dense / CSR time")
    for pat in PATTERN:
        rows = [r for r in sweep_rows(summary, pat) if r["density"]>=.85]
        line(ax, rows, "density", "csr_gain", PATTERN[pat], DISPLAY[pat], dashed=pat=="band", xscale=100)
    ax.axhline(1, c=INK, lw=1, ls=":")
    ax.set_xticks([85,90,95,100])
    key(ax, loc="upper right")

    ax = axes(fig, 10.91, 7.76, 3.53, 1.55)
    tiles = sorted({r["tile"] for r in select(summary, study="layout")})
    labels = [("random","row"),("band","row"),("random","column"),("band","column")]
    times = np.array([[one(summary, study="layout", format=f, pattern=p, b_layout=b, tile=t)["ms"]
                       for f in KERNEL for t in tiles] for p,b in labels])
    cmap = LinearSegmentedColormap.from_list("runtime", ["#f4f7f6","#c0ddd9","#4f8d91","#234854"])
    norm = LogNorm(vmin=times.min(), vmax=times.max())
    ax.grid(False)
    ax.imshow(times, cmap=cmap, norm=norm, aspect="auto")
    for i,j in np.ndindex(times.shape):
        v=times[i,j]
        ax.text(j,i,f"{v:.2f}",ha="center",va="center",fontsize=9.6,
                color="white" if norm(v)>.64 else INK)
    ax.set_yticks(range(4), [f"{DISPLAY[p]} / {b}" for p,b in labels],fontsize=9.5)
    ax.set_xticks(range(6), tiles*2, fontsize=10)
    ax.axvline(2.5,color=PAPER,lw=3)
    ax.text(.25,1.065,"Dense",transform=ax.transAxes,ha="center",weight="bold",color=KERNEL["dense"])
    ax.text(.75,1.065,"CSR",transform=ax.transAxes,ha="center",weight="bold",color=KERNEL["csr"])
    ax.set_xlabel("Inner tile width (elements)")
    for spine in ax.spines.values(): spine.set_visible(False)
    rnd = sweep_rows(summary, "random")
    band = sweep_rows(summary, "band")
    ranges = [first_loss(rows,"csr_gain",lambda v:v>1) for rows in [rnd,band]]
    text(fig, .48, 10.17, f"CSR first lost its median speed advantage at {ranges[0]} for random A and {ranges[1]} for banded A.\n"
         "Ratios above 1 favor CSR. Near parity, the winner varies across densities and trials.", 11.5, MUTED)
    layout = select(summary,study="layout",pattern="random",format="csr",tile=128)
    cost = one(layout,b_layout="column")["ms"]/one(layout,b_layout="row")["ms"]
    text(fig, 9.75, 10.09, f"Rows give A’s pattern / B’s order. Cells show ms\n"
         f"at 10% density (192 × 512 × 512). At tile 128,\n"
         f"column-major B was {cost:.1f}× slower for random CSR.", 11, MUTED)


def cache_and_roofline(fig, summary, meta):
    rule(fig, 10.98)
    goal(fig, .48, 11.22, 4, "Relate throughput to cache size and arithmetic intensity")
    text(fig, .48, 11.68, "One-core SIMD at 10% density. Four square sizes (24, 96, 256, 512) and two rectangular products (128 × 1,024 × 2,048 and 64 × 1,024 × 8,192).", 12)
    text(fig, .48, 12.13, "Working-set transitions", 14, weight="bold")
    text(fig, 7.80, 12.13, "Single-core roofline", 14, weight="bold")
    a = axes(fig, 1.08, 12.55, 5.88, 1.88, "Modeled active data (MiB)", "Native GFLOP/s")
    b = axes(fig, 8.46, 12.55, 5.95, 1.88, "Arithmetic intensity (native FLOPs / modeled byte)", "Native GFLOP/s")
    working = select(summary,study="working_set")
    for fmt,color in KERNEL.items():
        rows = select(working,format=fmt)
        line(a,rows,"footprint_mib","gflops",color,DISPLAY[fmt])
        for i,r in enumerate(rows):
            b.errorbar(r["intensity"], r["gflops"],
                       yerr=[[r["gflops"]-r["gflops_q25"]],[r["gflops_q75"]-r["gflops"]]],
                       fmt="s" if fmt=="csr" else "o", ms=6, color=color, capsize=2,
                       label=DISPLAY[fmt] if i==0 else None)
    a.set_xscale("log")
    a.set_ylim(0, max(r["gflops_q75"] for r in working)*1.24)
    human_ticks(a,"x",[.01,.1,1,10])
    for c in meta["caches"]:
        if int(c["logical_cpu_mask"],16) & 1 and c["type"] in ("data","unified"):
            mib = c["bytes"]/2**20
            a.axvline(mib,ls=":",c=MUTED,lw=1)
            a.text(mib,.96,f"L{c['level']}",transform=a.get_xaxis_transform(),ha="center",va="top",
                   size=10,bbox=dict(facecolor=PAPER,edgecolor="none",pad=.5))
    key(a, loc="lower left", ncols=2)
    bw = one(summary,study="bandwidth")["gb_s"]
    peak = 80.
    x = np.geomspace(.22,120,160)
    b.plot(x,np.minimum(bw*x,peak),color=INK,lw=1.5,ls="--",label="Modeled ceiling")
    b.set(xscale="log",yscale="log",ylim=(3.7,120))
    human_ticks(b,"x",[.25,1,4,16,64])
    human_ticks(b,"y",[5,10,20,40,80])
    key(b,loc="upper left",ncols=1)
    big = {f:one(working,format=f,m=64) for f in KERNEL}
    text(fig,.48,15.08,f"The largest B occupies 32 MiB, exceeding the 24 MiB L3. Throughput fell\n"
         f"to {big['dense']['gflops']:.1f} GFLOP/s for dense and {big['csr']['gflops']:.1f} for CSR.",11.5,MUTED)
    text(fig,7.80,15.08,f"Streaming bandwidth measured {bw:.1f} GB/s. The estimated 80 GFLOP/s\n"
         f"compute ceiling gives a ridge at {peak/bw:.1f} FLOPs/byte. Traffic is modeled.",11.5,MUTED)


def conversion(fig, summary, derived):
    rule(fig,15.8)
    goal(fig,.48,16.04,5,"Determine when CSR repays the conversion cost")
    text(fig,.48,16.5,"Charge one dense-to-CSR conversion to A, then reuse A for repeated 384 × 384 products. A time ratio below 1 favors CSR.",12)
    text(fig,.48,16.95,"One product, including conversion",14,weight="bold")
    text(fig,7.80,16.95,"Projected time with reuse at 90% density",14,weight="bold")
    a = axes(fig,1.08,17.36,5.88,1.62,"Requested nonzeros (%)","CSR total / dense time")
    b = axes(fig,8.46,17.36,5.95,1.62,"Number of products using the same A","CSR total / dense time")
    for ax in (a,b): ax.axhline(1,color=INK,ls=":",lw=1)
    products = np.arange(1,13)
    crossings, reuse = [], []
    for pat,color in PATTERN.items():
        rows = sweep_rows(summary,pat)
        line(a,rows,"density","one_product_ratio",color,DISPLAY[pat],dashed=pat=="band",xscale=100)
        crossings.append(first_loss(rows,"one_product_ratio",lambda v:v<1))
        trials = select(sweep_rows(derived,pat),density=.90)
        # T_csr/T_dense + T_convert/(products*T_dense), paired within each repetition.
        ratios = np.array([1/r["csr_gain"]+(r["one_product_ratio"]-1/r["csr_gain"])/products for r in trials])
        low,med,high = np.percentile(ratios,[25,50,75],axis=0)
        b.fill_between(products,low,high,color=color,alpha=.12,linewidth=0)
        b.plot(products,med,color=color,lw=1.8,ls="--" if pat=="band" else "-",
               marker="s" if pat=="band" else "o",ms=3.8,label=DISPLAY[pat])
        threshold = np.median([r.get("reuse_products",math.inf) for r in trials])
        reuse.append(f"{threshold:g}" if np.isfinite(threshold) else "unbounded")
    a.set_ylim(bottom=0)
    a.set_xticks([0,20,40,60,80,100])
    b.set_xticks([1,2,4,6,8,10,12])
    key(a,loc="upper left",ncols=2)
    key(b,loc="upper right",ncols=2)
    text(fig,.48,19.60,f"With conversion included, the first median crossing fell at {crossings[0]}\n"
         f"for random A and {crossings[1]} for banded A.",11.5,MUTED)
    text(fig,7.80,19.60,f"Conversion paid off after a median of {reuse[0]} products for random A and {reuse[1]} for banded A.\n"
         "A trial in which CSR never wins counts as infinite reuse.",11.5,MUTED)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    meta,derived,summary = process_run(PROJECT,run)
    if meta["correctness"]!="PASS" or not sweep_rows(summary,"band"):
        raise ValueError("Requires a validated A2 run with the banded density sweep")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.labelsize":11,
                         "axes.spines.right":False,"axes.spines.top":False,
                         "axes.edgecolor":"#94a9ae","axes.labelcolor":INK,
                         "xtick.color":MUTED,"ytick.color":MUTED,"text.color":INK,
                         "axes.labelpad":5})
    if "products" in summary[0]:
        from fine_figure import draw
        draw(run,meta,derived,summary)
        return
    fig = plt.figure(figsize=(W,H),facecolor=PAPER)
    text(fig,.48,.28,"A2   /   ADVANCED COMPUTER SYSTEMS",11,"#067266","bold")
    text(fig,.46,.55,"When does sparse matrix multiplication pay off?",29,INK,"bold")
    cpu=json.loads(meta["cpu"])["Name"].split("Core(TM) ")[-1]
    text(fig,.48,1.12,f"Intel Core {cpu}   ·   FP32   ·   {len(summary)} configurations   ·   "
         f"{meta['repetitions']} seeded repetitions   ·   {meta['start_utc'][:10]}   ·   CSR = compressed sparse row",12.5,MUTED)
    rule(fig,1.55)
    baselines_and_scaling(fig,summary)
    density_and_layout(fig,summary)
    cache_and_roofline(fig,summary,meta)
    conversion(fig,summary,derived)
    rule(fig,20.30)
    text(fig,.48,20.40,"Points and cells show medians. Shading and whiskers show the middle 50% of repetitions. "
         "Speedups and time ratios pair measurements within each repetition.",10,MUTED)
    dest=run/"a2-learning-goals.png"
    fig.savefig(dest,dpi=200,facecolor=PAPER)
    plt.close(fig)
    print(f"{dest} ({len(derived)} measurements)")


if __name__=="__main__":
    main()
