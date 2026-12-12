"""Draw all A2 resolution sweeps, including measured batch checkpoints."""
import json

import matplotlib.pyplot as plt
import numpy as np

from analysis import one, select
from figure_elements import (DISPLAY, INK, KERNEL, MUTED, PAPER, PATTERN, axes,
                             first_loss, goal, human_ticks, key, line, rule, sweep_rows, text)


def panel(fig, left, top, height, xlabel, ylabel):
    return axes(fig, 1.15 if left else 8.48, top, 5.84, height, xlabel, ylabel)


def square(r):
    return r["m"]==r["k"]==r["n"]


def baseline(fig, data, meta):
    goal(fig,.48,1.83,1,"Compare dense and sparse kernels")
    goal(fig,7.8,1.83,2,"Separate SIMD and threading gains")
    sizes=[r for r in data if r["study"] in ("working_set","baseline_scalar") and square(r)]
    text(fig,.48,2.29,f"Single-core time at 10% density across {len({r['n'] for r in sizes})} square sizes.",12)
    text(fig,7.8,2.29,"512 × 512 at 10% density. Each format uses its scalar baseline.",12)
    a=panel(fig,True,2.77,1.89,"Square matrix dimension","Time per product (ms)")
    b=panel(fig,False,2.77,1.89,"Pinned physical cores","Speedup (×)")
    for fmt,color in KERNEL.items():
        for isa in ("scalar","simd"):
            label=f"{DISPLAY[fmt]} · {'SIMD' if isa=='simd' else 'scalar'}"
            line(a,select(sizes,format=fmt,isa=isa),"n","ms",color,label,dashed=isa=="scalar")
            line(b,select(data,study="scaling",format=fmt,isa=isa),"threads","speedup",
                 color,label,dashed=isa=="scalar")
    a.set(xscale="log",yscale="log")
    human_ticks(a,"x",[16,32,64,128,256,512])
    human_ticks(a,"y",[.001,.01,.1,1,10,100])
    workers=sorted({r["threads"] for r in select(data,study="scaling")})
    b.set_xticks(workers)
    b.set_ylim(bottom=0)
    core_classes=[int(row.split(",")[1]) for row in meta["topology"].splitlines()[1:]]
    if len(set(core_classes))>1:
        performance_cores=core_classes.count(max(core_classes))
        b.axvline(performance_cores+.5,color=MUTED,ls=":",lw=1)
        b.text((performance_cores+.5),.015,"  E-cores added",transform=b.get_xaxis_transform(),
               ha="left",va="bottom",color=MUTED,fontsize=9)
    key(a,loc="upper left",ncols=2)
    key(b,loc="upper left",ncols=2)
    large={f:one(sizes,format=f,isa="simd",n=512)["ms"] for f in KERNEL}
    text(fig,.48,5.24,f"At dimension 512, SIMD took {large['dense']:.2f} ms for dense and {large['csr']:.2f} ms for CSR.\n"
         "The scalar and SIMD kernels passed double-precision reference checks.",11.3,MUTED)
    best=max(select(data,study="scaling",format="csr",isa="simd"),key=lambda r:r["speedup"])
    end=one(data,study="scaling",format="csr",isa="simd",threads=workers[-1])
    text(fig,7.8,5.24,f"CSR with SIMD reached its highest median speedup at {best['threads']} cores ({best['speedup']:.1f}×).\n"
         f"With all {end['threads']} physical cores it reached {end['speedup']:.1f}×.",11.3,MUTED)


def density(fig,data):
    rule(fig,5.88)
    goal(fig,.48,6.08,3,"Find where density and structure change the winner")
    text(fig,.48,6.55,"Kernel runtime across the full density sweep",14,weight="bold")
    text(fig,7.8,6.55,"Kernel speedup near full density",14,weight="bold")
    a=panel(fig,True,6.98,1.97,"Requested nonzeros (%)","Time per product (ms)")
    b=panel(fig,False,6.98,1.97,"Requested nonzeros (%)","Dense / CSR time")
    for fmt,color in KERNEL.items():
        for pat in PATTERN:
            line(a,sweep_rows(data,pat,fmt),"density","ms",color,
                 f"{DISPLAY[fmt]} · {DISPLAY[pat].lower()}",xscale=100,dashed=pat=="band")
    a.set(xscale="log",yscale="log")
    human_ticks(a,"x",[.1,1,10,100])
    key(a,loc="lower right",ncols=2)
    ranges=[]
    for pat,color in PATTERN.items():
        rows=sweep_rows(data,pat)
        zoom=[r for r in rows if r["density"]>=.85]
        line(b,zoom,"density","csr_gain",color,DISPLAY[pat],xscale=100,dashed=pat=="band")
        ranges.append(first_loss(rows,"csr_gain",lambda x:x>1))
    b.axhline(1,c=INK,ls=":",lw=1)
    b.set_xticks([85,87.5,90,92.5,95,97.5,100])
    key(b,loc="upper right",ncols=2)
    n=len(sweep_rows(data,"random"))
    text(fig,.48,9.55,f"Both patterns use {n} density settings on one core at 384 × 384. The\n"
         "band follows adjacent columns. Random entries are sampled independently.",11.3,MUTED)
    text(fig,7.8,9.55,f"The first median crossover was {ranges[0]} for random A and {ranges[1]} for banded A.\n"
         "Above 1, CSR is faster. Near parity the measured winner can change again.",11.3,MUTED)

    text(fig,.48,10.23,"Dense kernel by inner tile width",14,weight="bold")
    text(fig,7.8,10.23,"CSR kernel by inner tile width",14,weight="bold")
    for i,fmt in enumerate(KERNEL):
        ax=panel(fig,i==0,10.63,1.64,"Inner tile width (FP32 elements)","Time per product (ms)")
        for pat,color in PATTERN.items():
            for order in ("row","column"):
                group=select(data,study="layout",format=fmt,pattern=pat,b_layout=order)
                line(ax,group,"tile","ms",color,f"{DISPLAY[pat]} · {order}",dashed=order=="column")
        ax.set(xscale="log",yscale="log")
        human_ticks(ax,"x",[8,16,32,64,128,256,512])
        lo,hi=ax.get_ylim()
        human_ticks(ax,"y",[v for v in (.1,.2,.5,1,2,5,10,20,50,100) if lo<=v<=hi])
        ax.set_ylim(lo,hi)
        key(ax,loc="best",ncols=2)
    widths={r["tile"] for r in select(data,study="layout")}
    layout=select(data,study="layout",format="csr",pattern="random",tile=128)
    cost=one(layout,b_layout="column")["ms"]/one(layout,b_layout="row")["ms"]
    text(fig,.48,12.88,f"Each curve covers {len(widths)} tile widths. Labels give the pattern of A and the storage order of B. At tile 128, random CSR took {cost:.1f}× as long with column-major B.\n"
         "These products use 192 × 512 × 512 dimensions, 10% density, one core and SIMD.",11.3,MUTED)


def memory(fig,data,meta):
    rule(fig,13.49)
    goal(fig,.48,13.72,4,"Relate throughput to cache size and arithmetic intensity")
    rows=select(data,study="working_set")
    sizes={r["n"] for r in rows if square(r)}
    widths={r["n"] for r in rows if not square(r)}
    text(fig,.48,14.17,f"One-core SIMD at 10% density. {len(sizes)} square sizes span dimensions {min(sizes)}–{max(sizes)}. "
         f"{len(widths)} rectangular shapes fix M = 64 and K = 1,024 and vary N from {min(widths):,} to {max(widths):,}.",12)
    text(fig,.48,14.62,"Working sets across the cache hierarchy",14,weight="bold")
    text(fig,7.8,14.62,"Single-core roofline",14,weight="bold")
    a=panel(fig,True,15.04,1.89,"Modeled active data (MiB)","Native GFLOP/s")
    b=panel(fig,False,15.04,1.89,"Arithmetic intensity (native FLOPs / modeled byte)","Native GFLOP/s")
    for fmt,color in KERNEL.items():
        for is_square in (True,False):
            family="square" if is_square else "rect."
            group=[r for r in rows if r["format"]==fmt and square(r)==is_square]
            label=f"{DISPLAY[fmt]} · {family}"
            line(a,group,"footprint_mib","gflops",color,label,dashed=not is_square)
            x=[r["intensity"] for r in group]
            y=np.array([r["gflops"] for r in group])
            b.errorbar(x,y,yerr=[y-[r["gflops_q25"] for r in group],
                                [r["gflops_q75"] for r in group]-y],
                       fmt="o" if is_square else "s", ms=4,elinewidth=.8,
                       mfc=color if is_square else PAPER,mec=color,mew=.8,
                       color=color,label=label,alpha=.92)
    a.set_xscale("log")
    a.set_ylim(0,max(r["gflops_q75"] for r in rows)*1.35)
    human_ticks(a,"x",[.01,.1,1,10,64])
    for c in meta["caches"]:
        if int(c["logical_cpu_mask"],16)&1 and c["type"] in ("data","unified"):
            mib=c["bytes"]/2**20
            a.axvline(mib,ls=":",c=MUTED,lw=1)
            a.text(mib,.98,f"L{c['level']}",transform=a.get_xaxis_transform(),ha="center",va="top",
                   size=9,bbox=dict(facecolor=PAPER,edgecolor="none",pad=.5))
    key(a,loc="lower center",bbox_to_anchor=(.43,.01),ncols=2)
    bw=one(data,study="bandwidth")["gb_s"]
    peak=80.
    x=np.geomspace(min(r["intensity"] for r in rows)*.8,max(r["intensity"] for r in rows)*1.18,160)
    b.plot(x,np.minimum(bw*x,peak),color=INK,lw=1.5,ls="--",label="Modeled ceiling")
    b.set(xscale="log",yscale="log",ylim=(min(r["gflops_q25"] for r in rows)*.65,135))
    human_ticks(b,"x",[.5,1,2,4,8,16,32,64])
    lo,hi=b.get_ylim()
    human_ticks(b,"y",[v for v in (1,2,5,10,20,40,80) if lo<=v<=hi])
    key(b,loc="upper left",ncols=1,fontsize=8.3)
    largest={f:one(rows,format=f,n=max(widths))["gflops"] for f in KERNEL}
    text(fig,.48,17.55,f"The largest B occupies {1024*max(widths)*4/2**20:g} MiB. Its dense throughput was {largest['dense']:.1f} GFLOP/s\n"
         f"and its CSR throughput was {largest['csr']:.1f} GFLOP/s. Dotted lines mark cache capacities.",11.3,MUTED)
    text(fig,7.8,17.55,f"The streaming test measured {bw:.1f} GB/s. At an estimated 80 GFLOP/s,\n"
         f"the ridge is {peak/bw:.1f} FLOPs/byte. The byte model counts one pass over A, B and C.",11.3,MUTED)


def conversion(fig,data):
    rule(fig,18.19)
    goal(fig,.48,18.40,5,"Measure when conversion pays off")
    text(fig,.48,18.86,"The timer starts with dense A and B ready. The CSR path converts A once. Each elapsed-time ratio pairs the two formats within a repetition.",12)
    text(fig,.48,19.31,"Convert A and multiply once",14,weight="bold")
    text(fig,7.80,19.31,"Measured reuse of the same A and B",14,weight="bold")
    a=panel(fig,True,19.85,1.76,"Requested nonzeros (%)","CSR total / dense time")
    ranges=[]
    for pat,color in PATTERN.items():
        rows=sweep_rows(data,pat)
        line(a,rows,"density","measured_one_ratio",color,DISPLAY[pat],dashed=pat=="band",xscale=100)
        ranges.append(first_loss(rows,"measured_one_ratio",lambda x:x<1))
    a.axhline(1,c=INK,ls=":",lw=1)
    a.set_xticks([0,20,40,60,80,100])
    a.set_ylim(bottom=0)
    key(a,loc="upper left",ncols=2)
    reuse=select(data,study="reuse",format="csr")
    densities=sorted({r["density"] for r in reuse})
    limits=(min(r["measured_batch_ratio_q25"] for r in reuse)*.92,
            max(r["measured_batch_ratio_q75"] for r in reuse)*1.08)
    for i,d in enumerate(densities):
        ax=axes(fig,8.40+i*2.08,19.85,1.82,1.76)
        ax.set_title(f"{100*d:g}% nonzeros",fontsize=11,pad=5)
        ax.set(xscale="log",ylim=limits)
        ax.axhline(1,c=INK,ls=":",lw=1)
        for pat,color in PATTERN.items():
            line(ax,select(reuse,density=d,pattern=pat),"products","measured_batch_ratio",
                 color,DISPLAY[pat],dashed=pat=="band")
        human_ticks(ax,"x",[1,2,4,8,16,32])
        ax.tick_params(axis="x",labelsize=9)
        ax.minorticks_off()
        if i==0: ax.set_ylabel("CSR total / dense time")
        else: ax.tick_params(labelleft=False)
        if i==1: ax.set_xlabel("Products completed in one timed batch")
    text(fig,.48,22.22,f"Charging the first product for conversion, the median ratio first reached 1\n"
         f"at {ranges[0]} for random A and {ranges[1]} for banded A.",11.3,MUTED)
    text(fig,7.8,22.22,"Every count from 1 to 32 is a timed checkpoint. Counts in a batch share\n"
         "the same conversion and earlier products. Ratios below 1 favor CSR.",11.3,MUTED)


def draw(run,meta,derived,summary):
    fig=plt.figure(figsize=(15,23.35),facecolor=PAPER)
    text(fig,.48,.23,"A2   /   ADVANCED COMPUTER SYSTEMS",11,"#067266","bold")
    text(fig,.46,.49,"When does sparse matrix multiplication pay off?",29,weight="bold")
    cpu=json.loads(meta["cpu"])["Name"].split("Core(TM) ")[-1]
    text(fig,.48,1.04,f"Intel Core {cpu}   ·   FP32   ·   {meta['repetitions']} repetitions   ·   "
         f"{len(derived):,} recorded timings   ·   {meta['start_utc'][:10]}",13,MUTED)
    text(fig,.48,1.39,"CSR = compressed sparse row     ·     SIMD = single instruction, multiple data     ·     Shading and whiskers show the middle 50% of repetitions.",10.5,MUTED)
    rule(fig,1.66)
    baseline(fig,summary,meta)
    density(fig,summary)
    memory(fig,summary,meta)
    conversion(fig,summary)
    rule(fig,22.93)
    text(fig,.48,23.05,"Points show medians at measured settings. Kernel timings use warm batches. The conversion panels use directly timed first products and cumulative batches.",10.5,MUTED)
    dest=run/"a2-learning-goals.png"
    fig.savefig(dest,dpi=320,facecolor=PAPER)
    plt.close(fig)
    print(f"{dest} ({len(derived):,} records)",flush=True)
