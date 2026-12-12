"""Render the complete high-resolution A4 campaign as a single scientific figure."""
import argparse
import csv
import hashlib
import json
import zipfile
from collections import Counter
from io import StringIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullLocator
import numpy as np

from reduce_fine import case_key, process

ROOT = Path(__file__).resolve().parents[1]
W, H, LEFT = 16.2, 27.8, .6
INK, TEXT, GREEN, GRID = "#193447", "#435d6a", "#06695e", "#d5dfe2"
LOCKS = {1:("Global mutex", "#a64b29", "s", "--"), 64:("64 lock stripes", "#007767", "o", "-")}
PLACEMENT = {1:("1 core", "#766383", "s", "--"), 2:("All cores", "#225b88", "o", "-")}
SPACING = {8:("Packed, 8 B", "#766383", "s", "--"), 64:("Padded, 64 B", "#225b88", "o", "-")}
TAILS = {"p50_ns":("p50","#657783","o",":"), "p90_ns":("p90","#48859a","^","--"),
         "p95_ns":("p95","#007764","s","-."), "p99_ns":("p99","#ae4e22","D","-"),
         "p999_ns":("p99.9","#5f3685","v","-")}
WORK = [("rw",0,"Lookup only"),("insert",100,"Insert only"),("erase",80,"80% erase / 20% lookup"),
        ("rw",30,"70% lookup / 30% update")]
MAP = LinearSegmentedColormap.from_list("table_rate", ["#f0f5f1","#c8e6d5","#7fc3ad","#3d948a","#1c687a","#143e60"])


def text(fig,x,y,message,size=12,color=INK,bold=False,align="left"):
    return fig.text(x/W,1-y/H,message,ha=align,va="top",fontsize=size,color=color,
                    weight="bold" if bold else "normal",linespacing=1.32)


def rule(fig,y):
    fig.add_artist(Line2D([LEFT/W,1-LEFT/W],[1-y/H]*2,color=GRID,lw=.95,transform=fig.transFigure))


def section(fig,y,num,title):
    rule(fig,y)
    text(fig,LEFT,y+.25,f"GOAL {num}",11,GREEN,True)
    text(fig,1.64,y+.13,title,21,bold=True)


def legend(fig,styles,x,y,step):
    for i,(name,color,marker,ls) in enumerate(styles.values()):
        left=x+i*step
        fig.add_artist(Line2D([(left+d)/W for d in (0,.15,.30)],[1-(y+.095)/H]*3,
                              lw=1.7,color=color,ls=ls,marker=marker,ms=4.8,markevery=[1],
                              markeredgecolor="white",markeredgewidth=.35,transform=fig.transFigure))
        text(fig,left+.37,y,name,10.7)


def ax_at(fig,x,y,w,h):
    ax=fig.add_axes((x/W,1-(y+h)/H,w/W,h/H))
    ax.grid(axis="y",color=GRID,lw=.65)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4,min_n_ticks=3))
    ax.tick_params(axis="both",length=2.5,pad=4,labelsize=9.5)
    return ax


def bounds(ax,low,high):
    ax.set_ylim(low,high)
    ax.set_yticks([v for v in ax.get_yticks() if low<=v<=high])


def curve(ax,xs,rows,metric,style,unit=1,band=True):
    _,color,marker,ls=style
    if band:
        ax.fill_between(xs,[r[metric+"_q25"]*unit for r in rows],[r[metric+"_q75"]*unit for r in rows],
                        color=color,alpha=.13,lw=0)
    ax.plot(xs,[r[metric]*unit for r in rows],color=color,lw=1.65,ls=ls,
            marker=marker,ms=3.7 if len(xs)<30 else 2.1,mec="white",mew=.25 if len(xs)<30 else .1)


def cell(index,keys=100_000,t=1,locks=64,writes=30,hot=0,kind="rw"):
    return index[kind,keys,t,locks,writes,hot,0]


def spacing(index,t,stride):
    return index["spacing",0,t,0,0,0,stride]


def pair(ax,xs,lookup,metric,unit=1):
    for locks,style in LOCKS.items():
        curve(ax,xs,[lookup(x,locks) for x in xs],metric,style,unit)


def one_core_reference(ax,xs,lookup):
    for locks,(_,color,_,_) in LOCKS.items():
        ax.plot(xs,[lookup(x,locks)["mops"] for x in xs],ls=":",lw=1.45,color=color,
                marker="+",ms=3.1,markevery=max(1,len(xs)//12),alpha=.85)


def core_ticks(ax,cores):
    ax.set_xticks(sorted({1,cores,*range(4,cores-1,3)}))


def size_ticks(ax):
    ax.set_xscale("log")
    ticks=[10_000,30_000,100_000,300_000,1_000_000]
    ax.set_xticks(ticks,["10k","30k","100k","300k","1M"])
    ax.xaxis.set_minor_locator(NullLocator())


def size_y(ax):
    ax.set_yscale("log")
    ax.set_yticks([10_000,30_000,100_000,300_000,1_000_000],["10k","30k","100k","300k","1M"])
    ax.yaxis.set_minor_locator(NullLocator())


def heat(fig,rect,xs,ys,values,norm,*,log_y=False):
    x,y,w,h=rect
    ax=fig.add_axes((x/W,1-(y+h)/H,w/W,h/H))
    xedges=np.r_[xs[0]-.5,(xs[:-1]+xs[1:])/2,xs[-1]+.5]
    if log_y:
        mids=np.sqrt(ys[:-1]*ys[1:])
        yedges=np.r_[ys[0]**2/mids[0],mids,ys[-1]**2/mids[-1]]
    else:
        delta=(ys[1]-ys[0])/2
        yedges=np.r_[ys-delta,ys[-1]+delta]
    mesh=ax.pcolormesh(xedges,yedges,values,cmap=MAP,norm=norm,shading="flat",rasterized=True)
    if log_y: size_y(ax)
    ax.tick_params(labelsize=9.5,length=2.5)
    core_ticks(ax,int(xs[-1]))
    ax.set_xlabel("Pinned physical cores",fontsize=10.8)
    return ax,mesh


def stress_panel(fig,meta,coverage,stress,cores):
    section(fig,1.63,1,"Check correctness at every worker count")
    text(fig,LEFT,2.30,"Each cell gives the number of seeds that passed both the reference-map test and the contested insert, lookup and erase tests.",11.8,TEXT)
    passed=Counter((int(r["threads"]),int(r["locks"])) for r in stress if r["status"]=="PASS")
    x0,pitch=2.05, .48
    text(fig,LEFT,2.78,"Workers",10.6,TEXT,True)
    for i,t in enumerate(cores):
        text(fig,x0+i*pitch+.19,2.76,str(t),10.4,TEXT,align="center")
    for j,locks in enumerate((1,64)):
        y=3.06+j*.33
        text(fig,LEFT,y+.015,LOCKS[locks][0],10.6,INK,True)
        for i,t in enumerate(cores):
            x=x0+i*pitch
            fig.add_artist(Rectangle((x/W,1-(y+.25)/H),.40/W,.25/H,
                                     transform=fig.transFigure,fc="#d9eee4",ec="none"))
            text(fig,x+.20,y+.025,str(passed[t,locks]),9.8,GREEN,True,"center")
    text(fig,9.35,2.74,f"{coverage['stress_trials']:,} of {coverage['stress_trials']:,} stress trials passed",15.2,bold=True)
    text(fig,9.35,3.10,f"{coverage['random_stress_operations']/1e6:.2f}M randomized operations. For each of 512 shared\nkeys per trial, exactly one insert and one erase succeeded.",11.2,TEXT)
    sanitizer = meta["thread_sanitizer"]["status"]
    race = "ThreadSanitizer passed." if sanitizer=="passed" else "ThreadSanitizer could not link on the acquisition host."
    text(fig,LEFT,3.82,"Each call holds one lock. Values are copied before an erase can invalidate a lookup result. "+race,10.8,TEXT)


def scale_panels(fig,index,cores,sizes):
    section(fig,4.15,2,"Measure the effects of lock granularity, workload and table size")
    text(fig,LEFT,4.81,f"All {len(cores)} worker counts at three table sizes. Throughput is in millions of operations per second.",12,TEXT)
    legend(fig,LOCKS,11.30,4.83,1.78)
    anchors=[10_000,100_000,1_000_000]
    high=max(cell(index,n,t,l,writes=w,kind=k)["mops_q75"] for n in anchors for t in cores for l in LOCKS for k,w,_ in WORK)*1.055
    cols=[1.86+i*3.50 for i in range(4)]
    for col,(kind,writes,title) in enumerate(WORK):
        text(fig,cols[col]+1.44,5.30,title,12.1,bold=True,align="center")
        for row,n in enumerate(anchors):
            top=5.73+row*1.26
            ax=ax_at(fig,cols[col],top,2.91,.96)
            pair(ax,cores,lambda t,l: cell(index,n,t,l,writes=writes,kind=kind),"mops")
            bounds(ax,0,high)
            core_ticks(ax,cores[-1])
            ax.tick_params(labelbottom=row==2,labelleft=col==0)
            if col==0:
                text(fig,LEFT,top+.19,["10k","100k","1M"][row],15,bold=True)
                text(fig,LEFT,top+.51,"keys",10.5,TEXT)
    text(fig,W/2,9.58,"Pinned physical cores",11.5,TEXT,align="center")
    text(fig,LEFT,10.04,f"How all four workloads respond to table size at 1 and {cores[-1]} cores",16,bold=True)
    ratio=cell(index,t=cores[-1])["vs_global"]
    text(fig,W-LEFT,10.09,f"100k mixed keys   ·   {ratio:.1f}× throughput with striping at {cores[-1]} cores",11.3,GREEN,True,"right")
    text(fig,LEFT,10.44,f"All {len(sizes)} sizes. Vertical rules mark bucket-array doublings. Dotted + lines show one-core medians. Bands span the middle 50% at {cores[-1]} cores.",11.7,TEXT)
    ymax=max(cell(index,n,t,l,writes=w,kind=k)["mops_q75"] for n in sizes for t in (1,cores[-1]) for l in LOCKS for k,w,_ in WORK)*1.055
    for col,(kind,writes,title) in enumerate(WORK):
        x=1.03+3.79*col
        text(fig,x+1.47,10.90,title,12.1,bold=True,align="center")
        ax=ax_at(fig,x+.05,11.27,3.00,1.07)
        buckets=1 << (max(64,min(sizes)//2)-1).bit_length()
        while 2*(buckets+1) <= max(sizes):
            ax.axvline(2*(buckets+1),lw=.55,color="#d8e0e1",zorder=0)
            buckets*=2
        one_core_reference(ax,sizes,lambda n,l:cell(index,n,1,l,writes=writes,kind=kind))
        pair(ax,sizes,lambda n,l:cell(index,n,cores[-1],l,writes=writes,kind=kind),"mops")
        size_ticks(ax)
        bounds(ax,0,ymax)
        if col==0: ax.set_ylabel("Mops/s",fontsize=10.5)
    text(fig,W/2,12.70,"Preloaded keys (log scale)",11.1,TEXT,align="center")


def size_maps(fig,index,cores,sizes):
    text(fig,LEFT,13.13,"Where cores help across the full range of table sizes",16,bold=True)
    text(fig,LEFT,13.53,"70% lookup / 30% update. Each tile is a measured core-count and table-size combination. Both maps use the same color scale.",11.8,TEXT)
    arrays = [np.array([[cell(index,n,t,l)["mops"] for t in cores] for n in sizes]) for l in LOCKS]
    norm=Normalize(0,max(np.max(a) for a in arrays))
    for col,(l,z) in enumerate(zip(LOCKS,arrays)):
        left=1.37+col*6.43
        text(fig,left,13.98,LOCKS[l][0],12.7,LOCKS[l][1],True)
        ax,mesh=heat(fig,(left,14.37,5.72,1.50),np.array(cores),np.array(sizes),z,norm,log_y=True)
        if col==0: ax.set_ylabel("Preloaded keys",fontsize=10.8)
    barax=fig.add_axes((14.24/W,1-15.87/H,.17/W,1.50/H))
    bar=fig.colorbar(mesh,cax=barax)
    bar.ax.tick_params(labelsize=9,length=2)
    bar.set_label("Mops/s",fontsize=10.3)


def tails_and_writes(fig,index,cores,sizes):
    t=cores[-1]
    text(fig,LEFT,16.56,f"Tail latency, CPU cost and write share at {t} cores",16,bold=True)
    text(fig,LEFT,17.00,"Size sweeps use 70% lookup / 30% update.",11.5,TEXT)
    legend(fig,TAILS,6.03,17.01,1.18)
    legend(fig,LOCKS,11.98,17.01,1.61)
    cols=[1.13+3.77*i for i in range(4)]
    global_min=min(cell(index,n,t,l)[m+"_q25"] for n in sizes for l in LOCKS for m in TAILS)*.001
    global_max=max(cell(index,n,t,l)[m+"_q75"] for n in sizes for l in LOCKS for m in TAILS)*.001
    for i,l in enumerate(LOCKS):
        text(fig,cols[i]+1.47,17.50,"Latency · "+LOCKS[l][0],12.0,bold=True,align="center")
        ax=ax_at(fig,cols[i],17.90,2.98,1.26)
        rows=[cell(index,n,t,l) for n in sizes]
        for metric,style in TAILS.items():
            curve(ax,sizes,rows,metric,style,.001,band=False)
        size_ticks(ax)
        ax.set_yscale("log")
        ax.set_ylim(global_min*.8,global_max*1.2)
        bottom,top=ax.get_ylim()
        ax.set_yticks([10.0**p for p in range(int(np.floor(np.log10(bottom))),int(np.ceil(np.log10(top)))+1)
                       if bottom<=10.0**p<=top])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:g}"))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("Preloaded keys",fontsize=10.5)
        if i==0: ax.set_ylabel("Latency (µs, log)",fontsize=10.4,labelpad=7)
    text(fig,cols[2]+1.47,17.50,"OS-charged cycles per operation",12,bold=True,align="center")
    ax=ax_at(fig,cols[2],17.90,2.98,1.26)
    pair(ax,sizes,lambda n,l:cell(index,n,t,l),"cycles_op")
    size_ticks(ax)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Preloaded keys",fontsize=10.5)
    text(fig,cols[3]+1.47,17.50,"Write share · 100k keys",12,bold=True,align="center")
    ax=ax_at(fig,cols[3],17.90,2.98,1.26)
    one_core_reference(ax,range(101),lambda w,l:cell(index,t=1,locks=l,writes=w))
    pair(ax,range(101),lambda w,l:cell(index,t=t,locks=l,writes=w),"mops")
    ax.set_xticks([0,25,50,75,100]); ax.set_ylim(bottom=0)
    ax.set_ylabel("Mops/s",fontsize=10.4)
    ax.set_xlabel("Updates (%)   ·   dotted + gives 1 core",fontsize=10.2)


def contention(fig,index,cores):
    section(fig,19.92,3,"Identify contention and interpret the limits to speedup")
    t=cores[-1]
    text(fig,LEFT,20.60,"100k keys, 70% lookup and 30% update. The hot-key sweep changes the exact share directed to the same key.",11.6,TEXT)
    legend(fig,LOCKS,11.54,20.61,1.77)
    cols=[1.13+3.77*i for i in range(4)]
    ymax=max(cell(index,t=w,locks=l,hot=h)["speedup_q75"] for w in cores for l in LOCKS for h in (0,100))*1.08
    for i,(h,title) in enumerate(((0,"Uniform keys"),(100,"All calls use one key"))):
        text(fig,cols[i]+1.47,21.10,title,12.1,bold=True,align="center")
        ax=ax_at(fig,cols[i],21.56,2.98,1.21)
        pair(ax,cores,lambda w,l:cell(index,t=w,locks=l,hot=h),"speedup")
        ax.axhline(1,color="#667a84",ls=":",lw=.7)
        core_ticks(ax,t); bounds(ax,0,ymax)
        ax.set_xlabel("Pinned physical cores",fontsize=10.5)
        if i==0: ax.set_ylabel("Speedup (×)",fontsize=10.4)
    text(fig,cols[2]+1.47,21.10,f"Key concentration · {t} cores",12,bold=True,align="center")
    ax=ax_at(fig,cols[2],21.56,2.98,1.21)
    one_core_reference(ax,range(101),lambda h,l:cell(index,t=1,locks=l,hot=h))
    pair(ax,range(101),lambda h,l:cell(index,t=t,locks=l,hot=h),"mops")
    ax.set_xticks([0,25,50,75,100]); ax.set_ylim(bottom=0)
    ax.set_xlabel("Hot-key share (%)   ·   dotted + gives 1 core",fontsize=9.9); ax.set_ylabel("Mops/s",fontsize=10.4)
    text(fig,cols[3]+1.47,21.10,"Lock count · uniform keys",12,bold=True,align="center")
    ax=ax_at(fig,cols[3],21.56,2.98,1.21)
    for i,w in enumerate((1,t),start=1):
        curve(ax,range(1,129),[cell(index,t=w,locks=l) for l in range(1,129)],"mops",PLACEMENT[i])
    ax.set_xticks([1,32,64,96,128]); ax.set_ylim(bottom=0)
    ax.set_xlabel("Active stripes",fontsize=10.4)
    key={1:PLACEMENT[1],2:(f"{t} cores",*PLACEMENT[2][1:])}
    legend(fig,key,cols[3]+.10,21.32,1.34)
    uniform=cell(index,t=t)
    hot=cell(index,t=t,hot=100)
    text(fig,LEFT,23.40,f"With 64 stripes and {t} cores, speedup is {uniform['speedup']:.2f}× on uniform keys and {hot['speedup']:.2f}× on one key. "
         f"The uniform result implies an effective Amdahl serial fraction of {uniform['effective_fraction']:.2f}.",11.4,INK,True)
    text(fig,LEFT,23.70,"Speedups pair each case with its matching one-core run. The effective fraction includes lock waits, worker dispatch and differences between physical cores.",10.7,TEXT)


def sharing(fig,index,cores):
    section(fig,24.10,4,"Measure false sharing as the distance between counters changes")
    text(fig,LEFT,24.78,"Each worker increments a private atomic counter one million times. The first counter is 64-byte aligned. Adjacent counter positions range from 8 to 128 bytes apart.",11.5,TEXT)
    t=cores[-1]; strides=np.arange(8,129,8)
    values=np.array([[spacing(index,w,int(s))["mops"] for w in cores] for s in strides])
    text(fig,1.17,25.25,"All core counts and spacings",12.3,bold=True)
    ax,mesh=heat(fig,(1.17,25.70,4.39,1.14),np.array(cores),strides,values,Normalize(0,values.max()))
    ax.set_yticks([8,32,64,96,128]); ax.set_ylabel("Bytes apart",fontsize=10.4)
    barax=fig.add_axes((5.71/W,1-26.84/H,.12/W,1.14/H))
    bar=fig.colorbar(mesh,cax=barax); bar.ax.tick_params(labelsize=8.3,length=2)
    text(fig,6.77,25.25,"Packed and padded counters",12.1,bold=True)
    legend(fig,SPACING,6.80,25.48,1.52)
    ax=ax_at(fig,6.88,25.81,3.33,1.03)
    for stride,sty in SPACING.items():
        curve(ax,cores,[spacing(index,w,stride) for w in cores],"mops",sty)
    ax.set_ylim(bottom=0); core_ticks(ax,t); ax.set_xlabel("Pinned physical cores",fontsize=10.5)
    text(fig,11.39,25.25,f"Distance between counters · {t} cores",12.0,bold=True)
    ax=ax_at(fig,11.64,25.70,3.70,1.14)
    curve(ax,strides,[spacing(index,t,int(s)) for s in strides],"mops",PLACEMENT[2])
    ax.axvline(64,lw=.8,ls=":",color=TEXT)
    bounds(ax,0,max(spacing(index,t,int(s))["mops_q75"] for s in strides)*1.07)
    ax.set_xticks([8,32,64,96,128])
    ax.set_xlabel("Bytes apart   ·   64 B cache line",fontsize=10.4)
    gain=spacing(index,t,64)["vs_packed"]
    text(fig,LEFT,27.35,f"At {t} cores, spacing counters 64 bytes apart gives {gain:.1f}× the throughput at 8 bytes. "
         "All counter panels show millions of increments per second. Coherence transfers and LLC misses were unmeasured.",10.1,TEXT)


def draw(run,meta,coverage,summary,stress,clock,*,dpi=400,target=None):
    index={case_key(r):r for r in summary}
    cores=sorted({r["threads"] for r in summary})
    sizes=sorted({r["keys"] for r in summary if r["kind"]=="rw"})
    plt.rcParams.update({"font.family":"DejaVu Sans","text.color":INK,"axes.labelcolor":INK,
                         "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#a0b0b8",
                         "axes.axisbelow":True,"xtick.color":TEXT,"ytick.color":TEXT})
    fig=plt.figure(figsize=(W,H),facecolor="white")
    text(fig,LEFT,.31,"ADVANCED COMPUTER SYSTEMS     /     TRACK A4",11.0,GREEN,True)
    text(fig,LEFT,.60,"Concurrent hash tables and memory coherence",28,bold=True)
    text(fig,LEFT,1.16,f"{coverage['cases']:,} configurations   ·   {coverage['repetitions']} runs per case   ·   "
         f"{coverage['timing_rows']:,} timings   ·   {coverage['operation_latency_samples']/1e9:.2f}B operation-latency samples   ·   "
         "Medians, with shading for the middle 50% where shown.",11.8,TEXT)
    stress_panel(fig,meta,coverage,stress,cores)
    scale_panels(fig,index,cores,sizes)
    size_maps(fig,index,cores,sizes)
    tails_and_writes(fig,index,cores,sizes)
    contention(fig,index,cores)
    sharing(fig,index,cores)
    if meta["cpu"].startswith("{"):
        cpu=json.loads(meta["cpu"])["Name"].replace("13th Gen ","").replace("(R)","").replace("(TM)","").strip()
    else:
        cpu=meta["machine"]
    topology=Counter(int(r["efficiency_class"]) for r in csv.DictReader(StringIO(meta["topology"])))
    if cpu.endswith("i7-13800H") and len(topology)==2:
        cpu+=f", {topology[max(topology)]} P-cores + {topology[min(topology)]} E-cores"
    text(fig,LEFT,27.58,f"{run.name}   ·   {cpu}   ·   Every eighth operation timed   ·   "
         f"Median empty bracket {np.median([int(r['empty_median_ns']) for r in clock]):g} ns, included in latency.",9.5,TEXT)
    target=target or run/"a4-learning-goals.png"
    fig.savefig(target,dpi=dpi,facecolor="white")
    plt.close(fig)
    if target.parent == run:
        sources=run/"figure-source.zip"
        with zipfile.ZipFile(sources,"w",zipfile.ZIP_DEFLATED) as bundle:
            for name in ("plot-fine.py","reduce_fine.py"):
                path=Path(__file__).with_name(name)
                bundle.write(path,"project4-concurrency/experiments/"+name)
        coverage.update(figure=target.name,figure_pixels=[round(W*dpi),round(H*dpi)],
                        figure_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                        figure_source_sha256=hashlib.sha256(sources.read_bytes()).hexdigest())
        (run/"coverage.json").write_text(json.dumps(coverage,indent=2))
    return target


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",type=Path)
    args=p.parse_args()
    out=ROOT/"output"
    run=args.run_dir or out/(out/"FINE_LATEST").read_text().strip()
    print(draw(run,*process(run)),flush=True)


if __name__=="__main__":
    main()
