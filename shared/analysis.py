"""Reduce independent repetitions and plot pinned evidence. Run via pipeline.py."""
import csv
import hashlib
import json
import math
import textwrap
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter

NAVY, TEAL, ORANGE, LILAC, GREY = "#172e44", "#06756f", "#b65024", "#70529b", "#536676"
COLORS=[TEAL,ORANGE,LILAC,NAVY,"#977119"]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.labelcolor":NAVY,"text.color":NAVY,
                     "axes.edgecolor":"#abb7bf","xtick.color":GREY,"ytick.color":GREY,
                     "axes.axisbelow":True,"pdf.fonttype":42,"savefig.facecolor":"white"})
DESIGN=[
    ["kib","placement"],
    ["study","m","k","n","density","format","isa","threads","pattern","b_layout","tile"],
    ["study","filter","requested","width","target_fpr","requested_load","negative_pct"],
    ["study","keys","workload","strategy","threads"]]


def number(s):
    try: return float(s) if any(x in s.lower() for x in (".","e")) else int(s)
    except ValueError: return s


def write_csv(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader();writer.writerows(rows)


def case_dimensions(idx,rows):
    if idx==1 and "chunk_lines" in rows[0]:
        return ["kib","chunk_lines"]
    if idx==2 and "products" in rows[0]:
        return [*DESIGN[1],"products"]
    return DESIGN[idx-1]


def metrics(idx,rows):
    out=[]
    page_walk=idx==1 and "chunk_lines" in rows[0]
    dimensions=case_dimensions(idx,rows)
    if idx==2:
        dense_pairs={(r["rep"],r["study"],r["density"],r["pattern"],r.get("products",1)):r
                     for r in rows if r["format"]=="dense" and r["study"] in ("density","banded_density","reuse")}
        scalar_bases={(r["rep"],r["format"]):r for r in rows
                      if r["study"]=="scaling" and r["threads"]==1 and r["isa"]=="scalar"}
    sequential={(r["rep"],r["kib"]):1e9*r["seconds"]/r["loads"] for r in rows if page_walk and r["chunk_lines"]==64}
    small={(r["rep"],r["chunk_lines"]):1e9*r["seconds"]/r["loads"] for r in rows if page_walk and r["kib"]==16}
    for r in rows:
        if page_walk:
            latency=1e9*r["seconds"]/r["loads"]
            base=sequential[r["rep"],r["kib"]]
            relative=latency/base
            small_relative=small[r["rep"],r["chunk_lines"]]/sequential[r["rep"],16]
            vals=dict(ns_load=latency,cycles_load=r["thread_cycles"]/r["loads"],relative=relative,
                      interaction_vs_16=relative/small_relative,adjacent_pct=100*r["adjacent_edges"]/(r["lines"]-1))
        elif idx==1:
            match=next(s for s in rows if s["rep"]==r["rep"] and s["kib"]==r["kib"] and s["placement"]=="solo")
            latency=1e9*r["seconds"]/r["loads"]
            vals=dict(ns_load=latency,cycles_load=r["thread_cycles"]/r["loads"],
                      relative=latency/(1e9*match["seconds"]/match["loads"]))
        elif idx==2:
            sec=r["seconds"]/r["loops"]
            vals=dict(ms=1000*sec,gflops=r["ops_per_product"]/sec/1e9,intensity=r["ops_per_product"]/r["modeled_bytes"],
                      footprint_mib=r["modeled_bytes"]/2**20,gb_s=r["modeled_bytes"]/sec/1e9,
                      conversion_ms=1000*r["conversion_s"],actual_density=r["nnz"]/(r["k"]*r["m"]))
            if r["study"] in ("density", "banded_density") and r["format"]=="csr":
                dense=dense_pairs[r["rep"],r["study"],r["density"],r["pattern"],1]
                dense_s=dense["seconds"]/dense["loops"]
                vals["csr_gain"]=dense_s/sec
                vals["one_product_ratio"]=(r["conversion_s"]+sec)/dense_s
                if "first_product_s" in r:
                    vals["measured_one_ratio"]=r["first_product_s"]/dense["first_product_s"]
                if dense_s>sec: vals["reuse_products"]=math.floor(r["conversion_s"]/(dense_s-sec))+1
            if r["study"]=="reuse":
                vals["batch_ms"]=r["seconds"]*1000
                if r["format"]=="csr":
                    dense=dense_pairs[r["rep"],"reuse",r["density"],r["pattern"],r["products"]]
                    vals["measured_batch_ratio"]=r["seconds"]/dense["seconds"]
            if r["study"]=="scaling":
                base=scalar_bases[r["rep"],r["format"]]
                vals["speedup"]=(base["seconds"]/base["loops"])/sec
        elif idx==3:
            vals=dict(mops=r["operations"]/r["seconds"]/1e6,bpe=8*r["table_bytes"]/r["admitted"],
                      build_ms=1000*r["build_s"],load=r["achieved_load"],fail_rate=r["failures"]/r["operations"],
                      evictions_op=r["evictions"]/r["operations"],p95_ns=r["p95_ns"],p99_ns=r["p99_ns"])
            if r["study"]=="lookup":
                vals["fpr"]=r["false_positives"]/r["negative_trials"]
                vals["build_mkeys_s"]=r["admitted"]/r["build_s"]/1e6
                if "empty_median_ns" in r:
                    vals["empty_ns"]=r["empty_median_ns"]
        else:
            rate=r["operations"]/r["seconds"]
            base=next(s for s in rows if s["rep"]==r["rep"] and s["threads"]==1 and s["strategy"]==r["strategy"] and s["keys"]==r["keys"] and s["workload"]==r["workload"])
            speed=rate/(base["operations"]/base["seconds"])
            vals=dict(mops=rate/1e6,speedup=speed,p95_ns=r["p95_ns"],p99_ns=r["p99_ns"],cycles_op=r["worker_thread_cycles"]/r["operations"])
            if r["threads"]>1: vals["effective_fraction"]=(1/speed-1/r["threads"])/(1-1/r["threads"])
        out.append({**{k:r[k] for k in ["rep",*dimensions]},**vals})
    return out


def aggregate(rows,dim):
    groups=defaultdict(list)
    for r in rows:groups[tuple(r[k] for k in dim)].append(r)
    output=[]
    for key,group in sorted(groups.items()):
        val=dict(zip(dim,key))
        for metric in sorted(set().union(*(r.keys() for r in group))-set(dim)-{"rep"}):
            sample=[r[metric] for r in group if metric in r]
            q=np.percentile(sample,[25,50,75])
            val.update({metric:q[1],metric+"_q25":q[0],metric+"_q75":q[2],metric+"_n":len(sample)})
        output.append(val)
    return output


def select(data,**query):
    return [r for r in data if all(r[k]==v for k,v in query.items())]


def one(data,**query):
    result=select(data,**query)
    if len(result)!=1:raise ValueError(f"Expected one case for {query}, found {len(result)}")
    return result[0]


def series(ax,rows,x,y,label,color,scale=1,band=True):
    rows=sorted(rows,key=lambda r:r[x])
    xs=[r[x] for r in rows]
    ax.plot(xs,[r[y]*scale for r in rows],marker="o",ms=4,lw=1.7,color=color,label=label)
    if band:
        ax.fill_between(xs,[r[y+"_q25"]*scale for r in rows],[r[y+"_q75"]*scale for r in rows],color=color,alpha=.13)
    ax.grid(axis="y",alpha=.23)


def style(ax,xlabel,ylabel,legend=True):
    ax.set_xlabel(xlabel);ax.set_ylabel(ylabel);ax.grid(axis="y",alpha=.22)
    if legend:ax.legend(frameon=False,fontsize=8,loc="best",handlelength=1.6)


def para(fig,x,y,s,width=102,size=10):
    fig.text(x,y,textwrap.fill(s,width),ha="left",va="top",fontsize=size,linespacing=1.42,color=NAVY)


class Report:
    def __init__(self,project,run,data,meta):
        self.project,self.run,self.data,self.meta=project,run,data,meta
        self.assets=run/"figures";self.assets.mkdir(exist_ok=True)
        self.pdf=PdfPages(run/"report.pdf",metadata={"Title":project.name,"CreationDate":datetime.fromisoformat(meta["end_utc"])})
        self.index=0
    def page(self,title,hypothesis,plots,conclusion,detail):
        self.index+=1
        fig=plt.figure(figsize=(11,8.5))
        fig.text(.065,.95,self.project.name.upper().replace("-","  /  ")+"     •     ECSE 4320 / 6320",color=TEAL,weight="bold",fontsize=9)
        fig.text(.065,.882,title,fontsize=23,weight="bold",color=NAVY)
        para(fig,.065,.835,hypothesis,121,10)
        a=fig.add_axes([.09,.365,.375,.35]);b=fig.add_axes([.585,.365,.365,.35])
        plots(a,b)
        para(fig,.065,.245,conclusion,118,10.8)
        para(fig,.065,.118,detail,141,8.7)
        self.footer(fig)
        fig.savefig(self.assets/f"{self.index:02d}.png",dpi=140)
        self.pdf.savefig(fig);plt.close(fig)
    def footer(self,fig):
        fig.add_artist(plt.Line2D([.065,.95],[.06,.06],transform=fig.transFigure,color="#c7d1d7",lw=.7))
        fig.text(.065,.033,"RUN  "+self.run.name+"     |     Medians across repetitions; shaded intervals show the middle 50%.",color=GREY,fontsize=8)
        fig.text(.95,.033,str(self.index),ha="right",color=GREY,fontsize=8)
    def primary_caches(self):
        caches=self.meta.get("caches",[])
        if not isinstance(caches,list):
            return []
        cpu=int(self.meta["topology"].splitlines()[1].split(",")[2].split()[0])
        return sorted((c for c in caches if c["type"] in ("data","unified") and int(c["logical_cpu_mask"],16)&(1<<cpu)),
                      key=lambda c:c["level"])
    def methods(self,items):
        self.index+=1
        fig=plt.figure(figsize=(11,8.5))
        fig.text(.065,.95,"METHODS  /  REPRODUCIBILITY",color=TEAL,weight="bold",fontsize=9)
        fig.text(.065,.881,"How to read and repeat the measurements",fontsize=21,weight="bold")
        meta=self.meta
        topo=[line.split(",") for line in meta["topology"].splitlines()[1:]]
        cpu=meta["cpu"]
        try:cpu=json.loads(cpu)["Name"]
        except (ValueError,TypeError,KeyError):cpu=str(cpu).splitlines()[0]
        flags=" ".join(meta["build_command"][1:-3])
        machine=f"{cpu}, {meta['platform']}. {len(topo)} available physical cores and {sum(len(r[2].split()) for r in topo)} logical CPUs. Primary CPU {topo[0][2].split()[0]}. {meta['compiler'].splitlines()[0]}. Flags {flags}."
        info=[("Machine and build",machine),("Placement and repetition",f"{meta['repetitions']} independent, seeded process runs. Worker placement follows the physical-core order in metadata.json. Power policy: {meta.get('power_plan','')}. Background tasks, temperature and turbo frequency could vary."),*items,
              ("AI use and evidence","Codex wrote the implementation, test harness, experiment driver and analysis, and executed the native binaries. Each recorded run passed its automated correctness checks. Student review and independent replication are unverified. Raw repetitions, the build command, source snapshot and SHA-256 manifest accompany the figures.")]
        y=.81
        for heading,body in info:
            fig.text(.065,y,heading,color=TEAL,weight="bold",fontsize=11,va="top")
            para(fig,.065,y-.034,body,133,9.4)
            y-=.04+.022*len(textwrap.wrap(body,133))+.028
        self.footer(fig);self.pdf.savefig(fig);plt.close(fig);self.pdf.close()


def original_smt(book,d):
    sizes=sorted({r["kib"] for r in d})
    get=lambda p,k:one(d,placement=p,kib=k)
    small,big=sizes[0],sizes[-1]
    def plot(a,b):
        for i,p in enumerate(["solo","sibling","separate"]):
            rr=select(d,placement=p);series(a,rr,"kib","ns_load",p,COLORS[i]);series(b,rr,"kib","relative",p,COLORS[i])
        for ax in (a,b):
            ax.set_xscale("log",base=2);ax.set_xticks(sizes,["16 KiB","512 KiB","4 MiB","64 MiB"])
        b.axhline(1,color=GREY,ls=":",lw=1)
        style(a,"Private footprint per thread","ns per dependent load");style(b,"Private footprint per thread","Time / paired solo time")
    best=max(select(d,placement="sibling"),key=lambda r:r["relative"])
    book.page("Where SMT changes pointer-chase latency",
        "Prediction. Increasing a random chain's footprint should raise latency. Placing a second chase on the same physical core should change the penalty relative to a peer on a separate core.",plot,
        f"Solo latency rose from {get('solo',small)['ns_load']:.2f} ns at 16 KiB to {get('solo',big)['ns_load']:.1f} ns at 64 MiB. The largest paired sibling/solo ratio was {best['relative']:.2f}× at {best['kib']:,} KiB. At that same footprint the separate-core ratio was {get('separate',best['kib'])['relative']:.2f}×.",
        "One 32-bit next-index load determines the next address. The same primary core and within-repetition permutation are used for every placement.")
    def control(a,b):
        for i,p in enumerate(["solo","sibling","separate"]):
            series(a,select(d,placement=p),"kib","cycles_load",p,COLORS[i])
        a.set_xscale("log",base=2);a.set_xticks(sizes,["16 KiB","512 KiB","4 MiB","64 MiB"])
        style(a,"Private footprint per thread","OS-charged cycles / load")
        ix=np.arange(len(sizes))
        for i,p in enumerate(["sibling","separate"]):
            b.bar(ix+(i-.5)*.34,[(get(p,k)["relative"]-1)*100 for k in sizes],.32,label=p,color=COLORS[i+1])
        b.axhline(0,color=GREY,lw=.7);b.set_xticks(ix,["16 KiB","512 KiB","4 MiB","64 MiB"])
        style(b,"Private footprint per thread","Time change from paired solo (%)")
    book.page("Core placement and shared resources",
        "Prediction. A peer can compete for private-cache capacity and execution resources on an SMT core. A peer on another core can still compete in shared cache and memory.",control,
        f"At 512 KiB the primary thread used {get('solo',512)['cycles_load']:.1f} charged cycles/load solo and {get('sibling',512)['cycles_load']:.1f} with its sibling active. At 64 MiB the sibling changed elapsed time by {(get('sibling',big)['relative']-1)*100:+.1f}%. Both streams use private arrays, so they can contend without writing shared data.",
        "Windows QueryThreadCycleTime supplies charged cycles. Frequency changes, shared lower-level resources and OS scheduling limit causal attribution.")
    hierarchy=", ".join(f"L{c['level']} {c['bytes']/1024:g} KiB" for c in book.primary_caches())
    book.methods([("Cache hierarchy and timing",f"Primary-core cache information: {hierarchy or 'see metadata.json'}. Each randomized chain is traversed before timing. One warm calibration sets the measured load count. Allocation, initialization and worker startup precede timing."),("Correctness and benchmark pitfall","Test walks visit each index once and return to the starting index. Independent loads or a linear scan could overlap misses and activate prefetching. The benchmark instead follows one dependency chain and consumes its final index.")])


def os_cpu(book,d):
    if "placement" in d[0]:
        return original_smt(book,d)
    widths=[1,4,16,64]
    names={1:"1 line (shuffled)",4:"4 lines",16:"16 lines",64:"64 lines (sequential)"}
    colors={1:ORANGE,4:LILAC,16:NAVY,64:TEAL}
    def point(kib,width):
        return one(d,kib=kib,chunk_lines=width)
    def footprint_axis(ax):
        ax.set_xscale("log",base=2)
        ax.set_xticks([16,64,512,4096,16384,65536],["16 K","64 K","512 K","4 M","16 M","64 M"])
        for cache in book.primary_caches():
            ax.axvline(cache["bytes"]/1024,ls=":",lw=.8,color=GREY,zorder=0)
    def capacity(a,b):
        for width in widths:
            rows=select(d,chunk_lines=width)
            series(a,rows,"kib","ns_load",names[width],colors[width])
            series(b,rows,"kib","relative",names[width],colors[width])
        footprint_axis(a);footprint_axis(b)
        a.set_yscale("log",base=2);a.set_yticks([1,2,4,8,16,32],["1","2","4","8","16","32"])
        b.axhline(1,color=GREY,ls="--",lw=.8,zorder=0)
        style(a,"Active footprint (KiB or MiB)","Time per dependent load (ns)")
        style(b,"Active footprint (KiB or MiB)","Time / paired sequential time",False)
    low=point(16,1); high=point(65536,1); sequential=point(65536,64)
    cache_names=", ".join(f"L{c['level']} {c['bytes']/1024:g} KiB" for c in book.primary_caches())
    book.page("When predictable addresses start to pay",
        "A sequential walk gives the CPU a predictable next address. We expected that advantage to grow as the data outgrew the private caches. Each treatment visits the same lines in the same page order.",
        capacity,
        f"At 16 KiB, single-line shuffling took {low['relative']:.2f}× the sequential time. At 64 MiB, a load took {high['ns_load']:.2f} ns shuffled and {sequential['ns_load']:.2f} ns sequential. The median paired penalty was {high['relative']:.2f}× (middle half {high['relative_q25']:.2f}–{high['relative_q75']:.2f}×). The penalty grew {high['interaction_vs_16']:.2f}× relative to the 16 KiB condition within repetitions.",
        f"Dotted lines mark the primary core's reported cache capacities ({cache_names or 'see metadata'}). Curves measure access order with the hardware in its as-found state. OS-reported cache sizes are reference points.")
    def chunks(a,b):
        for kib,color,label in [(16,TEAL,"16 KiB"),(512,LILAC,"512 KiB"),(4096,NAVY,"4 MiB"),(65536,ORANGE,"64 MiB")]:
            series(a,select(d,kib=kib),"chunk_lines","ns_load",label,color)
        a.set_xscale("log",base=2);a.set_xticks(widths,["1","4","16","64"])
        a.set_yscale("log",base=2);a.set_yticks([1,2,4,8,16,32],["1","2","4","8","16","32"])
        style(a,"Contiguous lines per shuffled chunk","Time per dependent load (ns)")
        for width in (1,64):
            series(b,select(d,chunk_lines=width),"kib","cycles_load",names[width],colors[width])
        footprint_axis(b)
        style(b,"Active footprint (KiB or MiB)","OS-charged cycles per load")
    four=point(65536,4)
    book.page("Four adjacent lines recover most of the gap",
        "Each 4 KiB page contains 64 cache lines. We shuffled chunks within the page and kept the lines inside each chunk consecutive. A single 64-line chunk traverses the page sequentially.",
        chunks,
        f"At 64 MiB, increasing the chunk from one to four lines cut median latency from {high['ns_load']:.2f} to {four['ns_load']:.2f} ns. A four-line chunk spans just 256 bytes. At 16 KiB every width stayed between {min(point(16,w)['ns_load'] for w in widths):.2f} and {max(point(16,w)['ns_load'] for w in widths):.2f} ns. Once the ring fits in L1, predictable order offers little additional benefit.",
        "Shuffling all lines across the buffer would change page order and address-translation locality. The page-local design holds that order fixed. The cycle plot uses the Windows thread-cycle charge.")
    audit=book.run/"supplement"/"mlc"/"assessment.json"
    control="The native benchmark does not change hardware prefetch settings. It measures sensitivity to access order. Cache hit rates and prefetch traffic were not collected."
    if audit.exists():
        check=json.loads(audit.read_text())
        control=(f"Intel MLC {check['version']} ran elevated. All {check['driver_requested_trials']} driver-requested trials reported that the driver was not open and settings were left as found. The transcripts provide no verified prefetch-off condition. The native experiment establishes an access-order effect; its attribution to hardware prefetching remains indirect.")
    book.methods([("Protocol and correctness","One pinned thread reused one allocation per size. Two warm laps preceded 8,388,608 dependent loads per cell. Chunk widths rotated through all four time slots in each block of four repetitions. Tests checked full coverage, page sequence, chunk contiguity and closure."),
                  ("Hardware prefetch control",control)])


def matrix(book,d):
    density=select(d,study="density")
    csr=select(density,format="csr")
    def bracket(metric,winning):
        seq=sorted(csr,key=lambda r:r["density"])
        for l,r in zip(seq,seq[1:]):
            if winning(l[metric]) and not winning(r[metric]):
                return f"between {100*l['density']:g}% and {100*r['density']:g}%"
        return "outside the sampled winning-to-losing intervals"
    def cross(a,b):
        for i,f in enumerate(["dense","csr"]):
            series(a,select(density,format=f),"density","ms",f.upper(),COLORS[i])
        a.set_xscale("log");a.set_yscale("log");a.set_xticks([.001,.01,.1,1],["0.1%","1%","10%","100%"])
        ordered=sorted(csr,key=lambda r:r["density"])
        for l,r in zip(ordered,ordered[1:]):
            if l["csr_gain"]>1>=r["csr_gain"]:
                a.axvspan(l["density"],r["density"],color=LILAC,alpha=.24,label="Crossover bracket")
                break
        style(a,"Requested nonzero density","Kernel time per product (ms)")
        series(b,csr,"density","one_product_ratio","Convert once + one CSR product",ORANGE)
        b.axhline(1,ls="--",lw=1,color=NAVY,label="One dense product");b.xaxis.set_major_formatter(PercentFormatter(1))
        style(b,"Requested nonzero density","End-to-end time / dense time")
    mid=one(csr,density=.75); low=one(csr,density=.1)
    reuse=mid.get("reuse_products")
    reuse_text=f"{reuse:g} products" if reuse is not None else "no finite reuse in the sampled repetitions"
    book.page("When CSR pays for conversion",
        "Prediction. Skipping zero entries should pay at low density. At high density the CSR index stream and the initial conversion can erase the gain.",cross,
        f"On the 384³ product, the median paired kernel gain crossed 1× {bracket('csr_gain',lambda v:v>1)} density. Including conversion moved the one-product crossing {bracket('one_product_ratio',lambda v:v<1)}. At 10% density the CSR kernel was {low['csr_gain']:.2f}× faster. At 75%, the median amortization threshold was {reuse_text} among winning repetitions.",
        "The curves use identical within-repetition matrices and single-thread SIMD. Break-even intervals use measured sample points. Narrower transitions and other matrix shapes can differ.")
    scale=select(d,study="scaling"); n=max(r["threads"] for r in scale)
    def scaling(a,b):
        for ax,f in zip((a,b),("dense","csr")):
            for i,isa in enumerate(("scalar","simd")):
                series(ax,select(scale,format=f,isa=isa),"threads","speedup",isa.upper(),COLORS[i])
            ax.set_xticks(sorted({r["threads"] for r in scale}));style(ax,"Pinned physical cores",f"{f.upper()} speedup / one scalar worker")
    def sg(f,isa,t): return one(scale,format=f,isa=isa,threads=t)["speedup"]
    book.page("SIMD and worker scaling",
        "Prediction. Contiguous FP32 vectors should improve a one-core product. Additional workers should help when each worker gets enough rows to offset dispatch and shared-resource costs.",scaling,
        f"On 512³ inputs at 10% density, one-core SIMD gained {sg('dense','simd',1):.2f}× for dense and {sg('csr','simd',1):.2f}× for CSR over each scalar baseline. At {n} workers, scalar-only gains were {sg('dense','scalar',n):.2f}× and {sg('csr','scalar',n):.2f}×. Combining SIMD and workers yielded {sg('dense','simd',n):.2f}× and {sg('csr','simd',n):.2f}×, respectively.",
        "The compiler's automatic vectorizer is disabled. SIMD uses explicit AVX2/FMA and a scalar tail. Worker threads partition rows; scheduling and dispatch are included in each product.")
    working=select(d,study="working_set")
    bw=one(d,study="bandwidth")["gb_s"];peak=80.
    def roof(a,b):
        for i,f in enumerate(("dense","csr")):
            rr=select(working,format=f)
            series(a,rr,"footprint_mib","gflops",f.upper(),COLORS[i])
            b.scatter([r["intensity"] for r in rr],[r["gflops"] for r in rr],label=f.upper(),c=COLORS[i],s=30,marker=["o","^"][i])
        for cache in book.primary_caches():a.axvline(cache["bytes"]/2**20,lw=.65,ls=":",color=GREY)
        a.set_xscale("log");style(a,"Modeled active data (MiB)","Native GFLOP/s")
        grid=np.geomspace(.3,130,150);b.plot(grid,np.minimum(peak,grid*bw),color=NAVY,ls="--",lw=1.25,label="Single-core model")
        b.set_xscale("log");b.set_yscale("log");style(b,"Modeled FLOPs / byte","Achieved native GFLOP/s")
    large=[one(working,format=f,m=64,n=8192)["gflops"] for f in ("dense","csr")]
    book.page("Working sets and the single-core roofline",
        "Prediction. Larger active arrays should reduce cache reuse. Sparse matrix multiplication also trades arithmetic for index and RHS traffic, so native FLOP/s can fall even as runtime improves.",roof,
        f"The streaming triad measured {bw:.1f} GB/s. With a conditional 80 GFLOP/s peak, the modeled ridge is {peak/bw:.1f} FLOPs/byte. At 64 × 1,024 × 8,192 the kernels reached {large[0]:.1f} dense and {large[1]:.1f} CSR GFLOP/s. The dense RHS alone occupies 32 MiB. Repeated RHS visits and tiling can lower achieved throughput.",
        "Dotted lines mark this primary core's L1 data, L2 and L3 capacities. The byte model counts one compulsory pass. Warm data can exceed a DRAM-only bound; actual traffic and cache misses were not measured.")
    layout=select(d,study="layout")
    def lay(a,b):
        for ax,f in zip((a,b),("dense","csr")):
            for i,(pat,rhs) in enumerate((("random","row"),("band","row"),("random","column"),("band","column"))):
                series(ax,select(layout,format=f,pattern=pat,b_layout=rhs),"tile","ms",pat+" / "+rhs,COLORS[i],band=False)
            ax.set_yscale("log");ax.set_xscale("log",base=2);ax.set_xticks([32,128,512],["32","128","512"])
            style(ax,"Inner tile width (FP32 elements)",f"{f.upper()} kernel time (ms)")
    lr=lambda f,p,b:one(layout,format=f,pattern=p,b_layout=b,tile=128)["ms"]
    book.page("What a gather costs",
        "Prediction. Explicit vector instructions can lose much of their benefit when they gather across strided RHS columns. A banded sparse A can change locality even at similar nonzero density.",lay,
        f"At tile width 128, column-major B took {lr('dense','random','column')/lr('dense','random','row'):.2f}× as long for dense and {lr('csr','random','column')/lr('csr','random','row'):.2f}× for random CSR as the corresponding row-major kernel. With row-major B, banded/random CSR runtime was {lr('csr','band','row')/lr('csr','random','row'):.2f}×. Data layout changed the work of each vector load.",
        "C is always row-major. The column-major B representation was prepared before timing. The band has a fixed rounded width; random nonzero counts vary. Raw data records actual nnz.")
    book.methods([("Validation and timing","A separate FP64 triple loop checks odd shapes, scalar tails, zero/full matrices, tiled gathers, both formats and multiworker partitions. Warmed batches target 24 ms. Each call includes clearing C. Format conversion is timed independently."),("Roofline assumptions","The compute estimate assumes two 256-bit FP32 FMAs per cycle, eight lanes, two operations per lane and a 2.5 GHz scenario. FP32 triad uses 96 MiB and one worker. The intensity model counts one pass over A, B and C. Dense and CSR native FLOP counts differ.")])


def membership(book,d):
    million=select(d,study="lookup",requested=1000000)
    standard={"bloom":{"target_fpr":.01},"xor":{"width":12},"cuckoo":{"width":12}}
    kinds=["bloom","xor","cuckoo"]
    def standard_case(kind,size=1000000,share=90):
        return one(d,study="lookup",requested=size,filter=kind,negative_pct=share,**standard[kind])
    def accuracy(a,b):
        for i,k in enumerate(kinds):
            rr=select(million,filter=k,negative_pct=0)
            series(a,rr,"bpe","fpr",k.title(),COLORS[i],scale=100)
        a.set_yscale("log");style(a,"Resident table bits / admitted key","Measured false positives (%)")
        xx=np.arange(3)
        for i,k in enumerate(kinds):
            sizes=[100000,1000000,5000000]
            b.bar(xx+(i-1)*.25,[standard_case(k,n)["build_ms"] for n in sizes],.24,label=k.title(),color=COLORS[i])
        b.set_yscale("log");b.set_xticks(xx,["100k","1M","5M"]);style(b,"Requested keys","Build time (ms)")
    x,c,b=[standard_case(k) for k in ("xor","cuckoo","bloom")]
    book.page("Space, false positives and construction cost",
        "Prediction. Wider fingerprints should reduce false positives at a space cost. Static XOR construction should pay an up-front cost to encode a fixed set.",accuracy,
        f"At one million keys, 12-bit XOR used {x['bpe']:.2f} bits/key with {100*x['fpr']:.4f}% false positives. Cuckoo used {c['bpe']:.2f} bits/key with {100*c['fpr']:.4f}%. The 1% Bloom configuration reached {100*b['fpr']:.3f}%. These are distinct accuracy levels; comparing only table size would conceal that difference.",
        "Left panel uses independent negatives and the full precision sweep. Build-time panel uses the 1% Bloom configuration and 12-bit XOR/Cuckoo. Bytes exclude scratch storage and allocator overhead.")
    def mixplot(a,b):
        for i,k in enumerate(kinds):
            rr=select(million,filter=k,**standard[k]);series(a,rr,"negative_pct","mops",k.title(),COLORS[i])
            series(b,rr,"negative_pct","p99_ns",k.title(),COLORS[i])
        for ax in (a,b):ax.set_xticks([0,50,90])
        style(a,"Negative lookup share (%)","Million lookups / second");style(b,"Negative lookup share (%)","p99 individual lookup (ns)")
    book.page("Lookups as the negative share rises",
        "Prediction. Bloom misses can stop after an unset bit. Cuckoo misses can require two candidate buckets. XOR performs three table probes for either answer.",mixplot,
        f"With 90% negatives at one million keys, Bloom, XOR and Cuckoo sustained {b['mops']:.1f}, {x['mops']:.1f} and {c['mops']:.1f} million queries/s. Their median run-level p95/p99 latencies were {b['p95_ns']:.0f}/{b['p99_ns']:.0f}, {x['p95_ns']:.0f}/{x['p99_ns']:.0f} and {c['p95_ns']:.0f}/{c['p99_ns']:.0f} ns. Batch throughput and isolated lookup latency measure different access patterns.",
        (f"Separate tail pass, every 17th query. The XOR empty bracket measured {x['empty_ns']:.0f} ns during calibration under different clock conditions. Subtracting that value from warmed samples would be misleading." if "empty_ns" in x else "Separate tail pass, every 17th query. The steady clock quantizes many measured lookups to a 100 ns step on the pilot host."))
    def sizeplot(a,b):
        for i,k in enumerate(kinds):
            rr=select(d,study="lookup",filter=k,negative_pct=90,**standard[k])
            series(a,rr,"requested","mops",k.title(),COLORS[i]);series(b,rr,"requested","p95_ns",k.title(),COLORS[i])
        for ax in (a,b):ax.set_xscale("log");ax.set_xticks([1e5,1e6,5e6],["100k","1M","5M"])
        style(a,"Requested keys","Million lookups / second");style(b,"Requested keys","p95 individual lookup (ns)")
    big=standard_case("xor",5000000);small=standard_case("xor",100000)
    book.page("A larger table changes the price of a probe",
        "Prediction. Growing the table and query pool should reduce cache locality, especially for queries that need several unrelated table positions.",sizeplot,
        f"At 90% negatives, XOR moved from {small['mops']:.1f} million queries/s at 100k keys to {big['mops']:.1f} million/s at 5M. A 12-bit XOR table occupies about {big['bpe']*5e6/8/2**20:.1f} MiB at the larger size. Extra latency is consistent with reduced cache locality, although these runs do not isolate miss counts or separate the key stream's footprint.",
        f"Every size uses 250k queries per mix. At 1M keys the 1% Bloom configuration inserted {b['build_mkeys_s']:.1f} million keys/s including table allocation.")
    updates=select(d,study="insert_window")
    def dynamics(a,b):
        for i,op in enumerate(("insert_window","delete_window")):
            series(a,select(d,study=op),"requested_load","mops",op.split("_")[0].title(),COLORS[i])
        series(b,updates,"requested_load","evictions_op","Attempted evictions",LILAC)
        for ax in (a,b):ax.xaxis.set_major_formatter(PercentFormatter(1))
        style(a,"Requested final occupancy","Million attempts / second");style(b,"Requested final occupancy","Evictions / insertion attempt")
    lo=one(updates,requested_load=.5);hi=one(updates,requested_load=.98)
    book.page("Insertion near Cuckoo capacity",
        "Prediction. Near-full buckets should require longer relocation chains. A bounded insertion budget can reject new keys before the requested occupancy is reached.",dynamics,
        f"From the 50% to 98% requested load, median insertion speed fell from {lo['mops']:.1f} to {hi['mops']:.2f} million attempts/s. At the high setting, {100*hi['fail_rate']:.2f}% of attempts in the final window failed, with {hi['evictions_op']:.1f} evictions per attempt and {100*hi['load']:.2f}% achieved occupancy. An unsuccessful insertion rolls back its partial chain.",
        "Update experiments use 200k attempted keys, four-slot buckets, 12-bit fingerprints and a 256-kick cap. Insert windows cover the final 5% of attempts; delete windows remove 5% of known members.")
    book.methods([("Accuracy and space","A bijective 64-bit mixer maps disjoint integer ranges to members and independent negatives. Every admitted key is rechecked. Each repetition uses one million negative tests per configuration. Raw FP counts and denominators support exact recomputation."),("Correctness and API limits","The static XOR table is rebuilt for a changed set. Bloom supports insertion and lookup. Cuckoo deletion requires a known live key. Tests force failed evictions, check survivors after rollback and after deletion, and check packed 8-, 12- and 16-bit boundaries.")])


def concurrency(book,d):
    n=max(r["threads"] for r in d); work=["lookup","insert","erase","mixed"]
    sample=select(d,study="table",keys=100000)
    def get(k,s,t=n):return one(sample,workload=k,strategy=s,threads=t)
    def scaling(a,b):
        for ax,s in zip((a,b),("coarse","striped")):
            for i,k in enumerate(work):series(ax,select(sample,strategy=s,workload=k),"threads","mops",k.title(),COLORS[i])
            ax.set_xticks(sorted({r["threads"] for r in sample}));style(ax,"Pinned physical cores",f"{s.title()} lock throughput (Mops/s)")
    coarse,striped=get("mixed","coarse"),get("mixed","striped")
    book.page("What striping changes at 100,000 keys",
        "Prediction. Distributing independent keys across 64 locks should improve throughput as cores are added. A global mutex should serialize even read-only lookups.",scaling,
        f"At {n} cores, the 70/30 workload reached {coarse['mops']:.1f} Mops/s with one mutex and {striped['mops']:.1f} Mops/s with 64 stripes, a {striped['mops']/coarse['mops']:.1f}× ratio of medians. Against each strategy's one-core time, median paired speedups were {coarse['speedup']:.2f}× and {striped['speedup']:.2f}×. Insert-only also incurs chain allocation and growth.",
        "Every strategy uses identical buckets, key streams and operation mixes per repetition. Inserts target absent keys. The erase workload performs 80% novel erases and 20% lookups.")
    def sizes(a,b):
        for i,s in enumerate(["coarse","striped"]):
            rr=select(d,study="table",threads=n,strategy=s,workload="mixed")
            series(a,rr,"keys","mops",s.title(),COLORS[i]);series(b,rr,"keys","p99_ns",s.title(),COLORS[i],scale=.001)
        for ax in (a,b):ax.set_xscale("log");ax.set_xticks([1e4,1e5,1e6],["10k","100k","1M"])
        style(a,"Preloaded keys",f"{n}-core throughput (Mops/s)");style(b,"Preloaded keys",f"{n}-core p99 latency (µs)")
    def val(s,keys):return one(d,study="table",strategy=s,workload="mixed",threads=n,keys=keys)
    book.page("Dataset size and the tail of a lock wait",
        "Prediction. A larger table can require more cache misses while the lock is held. Lock contention and memory access can both appear in operation-level tail latency.",sizes,
        f"At {n} cores and 100k keys, the median run-level p95/p99 was {coarse['p95_ns']/1000:.1f}/{coarse['p99_ns']/1000:.1f} µs with one mutex and {striped['p95_ns']/1000:.1f}/{striped['p99_ns']/1000:.1f} µs with striping. On the 1M-key mixed workload the striped table completed {val('striped',1000000)['mops']:.1f} Mops/s, versus {val('striped',10000)['mops']:.1f} Mops/s at 10k keys.",
        "Each mixed run measures 180,000 operations and samples every 64th. The tail includes lock acquisition, table access and timer overhead. The raw CSV retains the number of latency samples.")
    def contention(a,b):
        for i,(k,s) in enumerate((("mixed","coarse"),("mixed","striped"),("hot","coarse"),("hot","striped"))):
            series(a,select(sample,strategy=s,workload=k),"threads","speedup",k+" / "+s,COLORS[i],band=False)
        for i,s in enumerate(["packed","padded"]):
            series(b,select(d,study="sharing",strategy=s),"threads","mops",s.title(),COLORS[i])
        for ax in (a,b):ax.set_xticks(sorted({r["threads"] for r in sample}))
        style(a,"Pinned physical cores","Speedup / same one-core strategy");style(b,"Pinned physical cores","Million atomic increments / second")
    pr=one(d,study="sharing",strategy="padded",threads=n)["mops"]/one(d,study="sharing",strategy="packed",threads=n)["mops"]
    book.page("A hot key and a shared cache line",
        "Prediction. A single hot key should defeat striping. Independent counters can also interfere when different cores repeatedly write the same cache line.",contention,
        f"The striped hot-key run reached {get('hot','striped')['speedup']:.2f}× its one-core throughput at {n} cores. For uniform mixed keys, the {striped['speedup']:.2f}× speedup implies an effective serial fraction of {striped['effective_fraction']:.2f} using Amdahl's inversion. Padding private counters raised aggregate throughput by {pr:.1f}× at {n} cores, consistent with less cache-line ownership traffic.",
        "Effective fraction = (1/S − 1/N) / (1 − 1/N). Lock contention, hybrid cores and dispatch violate the fixed-cost model. The counter microbenchmark changes only spacing; coherence traffic was inferred.")
    tsan=book.meta["thread_sanitizer"]["status"]
    race="ThreadSanitizer passed the stress harness." if tsan=="passed" else "ThreadSanitizer could not link on the acquisition host; metadata contains the compiler diagnostic."
    book.methods([("Shared state and synchronization","Each bucket belongs to one stripe. All accesses lock its mutex, and every operation takes exactly one mutex. Values are copied under the lock, so erases and vector reallocation cannot invalidate any caller reference. Workers join before destruction."),("Correctness and counters",race+" Randomized per-key operations match reference maps, and contested insert/erase phases have exactly one winner per key. Windows records summed worker cycle charges. LLC misses and coherence transfers were not directly measured.")])
    

def process_run(project,run):
    manifest=json.loads((run/"manifest.json").read_text())
    for name,expected in manifest.items():
        if hashlib.sha256((run/name).read_bytes()).hexdigest()!=expected:
            raise ValueError(f"Evidence hash mismatch for {name}")
    meta=json.loads((run/"metadata.json").read_text())
    idx=int(project.name[7])
    rows=[]
    for name in sorted(k for k in manifest if k.startswith("raw/")):
        with (run/name).open(newline="") as stream:
            rows.extend({k:number(v) for k,v in row.items()} for row in csv.DictReader(stream))
    dims=case_dimensions(idx,rows)
    derived=metrics(idx,rows); summary=aggregate(derived,dims)
    processed=run/"processed";processed.mkdir(exist_ok=True)
    write_csv(processed/"per-repetition.csv",derived)
    write_csv(processed/"summary.csv",summary)
    return meta,derived,summary


def render(project,run):
    meta,derived,summary=process_run(project,run)
    idx=int(project.name[7])
    book=Report(project,run,summary,meta)
    [os_cpu,matrix,membership,concurrency][idx-1](book,summary)
    info={"run":run.name,"raw_rows":len(derived),"distinct_cases":len(summary),"repetitions":meta["repetitions"],
          "plotted_values":"processed/summary.csv","replicate_metrics":"processed/per-repetition.csv",
          "report_pages":book.index,"numpy":np.__version__,"matplotlib":matplotlib.__version__}
    (run/"coverage.json").write_text(json.dumps(info,indent=2))
    print(f"{project.name}: {len(derived)} rows, {len(summary)} cases, {book.index} report pages.")




