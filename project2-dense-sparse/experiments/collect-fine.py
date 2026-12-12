"""Collect a full-resolution A2 run and check every planned dense/CSR pair."""
import argparse
import csv
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT.parent/"shared"))
from pipeline import build, digest, host, snapshot, test, utc

FIELDS = "study m k n density simd threads band column tile products".split()


def design(cores):
    basis_points = [10,25,50,75,*range(100,1001,100),*range(1250,5001,250),
                    *range(5100,8001,100),*range(8050,9201,50),*range(9225,10001,25)]
    squares = [16,24,32,40,48,56,64,72,80,96,112,128,144,160,192,224,
               256,288,320,352,384,416,448,480,512]
    widths = [128,192,256,384,512,768,1024,1536,2048,2560,3072,3584,4096,
              4608,5120,5632,5888,6144,6400,6656,7168,7680,8192,9216,10240,12288,16384]
    tiles = [8,16,24,32,40,48,56,64,80,96,112,128,144,160,192,224,256,288,320,384,448,512]
    for p in basis_points:
        for band in (0,1):
            yield ("banded_density" if band else "density",384,384,384,p/10000,1,1,band,0,128,1)
    for t in range(1,cores+1):
        for simd in (0,1):
            yield ("scaling",512,512,512,.1,simd,t,0,0,128,1)
    for n in squares:
        yield ("working_set",n,n,n,.1,1,1,0,0,128,1)
        yield ("baseline_scalar",n,n,n,.1,0,1,0,0,128,1)
    for n in widths:
        yield ("working_set",64,1024,n,.1,1,1,0,0,128,1)
    for band in (0,1):
        for column in (0,1):
            for tile in tiles:
                yield ("layout",192,512,512,.1,1,1,band,column,tile,1)
    for d in (.75,.90,.97):
        for band in (0,1):
            yield ("reuse",384,384,384,d,1,1,band,0,128,32)


def planned_keys(plan):
    return {(study,m,k,n,d,"simd" if simd else "scalar",t,"band" if band else "random",
             "column" if column else "row",tile,count)
            for study,m,k,n,d,simd,t,band,column,tile,products in plan
            for count in range(1,products+1)}


def validate(path, planned, rep):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    pairs = {}
    triads = 0
    for r in rows:
        assert int(r["rep"])==rep and float(r["seconds"])>0 and int(r["loops"])>=1
        if r["study"]=="bandwidth":
            triads+=1
            continue
        key=(r["study"],int(r["m"]),int(r["k"]),int(r["n"]),float(r["density"]),r["isa"],
             int(r["threads"]),r["pattern"],r["b_layout"],int(r["tile"]),int(r["products"]))
        assert float(r["first_product_s"])>0
        assert key in planned and r["format"] not in pairs.setdefault(key,{})
        pairs[key][r["format"]]=r
    assert triads==1 and set(pairs)==planned
    for key,group in pairs.items():
        dense,csr=group["dense"],group["csr"]
        assert dense["nnz"]==csr["nnz"]
        assert math.isclose(float(dense["checksum"]),float(csr["checksum"]),rel_tol=3e-4,abs_tol=2e-3)
        if key[0]=="reuse" and key[-1]>1:
            prev=pairs[(*key[:-1],key[-1]-1)]
            assert all(float(group[f]["seconds"])>float(prev[f]["seconds"]) for f in group)
    return len(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reps",type=int,default=21)
    reps=p.parse_args().reps
    if reps<1: p.error("repetitions must be positive")
    exe,command=build(PROJECT)
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    run=PROJECT/"output"/("fine-"+stamp)
    raw=run/"raw"
    raw.mkdir(parents=True)
    meta=host(exe,command,reps)
    meta["correctness"]=test(exe)
    meta["protocol"]="Matched adjacent format pairs; shuffled pair order and alternating leading format. Reuse records are cumulative checkpoints from a single timed batch per format, density, pattern and repetition."
    plan=list(design(len(meta["topology"].splitlines())-1))
    expected=planned_keys(plan)
    with (run/"design.tsv").open("w",newline="") as stream:
        writer=csv.writer(stream,delimiter="\t")
        writer.writerow(FIELDS)
        writer.writerows(plan)
    snapshot(PROJECT,run)
    (run/"metadata.json").write_text(json.dumps(meta,indent=2))
    print(f"{run.name}: {len(plan)} pairs + triad, {2*len(expected)+1} records per repetition",flush=True)
    for rep in range(1,reps+1):
        path=raw/f"rep-{rep:02d}.csv"
        with path.open("w",newline="") as stream:
            subprocess.run([exe,"fine-sweep",run/"design.tsv",str(rep)],stdout=stream,check=True)
        count=validate(path,expected,rep)
        print(f"Validated repetition {rep}/{reps} ({count} records).",flush=True)
    meta["end_utc"]=utc()
    meta["records_per_repetition"]=count
    meta["timed_series_or_cases_per_repetition"]=2*len(plan)+1
    (run/"metadata.json").write_text(json.dumps(meta,indent=2))
    files=[*raw.glob("*.csv"),run/"design.tsv",run/"metadata.json",run/"source.zip"]
    (run/"manifest.json").write_text(json.dumps({p.relative_to(run).as_posix():digest(p) for p in sorted(files)},indent=2))
    print(run,flush=True)


if __name__=="__main__":
    main()
