"""Build, validate, acquire and reproduce one Track A project."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
FLAGS = ["-std=c++20", "-O3", "-DNDEBUG", "-Wall", "-Wextra", "-pthread"]
NAMES = ["project1-os-cpu", "project2-dense-sparse", "project3-membership", "project4-concurrency"]


def utc():
    return datetime.now(timezone.utc).isoformat()


def info(command):
    try:
        return subprocess.run(command, text=True, capture_output=True, check=True, timeout=45).stdout.strip()
    except (OSError, subprocess.SubprocessError) as error:
        return f"Unavailable ({error})"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(project):
    compiler = os.environ.get("CXX", "g++")
    flags = FLAGS.copy()
    if project.name == NAMES[1]:
        flags += ["-mavx2", "-mfma", "-fno-tree-vectorize", "-ffp-contract=off"]
    build_root = Path(os.environ.get("ACS_BUILD_DIR", project / "build")).resolve() / project.name
    build_root.mkdir(exist_ok=True, parents=True)
    exe = build_root / ("bench.exe" if os.name == "nt" else "bench")
    command = [compiler, *flags, str(project / "src/main.cpp"), "-o", str(exe)]
    subprocess.run(command, check=True)
    return exe, command


def windows_cache():
    import ctypes as ct
    from ctypes import wintypes as wt
    class Cache(ct.Structure):
        _fields_ = [("level", ct.c_ubyte), ("ways", ct.c_ubyte), ("line", wt.WORD),
                    ("size", wt.DWORD), ("kind", ct.c_int)]
    class Details(ct.Union):
        _fields_ = [("cache", Cache), ("reserved", ct.c_ulonglong * 2)]
    class Info(ct.Structure):
        _fields_ = [("mask", ct.c_size_t), ("relation", ct.c_int), ("details", Details)]
    size = wt.DWORD()
    api = ct.windll.kernel32.GetLogicalProcessorInformation
    api(None, ct.byref(size))
    records = (Info * (size.value // ct.sizeof(Info)))()
    if not api(ct.byref(records), ct.byref(size)):
        raise ct.WinError()
    return [dict(level=r.details.cache.level, bytes=r.details.cache.size,
                 type=["unified", "instruction", "data", "trace"][r.details.cache.kind],
                 line_bytes=r.details.cache.line, logical_cpu_mask=hex(r.mask))
            for r in records if r.relation == 2]


def host(exe, command, reps):
    data = dict(start_utc=utc(), platform=platform.platform(), machine=platform.machine(),
                python=sys.version, compiler=info([command[0], "--version"]), build_command=command,
                repetitions=reps, topology=info([str(exe), "host"]), executable_sha256=digest(exe),
                perf_counter_resolution_s=time.get_clock_info("perf_counter").resolution,
                placement="Main thread pinned to first core. Workers use one logical CPU per core in topology order.",
                frequency_control="Existing system power policy, turbo and background activity uncontrolled.")
    if os.name == "nt":
        ps = ["powershell", "-NoProfile", "-Command"]
        data.update(cpu=info(ps+["Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed | ConvertTo-Json -Compress"]),
                    memory_bytes=info(ps+["(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"]),
                    power_plan=info(["powercfg", "/getactivescheme"]), caches=windows_cache(),
                    cycle_source="QueryThreadCycleTime, OS-charged cycles. No hardware LLC or coherence events collected.")
    else:
        data.update(cpu=info(["lscpu"]), caches=info(["lscpu","-C"]),
                    power_plan=info(["cat","/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"]),
                    cycle_source="Cycle fields are zero on Linux. This runner has no Linux PMU backend.")
    return data


def snapshot(project, run):
    sources = [*project.glob("src/*"), *project.glob("tests/*"), *project.glob("experiments/*"),
               project/"Makefile", *project.glob("requirements.txt"), *ROOT.glob("shared/*.hpp"), *ROOT.glob("shared/*.py")]
    with zipfile.ZipFile(run / "source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for source in sorted(set(sources)):
            if source.is_file():
                archive.write(source, source.relative_to(ROOT))


def test(exe):
    out = subprocess.run([str(exe), "test"], text=True, capture_output=True, check=True)
    if out.stdout.strip() != "PASS":
        raise RuntimeError("Correctness checks did not complete")
    return out.stdout.strip()


def race_check(project, exe, command):
    tsan = exe.with_name("tsan" + exe.suffix)
    compile_cmd = [command[0], *FLAGS, "-O1", "-g", "-fsanitize=thread", str(project/"src/main.cpp"), "-o", str(tsan)]
    probe = subprocess.run(compile_cmd, text=True, capture_output=True)
    if probe.returncode:
        return {"status":"unavailable","compiler_diagnostic":probe.stderr.strip()}
    result = subprocess.run([str(tsan), "test"], text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError("ThreadSanitizer check failed: "+result.stderr)
    return {"status":"passed","result":result.stdout.strip()}


def atomic_text(path, value):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        f.write(value)
    os.replace(f.name, path)


def validate_raw(path, number, threads, rep):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    page_walk = number==1 and bool(rows) and "chunk_lines" in rows[0]
    density_cases = 78 if number == 2 and any(r["study"] == "banded_density" for r in rows) else 18
    expected = [40 if page_walk else 12, density_cases + 4*threads + 12 + 24 + 1, 55, 28*threads][number-1]
    if len(rows)!=expected or any(int(r["rep"])!=rep or float(r["seconds"])<=0 for r in rows):
        raise ValueError(f"Incomplete or invalid {path.name}: {len(rows)} rows, expected {expected}")
    dimensions = [
        ["kib","chunk_lines"] if page_walk else ["kib","placement"],
        ["study","m","k","n","density","format","isa","threads","pattern","b_layout","tile"],
        ["study","filter","requested","width","target_fpr","requested_load","negative_pct"],
        ["study","keys","workload","strategy","threads"],
    ][number-1]
    keys = {tuple(r[d] for d in dimensions) for r in rows}
    if len(keys)!=expected:
        raise ValueError(f"Duplicate cases in {path.name}")
    if page_walk:
        sizes=(16,32,64,512,1024,2048,4096,16384,32768,65536)
        planned={(str(size),str(width)) for size in sizes for width in (1,4,16,64)}
        if keys!=planned:
            raise ValueError(f"Unexpected footprint or chunk width in {path.name}")
    return keys


def acquire(project, exe, command, reps):
    number=NAMES.index(project.name)+1
    out=project/"output"
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    run=out/stamp
    raw=run/"raw"
    raw.mkdir(parents=True)
    metadata=host(exe, command, reps)
    if number==1:
        metadata["experiment"]="Page-local access order and cache capacity"
        metadata["prefetch_control"]="Native process left hardware settings as found; no MSR readback."
    metadata["correctness"]=test(exe)
    if number==4:
        metadata["thread_sanitizer"]=race_check(project,exe,command)
    (run/"metadata.json").write_text(json.dumps(metadata,indent=2))
    snapshot(project,run)
    core_count=len(metadata["topology"].splitlines())-1
    thread_counts=len(set([1,core_count]+[2**i for i in range(1,core_count.bit_length()) if 2**i<core_count]))
    first=None
    for rep in range(1,reps+1):
        path=raw/f"rep-{rep:02d}.csv"
        with path.open("w",newline="") as target:
            subprocess.run([str(exe),"run",str(rep)],stdout=target,check=True)
        keys=validate_raw(path,number,thread_counts,rep)
        if first is not None and first!=keys:
            raise RuntimeError("Repetition design mismatch")
        first=keys
        print(f"{project.name} completed repetition {rep}/{reps}",flush=True)
    metadata["end_utc"]=utc()
    (run/"metadata.json").write_text(json.dumps(metadata,indent=2))
    evidence=[*raw.glob("*.csv"),run/"metadata.json",run/"source.zip"]
    (run/"manifest.json").write_text(json.dumps({str(p.relative_to(run).as_posix()):digest(p) for p in sorted(evidence)},indent=2))
    atomic_text(out/"LATEST",stamp+"\n")
    return run


def main():
    p=argparse.ArgumentParser()
    p.add_argument("project",choices=NAMES)
    p.add_argument("action",choices=["build","test","benchmark","plots","reproduce","all"])
    p.add_argument("--reps",type=int)
    p.add_argument("--run-dir",type=Path)
    a=p.parse_args()
    if a.reps is None: a.reps=8 if a.project==NAMES[0] else 5
    if a.reps<1: p.error("--reps must be positive")
    project=ROOT/a.project
    if a.action in ("build","test","benchmark","all"):
        exe,command=build(project)
        if a.action=="test": print(test(exe))
        if a.action in ("benchmark","all"):
            run=acquire(project,exe,command,a.reps)
    if a.action in ("plots","reproduce","all"):
        if a.action!="all":
            pointer="PINNED" if a.action=="reproduce" else "LATEST"
            run=a.run_dir or project/"output"/(project/"output"/pointer).read_text().strip()
        from analysis import render
        render(project,run.resolve())


if __name__=="__main__":
    main()

