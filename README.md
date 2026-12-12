# Advanced Computer Systems projects — Track A

| Project | Guide | Report |
|---|---|---|
| A1 · CPU affinity and cache performance | [Setup and experiments](project1-os-cpu/README.md) | [PDF](project1-os-cpu/report.pdf) |
| A2 · Dense and sparse matrix multiplication | [Setup and experiments](project2-dense-sparse/README.md) | [PDF](project2-dense-sparse/report.pdf) |
| A3 · Approximate membership filters | [Setup and experiments](project3-membership/README.md) | [PDF](project3-membership/report.pdf) |
| A4 · Concurrent data structures and memory coherence | [Setup and experiments](project4-concurrency/README.md) | [PDF](project4-concurrency/report.pdf) |

## Setup

- The recorded system ran Windows 11 on an Intel Core i7-13800H with six performance cores and eight efficiency cores.
- Analysis uses Python 3.10 or later, NumPy and Matplotlib. The PowerShell example uses `uv` and Python 3.12.
- Fresh measurements require a C++20 compiler with thread support. The recorded builds used GCC 16.2.0 from w64devkit. See each project guide for hardware requirements.

## Run

- Run benchmarks one at a time from the workspace root.
- Each project guide links the report datasets under **Studies and evidence**.

These commands set up Python, replot the earlier runs selected by `output/PINNED` and run the evidence checks. Each generated PDF stays in its run directory.

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r project1-os-cpu/requirements.txt
$analysisPython = (Resolve-Path .venv/Scripts/python.exe).Path
foreach ($project in (Get-ChildItem -Directory -Filter 'project*')) {
    & $analysisPython shared/pipeline.py $project.Name reproduce
    if ($LASTEXITCODE -ne 0) { throw "Report generation failed for $($project.Name)" }
}
& $analysisPython -m unittest discover -s shared/tests -v
```

Use `all` in place of `reproduce` to collect fresh measurements with the same workflow. To collect and plot one project with Make, use the Python path set above.

```powershell
make -C project2-dense-sparse benchmark "PYTHON=$analysisPython" REPS=5
make -C project2-dense-sparse plots "PYTHON=$analysisPython"
```

## Evidence and checks

- The reports contain 18 figures across four projects, with three in A1 and five each in A2, A3 and A4.
- [Dataset paths and hashes](shared/report-coverage.json) identify the current reports under `reports` and the earlier pinned runs under `campaigns`.
- The [evidence tests](shared/tests/test_evidence.py) verify file hashes, check the pinned trials and recalculate selected medians.
- The shared runner updates `output/LATEST` only after the run passes validation. Replotting leaves each project's `report.pdf` unchanged.
- Codex wrote and ran the C++ benchmarks and assisted with data analysis, figures and drafting. Each report describes its automated checks. The records do not establish independent student review.
- The [class projects](https://github.com/King-rg/ACS-Classwide-Proj) use the same layout for guides and report PDFs.
