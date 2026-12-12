"""Audit the released campaigns from their immutable raw records."""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import unittest

ROOT=Path(__file__).resolve().parents[2]


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def campaigns():
    for project in sorted(ROOT.glob("project[1-4]-*")):
        out=project/"output"
        run=out/(out/"PINNED").read_text().strip()
        yield project,run


class EvidenceTests(unittest.TestCase):
    def test_a1_pairing_and_order(self):
        project,run=next(campaigns())
        rows=[r for file in sorted((run/"raw").glob("*.csv")) for r in read_csv(file)]
        if "chunk_lines" not in rows[0]:
            self.skipTest("Historical SMT acquisition")
        by_case={(int(r["rep"]),int(r["kib"]),int(r["chunk_lines"])):r for r in rows}
        reps=sorted({int(r["rep"]) for r in rows})
        for kib in {int(r["kib"]) for r in rows}:
            for width in (1,4,16,64):
                case=[by_case[rep,kib,width] for rep in reps]
                for start in range(0,len(case)-3,4):
                    self.assertEqual({r["position"] for r in case[start:start+4]},{"1","2","3","4"})
                ratios=[]
                for r in case:
                    base=by_case[int(r["rep"]),kib,64]
                    self.assertEqual((r["loads"],r["cpu"],r["seed"]),(base["loads"],base["cpu"],base["seed"]))
                    ratios.append(float(r["seconds"])/float(base["seconds"]))
                summary=next(r for r in read_csv(run/"processed/summary.csv") if int(r["kib"])==kib and int(r["chunk_lines"])==width)
                self.assertAlmostEqual(statistics.median(ratios),float(summary["relative"]),places=9)
        mlc=run/"supplement/mlc"
        if mlc.is_dir():
            assessment=json.loads((mlc/"assessment.json").read_text())
            if assessment["driver_control_verified"] is False:
                self.assertEqual(len(assessment["rejected_driver_trials"]),assessment["driver_requested_trials"])
                for log in assessment["rejected_driver_trials"]:
                    self.assertIn("Windows driver not open",(mlc/log).read_text())

    def test_hashes_and_exact_design(self):
        from sys import path
        path.insert(0,str(ROOT/"shared"))
        from pipeline import validate_raw
        coverage=json.loads((ROOT/"shared/report-coverage.json").read_text())
        pinned={entry["project"]:entry for entry in coverage["campaigns"]}
        for project,run in campaigns():
            with self.subTest(project=project.name):
                manifest=json.loads((run/"manifest.json").read_text())
                for name,sha in manifest.items():
                    self.assertEqual(hashlib.sha256((run/name).read_bytes()).hexdigest(),sha,name)
                meta=json.loads((run/"metadata.json").read_text())
                self.assertEqual(meta["correctness"],"PASS")
                reps=meta["repetitions"]
                cores=len(meta["topology"].splitlines())-1
                counts=len({1,cores}|{2**i for i in range(1,cores.bit_length()) if 2**i<cores})
                cases=[validate_raw(run/f"raw/rep-{j:02}.csv",int(project.name[7]),counts,j) for j in range(1,reps+1)]
                self.assertTrue(all(case==cases[0] for case in cases))
                summary=read_csv(run/"processed/summary.csv")
                self.assertEqual(len(summary),len(cases[0]))
                self.assertEqual(len(read_csv(run/"processed/per-repetition.csv")),reps*len(summary))
                archived=run/"report.pdf"
                expected=pinned[project.name]["sha256"][archived.relative_to(ROOT).as_posix()]
                self.assertEqual(hashlib.sha256(archived.read_bytes()).hexdigest(),expected)

    def test_report_exports(self):
        coverage=json.loads((ROOT/"shared/report-coverage.json").read_text())
        reports={entry["project"]:entry for entry in coverage["reports"]}
        self.assertEqual(set(reports),{project.name for project,_ in campaigns()})
        for name,report in reports.items():
            with self.subTest(project=name):
                self.assertEqual(report["report"],f"{name}/report.pdf")
                self.assertIn(report["report"],report["sha256"])
                self.assertTrue((ROOT/report["report"]).read_bytes().startswith(b"%PDF-"))
                for filename,expected in report["sha256"].items():
                    actual=hashlib.sha256((ROOT/filename).read_bytes()).hexdigest()
                    self.assertEqual(actual,expected,filename)

    def test_measurement_invariants(self):
        for project,run in campaigns():
            for path in sorted((run/"raw").glob("*.csv")):
                rows=read_csv(path)
                for r in rows:
                    self.assertGreater(float(r["seconds"]),0)
                    if project.name.startswith("project1") and "chunk_lines" in r:
                        self.assertGreater(int(r["loads"]),0)
                        self.assertEqual(int(r["closed"]),1)
                        self.assertEqual(int(r["pages"])*4096,int(r["kib"])*1024)
                        self.assertEqual(int(r["lines"])*64,int(r["kib"])*1024)
                        self.assertEqual(int(r["loads"])%int(r["lines"]),0)
                        if int(r["chunk_lines"])==64:
                            self.assertEqual(int(r["adjacent_edges"]),int(r["lines"])-1)
                    elif project.name.startswith("project1"):
                        self.assertGreater(int(r["loads"]),0)
                        self.assertEqual(int(r["peer_loads"])==0,r["placement"]=="solo")
                        self.assertLess(int(r["end_index"]),int(r["kib"])*256)
                    elif project.name.startswith("project2") and r["study"]!="bandwidth":
                        nnz,m,k,n=map(int,[r["nnz"],r["m"],r["k"],r["n"]])
                        self.assertLessEqual(nnz,m*k)
                        self.assertEqual(float(r["ops_per_product"]),2*n*(nnz if r["format"]=="csr" else m*k))
                        self.assertTrue(math.isfinite(float(r["checksum"])))
                    elif project.name.startswith("project3") and r["study"]=="lookup":
                        self.assertEqual(int(r["negative_trials"]),1000000)
                        self.assertLessEqual(int(r["false_positives"]),int(r["negative_trials"]))
                        self.assertGreaterEqual(int(r["p99_ns"]),int(r["p95_ns"]))
                        if int(r["negative_pct"])==0: self.assertEqual(r["hits"],r["operations"])
                    elif project.name.startswith("project4"):
                        if r["workload"]!="erase": self.assertEqual(r["successful"],r["operations"])
                        self.assertGreaterEqual(int(r["p99_ns"]),int(r["p95_ns"]))

    def test_published_medians_recompute_from_raw(self):
        for project,run in campaigns():
            rows=[r for path in sorted((run/"raw").glob("*.csv")) for r in read_csv(path)]
            summary=read_csv(run/"processed/summary.csv")
            if project.name.startswith("project1"):
                match={"chunk_lines":"1","kib":"512"} if "chunk_lines" in rows[0] else {"placement":"solo","kib":"512"}
                metric="ns_load"
                calc=lambda r:1e9*float(r["seconds"])/int(r["loads"])
            elif project.name.startswith("project2"):
                match={"study":"density","density":"0.5","format":"csr"}
                metric="ms"
                calc=lambda r:1e3*float(r["seconds"])/int(r["loops"])
            elif project.name.startswith("project3"):
                match={"study":"lookup","filter":"xor","width":"12","requested":"1000000","negative_pct":"90"}
                metric="fpr"
                calc=lambda r:int(r["false_positives"])/int(r["negative_trials"])
            else:
                match={"workload":"mixed","strategy":"striped","keys":"100000","threads":"1"}
                metric="mops"
                calc=lambda r:int(r["operations"])/float(r["seconds"])/1e6
            def matches(r):
                return all(r[k]==v for k,v in match.items())
            observed=statistics.median(calc(r) for r in rows if matches(r))
            expected=[float(r[metric]) for r in summary if matches(r)]
            self.assertEqual(len(expected),1)
            self.assertAlmostEqual(observed,expected[0],places=9)


if __name__=="__main__":
    unittest.main()

