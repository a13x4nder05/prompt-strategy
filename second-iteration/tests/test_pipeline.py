"""Synthetic chronology, evidence and end-to-end smoke tests."""

from datetime import date, timedelta
from pathlib import Path
import json
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import duckdb
import joblib
import numpy as np
import pandas as pd
import yaml

from tender_signals.data import Document, Notice, Timeline, call_events, cpvs_of, origins, order_slice
from tender_signals.encoding import Chunk, Encoded
from tender_signals.model import Network, adjustment, pair_features, pool
from tender_signals.summarize import verify_quote


def nd(x, buyer="A", kind="competition", tender=None, cpvs=("33100000",), lots=(), ref=None):
    return Notice(ref or f"n{x}", tender or f"p{x}", "fixture", "FI", x, buyer, buyer,
                  kind, "Synthetic title", "Equipment will be purchased separately.", "", cpvs, lots)


class ChronologyTests(unittest.TestCase):
    def test_boundaries_and_future_attachments(self):
        notices = [nd(10), nd(11, kind="prior_info", cpvs=("45200000",)), nd(20), nd(22)]
        docs = [
            Document("test", 1, 21, "later.pdf", "later.pdf", "unclassified", "", "future", "proof"),
            Document("now", 1, 20, "now.pdf", "now.pdf", "text", "", "available", "proof"),
        ]
        tl = Timeline(notices, docs, [0,2,3], 3)
        refs, attachments, _ = tl.bag("A", 20, 10)
        self.assertEqual((refs, attachments), ([1,2], [1]))
        self.assertEqual(tl.bag("A", 21, 10)[1], [])
        self.assertEqual(tl.bag("A", 21, 11)[1], [0,1])
        self.assertEqual(order_slice(tl.buyer_events["A"],20,22),[(22,3)])
        self.assertEqual(cpvs_of(notices[1], 3), {"452"})

    def test_first_competition_only_and_distinct_lots(self):
        first = nd(10, tender="p", cpvs=("45200000",), lots=(
            {"lot_ref":"l1", "cpvs":["33100000-1"]}, {"lot_ref":"l2", "cpvs":["48000000"]}))
        original = call_events([first, nd(11,tender="p"), nd(12,tender="retender")], {})
        self.assertEqual(original, [0,2])
        self.assertEqual(cpvs_of(first, 3), {"331","452","480"})
        self.assertEqual(len(first.lots), 2)

    def test_truncated_outcomes_and_purge(self):
        start = date(2026,1,1).toordinal()
        tl = Timeline([nd(start)], [], [0], 3)
        cfg = {"examples":{"horizon_days":7,"lookback_days":5,"step_days":1,
                           "train":["2026-01-10","2026-01-10"],"validation":["2026-01-18","2026-01-18"],
                           "test":["2026-01-26","2026-01-26"]},
               "coverage":{"start":"2026-01-01","end":"2026-01-28","min_calls_per_cohort_month":1,
                           "cohorts":["fixture:FI"]}}
        self.assertEqual(tl.active(start+25,cfg),set())
        self.assertEqual(tl.active(start+25,cfg,supervised=False),{"fixture:FI"})
        self.assertEqual(len(origins(cfg)),3)
        cfg["examples"]["validation"][0]="2026-01-17"
        with self.assertRaises(ValueError):
            origins(cfg)

    def test_same_passage_two_categories_padding_and_quote(self):
        vector = np.array([[1.,0.]],dtype=np.float32)
        queries = np.array([[1.,0.],[0.,1.]],dtype=np.float32)
        chunk = Chunk(0,-1,20,None,"description",0,9,"",1,0)
        enc = Encoded([chunk],vector,queries,vector,queries,vector@queries.T)
        enc.lexical = np.array([[1.,0.]])
        f = pair_features(enc,np.array([0,0]),np.array([0,1]))
        self.assertFalse(np.array_equal(f[0],f[1]))
        values, winners = pool(np.array([[-3.,99.],[99.,22.]]), np.array([[True,False],[False,False]]))
        np.testing.assert_equal(values,[-3.,0.])
        np.testing.assert_equal(winners,[0,-1])
        net = Network.init(f.shape[1],np.random.default_rng(0))
        bag = np.array([[[[0],[-1]],[[-1],[-1]]]])
        shift, _, _ = adjustment(net,enc,bag)
        self.assertEqual(shift[0,1],0.0)
        dataset = type("Data",(),{"notices":[nd(20)],"documents":[]})
        from tender_signals.evaluate import citation
        cite=citation(dataset,enc,0)
        self.assertTrue(verify_quote(dataset,enc,cite,date.fromordinal(20)))
        self.assertFalse(verify_quote(dataset,enc,{**cite,"quote":"fabricated"},date.fromordinal(20)))
        self.assertFalse(verify_quote(dataset,enc,cite,date.fromordinal(19)))


def fixture(directory):
    config = yaml.safe_load((Path(__file__).parents[1]/"config.yaml").read_text())
    rows = []
    base = date(2026,1,1)
    def notice(i, *, buyer, d, kind, tender, cpvs, title, description):
        return {"notice_ref":f"fixture:FI:{i}","tender_id":tender,"source":"fixture","country":"FI",
                "published_at":pd.Timestamp(d),"buyer_id":buyer,"buyer_name":f"Synthetic buyer {buyer}",
                "notice_type":kind,"title":title,"description":description,
                "url":f"https://example.invalid/{i}","cpv_codes":cpvs,
                "lots":[{"lot_ref":"lot","title":"","description":"","cpv_codes":cpvs}],"raw":"{}"}
    for week in range(19):
        cutoff = base+timedelta(days=7*week)
        for i, buyer in enumerate(("A","B","C","D")):
            category = ["33100000","45200000","48000000"][(week+i)%3]
            planned = (week+i)%4 != 0
            rows.append(notice(f"{week}-{buyer}-planning",buyer=buyer,d=cutoff,kind="prior_info",
                               tender=f"project-{week}-{buyer}",cpvs=["45200000"],
                               title="Hospital building redevelopment" if buyer in "AB" else "Requirements consultation",
                               description=("Medical equipment will be purchased separately." if planned and category.startswith("331")
                                            else "Existing equipment will be relocated."))
            )
            if planned:
                rows.append(notice(f"{week}-{buyer}-call",buyer=buyer,d=cutoff+timedelta(days=5),
                                   kind="competition",tender=f"separate-{week}-{buyer}",cpvs=[category],
                                   title={"331":"Purchase of medical equipment","452":"Building work","480":"Software packages"}[category[:3]],
                                   description="First invitation to compete."))
    docs = pd.DataFrame([
        {"document_id":1,"notice_ref":"fixture:FI:1-A-planning","tender_id":"project-1-A","filename":"scope.pdf",
         "file_path":"scope.pdf","extraction":None,"unread":None,"text":"--- page 1 ---\nEquipment will be purchased separately."},
        {"document_id":2,"notice_ref":"fixture:FI:2-B-planning","tender_id":"project-2-B","filename":"later.pdf",
         "file_path":"later.pdf","extraction":"pdftotext","unread":None,"text":"--- page 2 ---\nNew software will be purchased separately."},
    ])
    with duckdb.connect() as db:
        db.register("notice_rows",pd.DataFrame(rows))
        db.register("document_rows",docs)
        db.execute("COPY notice_rows TO ? (FORMAT PARQUET)",[str(directory/"notices.parquet")])
        db.execute("COPY document_rows TO ? (FORMAT PARQUET)",[str(directory/"documents.parquet")])
    (directory/"versions.csv").write_text("document_id,notice_ref,available_at,source_url\n"
        "1,fixture:FI:1-A-planning,2026-01-08,https://example.invalid/evidence-a\n"
        "2,fixture:FI:2-B-planning,2026-02-12,https://example.invalid/evidence-b\n")
    config["dataset"].update(notices="notices.parquet",documents="documents.parquet",revision="synthetic fixture",
                             expected_hashes={},document_availability="versions.csv",aliases=None)
    config["coverage"].update(start="2026-01-01",end="2026-05-15",min_calls_per_cohort_month=1,
                              cohorts=["fixture:FI"])
    config["examples"].update(lookback_days=21,horizon_days=7,min_train_distinct_calls=1,history_warmup_origins=1,
                              train=["2026-01-22","2026-03-05"],validation=["2026-03-19","2026-03-26"],
                              test=["2026-04-09","2026-04-23"])
    config["encoder"].update(kind="hash",revision="synthetic-hash-v1",passage_tokens=40,overlap=5)
    config["model"].update(epochs=3,top_notices=3,negatives_per_bag=3)
    config["vocabulary"]["path"]=str((Path(__file__).parents[1]/"cpv-2008-en.tsv").resolve())
    config["alerts"]["weekly_budget"]=3
    config["output"]="outputs-synthetic"
    config["synthetic"]=True
    path=directory/"config.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


class SmokeTest(unittest.TestCase):
    def test_prepare_train_evaluate_score_summarize(self):
        with TemporaryDirectory(prefix="tender-signals-smoke-") as directory:
            root=Path(directory)
            config=fixture(root)
            out=root/"outputs-synthetic"
            def run(command,*args):
                proc=subprocess.run([sys.executable,"-m","tender_signals",command,"--config",str(config),*args],
                                    capture_output=True,text=True)
                self.assertEqual(proc.returncode,0,proc.stdout+proc.stderr)
            run("prepare")
            encoding=json.loads((out/"encoding-audit.json").read_text())
            self.assertGreaterEqual(encoding["extraction"]["unclassified"],1)
            run("train")
            trace=json.loads((out/"training-report.json").read_text())
            self.assertTrue(trace["history_out_of_fold"])
            self.assertTrue(all(x["last_resolved_outcome"] < x["origin_ordinal"] for x in trace["history_out_of_fold"]))
            run("evaluate")
            run("score","--as-of","2026-04-23")
            run("score","--as-of","2026-04-23","--category","331","--refresh-config",str(config))
            self.assertTrue((out/"refreshed-2026-04-23"/"refresh-manifest.json").is_file())
            run("summarize","--alerts",str(out/"alerts-mil_fixed_budget.jsonl"))
            self.assertTrue((out/"supplier-alert-drafts.jsonl").stat().st_size)
            prepared=joblib.load(out/"panel.joblib")
            self.assertGreater(len(prepared.categories),1)
            # The April outcome windows contain all supported categories at natural prevalence.
            self.assertEqual(prepared.targets.shape[1],len(prepared.categories))


if __name__ == "__main__":
    unittest.main()
