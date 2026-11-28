"""Smoke and chronology checks for the operator-run linked trainer."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import subprocess
import sys
import unittest

import duckdb
import numpy as np
import yaml

from types import SimpleNamespace

from tender_signals.linked import review_chunk_ids, smooth_pool
from test_pipeline import fixture


class LinkedTest(unittest.TestCase):
    def test_queue_requires_separate_purchase_outside_planning(self):
        texts = [
            "This tender is for the installation of medical gases.",
            "The endoscopy equipment will be purchased separately.",
            "The equipment will not be purchased separately.",
        ]
        notices = [SimpleNamespace(description=t, kind="competition", subtype="") for t in texts]
        chunks = [SimpleNamespace(notice=i, document=-1, field="description", start=0, end=len(t))
                  for i,t in enumerate(texts)]
        data = SimpleNamespace(notices=notices)
        encoded = SimpleNamespace(chunks=chunks)
        self.assertEqual(review_chunk_ids(data,encoded,notices[0],range(3)),frozenset({1}))

    def test_masked_smooth_max(self):
        x=np.array([[[2.0],[1000.0]],[[2.0],[2.0]]])
        mask=np.array([[True,False],[True,True]])
        pooled,gradient=smooth_pool(x,np.array([1.0]),.25,mask)
        np.testing.assert_allclose(pooled,[2,2])
        np.testing.assert_allclose(gradient,[[2],[2]])

    def test_training_and_scoring_synthetic_only(self):
        with TemporaryDirectory(prefix="linked-synthetic-") as directory:
            root=Path(directory)
            path=fixture(root)
            with duckdb.connect() as db:
                db.execute("""COPY (SELECT * REPLACE (CASE WHEN buyer_id IN ('A','B')
                           THEN regexp_replace(tender_id, '^separate-', 'project-')
                           ELSE tender_id END AS tender_id) FROM read_parquet(?))
                           TO ? (FORMAT PARQUET)""", [str(root/"notices.parquet"),str(root/"linked.parquet")])
            cfg=yaml.safe_load(path.read_text())
            cfg["dataset"]["notices"]="linked.parquet"
            cfg["linked"]["version"]=1
            cfg["linked"]["fit_before"]="2026-03-19"
            path.write_text(yaml.safe_dump(cfg))
            out=root/"outputs-synthetic"/"linked-v1"

            def run(*args):
                result=subprocess.run(args,capture_output=True,text=True)
                self.assertEqual(result.returncode,0,result.stdout+result.stderr)
                return json.loads(result.stdout[result.stdout.index("{"):])

            run(sys.executable,"-m","tender_signals","prepare","--config",str(path))
            result=run("./train-linked.sh","--config",str(path))
            self.assertFalse(result["evaluated"])
            self.assertGreater(result["paired_distinct_tenders"],0)
            self.assertGreater(result["timing_positive_intervals"],0)
            pairs=list(map(json.loads,(out/"training-pairs.jsonl").read_text().splitlines()))
            self.assertTrue(all(x["cutoff"] < x["outcome_date"] < "2026-03-19" for x in pairs))
            timing=list(map(json.loads,(out/"timing-risk-intervals.jsonl").read_text().splitlines()))
            self.assertTrue(all(x["interval_end"]<"2026-03-19" for x in timing))
            different=run(sys.executable,"-m","tender_signals.linked","score","--config",str(path),
                          "--notice-ref","fixture:FI:15-A-planning","--cpv","331")
            self.assertTrue(different["citations"])
            self.assertIsNone(different["observed_same_procedure_call_by_days"])
            self.assertTrue(all(x["published_at"]<=different["origin"] for x in different["citations"]))
            same=run(sys.executable,"-m","tender_signals.linked","score","--config",str(path),
                     "--notice-ref","fixture:FI:15-A-planning","--cpv","452")
            risks=list(same["observed_same_procedure_call_by_days"].values())
            self.assertEqual(len(risks),3)
            self.assertEqual(sorted(risks),risks)
            # Exercise review export without requiring 90 more days of synthetic notices.
            (out/"heldout-anchor-index.jsonl").write_text(
                '{"notice_ref":"fixture:FI:15-A-planning"}\n')
            queue=run(sys.executable,"-m","tender_signals.linked","review-queue","--config",str(path),
                      "--budget","1")
            self.assertFalse(queue["outcomes_scored"])
            self.assertEqual(queue["review_candidates"],2)
            blind=list(map(json.loads,(out/"cross-cpv-review-blind.jsonl").read_text().splitlines()))
            self.assertTrue(all(x["target_cpv"]!="452" and "method" not in x for x in blind))
            cfg["linked"]["version"]=2
            path.write_text(yaml.safe_dump(cfg))
            upgraded=run("./train-linked.sh","--config",str(path))
            self.assertEqual(upgraded["version"],"linked-evidence-v2")
            self.assertIn("same_cohort_other_buyer",upgraded["comparison_counts"])
            weighted=root/"outputs-synthetic"/"linked-v2"/"timing-risk-intervals.jsonl"
            self.assertTrue(all("risk_weight" in r for r in map(json.loads,weighted.read_text().splitlines())))
            self.assertTrue((out/"linked-model.joblib").is_file())


if __name__=="__main__":
    unittest.main()
