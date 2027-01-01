"""Domain supervision, reranking, and local inference contracts."""
import json
import os
from pathlib import Path
import unittest

import numpy as np

from adapt_v6b import examples
from engine import rows
from science_nli import candidates
from v6b import ScienceEngine, rerank


class ScientificTests(unittest.TestCase):
    def setUp(self):
        self.record = dict(id=7,ranked=[["p",0],["q",1]],
                           paper=dict(doc_id="p",sentence_ids=[0,1]))

    def test_unique_sentence_ids_include_paper(self):
        self.assertEqual(candidates(self.record["ranked"],self.record["paper"]),
                         [("p",0),("q",1),("p",1)])

    def test_use_whole_gold_rationales_only(self):
        g = dict(sentences=[2,1],label="CONTRADICT")
        row = dict(id=7,evidence={"p":[g,g]})
        self.assertEqual(examples([(self.record,row)],{}),[((7,"p",(1,2)),0,1.)])

    def test_hard_neutral_prefers_largest_contradiction_margin(self):
        row = dict(id=7,evidence={})
        frozen = {(7,"p",(0,)):[4,6,1],(7,"q",(1,)):[3,0,1],(7,"p",(1,)):[0,0,1]}
        self.assertEqual(examples([(self.record,row)],frozen),
                         [((7,"p",(0,)),2,1.),((7,"q",(1,)),2,.5)])
        frozen[7,"p",(0,)] = [10,0,0]
        self.assertEqual(len(examples([(self.record,row)],frozen)),1)

    def test_stable_top_six(self):
        head = dict(center=[0],scale=[1],weights=[[0,1]],bias=[0,0])
        order,_ = rerank(head,np.array([[0],[0],[0],[0],[0],[0],[1]]),0.)
        self.assertEqual(order.tolist(),[6,0,1,2,3,4])

    def test_fold_and_ablation_parity(self):
        report = lambda name: json.loads(Path(f"reports/{name}.json").read_text())
        self.assertEqual(report("v6-validation")["winner"],report("v6b-validation")["baseline"])
        adapted = report("v6b-ablation")["adapted"]
        self.assertEqual(adapted["classification"],report("v6b")["paired"]["v6b"])
        self.assertEqual(adapted["ranking"],report("v6b")["paired"]["rank"])

    def test_equal_acceptance_budgets(self):
        report = json.loads(Path("reports/v6b-review.json").read_text())
        self.assertEqual([p["accepted"] for p in report["v6"]["by_count"]],
                         [p["accepted"] for p in report["v6b"]["by_count"]])
        for name,values in report.items():
            report_metrics = json.loads(Path(f"reports/{name}.json").read_text())["scaled"]
            point = values["cutoff"]
            self.assertAlmostEqual(point["correct"]/point["accepted"],report_metrics["accuracy_at_80"])
            self.assertEqual(values["by_count"][-1]["accepted"],report_metrics["n"])

    @unittest.skipUnless(os.getenv("INTEGRATION") and Path("runs/v6b/release.json").is_file(),
                         "requires local v6B release")
    def test_serving_parity(self):
        engine = ScienceEngine(Path("runs/v6b"))
        claims = {r["id"]:r["claim"] for r in rows("data/claims_dev.jsonl")}
        saved = {r["id"]:r for r in rows("runs/v6b/dev.jsonl")}
        for i in (501,742,793,1303):
            logits,candidate,_ = engine.predict(claims[i])
            self.assertEqual((candidate["doc_id"],candidate["sentence_id"]),
                             (saved[i]["doc"],saved[i]["sentence"]))
            keys = {(c["doc_id"],c["sentence_id"]) for c in [candidate,*candidate["alternatives"]]}
            self.assertEqual(len(keys),6)
            np.testing.assert_allclose(logits,saved[i]["logits"],atol=.002)
