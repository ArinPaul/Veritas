import os
from pathlib import Path
import unittest

import numpy as np

from engine import BM25, rows
from paper_view import paper_view
from shortlist import cross_inputs, key, pool, select
from train_v5 import grouped_interval, rank_stats, rank_of
from v5 import WiderEngine, order, prepare


class WiderTests(unittest.TestCase):
    def setUp(self):
        self.docs = {str(i):dict(title="Sleep", abstract=[
            "Background sleep.", "Methods for sleep.", "Sleep duration.",
            "A sleep study.", "Results show benefit.", "Conclusion."])
            for i in range(4)}
        self.lexical = BM25(self.docs)
        self.ranks = {"hybrid":list(self.docs)}
        self.claim = "Sleep unknownword"

    def test_equal_budget_and_anchors(self):
        group = cross_inputs(pool(self.docs, self.lexical, self.claim, self.ranks))
        anchors = [group[2], group[0], group[1]]
        choices = select(group, range(len(group)), anchors)
        for candidates in choices.values():
            self.assertEqual(len(set(map(key,candidates))), 6)
            self.assertEqual(candidates[:3], anchors)
        self.assertNotEqual(choices["expanded"], choices["original"])
        self.assertLess(group[0]["features"][2], 1)
        with self.assertRaises(ValueError):
            select(group, [], anchors)

    def test_paper_view_deduplicates(self):
        string = paper_view(self.docs, self.lexical, self.ranks, self.claim)
        self.assertEqual(string.count("Conclusion."), 1)
        self.assertTrue(string.startswith("Sleep Background"))

    def test_rank_metrics_include_misses(self):
        row = {"evidence":{"1":[{"sentences":[2,3]}]}}
        group = [dict(doc="0",sentence=2),dict(doc="1",sentence=3)]
        self.assertEqual(rank_of(row,group),2)
        self.assertEqual(rank_of(row,group[:1]),0)
        metrics = rank_stats([0,1,2,6])
        self.assertEqual(metrics["hit1"],.25)
        self.assertEqual(metrics["hit3"],.5)
        self.assertEqual(metrics["hit6"],.75)
        self.assertAlmostEqual(metrics["mrr"],(1+.5+1/6)/4)

    def test_tuned_logits_are_excluded(self):
        item = dict(doc="0",sentence=0,features=[1]*14,nli=[0,2,1],cross=.2)
        source = dict(item,base=[1,2,3],tuned=[3,4,5])
        def vector():
            return prepare([dict(item)],{"candidates":[source]},self.claim,self.docs)[0]["vector"]
        before = vector()
        source["tuned"] = [100,0,0]
        self.assertEqual(before,vector())

    def test_connected_papers_resampled_together(self):
        data = [(None,dict(cited_doc_ids=ids)) for ids in ([1],[2],[1,2],[3])]
        result = grouped_interval(data,np.array([1,-1,0,0]))
        self.assertEqual(result,dict(groups=2,ci95=[0.,0.]))

    def test_pairwise_order(self):
        group = [{"vector":[1]}, {"vector":[2]}]
        head = dict(center=[0],scale=[1],weights=[[0,1]],bias=[0,0])
        heads = dict(point=head,pair=dict(head,weights=[[1,0]]))
        self.assertEqual(order(group,heads,0)[0],group[::-1])
        self.assertEqual(order(group,heads,2)[0],group)

    @unittest.skipUnless(os.getenv("INTEGRATION") and Path("runs/v5/release.json").exists(),
                         "requires local v5 release")
    def test_online_parity(self):
        engine = WiderEngine(Path("runs/v5"))
        claims = {r["id"]:r["claim"] for r in rows("data/claims_dev.jsonl")}
        saved = {r["id"]:r for r in rows("runs/v5/dev.jsonl")}
        for claim_id in (1,185,300,1339):
            expected = saved[claim_id]
            logits, candidate, _ = engine.predict(claims[claim_id])
            self.assertEqual(candidate["doc_id"],expected["doc"])
            self.assertEqual(candidate["sentence_id"],expected["sentence"])
            self.assertEqual(len(candidate["alternatives"]),5)
            np.testing.assert_allclose(logits,expected["logits"],atol=.002)
