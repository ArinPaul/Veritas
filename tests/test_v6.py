import json
import os
from pathlib import Path
import unittest

import numpy as np

from engine import BM25, rows
from fusion import linear
from paper_view import paper_view
from passages import paper, passages
from train_v6 import complete
from v6 import PassageEngine, context_vector, split_head


class PassageTests(unittest.TestCase):
    def setUp(self):
        self.docs = {"a":dict(title="Alpha",abstract=["Start","Sleep","More","End"]),
                     "b":dict(title="Beta",abstract=["One"])}

    def test_keep_source_order_and_separate_papers(self):
        views = passages(self.docs,[("a",3),("b",0),("a",1),("a",1),("a",0)])
        self.assertEqual(views,[dict(doc_id="a",sentence_ids=[0,1,3],text="Start Sleep End"),
                                dict(doc_id="b",sentence_ids=[0],text="One")])

    def test_overview_matches_frozen_cache_builder(self):
        args = (self.docs,BM25(self.docs),{"hybrid":["a"]},"Sleep")
        self.assertEqual(paper(*args)["text"],paper_view(*args))

    def test_rationale_cannot_cross_papers_or_views(self):
        row = {"evidence":{"a":[{"sentences":[0,1]}]}}
        views = [dict(doc_id="a",sentence_ids=[0]),dict(doc_id="b",sentence_ids=[0,1])]
        self.assertFalse(complete(views,row))
        views.append(dict(doc_id="a",sentence_ids=[1]))
        self.assertFalse(complete(views,row))
        views.append(dict(doc_id="a",sentence_ids=[0,1]))
        self.assertTrue(complete(views,row))

    def test_missing_paper_has_fixed_dimension(self):
        view = dict(doc_id="a",scores=[1.,0.,2.],text="Sleep")
        one = context_vector("Sleep",[view],"papers",True)
        two = context_vector("Sleep",[view,dict(view,doc_id="b")],"papers",True)
        self.assertEqual(len(one),len(two))
        self.assertTrue(np.isfinite(one).all())

    def test_split_head_retains_intercept_once(self):
        head = dict(weights=[[1,2],[3,4]],bias=[.1,.2],center=[2,1],scale=[3,4])
        base, passage = split_head(head,1)
        np.testing.assert_allclose(linear(head,[4,5]),linear(base,[4])+linear(passage,[5]))

    def test_control_matches_grouped_baseline(self):
        prior = json.loads(Path("reports/v5b-validation.json").read_text())
        current = json.loads(Path("reports/v6-validation.json").read_text())
        self.assertEqual(prior["classification"]["(True, 1.4, 50)"],current["baseline"])

    @unittest.skipUnless(os.getenv("INTEGRATION") and Path("runs/v6/release.json").exists(),
                         "requires local v6 release")
    def test_passage_parity(self):
        engine = PassageEngine(Path("runs/v6"))
        claims = {r["id"]:r["claim"] for r in rows("data/claims_dev.jsonl")}
        saved = {r["id"]:r for r in rows("runs/v6/dev.jsonl")}
        for i in (1,793,1303,1339):
            logits, candidate, _ = engine.predict(claims[i])
            actual = [{k:v[k] for k in ("doc_id","sentence_ids")} for v in candidate["passages"]]
            self.assertEqual(actual,saved[i]["passages"])
            np.testing.assert_allclose(logits,saved[i]["logits"],atol=.002)
