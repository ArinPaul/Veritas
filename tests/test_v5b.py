"""Hard negative mining contracts and opt-in release replay."""
import json
import os
from pathlib import Path
import unittest

import numpy as np

from engine import rows
from mine_v5b import counts, mine
from phase13b import folds
from shortlist import key
from v5b import HardEngine


class HardNegativeTests(unittest.TestCase):
    def setUp(self):
        self.heads = {"point":dict(center=[0],scale=[1],weights=[[0,1]],bias=[0,0])}
        self.row = dict(id=7,evidence={"a":[dict(sentences=[0,2],label="CONTRADICT"),
                                            dict(sentences=[4],label="CONTRADICT")]})
        self.record = {"expanded":[dict(doc=doc,sentence=i,vector=[s]) for doc,i,s in
                        [("b",1,9),("a",0,8),("a",1,5),("a",2,7),("a",3,2),("a",4,1)]]}
        self.data = [(self.record,self.row)]

    def test_prioritizes_same_paper_and_excludes_all_annotations(self):
        pairs = mine(self.data,self.heads)
        self.assertEqual(counts(pairs),dict(claims=1,pairs=6,same_paper=3,contradiction=6))
        self.assertEqual([key(neg) for _,_,neg,_ in pairs],[("a",1),("b",1)]*3)
        self.assertEqual({key(pos) for _,pos,_,_ in pairs},{("a",0),("a",2),("a",4)})

    def test_random_control_matches_budget(self):
        random = mine(self.data,self.heads,False)
        self.assertEqual(len(random),len(mine(self.data,self.heads)))
        self.assertEqual(random,mine(self.data,self.heads,False))

    def test_no_pair_when_positive_or_negative_missing(self):
        self.assertEqual(mine([(self.record,dict(id=1,evidence={}))],self.heads),[])
        for item in self.record["expanded"]:
            self.assertEqual(mine([(dict(expanded=[item]),self.row)],self.heads),[])

    def test_transitive_citations_stay_in_one_fold(self):
        data = [(None,dict(cited_doc_ids=ids)) for ids in ([1],[2],[1,2],[3],[4],[5])]
        for a,b in folds(data):
            def ids(part):
                return {doc for _,row in part for doc in row["cited_doc_ids"]}
            self.assertTrue(ids(a).isdisjoint(ids(b)))

    def test_full_replay_report(self):
        report = json.loads(Path("reports/v5b.json").read_text())
        ablation = json.loads(Path("reports/v5b-ablation.json").read_text())
        self.assertEqual(ablation["hard"]["classification"],report["paired"]["v5b"])
        self.assertEqual(ablation["hard"]["rank"],report["paired"]["rank"])
        self.assertEqual(ablation["hard"]["mining"]["pairs"],ablation["random"]["mining"]["pairs"])

    @unittest.skipUnless(os.getenv("INTEGRATION") and Path("runs/v5b/release.json").is_file(),
                         "requires local v5b release")
    def test_model_parity(self):
        engine = HardEngine(Path("runs/v5b"))
        claims = {r["id"]:r["claim"] for r in rows("data/claims_dev.jsonl")}
        saved = {r["id"]:r for r in rows("runs/v5b/dev.jsonl")}
        for claim_id in (1,300,793,1339):
            expected = saved[claim_id]
            logits, candidate, _ = engine.predict(claims[claim_id])
            self.assertEqual((candidate["doc_id"],candidate["sentence_id"]),
                             (expected["doc"],expected["sentence"]))
            ids = {(c["doc_id"],c["sentence_id"]) for c in [candidate,*candidate["alternatives"]]}
            self.assertEqual(len(ids),6)
            np.testing.assert_allclose(logits,expected["logits"],atol=.002)
