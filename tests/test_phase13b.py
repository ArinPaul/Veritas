import os
from pathlib import Path
import unittest

import numpy as np

from context_nli import views
from engine import rows
from ensemble import EnsembleEngine
from phase13b import folds, summary
from reasoning import cues
from train_ensemble import select


class ContradictionTests(unittest.TestCase):
    def test_grouped_folds(self):
        groups = [[1], [1, 2], [2, 3], [3], [4], [5], [6]]
        data = [(i, dict(cited_doc_ids=g)) for i, g in enumerate(groups)]
        seen = []
        for train, val in folds(data):
            def papers(part):
                return {p for _, row in part for p in row["cited_doc_ids"]}
            self.assertTrue(papers(train).isdisjoint(papers(val)))
            seen.extend(i for i, _ in val)
        self.assertEqual(sorted(seen), list(range(len(data))))

    def test_context_boundaries(self):
        docs = {"d": dict(title="Test", abstract=["One", "Two", "Three"])}
        for i, expected in [(0, "Test. One Two"), (2, "Test. Two Three")]:
            record = dict(candidates=[dict(doc="d", sentence=i)])
            self.assertEqual(views(docs, record)[1], expected)

    def test_polarity(self):
        flags = cues("X does not increase Y by 3.", "X increases Y by 4.")
        self.assertEqual(flags[2], 1)
        self.assertEqual(flags[-1], 1)
        self.assertEqual(cues("X decreases Y.", "X increases Y.")[5], 1)

    def test_metrics(self):
        result = summary(np.array([0, 0, 1, 2]), np.array([0, 1, 0, 0]))
        self.assertAlmostEqual(result["recall"], .5)
        self.assertAlmostEqual(result["precision"], 1/3)

    def test_selection_floor(self):
        with self.assertRaises(ValueError):
            select({"fails": dict(recall=.55, precision=.69)})

    @unittest.skipUnless(os.getenv("INTEGRATION") and Path("runs/v4/release.json").exists(),
                         "requires local v4 release")
    def test_ensemble_parity(self):
        engine = EnsembleEngine(Path("runs/v4"))
        dev = rows("data/claims_dev.jsonl")
        pred = rows("runs/v4/dev.jsonl")
        for i in (0, 30, 199, 299):
            logits, candidate, _ = engine.predict(dev[i]["claim"])
            self.assertEqual(candidate["doc_id"], pred[i]["doc"])
            self.assertEqual(candidate["sentence_id"], pred[i]["sentence"])
            np.testing.assert_allclose(logits, pred[i]["logits"], atol=.001)
