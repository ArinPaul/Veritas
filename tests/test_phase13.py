import json
import os
import unittest
from pathlib import Path

import numpy as np

from engine import rows
from fusion import FusionEngine, fit_linear, linear, pool
from phase13 import partition


class FusionTests(unittest.TestCase):
    def test_partition_excludes_shared_citations(self):
        held = [(None, {"cited_doc_ids": ids}) for ids in [[2, 5], [5], [7]]]
        validation, calibration = partition(held)
        self.assertEqual(validation, held[:1])
        self.assertEqual(calibration, held[2:])

    def test_constant_feature_and_serialization(self):
        x = [[1, 0], [1, 5], [1, -5]]
        head = json.loads(json.dumps(fit_linear(x, [1, 2, 0], penalty=.01)))
        np.testing.assert_array_equal(linear(head, x).argmax(1), [1, 2, 0])

    def test_secondary_evidence(self):
        c = dict(features=[1]*13, base=[0, 1, 2], tuned=[1, 2, 0])
        other = dict(c, base=[3, 2, 1])
        relevance = np.array([2, 1, -1])
        self.assertEqual(pool([c, c, c], relevance, 1), pool([c, other, c], relevance, 1))
        self.assertNotEqual(pool([c, c, c], relevance, 3), pool([c, other, c], relevance, 3))

    @unittest.skipUnless(os.getenv("INTEGRATION") and Path("runs/v2/release.json").exists(),
                         "requires local v2 release")
    def test_serving_parity(self):
        model = FusionEngine(Path("runs/v2"))
        dev = rows("data/claims_dev.jsonl")
        predictions = rows("runs/v2/dev.jsonl")
        for i in [0, 81, 299]:
            logits, evidence, _ = model.predict(dev[i]["claim"])
            self.assertEqual(evidence["doc_id"], predictions[i]["doc"])
            self.assertEqual(evidence["sentence_id"], predictions[i]["sentence"])
            np.testing.assert_allclose(logits, predictions[i]["logits"], atol=1e-4)
