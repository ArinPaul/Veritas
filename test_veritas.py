import os
import unittest
from unittest.mock import Mock

import numpy as np
from fastapi.testclient import TestClient

from api import app, slot
from engine import BM25, calibrate, fuse, nll, probabilities, split
from experiment import scores


class Tests(unittest.TestCase):
    def test_bm25(self):
        index = BM25({"1": dict(title="red", abstract=["blue", "orange"]),
                      "2": dict(title="green", abstract=["orange"])})
        self.assertEqual(index.search("BLUE"), ["1"])
        self.assertEqual(index.search("missing"), [])

    def test_fusion(self):
        self.assertEqual(fuse(["a", "c"], ["b", "c"])[0], "c")

    def test_temperature(self):
        x = np.array([[6, 0, 0], [0, 8, 0], [0, 0, 9]])
        y = np.array([0, 0, 2])
        p = probabilities(x, calibrate(x, y))
        self.assertLess(nll(p, y), nll(probabilities(x, 1), y))
        np.testing.assert_array_equal(p.argmax(1), x.argmax(1))
        np.testing.assert_allclose(p.sum(1), 1)

    def test_recall_denominator(self):
        r = dict(logits=[0, 1, 0], target=1, doc="1", sentence=2, ms=10,
                 ranks={key: ["1"] for key in ["bm25", "dense", "hybrid"]})
        evidence = {"1": [{"sentences": [2]}], "2": [{"sentences": [4]}]}
        metric = scores([r, r], [{"evidence": evidence}, {"evidence": {}}], 1)
        self.assertEqual(metric["recall_at_10"]["hybrid"], .5)
        self.assertEqual(metric["sentence_hit_at_1"], 1)

    def test_api(self):
        app.state.engine = Mock()
        app.state.engine.predict.return_value = ([0, 0, 1], {}, {})
        app.state.temperature = 1
        app.state.version = "test"
        client = TestClient(app)
        for claim in (" ", "???", "x"*501):
            self.assertEqual(client.post("/verify", json={"claim": claim}).status_code, 422)
        payload = {"claim": "Example claim"}
        with slot:
            self.assertEqual(client.post("/verify", json=payload).status_code, 503)
        data = client.post("/verify", json=payload).json()
        self.assertTrue(data["review_required"])
        self.assertEqual(data["prediction"], "NEI")

    @unittest.skipUnless(os.getenv("INTEGRATION"), "requires downloaded artifacts")
    def test_release(self):
        train, held = split()
        self.assertFalse({i for r in train for i in r["cited_doc_ids"]} &
                         {i for r in held for i in r["cited_doc_ids"]})
        with TestClient(app) as client:
            self.assertEqual(client.get("/ready").status_code, 200)
            data = client.post("/verify", json={"claim": "Exercise improves fitness."}).json()
            self.assertAlmostEqual(sum(data["probabilities"].values()), 1)
            self.assertTrue(data["candidate"]["text"])
