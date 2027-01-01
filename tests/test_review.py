import json
import unittest
from pathlib import Path

import numpy as np

from coverage_plot import render
from review import baseline, curve, hit


class EvaluationTests(unittest.TestCase):
    def test_threshold_is_inclusive_and_empty_accuracy_is_undefined(self):
        points = curve(np.array([.7, .8, .9]), np.array([False, True, False]))
        self.assertEqual(points[80]["accepted"], 2)
        self.assertEqual(points[80]["accuracy"], .5)
        self.assertIsNone(points[91]["accuracy"])
        self.assertTrue(all(a["coverage"] >= b["coverage"] for a, b in zip(points, points[1:])))

    def test_matched_baseline_joins_both_keys_and_excludes_context(self):
        record = dict(candidates=[dict(doc=d, sentence=i) for d, i in
                                  [("a", 0), ("b", 0), ("a", 1)]], scores=[1, 2, 3, 4])
        self.assertEqual(baseline(record, dict(doc="a", sentence=1)), 3)
        self.assertEqual(baseline(record, dict(doc="b", sentence=0)), 2)
        self.assertFalse(hit({"evidence": {"a": [{"sentences": [1]}]}}, "b", 1))

    def test_review_matches_release(self):
        report = json.loads(Path("reports/v4-review.json").read_text())
        released = json.loads(Path("reports/v4.json").read_text())["scaled"]
        self.assertEqual(report["baselines"]["v4"]["confusion"], released["confusion"])
        point = report["curve"][80]
        self.assertEqual(point["coverage"], released["coverage_at_80"])
        self.assertEqual(point["accuracy"], released["accuracy_at_80"])
        counts = report["dev_evidence"]["counts"]
        self.assertEqual(counts["hit"] + counts["rerank"] + counts["absent"], counts["annotated"])
        self.assertEqual(render(report["curve"]), Path("web/coverage.svg").read_text())

    def test_release_source_files_match_checkout(self):
        import hashlib
        for name in ("v1", "v2", "v3", "v4", "v4-replay", "v4-oof", "v5", "v5b", "v6", "v6b"):
            files = json.loads(Path(f"reports/{name}.json").read_text())["files"]
            self.assertIn("engine.py", files)
            for filename, expected in files.items():
                if filename.endswith(".py"):
                    with self.subTest(release=name, source=filename):
                        actual = hashlib.sha256((Path("src") / filename).read_bytes()).hexdigest()
                        self.assertEqual(actual, expected)
