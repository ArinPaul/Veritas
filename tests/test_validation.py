import unittest
from unittest.mock import Mock, patch

import numpy as np

from evidence import Extractor
from healthver import cohort
from train_ensemble import cross_fit, head_inputs


class ValidationTests(unittest.TestCase):
    def test_inner_rankers_exclude_related_claims_and_restore_order(self):
        ids = [[1], [2], [3], [4], [5], [6], [1, 2], [2, 7]]
        data = [(None, dict(id=i, cited_doc_ids=p)) for i, p in enumerate(ids)]

        def papers(rows):
            return {paper for _, row in rows for paper in row["cited_doc_ids"]}

        def design(rows, fitted, *_):
            self.assertTrue(fitted.isdisjoint(papers(rows)))
            return [([row["id"]], None) for _, row in rows]

        with patch("train_ensemble.train_ranker", side_effect=papers), patch(
                "train_ensemble.design", side_effect=design):
            plans = cross_fit(data)
            self.assertEqual(len(plans), 4)
            self.assertEqual(head_inputs(data, plans, {}, True, True), [[i] for i in range(len(ids))])

    def test_shared_nli_only_scores_once(self):
        engine = Extractor.__new__(Extractor)
        engine.docs = {"a": dict(title="Study", abstract=["one", "two", "three"])}
        engine.keys = ["a"]
        engine.vectors = np.ones((1, 1))
        engine.lexical = Mock(idf={})
        engine.lexical.search.return_value = ["a"]
        engine.lexical.candidates.return_value = [0, 1, 2]
        engine.encoder, engine.ranker, engine.base = object(), object(), object()
        for shared in (True, False):
            engine.classifier = engine.base if shared else object()

            def score(model, texts, claims):
                if model is engine.ranker:
                    return np.ones((3, 1))
                return np.full((3, 3), 1 if model is engine.base else 2)

            with patch("evidence.encode", return_value=np.ones((1, 1))), patch(
                    "evidence.pairs", side_effect=score) as pairs:
                result = engine.extract("study")
                self.assertEqual(pairs.call_count, 2 if shared else 3)
                for candidate in result["candidates"]:
                    self.assertEqual(candidate["base"], [1]*3)
                    self.assertEqual(candidate["tuned"], [1 if shared else 2]*3)
                    self.assertIsNot(candidate["base"], candidate["tuned"])

    def test_transfer_pool_eligibility_and_targets(self):
        records = []
        for claim, labels in [("seen", []), ("neutral", []), ("positive", ["Supports"]),
                              ("negative", ["Refutes"]), ("both", ["Supports", "Refutes"]),
                              ("small", [])]:
            for i, label in enumerate(labels+["Neutral"]*(6-len(labels))):
                records.append(dict(claim=claim, topic_ip="1", label=label,
                                    evidence=str(i) if claim != "small" else "same"))
        cases, excluded = cohort(records, {("seen",)})
        self.assertEqual(excluded, {"overlap": 1, "conflicting": 1, "small_pool": 1})
        self.assertEqual([row["target"] for _, row in cases], ["NEI", "SUPPORT", "CONTRADICT"])
        self.assertTrue(all(set(d) == {"title", "abstract"} for docs, _ in cases for d in docs.values()))
