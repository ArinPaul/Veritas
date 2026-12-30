import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

if importlib.util.find_spec("mlflow"):
    from tracking import MODEL, configure, metrics, mlflow, release_path, sync
    from registry import promote


@unittest.skipUnless(importlib.util.find_spec("mlflow"), "requires requirements-tracking.txt")
class TrackingTests(unittest.TestCase):
    def test_counts(self):
        result = metrics(dict(n=10, confusion=[[2, 1, 1], [0, 3, 0], [1, 0, 2]], recall_at_10={}))
        self.assertEqual(result["contradiction_recall"], .5)
        self.assertAlmostEqual(result["contradiction_precision"], 2/3)
        self.assertAlmostEqual(result["contradiction_f1"], 4/7)

    def test_path(self):
        for name in ["../v2", "x/y", ".", "v'1"]:
            with self.assertRaises(ValueError):
                release_path(name)

    def test_promotion_gate(self):
        client = Mock()
        current = SimpleNamespace(status="READY", version="1", run_id="a", tags={"verification":"passed"})
        target = SimpleNamespace(status="READY", version="2", run_id="b", tags={})
        client.get_model_version.side_effect = lambda _, v: current if v=="1" else target
        client.get_registered_model.return_value.aliases = {"champion":1}
        with self.assertRaises(ValueError):
            promote(client, "2")
        target.tags["verification"] = "passed"
        def mocked_run(run_id):
            return SimpleNamespace(data=SimpleNamespace(params={"dev_sha256":"same"},
                metrics=dict(accuracy=.5, macro_f1=.6, contradiction_f1=.6 if run_id=="a" else .5)))
        client.get_run.side_effect = mocked_run
        with self.assertRaisesRegex(ValueError, "contradiction_f1"):
            promote(client, "2")
        client.set_registered_model_alias.assert_not_called()

    def test_local_import(self):
        with tempfile.TemporaryDirectory() as temp:
            client, eid = configure(Path(temp))
            # Use the checked-in report without requiring corpus or weights.
            from unittest.mock import patch
            import shutil
            release = Path(temp)/"sample"
            release.mkdir()
            shutil.copyfile("reports/v1.json", release/"release.json")
            with patch("tracking.release_path", return_value=release):
                rid = sync("sample", eid)
                self.assertEqual(sync("sample", eid), rid)
            runs = client.search_runs([eid])
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0].data.tags["source"], "historical_import")
            self.assertAlmostEqual(runs[0].data.metrics["accuracy"], 160/300)
