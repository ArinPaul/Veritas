"""Ensure the static demo contains consistent public v4 examples."""
import json
import tempfile
import unittest
from pathlib import Path

from deploy.build import LIVE_URL, build


class PagesTests(unittest.TestCase):
    def test_export(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            build(root)
            page = (root / "index.html").read_text()
            self.assertIn('data-demo="examples"', page)
            self.assertNotIn('"/assets/', page)
            self.assertIn("precomputed", page)
            self.assertIn("readonly", page)
            self.assertIn(f'href="{LIVE_URL}"', page)
            self.assertIn("Live verifier", page)
            self.assertIn(LIVE_URL, Path("README.md").read_text())
            data = json.loads((root / "assets/examples.json").read_text())
            self.assertEqual(len(data["results"]), 9)
            self.assertEqual(data["model"]["version"], "v4")
            script = (root / "assets/app.js").read_text()
            self.assertEqual({v["prediction"] for v in data["results"].values()},
                             {"CONTRADICT", "SUPPORT", "NEI"})
            for claim, result in data["results"].items():
                self.assertIn(claim, script)
                self.assertEqual(result["version"], data["model"]["version"])
                self.assertAlmostEqual(sum(result["probabilities"].values()), 1, places=5)
                top = result["candidate"]
                for item in [top, *top["alternatives"]]:
                    paper = data["papers"][str(item["doc_id"])]
                    self.assertEqual(paper["abstract"][item["sentence_id"]], item["text"])

    def test_editorial_notes_match_saved_passages(self):
        import re
        script = Path("web/app.js").read_text()
        results = json.loads(Path("deploy/examples.json").read_text())["results"]
        notes = re.findall(r'\["(\d+/\d+)", \["([^"]+)", "([^"]+)"', script)
        self.assertIn("Evidence selection failure", [title for _, _, title in notes])
        for key, claim, _ in notes:
            item = results[claim]["candidate"]
            self.assertEqual(key, f"{item['doc_id']}/{item['sentence_id']}")
