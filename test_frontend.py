"""Contract tests for the browser UI without network access or pretrained weights."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from api import app


class FrontendTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def test_page_and_assets(self):
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn("default-src 'self'", page.headers["content-security-policy"])
        self.assertIn('id="claim"', page.text)
        for filename in ("app.js", "visuals.js", "app.css", "mark.svg", "plate.png"):
            self.assertEqual(self.client.get("/assets/"+filename).status_code, 200)
        self.assertEqual(self.client.get("/assets/api.py").status_code, 404)
        self.assertEqual(self.client.get("/docs").status_code, 200)

    def test_public_metadata(self):
        report = json.loads(Path("reports/v4.json").read_text())
        state = SimpleNamespace(engine=SimpleNamespace(docs={"1":{}}),
                                version="v4", release=report)
        with patch.object(app, "state", state):
            info = self.client.get("/model").json()
        self.assertEqual(info["corpus_size"], 1)
        self.assertEqual(info["version"], "v4")
        self.assertEqual(info["metrics"]["accuracy"], report["scaled"]["accuracy"])
        self.assertNotIn("files", info)

    def test_paper_reader(self):
        doc = dict(title="A study", abstract=["First.", "Second."], internal="hidden")
        state = SimpleNamespace(engine=SimpleNamespace(docs={"7":doc}))
        with patch.object(app, "state", state):
            result = self.client.get("/papers/7").json()
            self.assertEqual(result, dict(doc_id="7", title="A study", abstract=doc["abstract"]))
            self.assertEqual(self.client.get("/papers/8").status_code, 404)
            self.assertEqual(self.client.get("/papers/bad").status_code, 422)
