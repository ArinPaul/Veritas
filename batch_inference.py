"""Batch adapter included inside the registry artifact."""
import json
import os
import sys
from pathlib import Path

from fastapi.testclient import TestClient
from api import app


def run_batch(claims):
    os.environ["RUN"] = Path("release-path.txt").read_text().strip()
    with TestClient(app) as client:
        for claim in claims:
            answer = client.post("/verify", json={"claim":claim}).raise_for_status().json()
            yield dict(version=answer["version"], prediction=answer["prediction"],
                       confidence=max(answer["probabilities"].values()),
                       probabilities=json.dumps(answer["probabilities"]),
                       review_required=answer["review_required"],
                       candidate=json.dumps(answer["candidate"]))


if __name__ == "batch_inference":
    print(json.dumps(list(run_batch(json.load(sys.stdin)))))
