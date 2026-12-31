"""Export public benchmark results from the local, running v4 API."""
import json
import re
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"


def export():
    source = (WEB / "app.js").read_text()
    claims = re.findall(r'^  \["[^"]+","[^"]+","([^"]+)"\]', source, re.M)
    if len(set(claims)) != 9:
        raise ValueError("Review the example list before publishing")
    results, papers = {}, {}
    with httpx.Client(base_url="http://127.0.0.1:8077", timeout=60) as client:
        model = client.get("/model").raise_for_status().json()
        if model["version"] != "v4":
            raise ValueError("Expected v4")
        for claim in claims:
            response = client.post("/verify", json={"claim": claim}).raise_for_status().json()
            if response["version"] != model["version"]:
                raise ValueError("Model changed during export")
            results[claim] = response
            top = response["candidate"]
            for passage in [top, *top.get("alternatives", [])]:
                key = str(passage["doc_id"])
                if key not in papers:
                    papers[key] = client.get("/papers/" + key).raise_for_status().json()
                if papers[key]["abstract"][passage["sentence_id"]] != passage["text"]:
                    raise ValueError("Mismatched abstract")
            print(response["prediction"], claim, flush=True)
    (ROOT / "deploy/examples.json").write_text(json.dumps(
        dict(model=model, results=results, papers=papers), ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    export()
