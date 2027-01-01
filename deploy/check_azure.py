"""Smoke-test the live Veritas frontend and v4 API with a public SciFact example."""
import argparse
import json
import math
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


def check(base):
    url = urlsplit(base)
    if url.scheme != "https" or not url.hostname or not url.hostname.endswith(".azurecontainerapps.io"):
        raise ValueError("Expected an HTTPS Container Apps endpoint")

    def fetch(path, payload=None):
        body = None if payload is None else json.dumps(payload).encode()
        request = Request(base.rstrip("/") + path, data=body, headers={"Content-Type":"application/json"})
        with urlopen(request, timeout=180) as response:
            return response.read().decode()

    def require(condition, message):
        if not condition:
            raise ValueError(message)

    page = fetch("/")
    require("Claim verifier" in page and "data-demo=" not in page, "Expected live frontend")
    require("/verify" in fetch("/assets/app.js") and "--pine" in fetch("/assets/app.css"), "Missing assets")
    require(json.loads(fetch("/ready"))["version"] == "v4", "Unexpected release")
    info = json.loads(fetch("/model"))
    require(info["corpus_size"] == 5183 and info["version"] == "v4", "Unexpected corpus or model")
    claim = "Ultrasound guidance significantly raises the number of traumatic procedures when attempting needle insertion."
    result = json.loads(fetch("/verify", {"claim":claim}))
    evidence = result["candidate"]
    require(result["prediction"] == "CONTRADICT" and str(evidence["doc_id"]) == "15482274"
            and evidence["sentence_id"] == 9, "Unexpected verdict or evidence")
    require(math.isclose(sum(result["probabilities"].values()), 1., abs_tol=1e-5), "Invalid probabilities")
    paper = json.loads(fetch("/papers/15482274"))
    require(paper["abstract"][9] == evidence["text"], "Evidence differs from source")
    print(result["version"], result["prediction"], result["probabilities"], "evidence matched")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    check(parser.parse_args().url)
