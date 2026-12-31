"""Small loopback smoke benchmark for the deployed release."""
import json
import time
from pathlib import Path

import httpx
import numpy as np


def read(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines()]


if __name__ == "__main__":
    dev = read("data/claims_dev.jsonl")
    pred = read("runs/v4/dev.jsonl")
    release = json.loads(Path("runs/v4/release.json").read_text())
    times = []
    matched = 0
    with httpx.Client(base_url="http://127.0.0.1:8077", timeout=20, trust_env=False) as client:
        assert client.get("/ready").raise_for_status().json()["version"] == "v4"
        example = next(row for row in dev if row["id"] == 1339)
        print(client.post("/verify", json={"claim":example["claim"]}).raise_for_status().json(), flush=True)
        for i in range(0, len(dev), 10):
            start = time.perf_counter()
            answer = client.post("/verify", json={"claim":dev[i]["claim"]}).raise_for_status().json()
            times.append(1000*(time.perf_counter()-start))
            assert answer["version"] == "v4"
            matched += int(answer["prediction"] == release["labels"][np.argmax(pred[i]["logits"])])
    result = dict(n=len(times), matched=matched, median_ms=np.median(times), p95_ms=np.percentile(times, 95))
    Path("reports/v4-loopback.json").write_text(json.dumps(result, indent=2)+"\n")
    print(result)
