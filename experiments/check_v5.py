"""Compare local HTTP latency and offline parity in alternating order after warmup."""
import json
from pathlib import Path
from time import perf_counter

import httpx
import numpy as np


def read(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines()]


def benchmark(include_v5b=False, include_v6=False, include_v6b=False):
    dev = read("data/claims_dev.jsonl")
    urls = {"v4":"http://127.0.0.1:8077", "v5":"http://127.0.0.1:8079"}
    if include_v6b:
        urls = {"v6":"http://127.0.0.1:8082","v6b":"http://127.0.0.1:8083"}
    elif include_v6:
        urls = {"v5b":"http://127.0.0.1:8081","v6":"http://127.0.0.1:8082"}
    elif include_v5b:
        urls["v5b"] = "http://127.0.0.1:8081"
    times = {version:[] for version in urls}
    reports = {v:json.loads(Path(f"runs/{v}/release.json").read_text()) for v in urls}
    estimates = {v:read(f"runs/{v}/dev.jsonl") for v in urls}
    if len({r["dev"] for r in reports.values()}) != 1:
        raise ValueError("Different evaluation sets")
    with httpx.Client(timeout=35, trust_env=False) as client:
        for v, url in urls.items():
            if client.get(url+"/ready").raise_for_status().json()["version"] != v:
                raise ValueError(f"Unexpected model on {url}")
            client.post(url+"/verify",json={"claim":dev[1]["claim"]}).raise_for_status()
        for n,i in enumerate(range(0,len(dev),10)):
            versions = list(urls)
            offset = n % len(versions)
            for v in versions[offset:]+versions[:offset]:
                start = perf_counter()
                result = client.post(urls[v]+"/verify",json={"claim":dev[i]["claim"]}).raise_for_status().json()
                times[v].append(1000*(perf_counter()-start))
                pred = estimates[v][i]
                top = result["candidate"]
                if v in ("v6","v6b"):
                    ids = [{k:view[k] for k in ("doc_id","sentence_ids")} for view in top["passages"]]
                    if ids!=pred["passages"]:
                        raise ValueError(f"Passage provenance mismatch at {i}")
                label = reports[v]["labels"][np.argmax(pred["logits"])]
                if (result["version"],result["prediction"],top["doc_id"],top["sentence_id"],dev[i]["id"]) != (
                        v,label,pred["doc"],pred["sentence"],pred["id"]):
                    raise ValueError(f"{v} deviates from offline predictions at {i}")
            print(n+1,flush=True)
    summary = {v:dict(n=len(ms),matched=len(ms),median_ms=np.median(ms),
                      p95_ms=np.percentile(ms,95)) for v,ms in times.items()}
    target = list(urls)[-1]
    Path(f"reports/{target}-loopback.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--v5b",action="store_true")
    parser.add_argument("--v6",action="store_true")
    parser.add_argument("--v6b",action="store_true")
    args = parser.parse_args()
    benchmark(args.v5b,args.v6,args.v6b)
