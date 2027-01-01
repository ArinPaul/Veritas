import json
import logging
import math
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from layout import ROOT
from engine import Engine, LABELS, fingerprint, probabilities, tokens

slot = threading.Lock()
log = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app):
    path = Path(os.getenv("RUN", "runs/v1"))
    release = json.loads((path/"release.json").read_text())
    engine_cls, manifest = Engine, fingerprint
    if release.get("architecture") == "fusion":
        from fusion import FusionEngine, artifacts
        engine_cls, manifest = FusionEngine, artifacts
    elif release.get("architecture") == "ensemble":
        from ensemble import EnsembleEngine, manifest as ensemble_manifest
        engine_cls, manifest = EnsembleEngine, ensemble_manifest
    elif release.get("architecture") == "wide":
        from v5 import WiderEngine, manifest as wide_manifest
        engine_cls, manifest = WiderEngine, wide_manifest
    elif release.get("architecture") == "hard_negative":
        from v5b import HardEngine, manifest as hard_manifest
        engine_cls, manifest = HardEngine, hard_manifest
    elif release.get("architecture") == "passage":
        from v6 import PassageEngine, manifest as passage_manifest
        engine_cls, manifest = PassageEngine, passage_manifest
    elif release.get("architecture") == "scientific_nli":
        from v6b import ScienceEngine, manifest as science_manifest
        engine_cls, manifest = ScienceEngine, science_manifest
    t = release["temperature"]
    if (not math.isfinite(t) or t <= 0 or release["labels"] != LABELS
            or release["files"] != manifest(path)):
        raise RuntimeError("Invalid release or mismatched artifacts")
    app.state.engine = engine_cls(path)
    app.state.temperature = t
    app.state.version = path.name
    app.state.release = release
    yield


app = FastAPI(title="Veritas", lifespan=lifespan)


WEB = ROOT / "web"
# Older MLflow packages contain only the inference API.
if WEB.is_dir():
    app.mount("/assets", StaticFiles(directory=WEB), name="assets")

    @app.get("/", include_in_schema=False)
    def workspace():
        return FileResponse(WEB/"index.html", headers={
            "Cache-Control": "no-cache",
            "Content-Security-Policy": "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
            "Referrer-Policy": "no-referrer",
        })


@app.get("/model")
def model_info():
    release = app.state.release
    return {"version": app.state.version, "corpus_size": len(app.state.engine.docs),
            "architecture": release.get("architecture", "single_sentence"),
            "temperature": release["temperature"], "labels": release["labels"],
            "metrics": release["scaled"], "review_threshold": REVIEW_THRESHOLD}


@app.get("/papers/{doc_id}")
def paper(doc_id: int):
    doc = app.state.engine.docs.get(str(doc_id))
    if not doc:
        raise HTTPException(404, "Unknown SciFact paper")
    return {"doc_id": str(doc_id), "title": doc["title"], "abstract": doc["abstract"]}


REVIEW_THRESHOLD = 0.8


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    claim: str = Field(min_length=3, max_length=500)


@app.exception_handler(RequestValidationError)
async def invalid(request, exc):
    return JSONResponse({"detail": "Expected a claim of 3 to 500 characters"}, status_code=422)


@app.get("/ready")
def ready():
    return {"version": app.state.version}


@app.post("/verify")
def verify(body: Claim):
    if not tokens(body.claim):
        raise HTTPException(422, "Claim needs words")
    if not slot.acquire(blocking=False):
        raise HTTPException(503, "Busy", headers={"Retry-After": "1"})
    try:
        start = time.perf_counter()
        logits, evidence, _ = app.state.engine.predict(body.claim)
        p = probabilities(logits, app.state.temperature)
        label = LABELS[int(p.argmax())]
        review = bool(p.max() < REVIEW_THRESHOLD)
        log.info("version=%s label=%s review=%s ms=%.1f", app.state.version,
                 label, review, 1000*(time.perf_counter()-start))
        return {"version": app.state.version, "prediction": label,
                "review_required": review, "probabilities": dict(zip(LABELS, p.tolist())),
                "candidate": evidence}
    finally:
        slot.release()
