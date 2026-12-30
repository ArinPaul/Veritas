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
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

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
    t = release["temperature"]
    if (not math.isfinite(t) or t <= 0 or release["labels"] != LABELS
            or release["files"] != manifest(path)):
        raise RuntimeError("Invalid release or mismatched artifacts")
    app.state.engine = engine_cls(path)
    app.state.temperature = t
    app.state.version = path.name
    yield


app = FastAPI(title="Veritas", lifespan=lifespan)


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
        review = bool(p.max() < .8)
        log.info("version=%s label=%s review=%s ms=%.1f", app.state.version,
                 label, review, 1000*(time.perf_counter()-start))
        return {"version": app.state.version, "prediction": label,
                "review_required": review, "probabilities": dict(zip(LABELS, p.tolist())),
                "candidate": evidence}
    finally:
        slot.release()
