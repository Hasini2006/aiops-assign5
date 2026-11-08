from __future__ import annotations

import logging
import os
import time
import uuid
from pathlib import Path
from typing import List

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field, model_validator
from starlette.exceptions import HTTPException as StarletteHTTPException

log = logging.getLogger("eta_app")

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "data/eta_v1.joblib"


def _resolve(path_str: str) -> Path:
    """Use the path as given; if it is relative and missing from the CWD, try the repo root."""
    p = Path(path_str)
    if p.exists() or p.is_absolute():
        return p
    return REPO_ROOT / p


MODEL_PATH = _resolve(os.getenv("ETA_MODEL", DEFAULT_MODEL))
_bundle = joblib.load(MODEL_PATH)              # {"model", "feature_columns", "version"}
model = _bundle["model"]                       # module-level variable required by the contract
FEATURE_COLUMNS: List[str] = list(_bundle["feature_columns"])
MODEL_VERSION: str = str(_bundle["version"])

MAX_BATCH = 500
PREDICT_PATH = "/v1/models/eta:predict"

class Instance(BaseModel):
    distance_km: float = Field(ge=0.1, le=500)
    n_stops: int = Field(ge=1, le=60)
    hour: int = Field(ge=0, le=23)
    weekday: int = Field(ge=0, le=6)
    traffic_index: float = Field(ge=0, le=1)
    rain: int = Field(ge=0, le=1)
    weight_kg: float = Field(gt=0, le=1000)

    @model_validator(mode="after")
    def feasible(self):
        if self.distance_km > 150 and self.n_stops > 20:
            raise ValueError("infeasible delivery: distance_km > 150 and n_stops > 20")
        return self


class PredictRequest(BaseModel):
    instances: List[Instance] = Field(min_length=1, max_length=MAX_BATCH)


REGISTRY = CollectorRegistry()
REQUESTS = Counter("eta_requests", "Total HTTP requests", ["path", "status"], registry=REGISTRY)
LATENCY = Histogram(
    "eta_request_latency_seconds", "Request latency in seconds", ["path"], registry=REGISTRY,
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.08, 0.1, 0.25, 0.5, 1.0, 2.5),
)
# prometheus_client appends "_total" to counters -> exposed as eta_requests_total{path=..,status=..}

app = FastAPI(title="SwiftParcel ETA service", version=MODEL_VERSION)


def _rid(request: Request) -> str:
    return getattr(request.state, "request_id", None) or str(uuid.uuid4())


def _path_label(request: Request) -> str:
    """Use the route template (bounded cardinality); unknown paths share one label."""
    route = request.scope.get("route")
    return getattr(route, "path", None) or "unmatched"


@app.middleware("http")
async def request_id_and_metrics(request: Request, call_next):
    rid = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    request.state.request_id = rid
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:                                       # last-resort safety net
        log.exception("unhandled error (request_id=%s)", rid)
        response = JSONResponse(status_code=500, content={"error": "internal_error", "request_id": rid})
    response.headers["X-Request-ID"] = rid
    if request.url.path != "/metrics":                      # /metrics itself is not counted
        path = _path_label(request)
        REQUESTS.labels(path=path, status=str(response.status_code)).inc()
        LATENCY.labels(path=path).observe(time.perf_counter() - start)
    return response


@app.exception_handler(RequestValidationError)
async def on_validation_error(request: Request, exc: RequestValidationError):
    details = []
    for err in exc.errors():
        loc = [str(x) for x in err.get("loc", ()) if x != "body"]
        details.append({"field": ".".join(loc) or "body", "msg": err.get("msg", "invalid")})
    return JSONResponse(status_code=422,
                        content={"error": "validation_failed", "details": details, "request_id": _rid(request)})


@app.exception_handler(StarletteHTTPException)
async def on_http_error(request: Request, exc: StarletteHTTPException):
    return JSONResponse(status_code=exc.status_code,
                        content={"error": str(exc.detail), "request_id": _rid(request)})

@app.post(PREDICT_PATH)
def predict(req: PredictRequest, request: Request):
    rid = _rid(request)
    try:
        X = pd.DataFrame([inst.model_dump() for inst in req.instances], columns=FEATURE_COLUMNS)
        preds = model.predict(X)                 # looks up the module global -> monkeypatch-friendly
        predictions = [round(float(p), 1) for p in preds]
    except Exception:
        log.exception("inference failed (request_id=%s)", rid)          # details only in the server log
        return JSONResponse(status_code=500, content={"error": "internal_error", "request_id": rid})
    return {"predictions": predictions, "model_version": MODEL_VERSION, "request_id": rid}


@app.get("/healthz")
def healthz():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)