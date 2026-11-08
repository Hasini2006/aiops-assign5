import hashlib
import os
import time
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, Header
from pydantic import BaseModel, Field, model_validator
from ray import serve

here = Path(__file__).resolve().parent
root = here.parent
route = "/v1/models/eta:predict"
cpus_per_replica = 0.25

# replicas must be able to `import eta_ray` even when the driver script lives somewhere else
pythonpath = os.pathsep.join(p for p in (str(here), str(root), os.environ.get("PYTHONPATH", "")) if p)
actor_options = {"num_cpus": cpus_per_replica, "runtime_env": {"env_vars": {"PYTHONPATH": pythonpath}}}

autoscaling = {
    "min_replicas": 1,
    "initial_replicas": 1,
    "max_replicas": 3,
    "target_ongoing_requests": 2,    # ~2 requests in flight per replica, then add a replica
    "upscale_delay_s": 5,            # react to a real burst within seconds, ignore 1-2 s blips
    "downscale_delay_s": 60,         # remove replicas slowly so we don't keep restarting them
    "metrics_interval_s": 2,
    "look_back_period_s": 10,
}


# ------------------------------------------------------------------ sticky bucketing
def bucket(customer_id):
    """stable hash of the id -> number in [0, 1). same id gives the same number in every process."""
    digest = hashlib.sha256(customer_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def choose_arm(customer_id, weight, beta=False):
    """candidate if bucket < weight. raising the weight only ADDS customers to the candidate,
    so nobody already on the candidate is moved back to prod."""
    if beta:
        return "v2"
    if not customer_id:
        return "v1"                  # no id -> stay on prod
    return "v2" if bucket(customer_id) < weight else "v1"


# ------------------------------------------------------------------ request schema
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
    customer_id: Optional[str] = None
    instances: List[Instance] = Field(min_length=1, max_length=500)


# ------------------------------------------------------------------ model deployment
@serve.deployment(ray_actor_options=actor_options)
class EtaModel:
    """loads the joblib bundle ONCE per replica and predicts a batch of rows."""

    def __init__(self, model_path, extra_work_ms=0.0):
        import joblib
        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.features = list(bundle["feature_columns"])
        self.version = str(bundle["version"])
        self.extra_work_ms = float(extra_work_ms)
        self.name = f"{self.version}-pid{os.getpid()}"      # which replica answered

    def predict(self, rows):
        import pandas as pd
        if self.extra_work_ms > 0:                          # fake extra CPU work (to test autoscaling)
            end = time.perf_counter() + self.extra_work_ms / 1000
            while time.perf_counter() < end:
                pass
        x = pd.DataFrame(rows, columns=self.features)
        preds = [round(float(p), 1) for p in self.model.predict(x)]
        return {"predictions": preds, "model_version": self.version, "served_by": self.name}


# ------------------------------------------------------------------ router (FastAPI ingress)
api = FastAPI(title="SwiftParcel ETA - sticky canary")


@serve.deployment(ray_actor_options=actor_options)
@serve.ingress(api)
class Router:
    def __init__(self, prod, candidate, weight=0.1):
        self.arms = {"v1": prod, "v2": candidate}
        self.weight = float(weight)

    @api.post(route)
    async def predict(self, req: PredictRequest, x_beta: Optional[str] = Header(default=None)):
        arm = choose_arm(req.customer_id, self.weight, beta=(x_beta or "").strip() == "1")
        rows = [inst.model_dump() for inst in req.instances]
        out = await self.arms[arm].predict.remote(rows)
        return {**out, "arm": arm, "customer_id": req.customer_id}

    @api.get("/healthz")
    async def healthz(self):
        return {"status": "ok", "weight": self.weight}


def model_path(v):
    path = Path("data") / f"eta_{v}.joblib"
    return str((path if path.exists() else root / path).resolve())    # absolute path for the replicas


def build(weight=0.1, extra_work_ms=0.0):
    """the Serve app: Router -> EtaProd (2 replicas) and EtaCandidate (autoscaling 1-3)."""
    prod = EtaModel.options(name="EtaProd", num_replicas=2).bind(model_path("v1"), extra_work_ms)
    candidate = EtaModel.options(name="EtaCandidate", autoscaling_config=autoscaling) \
                        .bind(model_path("v2"), extra_work_ms)
    return Router.bind(prod, candidate, weight)


app = build()      # lets `serve run partC.eta_ray:app` work too


if __name__ == "__main__":
    import argparse
    import ray

    parser = argparse.ArgumentParser()
    parser.add_argument("--weight", type=float, default=0.1)
    parser.add_argument("--extra-work-ms", type=float, default=0.0)
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()

    ray.init(num_cpus=2, include_dashboard=False)
    serve.start(http_options={"host": "127.0.0.1", "port": args.port})
    serve.run(build(args.weight, args.extra_work_ms), name="eta", route_prefix="/")
    print(f"serving on http://127.0.0.1:{args.port}{route}  (weight={args.weight}). Ctrl-C to stop.")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        serve.shutdown()