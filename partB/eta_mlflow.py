import argparse
import json
import os
import sys
import time
from importlib.metadata import version as pkg_version
from pathlib import Path

import joblib
import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent.parent
if str(root) not in sys.path:                      # lets `import eta_data` work from partB/
    sys.path.insert(0, str(root))

import eta_data  # noqa: E402

model_name = "eta-model"
experiment_name = "swiftparcel-eta"
rush_hours = [7, 8, 9, 16, 17, 18, 19]
eps = 1e-9                                         # float tolerance: a value exactly at a threshold passes


def tracking_uri():
    return os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")


def bundle_path(v):
    path = Path("data") / f"eta_{v}.joblib"
    return path if path.exists() else root / path


# ==================================================================== B1: pyfunc + register
class EtaPyfunc(mlflow.pyfunc.PythonModel):
    """wraps a joblib bundle {model, feature_columns, version}.
    returns a DataFrame with columns eta_minutes (1 decimal) and model_version."""

    def load_context(self, context):
        bundle = joblib.load(context.artifacts["bundle"])
        self.model = bundle["model"]
        self.features = list(bundle["feature_columns"])
        self.version = str(bundle["version"])

    def predict(self, context, model_input, params=None):
        x = pd.DataFrame(model_input)[self.features]
        preds = np.round(self.model.predict(x).astype(float), 1)
        return pd.DataFrame({"eta_minutes": preds, "model_version": [self.version] * len(preds)})


def pinned_requirements():
    return [f"{pkg}=={pkg_version(pkg)}" for pkg in ("mlflow", "scikit-learn", "pandas", "numpy", "joblib")]


def register():
    """log v1 and v2 as pyfunc models, register both as eta-model, set prod -> v1 and candidate -> v2."""
    import cloudpickle
    from mlflow import MlflowClient
    from mlflow.models import infer_signature
    from sklearn.metrics import mean_absolute_error

    # store EtaPyfunc by value, so `mlflow models serve` works even if partB/ is not on sys.path
    if __name__ != "__main__":
        cloudpickle.register_pickle_by_value(sys.modules[__name__])

    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment(experiment_name)
    client = MlflowClient()

    fresh = eta_data.make_data(2000, seed=99)
    example = fresh[eta_data.FEATURES].head(5)            # input example
    reqs = pinned_requirements()

    for v, alias in [("v1", "prod"), ("v2", "candidate")]:
        path = bundle_path(v)
        bundle = joblib.load(path)
        model = bundle["model"]

        example_out = pd.DataFrame({"eta_minutes": np.round(model.predict(example), 1),
                                    "model_version": [v] * len(example)})
        signature = infer_signature(example, example_out)
        mae = mean_absolute_error(fresh.eta_minutes, model.predict(fresh[eta_data.FEATURES]))

        with mlflow.start_run(run_name=f"eta-{v}"):
            mlflow.log_params({"bundle_version": v, "estimator": type(model).__name__})
            mlflow.log_metric("fresh_mae", float(mae))
            info = mlflow.pyfunc.log_model(
                name="model",
                python_model=EtaPyfunc(),
                artifacts={"bundle": str(path)},
                signature=signature,
                input_example=example,
                pip_requirements=reqs,
                registered_model_name=model_name,
            )

        ver = info.registered_model_version
        client.set_registered_model_alias(model_name, alias, ver)
        client.set_model_version_tag(model_name, ver, "bundle_version", v)

    print(f"tracking uri: {tracking_uri()}")
    print(f"pinned pip_requirements: {reqs}")
    table = registry_table()
    print(table.to_string(index=False))
    return table


def registry_table():
    from mlflow import MlflowClient
    mlflow.set_tracking_uri(tracking_uri())
    client = MlflowClient()

    aliases = client.get_registered_model(model_name).aliases or {}     # {"prod": "1", ...}
    rows = []
    for mv in client.search_model_versions(f"name='{model_name}'"):
        names = [a for a, ver in aliases.items() if str(ver) == str(mv.version)]
        rows.append({"name": model_name, "version": int(mv.version),
                     "alias": ",".join(sorted(names)) or "-",
                     "bundle": mv.tags.get("bundle_version", "?"), "run_id": mv.run_id[:8]})
    return pd.DataFrame(rows).sort_values("version")


# ==================================================================== B2: decide + gate
def decide(prod, cand, min_rel_gain=0.03, max_p95_ms=10.0, max_slice_regression=0.05):
    """pure function: no I/O, inputs are not changed.
    prod / cand are dicts with keys mae, mae_rush, mae_rain, p95_ms.

    promote only if ALL hold (thresholds are inclusive):
      mae_gain   : (prod mae - cand mae) / prod mae >= min_rel_gain
      latency    : cand p95_ms <= max_p95_ms
      rush_slice : cand mae_rush <= prod mae_rush * (1 + max_slice_regression)
      rain_slice : cand mae_rain <= prod mae_rain * (1 + max_slice_regression)
    """
    gain = (prod["mae"] - cand["mae"]) / prod["mae"]
    rush_change = (cand["mae_rush"] - prod["mae_rush"]) / prod["mae_rush"]
    rain_change = (cand["mae_rain"] - prod["mae_rain"]) / prod["mae_rain"]

    criteria = {
        "mae_gain": gain >= min_rel_gain - eps,
        "latency": cand["p95_ms"] <= max_p95_ms + eps,
        "rush_slice": rush_change <= max_slice_regression + eps,
        "rain_slice": rain_change <= max_slice_regression + eps,
    }
    values = {
        "rel_gain": round(gain, 4), "min_rel_gain": min_rel_gain,
        "cand_p95_ms": cand["p95_ms"], "max_p95_ms": max_p95_ms,
        "rush_change": round(rush_change, 4), "rain_change": round(rain_change, 4),
        "max_slice_regression": max_slice_regression,
    }
    return {"criteria": criteria, "promote": all(criteria.values()), "values": values}


def evaluate(model, fresh, n=200):
    """MAE overall / rush / rain on fresh data + p95 latency of n single-row predictions."""
    x = fresh[eta_data.FEATURES]
    preds = model.predict(x)["eta_minutes"].to_numpy()
    errors = np.abs(preds - fresh["eta_minutes"].to_numpy())
    rush = fresh["hour"].isin(rush_hours).to_numpy()
    rain = (fresh["rain"] == 1).to_numpy()

    for i in range(10):                         # warm-up, not timed
        model.predict(x.iloc[[i]])
    times = []
    for i in range(n):
        start = time.perf_counter()
        model.predict(x.iloc[[i]])
        times.append((time.perf_counter() - start) * 1000)

    return {"mae": round(float(errors.mean()), 3),
            "mae_rush": round(float(errors[rush].mean()), 3),
            "mae_rain": round(float(errors[rain].mean()), 3),
            "p95_ms": round(float(np.percentile(times, 95)), 3)}


def promotion_gate(**thresholds):
    """load @prod and @candidate from the registry, evaluate both on fresh data, call decide()."""
    mlflow.set_tracking_uri(tracking_uri())
    fresh = eta_data.make_data(2000, seed=99)
    prod_model = mlflow.pyfunc.load_model(f"models:/{model_name}@prod")
    cand_model = mlflow.pyfunc.load_model(f"models:/{model_name}@candidate")

    prod = evaluate(prod_model, fresh)
    cand = evaluate(cand_model, fresh)
    result = decide(prod, cand, **thresholds)
    result["metrics"] = {"prod": prod, "candidate": cand}
    result["thresholds"] = thresholds or "defaults"
    return result


def main():
    parser = argparse.ArgumentParser(description="eta-model registry and promotion gate")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("register")
    sub.add_parser("table")
    gate = sub.add_parser("gate")
    gate.add_argument("--min-rel-gain", type=float)
    gate.add_argument("--max-p95-ms", type=float)
    gate.add_argument("--max-slice-regression", type=float)
    args = parser.parse_args()

    if args.cmd == "register":
        register()
    elif args.cmd == "table":
        print(registry_table().to_string(index=False))
    else:
        thresholds = {"min_rel_gain": args.min_rel_gain, "max_p95_ms": args.max_p95_ms,
                      "max_slice_regression": args.max_slice_regression}
        thresholds = {k: v for k, v in thresholds.items() if v is not None}
        result = promotion_gate(**thresholds)

        label = ", ".join(f"{k}={v}" for k, v in thresholds.items()) or "default thresholds"
        print(f"=== promotion_gate({label}) ===")
        print(json.dumps(result, indent=2))
        print(f"DECISION: {'PROMOTE' if result['promote'] else 'DO NOT PROMOTE'}\n")


if __name__ == "__main__":
    main()