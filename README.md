# Module 4 - Assignment 5 - SwiftParcel ETA service

**K. Sree Hasini - DA24B041**

**Video Link** - https://drive.google.com/file/d/1kB3tcVA7tJPjGIFhHQVctk6W--ChZkiI/view?usp=sharing

## I have put the folder link(all assignment recordings) in the gform, please find the assignment 5 video in it.

This repo serves a delivery-time (ETA) prediction model in four ways:

| Part | What | Main files |
|---|---|---|
| **A** | FastAPI REST service: input validation, request IDs, Prometheus metrics; tests; load test | `partA/eta_app.py`, `partA/test_eta_app.py` |
| **B** | MLflow pyfunc + model registry (aliases `prod` / `candidate`), promotion gate, shadow comparison | `partB/eta_mlflow.py`, `partB/test_gate.py`, `partB/shadow_compare.py` |
| **C** | Ray Serve sticky canary (each customer always gets the same model) | `partC/eta_ray.py`, `partC/verify_ray.py` |
| **D** | Release gate / smoke test (exit 0 = release allowed, 1 = blocked) | `partD/smoke_eta.py` |

There are two models:
- **v1**: Ridge regression (current production model)
- **v2**: Gradient Boosting (candidate)

All tables, written answers, the machine description and the "not tested" list are in **[REPORT.md](REPORT.md)**. Screenshots of every result are in **[evidence/](evidence/)**.

---

## 1. Repository layout

```
aiops-assign5/
├── README.md                     this file
├── REPORT.md                     all answers, tables, screenshots, machine, NOT-tested list
├── AI_DISCLOSURE.md              how AI tools were used
├── requirements.txt              Python packages
├── .gitignore                    excludes generated data, MLflow store, caches
├── eta_data.py                   (given) generates the data and trains v1 / v2
├── load_test.py                  (given) load generator
│
├── partA/
│   ├── eta_app.py                FastAPI service
│   ├── test_eta_app.py           15 pytest tests (TestClient)
│   ├── loadtest_results.json     A3.1 load test, v1, 1 worker, concurrency 1-96
│   ├── loadtest_batch1.json      A3.3 batch size 1, concurrency 1
│   ├── loadtest_batch100.json    A3.3 batch size 100, concurrency 1
│   └── loadtest_workers2.json    A3.4 load test with 2 uvicorn workers
│
├── partB/
│   ├── eta_mlflow.py             EtaPyfunc, register(), decide(), promotion_gate() + command line
│   ├── test_gate.py              13 pytest tests of decide() (boundary cases)
│   ├── shadow_compare.py         B3: same 200 requests to prod (5101) and candidate (5102)
│   ├── gate_output.txt           gate output: default thresholds and min_rel_gain = 0.60
│   └── shadow_output.txt         shadow metrics + alias experiment
│
├── partC/
│   ├── eta_ray.py                EtaModel, Router, build(weight, extra_work_ms)
│   ├── verify_ray.py             checks (a)-(e) with asserts and printed evidence
│   └── verify_output.txt         output of verify_ray.py
│
├── partD/
│   ├── smoke_eta.py              8-check release gate
│   └── smoke_output.txt          smoke test runs (Part A v1 and Ray candidate)
│
└── evidence/                     terminal / MLflow UI screenshots, grouped by part
    ├── partA/  partB/  partC/  partD/
```

**Not in the repo.** These are regenerated in setup (section 3):

| Folder / file | Created by |
|---|---|
| `data/` (CSVs and `eta_v1.joblib` / `eta_v2.joblib`) | `python eta_data.py` |
| `mlflow.db`, `mlruns/` | `python partB/eta_mlflow.py register` |

---

## 2. Where each requirement is

| Rubric item | File | Where to look |
|---|---|---|
| **A1** service | `partA/eta_app.py` | the model is loaded once at import (`model`, `MODEL_VERSION`); the `Instance` / `PredictRequest` schemas (ranges, batch 1–500, cross-field rule); the `request_id_and_metrics` middleware (`X-Request-ID`, metrics); the error handlers (422 body, generic 500); `/healthz`, `/metrics` |
| **A2** tests | `partA/test_eta_app.py` | 15 tests, one per area; their names say what they test |
| **A3** load test | `partA/loadtest_*.json` | the tables and reasoning (Little's Law, capacity, 2 workers, percentiles) are in REPORT.md A3 |
| **B1** registry | `partB/eta_mlflow.py` | `EtaPyfunc` (output `eta_minutes`, `model_version`); `register()` (signature, input example, pinned `pip_requirements`, aliases) |
| **B2** gate | `partB/eta_mlflow.py`, `partB/test_gate.py`, `partB/gate_output.txt` | `decide()` is pure; `promotion_gate()` evaluates on fresh data (`make_data(2000, seed=99)`) |
| **B3** shadow | `partB/shadow_compare.py`, `partB/shadow_output.txt` | metrics (i), (ii), (iii) + the alias experiment |
| **C1** canary app | `partC/eta_ray.py` | `bucket()` / `choose_arm()` (SHA-256 sticky split, `X-Beta`); `autoscaling` config; `actor_options` (`num_cpus: 0.25`); `build()` |
| **C2** verification | `partC/verify_ray.py`, `partC/verify_output.txt` | checks (a)–(e), each with an `assert` |
| **C3** short answers | REPORT.md C3 | |
| **D1** release gate | `partD/smoke_eta.py`, `partD/smoke_output.txt` | 8 checks (3 model-sanity, 1 for 422); the abort criteria are in REPORT.md D2 |

**Interface contract** (as given in the assignment):

| Item | Value |
|---|---|
| FastAPI object | `app` in `partA/eta_app.py` |
| Model path | env var `ETA_MODEL` (default `data/eta_v1.joblib`) |
| Loaded model | module-level `model` |
| Part B functions | `register()`, `decide(prod, cand, **thresholds)`, `promotion_gate(**thresholds)` |
| Tracking store | from `MLFLOW_TRACKING_URI` (default `sqlite:///mlflow.db`) |
| Part C builder | `build(weight=0.1, extra_work_ms=0.0)` |
| Part D options | `--url`, `--expect-version`, `--max-p95-ms` (default 80) |

---

## 3. Setup

Tested on Ubuntu (aarch64) in a UTM VM on a MacBook with **Python 3.14.4**. Python 3.10+ should work. If `ray[serve]` has no build for your Python version, use Python 3.11 or 3.12.

> Run **every command from the repo root.** The scripts look for `data/...` from there.

```bash
git clone https://github.com/<username>/aiops-assign5.git
cd aiops-assign5

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Generate the data and both models:

```bash
python eta_data.py
python -c "import pandas as pd, eta_data; pd.read_csv('data/eta_fresh.csv')[eta_data.FEATURES].head(200).to_csv('data/eta_sample.csv', index=False)"
```

This creates `data/eta_train.csv`, `data/eta_fresh.csv`, `data/eta_sample.csv`, `data/eta_v1.joblib` and `data/eta_v2.joblib`.

Ports used:

| Port | Used by |
|---|---|
| 8000 | Part A service |
| 5101 / 5102 | Part B MLflow servers |
| 8001 | Part C Ray app |

---

## 4. Quick check: all tests (no servers needed)

```bash
pytest -v partA/test_eta_app.py partB/test_gate.py
```
Expected: **28 passed** (15 + 13).

---

## 5. Part A - REST service

**Terminal 1:** start the service.
```bash
uvicorn partA.eta_app:app --port 8000
# to serve v2 instead:  ETA_MODEL=data/eta_v2.joblib uvicorn partA.eta_app:app --port 8000
```

**Terminal 2:** try it.
```bash
curl -s localhost:8000/healthz; echo
curl -s -H 'Content-Type: application/json' -H 'X-Request-ID: demo-1' -d '{"instances":[{"distance_km":12.5,"n_stops":4,"hour":8,"weekday":2,"traffic_index":0.4,"rain":0,"weight_kg":10}]}' localhost:8000/v1/models/eta:predict; echo
curl -s -H 'Content-Type: application/json' -d '{"instances":[{"distance_km":200,"n_stops":30,"hour":8,"weekday":2,"traffic_index":0.4,"rain":0,"weight_kg":10}]}' localhost:8000/v1/models/eta:predict; echo
curl -s localhost:8000/metrics | grep eta_
```

Expected:
- The health check returns `ok` and v1.
- The prediction returns 47.2 with `request_id` `demo-1`.
- The 200 km / 30-stop request returns a 422 that mentions "infeasible".
- `/metrics` shows the counter and the histogram.

**A3: load tests** (Terminal 2, with the server from Terminal 1 running):
```bash
# A3.1 / A3.2: concurrency 1-16 as required, plus 32-96 to find where p95 crosses 80 ms
python load_test.py --url http://localhost:8000/v1/models/eta:predict --data data/eta_sample.csv --concurrency 1 2 4 8 16 32 48 64 80 96 --duration 4 --out partA/loadtest_results.json

# A3.3: cost per row
python load_test.py --url http://localhost:8000/v1/models/eta:predict --data data/eta_sample.csv --concurrency 1 --duration 4 --batch 1 --out partA/loadtest_batch1.json
python load_test.py --url http://localhost:8000/v1/models/eta:predict --data data/eta_sample.csv --concurrency 1 --duration 4 --batch 100 --out partA/loadtest_batch100.json
```

**A3.4: the 2-worker change.** Stop Terminal 1 (Ctrl-C), then:
```bash
uvicorn partA.eta_app:app --host 0.0.0.0 --port 8000 --workers 2                    # Terminal 1
python load_test.py --url http://localhost:8000/v1/models/eta:predict --data data/eta_sample.csv --concurrency 1 2 4 8 16 24 32 --duration 4 --out partA/loadtest_workers2.json   # Terminal 2
```

> Load-test numbers depend on the machine. The ones in REPORT.md are from my VM.

---

## 6. Part B — MLflow registry, gate, shadow

Run this in **every** terminal used for Part B:
```bash
export MLFLOW_TRACKING_URI=sqlite:///mlflow.db
```

**B1: register.** Expected: version 1 → `prod` (v1), version 2 → `candidate` (v2).
```bash
rm -rf mlflow.db mlruns              # only if re-running, so the versions are 1 and 2
python partB/eta_mlflow.py register
python partB/eta_mlflow.py table     # prints the registry table again
```

**B2: gate.**
```bash
pytest -v partB/test_gate.py                                                        # 13 passed
python partB/eta_mlflow.py gate | tee partB/gate_output.txt                         # -> PROMOTE
python partB/eta_mlflow.py gate --min-rel-gain 0.60 | tee -a partB/gate_output.txt  # -> DO NOT PROMOTE
```

**B3: shadow** (3 terminals, each with the export above).
```bash
mlflow models serve -m "models:/eta-model@prod" -p 5101 --env-manager local        # Terminal 1
mlflow models serve -m "models:/eta-model@candidate" -p 5102 --env-manager local   # Terminal 2
python partB/shadow_compare.py | tee partB/shadow_output.txt                        # Terminal 3
```
`--env-manager local` uses the current environment instead of building a new one, which is slow and needs internet.

**Optional: the alias experiment** (Terminal 3, both servers still running). It moves `prod` to version 2 and shows that the running server on 5101 still answers v1, then moves the alias back. Paste the whole block at once:
```bash
python - <<'EOF' | tee -a partB/shadow_output.txt
import requests; from mlflow import MlflowClient
c = MlflowClient()
row = {"dataframe_records":[{"distance_km":12.5,"n_stops":4,"hour":8,"weekday":2,"traffic_index":0.4,"rain":0,"weight_kg":10.0}]}
ask = lambda: requests.post("http://127.0.0.1:5101/invocations", json=row).json()["predictions"][0]
print("\nAlias experiment (5101 was started with models:/eta-model@prod):")
print("  before move: prod ->", c.get_model_version_by_alias("eta-model","prod").version, "| 5101 answers", ask())
c.set_registered_model_alias("eta-model","prod","2")
print("  after  move: prod ->", c.get_model_version_by_alias("eta-model","prod").version, "| 5101 answers", ask())
c.set_registered_model_alias("eta-model","prod","1"); print("  alias restored: prod -> 1")
EOF
```

---

## 7. Part C - Ray Serve sticky canary

**C2: verification.** It starts its own 2-CPU Ray, runs checks (a)–(e) and shuts down, in about 1 minute.
```bash
ray stop --force
python partC/verify_ray.py 2>/dev/null | tee partC/verify_output.txt
```
Expected: it ends with `ALL 5 CHECKS PASSED`. The `2>/dev/null` only hides Ray's INFO/WARNING messages.

**C1: run the app and try it.**

Terminal 1:
```bash
ray stop --force
python partC/eta_ray.py --weight 0.1
```
Wait for `serving on http://127.0.0.1:8001/v1/models/eta:predict`.

Terminal 2:
```bash
B='{"customer_id":"cust-00042","instances":[{"distance_km":12.5,"n_stops":4,"hour":8,"weekday":2,"traffic_index":0.4,"rain":0,"weight_kg":10}]}'
curl -s -H 'Content-Type: application/json' -d "$B" localhost:8001/v1/models/eta:predict; echo
curl -s -H 'Content-Type: application/json' -d "$B" localhost:8001/v1/models/eta:predict; echo
curl -s -H 'Content-Type: application/json' -H 'X-Beta: 1' -d "$B" localhost:8001/v1/models/eta:predict; echo
```
Expected:
- The first two calls show the same `arm` (sticky).
- The third shows `"arm":"v2"` (the header override).

**Check the config without starting Ray:**
```bash
python -c "import sys; sys.path.insert(0,'partC'); import eta_ray; print(eta_ray.autoscaling); print('num_cpus per replica:', eta_ray.actor_options['num_cpus'])"
```

---

## 8. Part D - release gate

**Against Part A v1** (`uvicorn partA.eta_app:app --port 8000` running):
```bash
python partD/smoke_eta.py --url http://127.0.0.1:8000/v1/models/eta:predict --expect-version v1; echo "exit code: $?"   # 8/8, exit 0
python partD/smoke_eta.py --url http://127.0.0.1:8000/v1/models/eta:predict --expect-version v2; echo "exit code: $?"   # blocked, exit 1
```

**Against the Ray candidate** (`python partC/eta_ray.py --weight 0.1` running):
```bash
python partD/smoke_eta.py --url http://127.0.0.1:8001/v1/models/eta:predict --expect-version v2 --beta; echo "exit code: $?"   # 8/8, exit 0
```

Options:

| Option | Meaning |
|---|---|
| `--max-p95-ms` | latency limit (default 80) |
| `--beta` | sends `X-Beta: 1`, so the Ray router uses the candidate |
| `--n` | number of requests for the latency check (default 50) |

> After a `| tee`, use `${PIPESTATUS[0]}` instead of `$?` to get the smoke test's exit code.

---
