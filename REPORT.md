# Module 4 - Assignment 5 Report: SwiftParcel ETA service

**Name / Roll no.:** K. Sree Hasini / DA24B041

**Machine:** Linux VM (Ubuntu, aarch64) under UTM on a MacBook, 4 vCPU, 7.2 GB RAM, Python 3.14.4. 
---

## Part A - REST service

### A1. The service (`partA/eta_app.py`)

The model is loaded **once**, when the app starts (path from `ETA_MODEL`, default `data/eta_v1.joblib`). The seven requirements are covered like this:

![A1: healthz, a prediction and the /metrics output](evidence/partA/a1_healthz_predict_metrics.png)

### A2. Tests (`partA/test_eta_app.py`)

There are 15 pytest tests using FastAPI's `TestClient`, and all pass. They cover:
- a valid request, and the prediction matching the model;
- batch order kept;
- three kinds of bad input: a missing field, values out of range, and the wrong type;
- the cross-field rule: rejected when both conditions hold, accepted when only one does;
- both batch-size limits: 0 rows rejected and 1 row accepted; 500 rows accepted and 501 rejected;
- the request ID: echoed, generated as a UUID, and also present on a 422 error;
- the metrics output: counter values, histogram buckets including `+Inf`, `_sum` and `_count`, and `/metrics` not counted;
- a generic 500, by using `monkeypatch` to make the model raise an error.
![A: check tests](evidence/partA/a_15tests_passed.png)
Each test checks the exact status code and body, so it fails if that behaviour breaks.

### A3.1 Load test (v1, 1 uvicorn worker, 4 s per level)

| concurrency | requests | rps | p50 ms | p95 ms | p99 ms | errors |
|---:|---:|---:|---:|---:|---:|---:|
| 1  | 4300 | 1075.0 | 0.9  | 1.0   | 1.1   | 0 |
| 2  | 5260 | **1315.0** | 1.5  | 1.6   | 2.1   | 0 |
| 4  | 4950 | 1237.5 | 3.1  | 4.7   | 5.9   | 0 |
| 8  | 4806 | 1201.5 | 6.3  | 10.2  | 13.0  | 0 |
| 16 | 4743 | 1185.8 | 13.1 | 19.4  | 23.5  | 0 |
| 32 *(extra)* | 4711 | 1177.8 | 26.8 | 34.6  | 38.7  | 0 |
| 48 *(extra)* | 4666 | 1166.5 | 40.8 | 51.7  | 57.8  | 0 |
| 64 *(extra)* | 4606 | 1151.5 | 55.3 | **67.6** | 74.7  | 0 |
| 80 *(extra)* | 4543 | 1135.8 | 70.1 | **83.6** | 95.6  | 0 |
| 96 *(extra)* | 4508 | 1127.0 | 85.5 | 100.0 | 114.7 | 0 |

The assignment asks for 1–16. I added 32–96 to find where p95 crosses 80 ms. (Raw data: `partA/loadtest_results.json`.)

![A3.1: load test output, 1 worker](evidence/partA/a3_1_loadtest_v1_1worker_final.png)

### A3.2 Saturation point and capacity under the SLO (p95 ≤ 80 ms)

**Saturation point: concurrency ≈ 2. Capacity under the SLO: ≈ 1,315 rps.**

**Step 1 — throughput stops growing.** Throughput rises from 1075.0 to 1315.0 rps between c = 1 and c = 2 (+22 %). After that it does not go up any more: 1237.5, 1201.5, 1185.8 rps, so it is flat or slightly down. Meanwhile latency doubles every time concurrency doubles (p50: 1.5 → 3.1 → 6.3 → 13.1 ms). This means the single worker is already busy all the time from about c = 2.

**Step 2 — Little's Law.** For a closed-loop test, L = λ × W, where L is the requests in flight (concurrency), λ is the throughput, and W is the time per request. So W = L ÷ λ:

| c | L ÷ λ | measured p50 |
|---:|---:|---:|
| 16 | 16 ÷ 1185.8 = 13.5 ms | 13.1 ms |
| 64 | 64 ÷ 1151.5 = 55.6 ms | 55.3 ms |
| 80 | 80 ÷ 1135.8 = 70.4 ms | 70.1 ms |

The predicted time matches the measured time. Since λ is stuck at about 1,150–1,300 rps, adding more requests only makes W bigger. The extra requests just wait in a queue, which is exactly what saturation means.

**Step 3 — the SLO limit.** p95 is 67.6 ms at c = 64 (pass) and 83.6 ms at c = 80 (fail). So the SLO breaks somewhere between 64 and 80 requests in flight.Bound is at around c=72
![A3.2: SLO limit](evidence/partA/a3_slo_72.png)
**Step 4 — capacity.** Capacity is the highest throughput among the rows that meet the SLO, which is **1315.0 rps (at c = 2)**. The server can sustain about 1,150–1,240 rps with up to 64 requests in flight. Pushing concurrency higher never raises throughput; it only adds latency until the SLO breaks.

### A3.3 Cost per row: batch 1 vs batch 100 (concurrency 1)

Cost per row = p50 latency of one request ÷ batch size.

| | batch 1 | batch 100 |
|---|---:|---:|
| requests/s | 1056.0 | 788.5 |
| p50 per request | 0.9 ms | 1.2 ms |
| **ms per row** | **0.9 ms** | **0.012 ms** |
| rows/s | ≈ 1,056 | ≈ 78,850 |

A row is about **75× cheaper** in a batch of 100. Each request has a fixed cost that is paid once, no matter how many rows it carries: the HTTP call, reading the JSON, pydantic validation, building the DataFrame, and the metrics. The Ridge model itself is just a small calculation over 7 numbers per row, and numpy does it for all rows at once. So 100 rows take only about 0.3 ms more than 1 row, and the fixed cost is shared by all 100 rows.

### A3.4 One change to roughly double capacity: 2 uvicorn workers

**Why it should help:** one uvicorn worker is one Python process. Because of the GIL it uses only about one CPU core, which is why throughput levelled off. With `--workers 2`, two processes can serve requests at the same time on two cores, so capacity should roughly double.

```bash
uvicorn partA.eta_app:app --host 0.0.0.0 --port 8000 --workers 2
```

| concurrency | rps, 1 worker | rps, 2 workers | speed-up | p95, 1 worker | p95, 2 workers |
|---:|---:|---:|---:|---:|---:|
| 1  | 1075.0 | 1063.8 | 0.99× | 1.0 ms  | 1.0 ms  |
| 2  | 1315.0 | 1810.8 | 1.38× | 1.6 ms  | 1.4 ms  |
| 4  | 1237.5 | 2059.0 | 1.66× | 4.7 ms  | 2.8 ms  |
| 8  | 1201.5 | 2165.2 | 1.80× | 10.2 ms | 6.1 ms  |
| 16 | 1185.8 | **2190.5** | 1.85× | 19.4 ms | 11.5 ms |
| 32 | 1177.8 | 2062.8 | 1.75× | 34.6 ms | 27.0 ms |

**Honest result: it did not fully double.**
- **Peak vs peak:** 1315.0 → 2190.5 rps, which is **1.67×**.
- **At the same concurrency (8–32):** 1.75–1.85×.
- **Latency improved too:** for example, p95 at c = 16 went from 19.4 to 11.5 ms.
- **No gain at c = 1:** with one request at a time, only one worker can be busy.
- **SLO still met at c = 32** (p95 = 27.0 ms). I didn't test higher, so the capacity with 2 workers is at least ≈ 2,190 rps.

The most likely reason it isn't 2× is that `load_test.py` runs on the same VM and uses CPU too, so the two workers don't get the cores to themselves.

**Trade-offs:**
- Each worker loads its own copy of the model, so RAM use doubles.
- Prometheus counters are kept separately in each worker, so `/metrics` shows only one worker's counts.

![A3.3 and A3.4: 2-worker load test and batch 1 vs 100](evidence/partA/a3_loadtest_session_workers2_results_batch.png)

### A3.5 Why p95/p99 rather than the mean?

Latency is skewed: most requests are fast, so the mean stays low even when some users wait much longer. At c = 80, for example, the p50 was 70.1 ms but the p95 was 83.6 ms. p95/p99 show what the slowest 5 % / 1 % of users actually get, which is what an SLO promises and where overload shows up first.

---

## Part B - MLflow: registry, gate and shadow

All Part B runs use a **SQLite tracking store**: `MLFLOW_TRACKING_URI=sqlite:///mlflow.db`.

### B1. Register

Each model was logged with:
- a **signature**, built from 5 real input rows and the model's real output;
- an **input example** (the same 5 rows);
- **pinned `pip_requirements`**: `mlflow==3.17.2, scikit-learn==1.9.1, pandas==3.1.0, numpy==2.5.4, joblib==1.6.0`.

Both models are registered as `eta-model`, with the alias `prod` on v1 and `candidate` on v2.

| version | alias | bundle | estimator | MAE on fresh data (min) |
|---:|---|---|---|---:|
| 1 | **prod** | v1 | Ridge | 11.955 |
| 2 | **candidate** | v2 | GradientBoostingRegressor | 6.105 |

![B1: registry table in the terminal](evidence/partB/b1_registry_terminal.png)

![B1: the two runs and their registered models in the MLflow UI](evidence/partB/b1_registry_mlflow_ui.png)

### B2. Promotion gate
A value exactly at a limit counts as a pass.

**Tests:** `partB/test_gate.py` has 13 tests of `decide()` with made-up numbers. With prod = (MAE 10, rush 20, rain 12, p95 3 ms), the limits are: cand MAE ≤ 9.7, p95 ≤ 10 ms, rush ≤ 21.0, rain ≤ 12.6.

![B2: 13 tests passed](evidence/partB/b2_test_gate_13_passed.png)

**Gate output (`partB/gate_output.txt`):**

| metric (fresh data) | prod (v1) | candidate (v2) | change |
|---|---:|---:|---:|
| MAE overall | 11.955 | 6.105 | −48.9 % |
| MAE rush hour | 19.680 | 8.580 | −56.4 % |
| MAE rain | 11.623 | 6.285 | −45.9 % |
| single-row p95 | 0.762 ms | 0.728 ms | ≤ 10 ms |

| run | mae_gain | latency | rush_slice | rain_slice | promote |
|---|---|---|---|---|---|
| default thresholds | ✓ (0.489 ≥ 0.03) | ✓ | ✓ | ✓ | **true → PROMOTE** |
| `min_rel_gain = 0.60` | ✗ (0.489 < 0.60) | ✓ | ✓ | ✓ | **false → DO NOT PROMOTE** |

With the defaults, v2 passes everything. With a 60 % gain required, only the gain check fails, and that alone blocks the promotion.

![B2: gate with default thresholds — PROMOTE](evidence/partB/b2_gate_default_promote.png)

![B2: gate with min_rel_gain = 0.60 — DO NOT PROMOTE](evidence/partB/b2_gate_min_rel_gain_060_do_not_promote.png)

### B3. Shadow comparison

I served `prod` on port 5101 and `candidate` on port 5102 with `mlflow models serve`. I then sent the **same 200 requests** (the first 200 rows of `data/eta_fresh.csv`, one row each) to both servers. Each row went to both, and I switched which server got it first each time, so the comparison is fair.

| metric | prod (v1) | candidate (v2) |
|---|---:|---:|
| **(i)** mean absolute difference between the predictions | **9.48 min** | |
| **(ii)** requests that differ by more than 10 min | **35 %** (70 of 200) | |
| **(iii)** p95 latency | **5.04 ms** | **4.97 ms** |
| MAE against the real delivery time (for context) | 11.42 min | 6.11 min |

**Decision.** I would promote v2, but gradually through a canary, not all at once. v2's error is about half of v1's (6.11 vs 11.42 min), it passed every check in the B2 gate, and it is just as fast (p95 about 5 ms for both). However, the two models differ by more than 10 minutes on about a third of requests, so customers will clearly notice the change. In the 5 biggest differences, v2 was closer to the real time each time, so the change is an improvement. I would give v2 to a small group of customers first (Part C), watch the abort criteria (Part D), and only then move `prod` to v2 for everyone.

**Why moving an alias doesn't change a running server.** `models:/eta-model@prod` is looked up only **once, when the server starts**: MLflow finds which version the alias points to, downloads that model and loads it into memory. The alias is just a label in the registry, and the running server never checks it again. I tested this: while the server on 5101 was running, I moved `prod` to version 2, and it still answered with v1.

```
before move: prod -> 1 | 5101 answers {'eta_minutes': 47.2, 'model_version': 'v1'}
after  move: prod -> 2 | 5101 answers {'eta_minutes': 47.2, 'model_version': 'v1'}
```

**Two ways to pick up the new version without dropping requests:**
1. **Rolling (blue-green) restart.** Start new server instances. They read the alias at start-up, so they load v2. Once they pass a health check, move the traffic to them, and stop the old servers only after they finish the requests they are still handling.
2. **Hot reload inside the server.** A background thread checks the alias every few seconds. When it changes, the thread loads the new model next to the old one and swaps it in with one quick step. New requests use the new model, and requests already in progress finish on the old one.

---

## Part C - Ray Serve: sticky canary

### C1. The app (`partC/eta_ray.py`)

- **`EtaModel`** is a Serve deployment. Each replica loads the bundle once, in `__init__`, and predicts a batch of rows. It is deployed twice:
  - **prod** (`EtaProd`): v1 with **2 replicas**.
  - **candidate** (`EtaCandidate`): v2 with an **`autoscaling_config`** of min 1 and max 3 replicas.
- **`Router`** (the FastAPI ingress) takes `{"customer_id": ..., "instances": [...]}` and returns the model's output plus `"arm": "v1"` or `"v2"`.
- **Sticky canary:** the router turns the `customer_id` into a number between 0 and 1 using a **SHA-256 hash**. If the number is below `weight`, the customer goes to v2; otherwise to v1. The same id always gives the same number, so a customer always gets the same arm. And since the split is by customer, about `weight` of the **customers** (not requests) get v2.
- **Header override:** `X-Beta: 1` sends that request to v2.
- **Fractional CPUs:** every replica reserves 0.25 CPU. At most that is 0.25 (router) + 2 × 0.25 (prod) + 3 × 0.25 (candidate) = **1.5 CPU**, which fits on 2 CPUs.
- `build(weight=0.1, extra_work_ms=0.0)` returns the app.

Manual check — the same customer twice, then once with `X-Beta: 1`:

```
{"predictions":[47.2],"model_version":"v1","served_by":"v1-pid46590","arm":"v1","customer_id":"cust-00042"}
{"predictions":[47.2],"model_version":"v1","served_by":"v1-pid46590","arm":"v1","customer_id":"cust-00042"}
{"predictions":[63.1],"model_version":"v2","served_by":"v2-pid46620","arm":"v2","customer_id":"cust-00042"}
```

![C1: same customer twice, then with X-Beta](evidence/partC/c1_curl_sticky_and_xbeta.png)

### C2. Verification (`partC/verify_ray.py`)

The script runs `ray.init(num_cpus=2)` and deploys the app. It uses 1000 distinct customer ids and weight = 0.2, checks each rule with an **`assert`**, and **prints the evidence**. All 5 passed (`partC/verify_output.txt`):

| check | printed evidence |
|---|---|
| (a) share on the candidate | 208 of 1000 = **0.208**, inside 0.2 ± 0.04. The app reserved 1.00 of 2 CPUs. |
| (b) 200 customers, second call | 167 on v1 and 33 on v2; **0 of 200 changed** arm |
| (c) after redeploying (`serve.delete` and then `serve.run`) | all replicas had new process ids; **0 of 200 changed** arm |
| (d) weight 0.2 → 0.5 | share became 0.520; **0 of the 208 candidate customers moved back** to prod, and 312 new customers joined v2 |
| (e) `X-Beta: 1` on 50 requests from prod customers | **50 of 50 went to v2**; without the header the same customers went back to v1 |

![C2: verify_ray.py, all 5 checks passed](evidence/partC/c2_verify_ray_all_5_passed.png)

### C3. Short answers

**1. Why not Python's built-in `hash()`?**
Python **salts** string hashes with a random value every time a new process starts (`PYTHONHASHSEED`). So the same `customer_id` would get a different hash in each router replica and after every restart or redeploy, and the customer would keep switching between v1 and v2. That breaks stickiness, and check (c) would fail. SHA-256 gives the same value for the same id on every machine and every run.

**2. Why stickiness matters.**
- *For the ETA product:* a customer who refreshes the tracking page should see a steady ETA. In my test the same delivery got 47.2 min from v1 and 63.1 min from v2, so switching between models would make the ETA jump around and customers would stop trusting it. Stickiness also means a complaint can be traced back to one model.
- *For analysing the experiment:* the experiment compares customers, so each customer must see only one model. Then the v1 and v2 groups can be compared fairly on things like complaints, late deliveries and repeat orders. If customers were mixed, both groups would get both models and the difference would be hidden.

**3. Autoscaling parameters.**
`target_ongoing_requests = 2` adds a replica once each replica has about 2 requests in progress, so the candidate scales up before requests start queueing and p95 rises. `upscale_delay_s = 5` reacts within seconds to a real increase in traffic but ignores very short spikes. `downscale_delay_s = 60` removes replicas slowly, because starting a replica (new process plus loading the model) takes a few seconds, and scaling up and down again and again would hurt latency. `max_replicas = 3` keeps the whole app at 1.5 CPU, so it fits within the 2-CPU budget, and `min_replicas = 1` keeps the canary always ready.

---

## Part D - Release gate

### D1. Smoke test (`partD/smoke_eta.py`)

Usage: `smoke_eta.py --url ... --expect-version ... [--max-p95-ms 80]`. It exits with **0 if every check passes** and **1 if any fail**. There are 8 checks:

| # | check | what it tests |
|---|---|---|
| 1 | contract | a normal request returns 200 with one sensible prediction (a number, > 0, < 24 h) |
| 2 | version | `model_version` equals `--expect-version` |
| 3 | batch-order | 5 rows sent together give the same answers, in the same order, as sending them one by one |
| 4 | **model sanity: distance** | a longer distance must not give a shorter ETA |
| 5 | **model sanity: traffic** | heavier traffic must not give a shorter ETA |
| 6 | **model sanity: stops** | more stops must not give a shorter ETA |
| 7 | **invalid input → 422** | `distance_km = -5` and an infeasible delivery (200 km, 30 stops) both return 422 |
| 8 | latency | p95 over 50 requests ≤ `--max-p95-ms` |

| run | result | exit code |
|---|---|---|
| Part A (v1), `--expect-version v1` | 8/8 passed, p95 4.8 ms → RELEASE ALLOWED | **0** |
| Part A (v1), `--expect-version v2` | 7/8, the version check failed → RELEASE BLOCKED | **1** |
| Part C Ray candidate (`--beta`), `--expect-version v2` | 8/8 passed, p95 15.3 ms → RELEASE ALLOWED | **0** |

The second run shows the gate really stops a bad release. The sanity checks passed for both models. For example, as distance goes from 2 to 150 km, the v1 ETA rises from 21.0 to 402.7 min.

![D1: pass against Part A (v1)](evidence/partD/d1_smoke_part_a_v1_pass.png)

![D1: blocked when the version is wrong (exit code 1)](evidence/partD/d1_smoke_wrong_version_blocked.png)

![D1: pass against the Ray candidate (v2)](evidence/partD/d1_smoke_ray_v2_pass.png)

### D2. Abort criteria for a 10 % canary of v2

The v2 group is always compared with the v1 group over the same window. If any of these happen, the canary is stopped and everyone goes back to v1.

| # | metric | abort threshold | window |
|---|---|---|---|
| 1 | **5xx error rate** of v2 (from `eta_requests_total`) | > 1 %, or > 2× the v1 error rate | rolling 5 min, at least 200 v2 requests |
| 2 | **p95 latency** of v2 (from `eta_request_latency_seconds`) | > 80 ms (the SLO), or > 1.5× v1's p95 | 3 one-minute windows in a row |
| 3 | **prediction shift**: median v2 ETA vs v1, and % of v2 predictions < 1 min or > 24 h | median differs by > 20 %, or > 0.1 % of predictions make no sense | rolling 30 min |
| 4 | **real accuracy**: MAE against actual delivery times, overall and in rush hour | v2 more than 5 % worse than v1 | rolling 24 h, at least 500 completed deliveries per group |

Criteria 1 and 2 catch crashes and slowness within minutes. Criterion 3 catches strange predictions before the real delivery times are known. Criterion 4 confirms whether v2 is really more accurate, but it is slow, because deliveries have to finish first.

---