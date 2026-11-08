import argparse
import math
import sys
import time

import numpy as np
import requests

base = {"distance_km": 10.0, "n_stops": 5, "hour": 11, "weekday": 2,
        "traffic_index": 0.3, "rain": 0, "weight_kg": 10.0}
tolerance = 0.5         


class client:
    def __init__(self, url, beta, customer_id):
        self.url = url
        self.session = requests.Session()
        self.headers = {"X-Beta": "1"} if beta else {}
        self.customer_id = customer_id

    def post(self, rows):
        body = {"customer_id": self.customer_id, "instances": rows}
        return self.session.post(self.url, json=body, headers=self.headers, timeout=10)

    def predict(self, rows):
        response = self.post(rows)
        response.raise_for_status()
        return response.json()["predictions"]

    def sweep(self, field, values):
        """predictions for the base row with one field changed to each value."""
        return self.predict([{**base, field: v} for v in values])


def never_decreases(preds):
    return all(b >= a - tolerance for a, b in zip(preds, preds[1:]))


def run_checks(api, expect_version, max_p95_ms, n):
    results = []
    first = {}

    def check(name, fn):
        try:
            ok, info = fn()
        except Exception as e:                
            ok, info = False, f"{type(e).__name__}: {e}"
        results.append((name, ok, info))

    def contract():
        response = api.post([base])
        if response.status_code != 200:
            return False, f"HTTP {response.status_code}: {response.text[:120]}"
        out = response.json()
        first.update(out)
        preds = out.get("predictions", [])
        ok = (len(preds) == 1 and isinstance(preds[0], (int, float))
              and math.isfinite(preds[0]) and 0 < preds[0] < 24 * 60)
        return ok, f"HTTP 200, predictions = {preds}"

    def version():
        got = first.get("model_version")
        return got == expect_version, f"model_version = {got!r}, expected {expect_version!r}"

    def batch_order():
        rows = [{**base, "distance_km": d} for d in (3, 60, 12, 140, 30)]
        batch = api.predict(rows)
        single = [api.predict([r])[0] for r in rows]
        return batch == single and len(batch) == 5, f"batch = {batch}, one by one = {single}"

    def sanity(field, values):
        def fn():
            preds = api.sweep(field, values)
            return never_decreases(preds), f"{field} {values} -> {preds}"
        return fn

    def invalid():
        bad_range = api.post([{**base, "distance_km": -5}])
        infeasible = api.post([{**base, "distance_km": 200, "n_stops": 30}])
        ok = (bad_range.status_code == 422 and infeasible.status_code == 422
              and "infeasible" in infeasible.text)
        return ok, f"distance_km = -5 -> {bad_range.status_code}; 200 km with 30 stops -> {infeasible.status_code}"

    def latency():
        for _ in range(5):                    
            api.post([base])
        times = []
        for i in range(n):
            start = time.perf_counter()
            response = api.post([{**base, "distance_km": 5 + i % 50}])
            times.append((time.perf_counter() - start) * 1000)
            if response.status_code != 200:
                return False, f"request {i} failed with HTTP {response.status_code}"
        p50, p95 = np.percentile(times, 50), np.percentile(times, 95)
        return p95 <= max_p95_ms, f"p50 = {p50:.1f} ms, p95 = {p95:.1f} ms over {n} requests (limit {max_p95_ms} ms)"

    check("1 contract", contract)
    check("2 version", version)
    check("3 batch-order", batch_order)
    check("4 sanity-distance", sanity("distance_km", [2, 5, 10, 20, 40, 80, 150]))
    check("5 sanity-traffic", sanity("traffic_index", [0.0, 0.25, 0.5, 0.75, 1.0]))
    check("6 sanity-stops", sanity("n_stops", [1, 5, 10, 20, 40]))
    check("7 invalid-422", invalid)
    check("8 latency-p95", latency)
    return results


def main():
    parser = argparse.ArgumentParser(description="ETA release gate (smoke test)")
    parser.add_argument("--url", required=True, help="full predict url, e.g. http://127.0.0.1:8000/v1/models/eta:predict")
    parser.add_argument("--expect-version", required=True, help="model_version the server must report, e.g. v1")
    parser.add_argument("--max-p95-ms", type=float, default=80.0)
    parser.add_argument("--n", type=int, default=50, help="number of requests for the latency check")
    parser.add_argument("--beta", action="store_true", help="send X-Beta: 1 (Ray router -> candidate)")
    parser.add_argument("--customer-id", default="smoke-test")
    args = parser.parse_args()

    api = client(args.url, args.beta, args.customer_id)
    try:
        results = run_checks(api, args.expect_version, args.max_p95_ms, args.n)
    except requests.ConnectionError as e:
        print(f"FAIL: cannot reach {args.url}: {e}")
        return 1

    print(f"smoke test: {args.url}  expect-version={args.expect_version}  max-p95-ms={args.max_p95_ms}\n")
    for name, ok, info in results:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:18s} {info}")
    passed = sum(ok for _, ok, _ in results)
    allowed = passed == len(results)
    print(f"\n{passed}/{len(results)} checks passed -> {'RELEASE ALLOWED' if allowed else 'RELEASE BLOCKED'}")
    return 0 if allowed else 1


if __name__ == "__main__":
    sys.exit(main())