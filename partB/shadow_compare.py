import argparse
import time

import numpy as np
import pandas as pd
import requests


def ask(session, url, row):
    """send one row, return (eta_minutes, model_version, latency_ms)."""
    start = time.perf_counter()
    response = session.post(url, json={"dataframe_records": [row]}, timeout=30)
    ms = (time.perf_counter() - start) * 1000
    response.raise_for_status()
    pred = response.json()["predictions"][0]
    return float(pred["eta_minutes"]), pred["model_version"], ms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prod", default="http://127.0.0.1:5101/invocations")
    parser.add_argument("--cand", default="http://127.0.0.1:5102/invocations")
    parser.add_argument("--data", default="data/eta_fresh.csv")
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--limit", type=float, default=10.0, help="minutes counted as a big difference")
    args = parser.parse_args()

    data = pd.read_csv(args.data).head(args.n)
    features = [c for c in data.columns if c != "eta_minutes"]
    rows = data[features].to_dict(orient="records")
    prod_session, cand_session = requests.Session(), requests.Session()

    for row in rows[:5]:                                  # warm-up, not measured
        ask(prod_session, args.prod, row)
        ask(cand_session, args.cand, row)

    results = []
    for i, row in enumerate(rows):
        # alternate which server goes first, so neither gets a systematic advantage
        if i % 2 == 0:
            prod_eta, prod_ver, prod_ms = ask(prod_session, args.prod, row)
            cand_eta, cand_ver, cand_ms = ask(cand_session, args.cand, row)
        else:
            cand_eta, cand_ver, cand_ms = ask(cand_session, args.cand, row)
            prod_eta, prod_ver, prod_ms = ask(prod_session, args.prod, row)
        results.append({"prod_eta": prod_eta, "cand_eta": cand_eta, "prod_ver": prod_ver,
                        "cand_ver": cand_ver, "prod_ms": prod_ms, "cand_ms": cand_ms})

    res = pd.DataFrame(results)
    res["truth"] = data["eta_minutes"].to_numpy()
    diff = (res["prod_eta"] - res["cand_eta"]).abs()
    big = diff > args.limit

    def pct(col, q):
        return np.percentile(res[col], q)

    print(f"shadow comparison on {len(res)} identical single-row requests from {args.data}")
    print(f"  prod      : {args.prod}  -> model_version {sorted(res.prod_ver.unique())}")
    print(f"  candidate : {args.cand}  -> model_version {sorted(res.cand_ver.unique())}\n")
    print(f"(i)   mean |prod - candidate|          = {diff.mean():.2f} min  "
          f"(median {diff.median():.2f}, max {diff.max():.2f})")
    print(f"(ii)  requests differing by > {args.limit:g} min  = {big.mean() * 100:.1f} %  ({int(big.sum())}/{len(res)})")
    print(f"(iii) prod      latency p50 / p95 / p99 = "
          f"{pct('prod_ms', 50):.2f} / {pct('prod_ms', 95):.2f} / {pct('prod_ms', 99):.2f} ms")
    print(f"      candidate latency p50 / p95 / p99 = "
          f"{pct('cand_ms', 50):.2f} / {pct('cand_ms', 95):.2f} / {pct('cand_ms', 99):.2f} ms")

    print("\ncontext (the true ETA is known for this replayed data):")
    print(f"      MAE prod = {(res.prod_eta - res.truth).abs().mean():.2f} min, "
          f"MAE candidate = {(res.cand_eta - res.truth).abs().mean():.2f} min")

    if big.any():
        print("\nlargest disagreements (row, prod, candidate, truth):")
        top = res[big].assign(diff=diff[big]).sort_values("diff", ascending=False).head(5)
        for i, r in top.iterrows():
            print(f"      row {i:3d}: prod {r.prod_eta:6.1f}  cand {r.cand_eta:6.1f}  truth {r.truth:6.1f}")


if __name__ == "__main__":
    main()