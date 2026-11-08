import concurrent.futures as cf
import sys
import time
from collections import Counter
from pathlib import Path

import ray
import requests
from ray import serve

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eta_ray 

port = 8001
url = f"http://127.0.0.1:{port}{eta_ray.route}"
app_name = "eta"
row = {"distance_km": 12.5, "n_stops": 4, "hour": 8, "weekday": 2,
       "traffic_index": 0.4, "rain": 0, "weight_kg": 10.0}
customers = [f"cust-{i:05d}" for i in range(1000)]      


def title(text):
    print(f"\n{'=' * 78}\n{text}\n{'=' * 78}")


def deploy(weight):
    start = time.time()
    serve.run(eta_ray.build(weight=weight), name=app_name, route_prefix="/")
    print(f"  deployed app '{app_name}' with weight={weight} in {time.time() - start:.1f}s")


def ask(customer_id, beta=False):
    headers = {"X-Beta": "1"} if beta else {}
    body = {"customer_id": customer_id, "instances": [row]}
    response = requests.post(url, json=body, headers=headers, timeout=30)
    response.raise_for_status()
    out = response.json()
    assert out["arm"] == out["model_version"], f"arm and model do not match: {out}"
    return out


def get_arms(ids, beta=False):
    """ask for every id (8 at a time); return {id: arm} and how many answers each replica gave."""
    with cf.ThreadPoolExecutor(8) as pool:
        answers = list(pool.map(lambda c: ask(c, beta), ids))
    arms = {c: a["arm"] for c, a in zip(ids, answers)}
    replicas = Counter(a["served_by"] for a in answers)
    return arms, replicas


def share_on_candidate(arms):
    return sum(a == "v2" for a in arms.values()) / len(arms)


def main():
    ray.init(num_cpus=2, include_dashboard=False, log_to_driver=False)
    serve.start(http_options={"host": "127.0.0.1", "port": port})
    print(f"ray cluster: CPU = {ray.cluster_resources().get('CPU')}")
    print(f"candidate autoscaling_config: {eta_ray.autoscaling}")

    # ------------------------------------------------------------------ (a)
    title("(a) weight = 0.2: share of 1000 distinct customers routed to the candidate")
    deploy(0.2)
    for name, dep in serve.status().applications[app_name].deployments.items():
        print(f"  deployment {name:13s} status={dep.status} replicas={dict(dep.replica_states)}")
    used = ray.cluster_resources()["CPU"] - ray.available_resources().get("CPU", 0)
    print(f"  CPUs reserved by the app: {used:.2f} of {ray.cluster_resources()['CPU']:.0f}")
    assert used <= 2.0

    first, replicas = get_arms(customers)
    share = share_on_candidate(first)
    print(f"  candidate share = {share:.3f}  ({sum(a == 'v2' for a in first.values())} of 1000 customers)")
    print(f"  replicas that answered: {dict(replicas)}")
    assert abs(share - 0.2) <= 0.04, f"share {share} is not within 0.2 +/- 0.04"
    print("  PASS (a)")

    # ------------------------------------------------------------------ (b)
    title("(b) 200 customers each get the same arm on a second call")
    sample = customers[:200]
    second, _ = get_arms(sample)
    changed = [c for c in sample if second[c] != first[c]]
    print(f"  arms in the sample: {dict(Counter(first[c] for c in sample))}")
    print(f"  examples: " + ", ".join(f"{c} -> {first[c]}/{second[c]}" for c in sample[:4]))
    print(f"  changed on the second call: {len(changed)} of {len(sample)}")
    assert not changed
    print("  PASS (b)")

    # ------------------------------------------------------------------ (c)
    title("(c) the same arms after REDEPLOYING the identical app")
    old_replicas = sorted(replicas)
    serve.delete(app_name)
    print("  serve.delete() done -> all replicas removed")
    deploy(0.2)
    third, new_replicas = get_arms(sample)
    changed = [c for c in sample if third[c] != first[c]]
    print(f"  old replicas: {old_replicas}")
    print(f"  new replicas: {sorted(new_replicas)}")
    print(f"  changed after redeploy: {len(changed)} of {len(sample)}")
    assert not set(old_replicas) & set(new_replicas), "replicas should be new processes"
    assert not changed
    print("  PASS (c)")

    # ------------------------------------------------------------------ (d)
    title("(d) raise weight 0.2 -> 0.5: nobody on the candidate moves back to prod")
    deploy(0.5)
    after, _ = get_arms(customers)
    was_candidate = [c for c in customers if first[c] == "v2"]
    moved_back = [c for c in was_candidate if after[c] != "v2"]
    newly_added = [c for c in customers if first[c] == "v1" and after[c] == "v2"]
    print(f"  candidate share is now {share_on_candidate(after):.3f}")
    print(f"  customers on the candidate at 0.2: {len(was_candidate)}; moved back to prod: {len(moved_back)}; "
          f"newly added to the candidate: {len(newly_added)}")
    assert not moved_back
    print("  PASS (d)")

    # ------------------------------------------------------------------ (e)
    title("(e) X-Beta: 1 forces the candidate for 50 requests")
    prod_customers = [c for c in customers if after[c] == "v1"][:50]     # customers normally on prod
    forced, _ = get_arms(prod_customers, beta=True)
    normal, _ = get_arms(prod_customers[:5])
    print(f"  50 prod customers WITH the header   : {dict(Counter(forced.values()))}")
    print(f"  5 of them again WITHOUT the header  : {dict(Counter(normal.values()))}")
    assert len(forced) == 50 and all(a == "v2" for a in forced.values())
    assert all(a == "v1" for a in normal.values())
    print("  PASS (e)")

    title("ALL 5 CHECKS PASSED")
    serve.shutdown()
    ray.shutdown()


if __name__ == "__main__":
    main()