"""Realistic increasing-load benchmark & chaos/rollout harness for Step 7.

Sends a realistic mix of:
- session lengths k in {1, 2, 3, 5, 10}
- new users (no history) and returning users (valid prior ended session)

Reports per run (3 runs per concurrency level):
- RPS, total requests, error count & error rate (%)
- client end-to-end latency p50 / p95 / p99 (ms)
- server processing latency `server_ms` p50 / p95 / p99 (ms)
- implied network + queueing overhead p50 (ms)
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np


def make_payload(rng: random.Random) -> dict:
    k = rng.choices([1, 2, 3, 5, 10], weights=[35, 15, 22, 18, 10], k=1)[0]
    cats = [2053013555631882655, 2053013558920217191, 2053013552326770905, 999999999999]
    events = [
        {
            "event_time": f"2019-11-05T10:{i:02d}:{rng.randint(0,59):02d}Z",
            "event_type": "cart" if (i == k - 1 and rng.random() < 0.12) else "view",
            "product_id": rng.randint(1000000, 9999999),
            "category_id": rng.choice(cats),
            "price": round(rng.uniform(10.0, 900.0), 2),
        }
        for i in range(k)
    ]
    if rng.random() < 0.45:
        ps = rng.randint(1, 8)
        pp = rng.randint(0, min(ps, 3))
        hist = {
            "prev_sessions": ps,
            "prev_purchases": pp,
            "prev_buy_rate": round(pp / ps, 4),
            "prev_events_total": ps * rng.randint(2, 10),
            "prev_carts_total": rng.randint(0, ps * 2),
            "hours_since_last_session": round(rng.uniform(1.0, 120.0), 2),
            "last_session_end_time": "2019-11-04T12:00:00Z",
        }
    else:
        hist = None
    return {"events": events, "user_history": hist}


def run_load_window(
    base_url: str,
    concurrency: int,
    duration_s: float,
    seed: int = 42,
    timeout_s: float = 5.0,
) -> dict:
    url = base_url.rstrip("/") + "/score"
    stop_at = time.perf_counter() + duration_s
    client_ms: list[float] = []
    server_ms: list[float] = []
    errors = 0
    total = 0
    pod_counts: dict[str, int] = {}
    lock = threading.Lock()

    def worker(wid: int) -> None:
        nonlocal errors, total
        rng = random.Random(seed + wid * 1009)
        local_c: list[float] = []
        local_s: list[float] = []
        local_err = 0
        local_tot = 0
        local_pods: dict[str, int] = {}
        with httpx.Client(timeout=timeout_s) as client:
            while time.perf_counter() < stop_at:
                payload = make_payload(rng)
                t0 = time.perf_counter()
                local_tot += 1
                try:
                    r = client.post(url, json=payload)
                    dt = (time.perf_counter() - t0) * 1000.0
                    if r.status_code == 200:
                        local_c.append(dt)
                        local_s.append(float(r.json()["server_ms"]))
                        pn = r.headers.get("X-Pod-Name", "unknown")
                        local_pods[pn] = local_pods.get(pn, 0) + 1
                    else:
                        local_err += 1
                except Exception:
                    local_err += 1
        with lock:
            client_ms.extend(local_c)
            server_ms.extend(local_s)
            errors += local_err
            total += local_tot
            for pn, c in local_pods.items():
                pod_counts[pn] = pod_counts.get(pn, 0) + c

    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        list(ex.map(worker, range(concurrency)))
    actual_dur = max(time.perf_counter() - t_start, 1e-6)

    c_arr = np.array(client_ms, dtype=np.float64) if client_ms else np.array([0.0])
    s_arr = np.array(server_ms, dtype=np.float64) if server_ms else np.array([0.0])
    net_arr = np.maximum(c_arr - s_arr, 0.0)
    return {
        "concurrency": concurrency,
        "duration_s": round(actual_dur, 2),
        "total_requests": total,
        "ok_requests": len(client_ms),
        "errors": errors,
        "error_rate_pct": round(100.0 * errors / max(total, 1), 3),
        "rps": round(len(client_ms) / actual_dur, 2),
        "client_p50_ms": round(float(np.percentile(c_arr, 50)), 2),
        "client_p95_ms": round(float(np.percentile(c_arr, 95)), 2),
        "client_p99_ms": round(float(np.percentile(c_arr, 99)), 2),
        "server_p50_ms": round(float(np.percentile(s_arr, 50)), 2),
        "server_p95_ms": round(float(np.percentile(s_arr, 95)), 2),
        "server_p99_ms": round(float(np.percentile(s_arr, 99)), 2),
        "network_p50_ms": round(float(np.percentile(net_arr, 50)), 2),
        "pod_distribution": pod_counts,
    }


def snapshot_kubectl() -> str:
    try:
        r = subprocess.run(["kubectl", "top", "pods", "-l", "app=purchase-prediction-api"], capture_output=True, text=True, timeout=10)
        return (r.stdout or r.stderr).strip()
    except Exception as exc:
        return f"error: {exc}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--levels", nargs="+", type=int, default=[2, 8, 20])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--duration", type=float, default=12.0)
    parser.add_argument("--out", type=Path, default=Path("k8s/load_results.json"))
    args = parser.parse_args()

    # Warmup
    with httpx.Client(timeout=5.0) as client:
        for _ in range(10):
            client.post(args.base_url.rstrip("/") + "/score", json=make_payload(random.Random(1)))

    results = {"base_url": args.base_url, "levels": []}
    for conc in args.levels:
        print(f"\n=== Load level: concurrency={conc} ({args.runs} runs x {args.duration}s) ===")
        runs = []
        for r_i in range(1, args.runs + 1):
            res = run_load_window(args.base_url, conc, args.duration, seed=42 + r_i * 17)
            res["run"] = r_i
            res["kubectl_top_pods"] = snapshot_kubectl()
            runs.append(res)
            print(
                f"  run {r_i}: RPS={res['rps']:>7.1f} | err={res['errors']} ({res['error_rate_pct']:.2f}%) | "
                f"client p50/p95/p99={res['client_p50_ms']}/{res['client_p95_ms']}/{res['client_p99_ms']} ms | "
                f"server p50/p95={res['server_p50_ms']}/{res['server_p95_ms']} ms | "
                f"net p50={res['network_p50_ms']} ms"
            )
        results["levels"].append(
            {
                "concurrency": conc,
                "runs": runs,
                "mean_rps": round(float(np.mean([x["rps"] for x in runs])), 2),
                "mean_client_p50_ms": round(float(np.mean([x["client_p50_ms"] for x in runs])), 2),
                "mean_client_p95_ms": round(float(np.mean([x["client_p95_ms"] for x in runs])), 2),
                "mean_client_p99_ms": round(float(np.mean([x["client_p99_ms"] for x in runs])), 2),
                "mean_server_p50_ms": round(float(np.mean([x["server_p50_ms"] for x in runs])), 2),
                "mean_server_p95_ms": round(float(np.mean([x["server_p95_ms"] for x in runs])), 2),
                "mean_network_p50_ms": round(float(np.mean([x["network_p50_ms"] for x in runs])), 2),
                "total_errors": sum(x["errors"] for x in runs),
                "total_requests": sum(x["total_requests"] for x in runs),
            }
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
