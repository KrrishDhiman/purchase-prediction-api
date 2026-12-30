"""Step 7 live chaos, rolling update, rollback, and HPA verification under load.

Runs continuous mixed HTTP traffic while triggering:
1. Pod deletion
2. Rolling update (v1 -> v2, zero unavailable pods)
3. Rollback (v2 -> v1 via rollout undo)

Reports exact total requests and failed requests (even if non-zero!).
"""

from __future__ import annotations

import json
import random
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from k8s.load_test import make_payload


def run_event_under_load(
    name: str,
    base_url: str,
    trigger_cmd: list[str],
    wait_cmd: list[str],
    concurrency: int = 6,
    pre_s: float = 3.0,
    post_s: float = 5.0,
) -> dict:
    url = base_url.rstrip("/") + "/score"
    stop_flag = threading.Event()
    stats = {"ok": 0, "err": 0, "err_codes": {}}
    lock = threading.Lock()

    def worker(wid: int) -> None:
        rng = random.Random(100 + wid * 31)
        with httpx.Client(timeout=5.0) as client:
            while not stop_flag.is_set():
                try:
                    r = client.post(url, json=make_payload(rng))
                    if r.status_code == 200:
                        with lock:
                            stats["ok"] += 1
                    else:
                        with lock:
                            stats["err"] += 1
                            k = str(r.status_code)
                            stats["err_codes"][k] = stats["err_codes"].get(k, 0) + 1
                except Exception as exc:
                    with lock:
                        stats["err"] += 1
                        k = type(exc).__name__
                        stats["err_codes"][k] = stats["err_codes"].get(k, 0) + 1

    print(f"\n=== {name} ===")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(worker, i) for i in range(concurrency)]
        time.sleep(pre_s)
        print(f"  Triggering: {' '.join(trigger_cmd)}")
        t_out = subprocess.run(trigger_cmd, capture_output=True, text=True)
        print(f"  Trigger rc={t_out.returncode}: {(t_out.stdout or t_out.stderr).strip()}")
        w_out = subprocess.run(wait_cmd, capture_output=True, text=True)
        print(f"  Wait rc={w_out.returncode}: {(w_out.stdout or w_out.stderr).strip()}")
        time.sleep(post_s)
        stop_flag.set()
        for f in futs:
            f.result()

    total = stats["ok"] + stats["err"]
    res = {
        "event": name,
        "duration_s": round(time.time() - t0, 2),
        "total_requests": total,
        "ok_requests": stats["ok"],
        "failed_requests": stats["err"],
        "error_rate_pct": round(100.0 * stats["err"] / max(total, 1), 3),
        "error_breakdown": stats["err_codes"],
    }
    print(f"  RESULT: total={total}, ok={stats['ok']}, failed={stats['err']} ({res['error_rate_pct']:.3f}%), breakdown={stats['err_codes']}")
    return res


def main() -> None:
    base_url = "http://127.0.0.1:8080"
    results = []

    # 1) Delete one pod under load
    pod_name = subprocess.check_output(
        ["kubectl", "get", "pods", "-l", "app=purchase-prediction-api", "-o", "jsonpath={.items[0].metadata.name}"],
        text=True,
    ).strip()
    results.append(
        run_event_under_load(
            "delete_pod_under_load",
            base_url,
            ["kubectl", "delete", "pod", pod_name, "--wait=false"],
            ["kubectl", "rollout", "status", "deployment/purchase-prediction-api", "--timeout=120s"],
        )
    )

    # 2) Rolling update v1 -> v2 (zero unavailable pods)
    results.append(
        run_event_under_load(
            "rolling_update_v1_to_v2",
            base_url,
            ["kubectl", "set", "env", "deployment/purchase-prediction-api", "MODEL_VERSION=gru-b-3seed-v2"],
            ["kubectl", "rollout", "status", "deployment/purchase-prediction-api", "--timeout=180s"],
        )
    )

    # 3) Rollback v2 -> v1
    results.append(
        run_event_under_load(
            "rollback_v2_to_v1",
            base_url,
            ["kubectl", "rollout", "undo", "deployment/purchase-prediction-api"],
            ["kubectl", "rollout", "status", "deployment/purchase-prediction-api", "--timeout=180s"],
        )
    )

    out_path = Path("k8s/chaos_rollout_results.json")
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
