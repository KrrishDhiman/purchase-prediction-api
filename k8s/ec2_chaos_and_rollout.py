"""Step 7 EC2/k3s chaos, rolling update, and rollback test over SSH."""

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

from k8s.load_test import make_payload


def make_kubectl(ssh_host: str, ssh_key: str) -> list[str]:
    return [
        "ssh",
        "-i",
        ssh_key,
        "-o",
        "StrictHostKeyChecking=no",
        ssh_host,
        "sudo k3s kubectl",
    ]


def run_ssh_kubectl(ssh_host: str, ssh_key: str, cmd_tail: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["ssh", "-i", ssh_key, "-o", "StrictHostKeyChecking=no", ssh_host, f"sudo k3s kubectl {cmd_tail}"],
        capture_output=True,
        text=True,
    )


def run_event_under_load(
    name: str,
    base_url: str,
    ssh_host: str,
    ssh_key: str,
    trigger_tail: str,
    wait_tail: str,
    concurrency: int = 6,
    pre_s: float = 5.0,
    post_s: float = 5.0,
) -> dict:
    url = base_url.rstrip("/") + "/score"
    stop_flag = threading.Event()
    stats = {"ok": 0, "err": 0, "err_codes": {}, "pods": {}}
    lock = threading.Lock()

    def worker(wid: int) -> None:
        rng = random.Random(200 + wid * 37)
        with httpx.Client(timeout=8.0) as client:
            while not stop_flag.is_set():
                try:
                    r = client.post(url, json=make_payload(rng))
                    if r.status_code == 200:
                        pn = r.headers.get("X-Pod-Name", "unknown")
                        with lock:
                            stats["ok"] += 1
                            stats["pods"][pn] = stats["pods"].get(pn, 0) + 1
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

    print(f"\n=== EC2: {name} ===")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(worker, i) for i in range(concurrency)]
        time.sleep(pre_s)
        print(f"  Triggering: kubectl {trigger_tail}")
        tr = run_ssh_kubectl(ssh_host, ssh_key, trigger_tail)
        print(f"  Trigger rc={tr.returncode}: {(tr.stdout or tr.stderr).strip()}")
        wr = run_ssh_kubectl(ssh_host, ssh_key, wait_tail)
        print(f"  Wait rc={wr.returncode}: {(wr.stdout or wr.stderr).strip()}")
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
        "pod_distribution": stats["pods"],
    }
    print(f"  RESULT: total={total}, ok={stats['ok']}, failed={stats['err']} ({res['error_rate_pct']:.3f}%), pods={stats['pods']}")
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--ssh-host", required=True)
    parser.add_argument("--ssh-key", required=True)
    parser.add_argument("--out", type=Path, default=Path("k8s/ec2_chaos_rollout_results.json"))
    args = parser.parse_args()

    pod_out = run_ssh_kubectl(
        args.ssh_host,
        args.ssh_key,
        'get pods -l app=purchase-prediction-api --field-selector=status.phase=Running -o jsonpath="{.items[0].metadata.name}"',
    )
    pod_name = pod_out.stdout.strip()
    print(f"Target pod for delete test: {pod_name}")

    results = [
        run_event_under_load(
            "delete_pod_under_load",
            args.base_url,
            args.ssh_host,
            args.ssh_key,
            f"delete pod {pod_name} --wait=false",
            "rollout status deployment/purchase-prediction-api --timeout=180s",
        ),
        run_event_under_load(
            "rolling_update_v1_to_v2",
            args.base_url,
            args.ssh_host,
            args.ssh_key,
            "set env deployment/purchase-prediction-api MODEL_VERSION=gru-b-3seed-v2",
            "rollout status deployment/purchase-prediction-api --timeout=180s",
        ),
        run_event_under_load(
            "rollback_v2_to_v1",
            args.base_url,
            args.ssh_host,
            args.ssh_key,
            "rollout undo deployment/purchase-prediction-api",
            "rollout status deployment/purchase-prediction-api --timeout=180s",
        ),
    ]

    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
