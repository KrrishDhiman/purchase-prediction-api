"""Plot Step 7 local Kubernetes load test results (RPS and server vs client latency)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    data = json.loads(Path("k8s/load_results.json").read_text(encoding="utf-8"))
    levels = data["levels"]
    labels = [f"c={lvl['concurrency']}" for lvl in levels]
    x = np.arange(len(levels))

    rps = [lvl["mean_rps"] for lvl in levels]
    srv_p50 = [lvl["mean_server_p50_ms"] for lvl in levels]
    srv_p95 = [lvl["mean_server_p95_ms"] for lvl in levels]
    cli_p50 = [lvl["mean_client_p50_ms"] for lvl in levels]
    cli_p95 = [lvl["mean_client_p95_ms"] for lvl in levels]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    fig.suptitle("Local kind Kubernetes Load Test (3 Runs/Level, 0 Errors)", fontsize=13, fontweight="bold")

    bars = ax1.bar(x, rps, color="#2563eb", width=0.55)
    ax1.set_xticks(x, labels)
    ax1.set_ylabel("Mean Requests / sec (RPS)")
    ax1.set_title("Throughput (HPA scaled 2 -> 5 pods)")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    for b, val in zip(bars, rps):
        ax1.text(b.get_x() + b.get_width() / 2, val + 3, f"{val:.1f}", ha="center", fontsize=9)

    w = 0.19
    ax2.bar(x - 1.5 * w, srv_p50, width=w, label="Server p50", color="#16a34a")
    ax2.bar(x - 0.5 * w, cli_p50, width=w, label="Client p50", color="#4ade80")
    ax2.bar(x + 0.5 * w, srv_p95, width=w, label="Server p95", color="#ea580c")
    ax2.bar(x + 1.5 * w, cli_p95, width=w, label="Client p95", color="#fdba74")
    ax2.set_xticks(x, labels)
    ax2.set_ylabel("Latency (ms)")
    ax2.set_title("Server vs Client End-to-End Latency")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8)

    plt.tight_layout()
    out = Path("k8s/load_results.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
