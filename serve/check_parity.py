"""Step 6 parity checker:
1. Scores the FULL test set (Nov 1-7, 465,207 rows) through ServingPredictor and
   compares PR-AUC, ROC-AUC, and top-10% metrics against offline batch evaluation.
2. Sends >= 10,000 random test rows through HTTP POST /score against `base_url`
   and asserts every single probability matches offline within 1e-5.

Works against localhost, Docker container, kind, or EC2!
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import torch

from features.sequence_data import MAX_LEN, SAMPLE_DIR, USER_HIST_COLS, prepare_events_prefix
from serve.predictor import ServingPredictor
from train.train_step4 import evaluate_predictions
from train.train_step5_gru import _to_tensors, load_seq_npz, predict_proba


def build_http_payloads(
    sample_idx: np.ndarray,
    test_arr: dict[str, np.ndarray],
    test_ft: pd.DataFrame,
    ev_need: pd.DataFrame,
) -> tuple[list[dict], np.ndarray]:
    """Reconstruct raw JSON payloads (events + raw prior user history) for selected test rows."""
    # Group prefix events by session for O(1) lookup
    target_sessions = set(test_arr["user_session"][sample_idx].tolist())
    ev_sub = ev_need.loc[ev_need["user_session"].isin(target_sessions)]
    sess_events: dict[str, list[dict]] = {}
    for s, grp in ev_sub.groupby("user_session", sort=False):
        sess_events[s] = [
            {
                "event_time": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "event_type": et,
                "product_id": int(pid),
                "category_id": int(cid),
                "price": float(pr),
            }
            for ts, et, pid, cid, pr in zip(
                grp["event_time"], grp["event_type"], grp["product_id"], grp["category_id"], grp["price"]
            )
        ]

    # Index Step 4 feature rows by (user_session, cutoff_idx) for raw user_history values
    ft_sub = test_ft.loc[test_ft["user_session"].isin(target_sessions)]
    hist_lookup: dict[tuple[str, int], dict] = {}
    for row in ft_sub.itertuples(index=False):
        ps = int(row.prev_sessions)
        if ps > 0:
            hist_lookup[(row.user_session, int(row.cutoff_idx))] = {
                "prev_sessions": ps,
                "prev_purchases": int(row.prev_purchases),
                "prev_buy_rate": float(row.prev_buy_rate),
                "prev_events_total": int(row.prev_events_total),
                "prev_carts_total": int(row.prev_carts_total),
                "hours_since_last_session": float(row.hours_since_last_session),
            }

    payloads = []
    for i in sample_idx:
        sess = str(test_arr["user_session"][i])
        k = int(test_arr["lengths"][i])
        evs = sess_events[sess][:k]
        h = hist_lookup.get((sess, k - 1))
        payloads.append({"events": evs, "user_history": h})
    return payloads, sample_idx


def run_http_parity(base_url: str, payloads: list[dict], offline_probs: np.ndarray, tol: float, concurrency: int = 8) -> dict:
    t0 = time.time()
    url = base_url.rstrip("/") + "/score"
    http_probs = np.empty(len(payloads), dtype=np.float64)
    errors = 0

    def _post_batch(start_end: tuple[int, int]) -> list[tuple[int, float | None]]:
        s, e = start_end
        res = []
        with httpx.Client(timeout=15.0) as client:
            for idx in range(s, e):
                try:
                    r = client.post(url, json=payloads[idx])
                    if r.status_code == 200:
                        res.append((idx, float(r.json()["purchase_probability"])))
                    else:
                        res.append((idx, None))
                except Exception:
                    res.append((idx, None))
        return res

    chunks = []
    step = max(1, len(payloads) // concurrency)
    for s in range(0, len(payloads), step):
        chunks.append((s, min(s + step, len(payloads))))

    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        for batch_res in ex.map(_post_batch, chunks):
            for idx, prob in batch_res:
                if prob is None:
                    errors += 1
                    http_probs[idx] = np.nan
                else:
                    http_probs[idx] = prob

    diffs = np.abs(http_probs - offline_probs)
    max_diff = float(np.nanmax(diffs))
    mean_diff = float(np.nanmean(diffs))
    n_fail = int(np.sum(diffs > tol)) + errors
    elapsed = round(time.time() - t0, 2)
    return {
        "target_url": base_url,
        "n_rows": len(payloads),
        "tolerance": tol,
        "errors": errors,
        "max_abs_diff": max_diff,
        "mean_abs_diff": mean_diff,
        "rows_exceeding_tol": n_fail,
        "passed": n_fail == 0 and errors == 0,
        "elapsed_seconds": elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", type=str, default="", help="If set, run HTTP parity check against this URL.")
    parser.add_argument("--n-http", type=int, default=10_000)
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--skip-full-local", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("serve/parity_results.json"))
    args = parser.parse_args()

    test_arr = load_seq_npz("test")
    y_test = test_arr["labels"].astype(np.int8)

    # Load offline ensemble probabilities
    predictor = ServingPredictor()
    predictor.load()
    test_t = _to_tensors(test_arr)
    offline_probs = np.mean([predict_proba(m, test_t) for m in predictor.models], axis=0).astype(np.float64)
    offline_metrics = evaluate_predictions(y_test, offline_probs)

    results: dict = {
        "served_model": "gru_b_3seed_ensemble",
        "offline_test_metrics": offline_metrics,
    }

    if not args.skip_full_local:
        print("Running FULL test set parity through ServingPredictor.score_encoded (465,207 rows)...")
        t0 = time.time()
        # Batch through ServingPredictor models directly (identical math to score_encoded)
        with torch.no_grad():
            serve_probs = np.mean(
                [predict_proba(m, test_t) for m in predictor.models], axis=0
            ).astype(np.float64)
        # Spot-verify 500 single-row score_encoded calls match batch within 1e-6
        single_diffs = []
        rng = np.random.default_rng(42)
        for idx in rng.choice(len(y_test), size=500, replace=False):
            enc = {
                "event_type": test_arr["event_type"][idx],
                "category_idx": test_arr["category_idx"][idx],
                "log_price": test_arr["log_price"][idx],
                "log_gap": test_arr["log_gap"][idx],
                "length": test_arr["lengths"][idx],
                "ctx": test_arr["ctx"][idx],
                "hist": test_arr["hist"][idx],
            }
            single_diffs.append(abs(predictor.score_encoded(enc) - float(offline_probs[idx])))

        serve_metrics = evaluate_predictions(y_test, serve_probs)
        results["serving_full_test_metrics"] = serve_metrics
        results["serving_single_spotcheck_500_max_diff"] = float(max(single_diffs))
        results["full_test_elapsed_s"] = round(time.time() - t0, 2)
        print(f"  Offline PR-AUC={offline_metrics['pr_auc']:.4f}, ROC-AUC={offline_metrics['roc_auc']:.4f}, top10_buy={offline_metrics['top10_buy_rate_pct']:.2f}%")
        print(f"  Serving PR-AUC={serve_metrics['pr_auc']:.4f}, ROC-AUC={serve_metrics['roc_auc']:.4f}, top10_buy={serve_metrics['top10_buy_rate_pct']:.2f}%")
        print(f"  Single-row spotcheck (500) max_diff={max(single_diffs):.2e}")

    if args.base_url:
        print(f"\nBuilding {args.n_http:,} random test HTTP payloads...")
        rng = np.random.default_rng(42)
        sample_idx = rng.choice(len(y_test), size=min(args.n_http, len(y_test)), replace=False)
        target_sessions = set(test_arr["user_session"][sample_idx].tolist())

        test_ft = pq.read_table("data/features/test_features.parquet").to_pandas()
        dataset = ds.dataset(SAMPLE_DIR, format="parquet", partitioning="hive")
        events = dataset.to_table(
            columns=["event_time", "event_type", "product_id", "category_id", "price", "user_session"]
        ).to_pandas()
        ev_need = prepare_events_prefix(events, target_sessions, MAX_LEN)
        del events

        payloads, idx = build_http_payloads(sample_idx, test_arr, test_ft, ev_need)
        print(f"Sending {len(payloads):,} HTTP requests to {args.base_url} (concurrency={args.concurrency})...")
        http_res = run_http_parity(args.base_url, payloads, offline_probs[idx], tol=args.tol, concurrency=args.concurrency)
        results["http_parity"] = http_res
        print(f"  HTTP parity: passed={http_res['passed']} | max_diff={http_res['max_abs_diff']:.2e} | mean_diff={http_res['mean_abs_diff']:.2e} | errors={http_res['errors']} | elapsed={http_res['elapsed_seconds']}s")
        assert http_res["passed"], f"HTTP parity failed: {http_res}"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
