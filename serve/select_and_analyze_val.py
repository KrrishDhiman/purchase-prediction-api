"""Step 6 pre-serving check (validation only):
1. Compare frozen GRU B single seeds (42, 43, 44) vs 3-seed ensemble on val.
2. Measure intermediate lengths k = 2, 4, 6, 7, 8, 9 on val sessions to
   document behavior & limits for lengths not seen during training (1, 3, 5, 10).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import torch

from features.sequence_data import (
    MAX_LEN,
    SAMPLE_DIR,
    SPLITS_DIR,
    USER_HIST_COLS,
    apply_vocab_and_scaler,
    extract_raw_sequences_for_split,
    prepare_events_prefix,
)
from features.session_features import compute_user_history_for_sessions
from train.gru_model import SessionGRU
from train.train_step4 import evaluate_predictions
from train.train_step5_gru import _to_tensors, load_seq_npz, predict_proba

OUT_JSON = Path("serve/val_model_selection.json")
INTERMEDIATE_K = (2, 4, 6, 7, 8, 9)


def load_gru_b(seed: int) -> SessionGRU:
    ckpt = torch.load(f"models/gru/gru_b_seed{seed}.pt", map_location="cpu", weights_only=True)
    cfg = ckpt["cfg"]
    m = SessionGRU(
        cat_vocab_size=ckpt["vocab_size"],
        cat_emb_dim=cfg["cat_emb_dim"],
        hidden_size=cfg["hidden_size"],
        head_dim=cfg["hidden_size"],
        dropout=cfg["dropout"],
        use_history=True,
    )
    m.load_state_dict(ckpt["state_dict"])
    m.eval()
    return m


def build_intermediate_k_val(vs: dict) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Build k=2,4,6,7,8,9 examples strictly before first purchase for val sessions."""
    val_splits = pq.read_table(SPLITS_DIR / "val.parquet").to_pandas()
    val_sessions = (
        val_splits[["user_session", "user_id", "session_start_time", "session_length", "first_purchase_idx", "label"]]
        .drop_duplicates("user_session")
    )
    val_sess_set = set(val_sessions["user_session"].tolist())

    # Load sample events to build exact prior user history & prefixes
    dataset = ds.dataset(SAMPLE_DIR, format="parquet", partitioning="hive")
    events = dataset.to_table(
        columns=["event_time", "event_type", "product_id", "category_id", "price", "user_id", "user_session"]
    ).to_pandas()

    ev_sorted = events.sort_values(
        ["user_session", "event_time", "product_id", "event_type"],
        kind="mergesort",
    ).reset_index(drop=True)
    ev_sorted["event_idx"] = ev_sorted.groupby("user_session", sort=False).cumcount()
    ev_sorted["is_cart"] = (ev_sorted["event_type"] == "cart").astype(np.int8)
    ev_sorted["is_purchase"] = (ev_sorted["event_type"] == "purchase").astype(np.int8)

    sess_summary = ev_sorted.groupby("user_session", sort=False).agg(
        user_id=("user_id", "first"),
        session_start_time=("event_time", "first"),
        session_end_time=("event_time", "last"),
        session_events=("event_idx", "count"),
        session_carts=("is_cart", "sum"),
        has_purchase=("is_purchase", "any"),
    ).reset_index()
    user_hist = compute_user_history_for_sessions(sess_summary)

    # Create examples for k in (2, 4, 6, 7, 8, 9) strictly before first purchase
    rows = []
    for k in INTERMEDIATE_K:
        sub = val_sessions.loc[
            (val_sessions["session_length"] >= k)
            & ((val_sessions["first_purchase_idx"] == -1) | (k - 1 < val_sessions["first_purchase_idx"]))
        ].copy()
        sub["cutoff_k"] = k
        sub["cutoff_idx"] = k - 1
        rows.append(sub[["user_session", "cutoff_k", "cutoff_idx", "label"]])
    ex_inter = pd.concat(rows, ignore_index=True)

    # Prepare prefix events for val sessions
    ev_need = prepare_events_prefix(
        ev_sorted[["event_time", "event_type", "product_id", "category_id", "price", "user_session"]],
        val_sess_set,
        MAX_LEN,
    )
    # Grab hour_utc and carts_so_far at each cutoff_idx
    ev_need["is_cart"] = (ev_need["event_type"] == "cart").astype(np.int8)
    ev_need["carts_so_far"] = ev_need.groupby("user_session", sort=False)["is_cart"].cumsum()
    ev_need["hour_utc"] = ev_need["event_time"].dt.hour.astype(np.float32)

    feat_inter = ex_inter.merge(
        ev_need[["user_session", "event_idx", "hour_utc", "carts_so_far"]],
        left_on=["user_session", "cutoff_idx"],
        right_on=["user_session", "event_idx"],
        how="inner",
    ).merge(user_hist, on="user_session", how="left")

    raw = extract_raw_sequences_for_split(ev_need, ex_inter, feat_inter, MAX_LEN)
    arr = apply_vocab_and_scaler(raw, vs)
    return arr, arr["lengths"]


def main() -> None:
    t0 = time.time()
    vs = json.loads(Path("data/sequences/vocab_scaler.json").read_text(encoding="utf-8"))
    val_arr = load_seq_npz("val")
    val_t = _to_tensors(val_arr)
    y_val = val_arr["labels"].astype(np.int8)

    models = {seed: load_gru_b(seed) for seed in (42, 43, 44)}
    probs = {}
    single_metrics = {}
    print("=== GRU B VALIDATION SELECTION (seeds 42, 43, 44 vs 3-seed ensemble) ===")
    for seed, m in models.items():
        p = predict_proba(m, val_t)
        probs[seed] = p
        ev = evaluate_predictions(y_val, p)
        single_metrics[str(seed)] = ev
        print(
            f"  seed={seed}: PR-AUC={ev['pr_auc']:.4f} | ROC-AUC={ev['roc_auc']:.4f} | "
            f"top10_buy={ev['top10_buy_rate_pct']:.2f}% | top10_rec={ev['top10_recall_pct']:.2f}%"
        )

    ens_val = (probs[42] + probs[43] + probs[44]) / 3.0
    ev_ens = evaluate_predictions(y_val, ens_val)
    print(
        f"  3-seed ensemble: PR-AUC={ev_ens['pr_auc']:.4f} | ROC-AUC={ev_ens['roc_auc']:.4f} | "
        f"top10_buy={ev_ens['top10_buy_rate_pct']:.2f}% | top10_rec={ev_ens['top10_recall_pct']:.2f}%"
    )

    # Measure intermediate k = 2, 4, 6, 7, 8, 9 on val
    print("\n=== INTERMEDIATE LENGTHS k = 2, 4, 6, 7, 8, 9 (VAL ONLY) ===")
    inter_arr, inter_lens = build_intermediate_k_val(vs)
    inter_t = _to_tensors(inter_arr)
    y_inter = inter_arr["labels"].astype(np.int8)

    ens_inter = (
        predict_proba(models[42], inter_t)
        + predict_proba(models[43], inter_t)
        + predict_proba(models[44], inter_t)
    ) / 3.0

    # Also compute k=1,3,5,10 for the 3-seed ensemble on val for one clean table
    by_k_all = {}
    for k in (1, 3, 5, 10):
        m = val_arr["lengths"] == k
        by_k_all[str(k)] = evaluate_predictions(y_val[m], ens_val[m])
    for k in INTERMEDIATE_K:
        m = inter_lens == k
        by_k_all[str(k)] = evaluate_predictions(y_inter[m], ens_inter[m])

    for k in range(1, 11):
        d = by_k_all[str(k)]
        tag = " (trained)" if k in (1, 3, 5, 10) else " (unseen k)"
        print(
            f"  k={k:2d}{tag}: n={d['n']:>7,} | pos={d['pos_rate_pct']:>5.2f}% | "
            f"PR-AUC={d['pr_auc']:.4f} | ROC-AUC={d['roc_auc']:.4f} | "
            f"top10_buy={d['top10_buy_rate_pct']:.2f}%"
        )

    out = {
        "val_single_seeds": single_metrics,
        "val_3seed_ensemble": ev_ens,
        "val_ensemble_by_k_1_to_10": by_k_all,
        "chosen_serving_model": "gru_b_3seed_ensemble",
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    OUT_JSON.parent.mkdir(exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON} in {out['elapsed_seconds']}s.")


if __name__ == "__main__":
    main()
