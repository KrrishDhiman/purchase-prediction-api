"""Shared feature engineering for Step 4 training and Step 6 serving.

Design guarantees:
1. Event features at cut-off k use ONLY events[0 : k] (strictly <= k-th event).
2. User history features use ONLY that user's sessions whose session_end_time
   is STRICTLY BEFORE the current session's session_start_time.
3. Single-session `compute_features_for_events` (for serving) and batch
   `build_feature_matrix` (for training) produce identical numbers.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

SAMPLE_DIR = Path("data/sample/events")
SPLITS_DIR = Path("data/splits")
OUT_DIR = Path("data/features")
SPLITS = ("train", "val", "test", "test_shifted")

EVENT_TYPE_CODE = {"view": 0, "cart": 1, "purchase": 2}

FEATURE_COLUMNS = [
    # Session prefix features (first k events only)
    "cutoff_k",
    "views_so_far",
    "carts_so_far",
    "seconds_since_start",
    "gap_since_last_event",
    "distinct_products",
    "distinct_categories",
    "last_price",
    "mean_price",
    "min_price",
    "max_price",
    "n_zero_price",
    "last_event_type_code",
    "hour_utc",
    # User history features (sessions strictly ended before this session started)
    "prev_sessions",
    "prev_purchases",
    "prev_buy_rate",
    "prev_events_total",
    "prev_carts_total",
    "hours_since_last_session",
]


def compute_features_for_events(
    events: list[dict[str, Any]],
    user_history: dict[str, float] | None = None,
) -> dict[str, float]:
    """Compute exact feature dict for one session's events so far (for serving/tests).

    Args:
        events: Chronological list of event dicts with keys:
            event_time (datetime/Timestamp/str), event_type, product_id, category_id, price
        user_history: Optional dict with prev_sessions, prev_purchases, prev_events_total,
            prev_carts_total, last_session_end_time (optional).
    """
    if not events:
        raise ValueError("events list must not be empty")

    # Convert timestamps deterministically
    times = [pd.Timestamp(e["event_time"]) for e in events]
    k = len(events)

    event_types = [str(e.get("event_type", "view")) for e in events]
    views = sum(1 for t in event_types if t == "view")
    carts = sum(1 for t in event_types if t == "cart")
    last_ev_code = EVENT_TYPE_CODE.get(event_types[-1], -1)

    seconds_since_start = float((times[-1] - times[0]).total_seconds())
    gap_since_last = float((times[-1] - times[-2]).total_seconds()) if k >= 2 else 0.0

    distinct_products = len({e.get("product_id") for e in events})
    distinct_categories = len({e.get("category_id") for e in events})

    prices = [float(e.get("price", 0.0) or 0.0) for e in events]
    n_zero_price = sum(1 for p in prices if p == 0.0)

    hist = user_history or {}
    prev_sessions = int(hist.get("prev_sessions", 0))
    prev_purchases = int(hist.get("prev_purchases", 0))
    prev_buy_rate = float(prev_purchases / prev_sessions) if prev_sessions > 0 else 0.0
    prev_events_total = int(hist.get("prev_events_total", 0))
    prev_carts_total = int(hist.get("prev_carts_total", 0))

    last_end = hist.get("last_session_end_time")
    if prev_sessions > 0 and last_end is not None:
        hours_since_last = float((times[0] - pd.Timestamp(last_end)).total_seconds() / 3600.0)
    else:
        hours_since_last = -1.0

    return {
        "cutoff_k": float(k),
        "views_so_far": float(views),
        "carts_so_far": float(carts),
        "seconds_since_start": seconds_since_start,
        "gap_since_last_event": gap_since_last,
        "distinct_products": float(distinct_products),
        "distinct_categories": float(distinct_categories),
        "last_price": prices[-1],
        "mean_price": float(sum(prices) / k),
        "min_price": float(min(prices)),
        "max_price": float(max(prices)),
        "n_zero_price": float(n_zero_price),
        "last_event_type_code": float(last_ev_code),
        "hour_utc": float(times[-1].hour),
        "prev_sessions": float(prev_sessions),
        "prev_purchases": float(prev_purchases),
        "prev_buy_rate": prev_buy_rate,
        "prev_events_total": float(prev_events_total),
        "prev_carts_total": float(prev_carts_total),
        "hours_since_last_session": hours_since_last,
    }


def compute_user_history_for_sessions(session_summary: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly prior ended-session history for every session.

    A session O is counted in session S's history IFF:
      O.user_id == S.user_id AND O.session_end_time < S.session_start_time.

    Input columns required: user_session, user_id, session_start_time, session_end_time,
        session_events, session_carts, has_purchase.
    """
    ss = session_summary.copy()
    # Explicitly normalize to nanoseconds so math is unit-safe across ms/us/ns timestamps
    ss["start_ns"] = ss["session_start_time"].dt.as_unit("ns").astype("int64")
    ss["end_ns"] = ss["session_end_time"].dt.as_unit("ns").astype("int64")

    # Sort by (user_id, end_ns, user_session) for deterministic prefix sums
    ss = ss.sort_values(["user_id", "end_ns", "user_session"], kind="mergesort").reset_index(drop=True)

    user_ids = ss["user_id"].to_numpy()
    start_ns = ss["start_ns"].to_numpy()
    end_ns = ss["end_ns"].to_numpy()
    ev_cnt = ss["session_events"].to_numpy(dtype=np.int64)
    cart_cnt = ss["session_carts"].to_numpy(dtype=np.int64)
    purch_cnt = ss["has_purchase"].to_numpy(dtype=np.int64)

    n = len(ss)
    prev_sessions = np.zeros(n, dtype=np.int32)
    prev_purchases = np.zeros(n, dtype=np.int32)
    prev_events = np.zeros(n, dtype=np.int64)
    prev_carts = np.zeros(n, dtype=np.int64)
    hours_since_last = np.full(n, -1.0, dtype=np.float64)

    # Walk contiguous slices per user
    i = 0
    while i < n:
        u = user_ids[i]
        j = i + 1
        while j < n and user_ids[j] == u:
            j += 1

        if j - i > 1:
            u_ends = end_ns[i:j]
            u_starts = start_ns[i:j]
            u_ev_cs = np.cumsum(ev_cnt[i:j])
            u_cart_cs = np.cumsum(cart_cnt[i:j])
            u_purch_cs = np.cumsum(purch_cnt[i:j])

            # Number of sessions with end_time STRICTLY LESS than start_time
            idxs = np.searchsorted(u_ends, u_starts, side="left")
            pos_mask = idxs > 0
            if np.any(pos_mask):
                p = idxs[pos_mask] - 1
                prev_sessions[i:j][pos_mask] = idxs[pos_mask]
                prev_purchases[i:j][pos_mask] = u_purch_cs[p]
                prev_events[i:j][pos_mask] = u_ev_cs[p]
                prev_carts[i:j][pos_mask] = u_cart_cs[p]
                # Nanoseconds -> hours
                hours_since_last[i:j][pos_mask] = (u_starts[pos_mask] - u_ends[p]) / 3.6e12
        i = j

    prev_buy_rate = np.where(prev_sessions > 0, prev_purchases / np.maximum(prev_sessions, 1), 0.0)

    return pd.DataFrame(
        {
            "user_session": ss["user_session"].to_numpy(),
            "prev_sessions": prev_sessions,
            "prev_purchases": prev_purchases,
            "prev_buy_rate": prev_buy_rate.astype(np.float64),
            "prev_events_total": prev_events,
            "prev_carts_total": prev_carts,
            "hours_since_last_session": hours_since_last,
        }
    )


def build_features_from_events_and_examples(
    events: pd.DataFrame,
    examples: pd.DataFrame,
) -> pd.DataFrame:
    """Build full feature table aligned row-for-row with `examples`."""
    # Sort deterministically, matching Step 3 build_splits.py
    ev = events.sort_values(
        ["user_session", "event_time", "product_id", "event_type"],
        kind="mergesort",
    ).reset_index(drop=True)

    ev["event_idx"] = ev.groupby("user_session", sort=False).cumcount()
    ev["is_view"] = (ev["event_type"] == "view").astype(np.int8)
    ev["is_cart"] = (ev["event_type"] == "cart").astype(np.int8)
    ev["is_purchase"] = (ev["event_type"] == "purchase").astype(np.int8)
    ev["is_zero"] = (ev["price"] == 0.0).astype(np.int8)

    # 1) Session-level summary for strictly-prior user history (uses ALL sessions in events)
    sess_summary = ev.groupby("user_session", sort=False).agg(
        user_id=("user_id", "first"),
        session_start_time=("event_time", "first"),
        session_end_time=("event_time", "last"),
        session_events=("event_idx", "count"),
        session_carts=("is_cart", "sum"),
        has_purchase=("is_purchase", "any"),
    ).reset_index()
    user_hist = compute_user_history_for_sessions(sess_summary)

    # 2) Restrict events to ONLY prefixes needed by `examples` (event_idx <= max_cutoff_idx per session)
    needed_max = examples.groupby("user_session")["cutoff_idx"].max().rename("max_needed_idx")
    ev_need = ev.merge(needed_max, on="user_session", how="inner")
    ev_need = ev_need.loc[ev_need["event_idx"] <= ev_need["max_needed_idx"]].copy()
    ev_need = ev_need.sort_values(["user_session", "event_idx"], kind="mergesort").reset_index(drop=True)

    # Compute session start time & previous event time strictly within prefix
    g = ev_need.groupby("user_session", sort=False)
    ev_need["sess_start_time"] = g["event_time"].transform("first")
    ev_need["prev_event_time"] = g["event_time"].shift(1)
    ev_need["seconds_since_start"] = (ev_need["event_time"] - ev_need["sess_start_time"]).dt.total_seconds()
    ev_need["gap_since_last_event"] = (
        (ev_need["event_time"] - ev_need["prev_event_time"]).dt.total_seconds().fillna(0.0)
    )

    # Cumulative counts & price stats strictly up to current row
    ev_need["views_so_far"] = g["is_view"].cumsum()
    ev_need["carts_so_far"] = g["is_cart"].cumsum()
    ev_need["n_zero_price"] = g["is_zero"].cumsum()
    ev_need["cum_price_sum"] = g["price"].cumsum()
    ev_need["mean_price"] = ev_need["cum_price_sum"] / (ev_need["event_idx"] + 1)
    ev_need["min_price"] = g["price"].cummin()
    ev_need["max_price"] = g["price"].cummax()
    ev_need["last_price"] = ev_need["price"]
    ev_need["last_event_type_code"] = ev_need["event_type"].map(EVENT_TYPE_CODE).fillna(-1).astype(np.int8)
    ev_need["hour_utc"] = ev_need["event_time"].dt.hour.astype(np.int8)

    # Running distinct counts (first appearance of product_id / category_id within session)
    ev_need["new_prod"] = (~ev_need.duplicated(subset=["user_session", "product_id"], keep="first")).astype(np.int8)
    ev_need["new_cat"] = (~ev_need.duplicated(subset=["user_session", "category_id"], keep="first")).astype(np.int8)
    ev_need["distinct_products"] = ev_need.groupby("user_session", sort=False)["new_prod"].cumsum()
    ev_need["distinct_categories"] = ev_need.groupby("user_session", sort=False)["new_cat"].cumsum()

    # Keep only rows matching (user_session, cutoff_idx) in examples
    feat_rows = ev_need.merge(
        examples[["user_session", "cutoff_idx", "cutoff_k", "split", "label"]],
        left_on=["user_session", "event_idx"],
        right_on=["user_session", "cutoff_idx"],
        how="inner",
    )

    # Join strictly-prior user history
    feat_rows = feat_rows.merge(user_hist, on="user_session", how="left")

    meta_cols = ["user_session", "split", "cutoff_k", "cutoff_idx", "label"]
    # Keep consistent order & avoid duplicating cutoff_k
    keep_cols = [c for c in meta_cols if c != "cutoff_k"] + FEATURE_COLUMNS
    out = feat_rows[keep_cols].copy()
    for c in FEATURE_COLUMNS:
        out[c] = out[c].astype(np.float32)
    return out.sort_values(["split", "cutoff_k", "user_session"]).reset_index(drop=True)


def main() -> None:
    t0 = time.time()
    print(f"Loading 10% sample events from {SAMPLE_DIR} ...")
    dataset = ds.dataset(SAMPLE_DIR, format="parquet", partitioning="hive")
    events = dataset.to_table(
        columns=["event_time", "event_type", "product_id", "category_id", "price", "user_id", "user_session"]
    ).to_pandas()
    print(f"Loaded {len(events):,} event rows.")

    print(f"Loading Step 3 splits from {SPLITS_DIR} ...")
    ex_frames = [pq.read_table(SPLITS_DIR / f"{s}.parquet").to_pandas() for s in SPLITS]
    examples = pd.concat(ex_frames, ignore_index=True)
    print(f"Loaded {len(examples):,} total examples across {len(SPLITS)} splits.")

    print("Building leak-free features (prefix + strictly prior ended sessions)...")
    feat_df = build_features_from_events_and_examples(events, examples)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split in SPLITS:
        sub = feat_df.loc[feat_df["split"] == split].reset_index(drop=True)
        out_path = OUT_DIR / f"{split}_features.parquet"
        pq.write_table(pa.Table.from_pandas(sub, preserve_index=False), out_path, compression="snappy")
        counts[split] = int(len(sub))
        print(f"  Wrote {out_path} ({len(sub):,} rows, {len(FEATURE_COLUMNS)} features)")

    meta = {
        "feature_columns": FEATURE_COLUMNS,
        "event_type_code": EVENT_TYPE_CODE,
        "row_counts": counts,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (OUT_DIR / "feature_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Done in {meta['elapsed_seconds']}s.")


if __name__ == "__main__":
    main()
