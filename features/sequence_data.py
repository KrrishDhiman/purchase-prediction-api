"""Step 5: Leak-free sequence dataset builder & single-session encoder for PyTorch GRU.

Design guarantees:
- Uses the exact same Step 3 examples/splits (train, val, test, test_shifted).
- Each sequence contains ONLY events[0 : k] (strictly <= k-th event).
- Strictly asserts NO 'purchase' event ever appears in any sequence.
- Category vocabulary (with PAD=0, UNKNOWN=1, RARE=2) and ALL numeric scaling
  (log_price, log_gap, hour, k, user_history) are fit on TRAIN ONLY.
- Provides `encode_single_session()` for exact serving/parity testing.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SAMPLE_DIR = Path("data/sample/events")
SPLITS_DIR = Path("data/splits")
FEATURES_DIR = Path("data/features")
OUT_DIR = Path("data/sequences")

SPLITS = ("train", "val", "test", "test_shifted")
MAX_LEN = 10

# Event type ids: 0 reserved for PAD, NEVER allow purchase in input sequence!
EVENT_PAD = 0
EVENT_MAP = {"view": 1, "cart": 2}
EVENT_UNKNOWN = 3

CAT_PAD = 0
CAT_UNKNOWN = 1
CAT_RARE = 2

USER_HIST_COLS = [
    "prev_sessions",
    "prev_purchases",
    "prev_buy_rate",
    "prev_events_total",
    "prev_carts_total",
    "hours_since_last_session",
]


def fit_vocab_and_scaler(
    train_ev_types: np.ndarray,
    train_cats: np.ndarray,
    train_log_prices: np.ndarray,
    train_log_gaps: np.ndarray,
    train_lengths: np.ndarray,
    train_hours: np.ndarray,
    train_cutoffs: np.ndarray,
    train_hist: np.ndarray,
    min_cat_freq: int = 200,
) -> dict[str, Any]:
    """Fit category vocabulary and numeric standardization stats on TRAIN ONLY."""
    # Count category_id frequencies ONLY on real (non-padded) positions
    valid_mask = train_ev_types > 0
    valid_cats = train_cats[valid_mask]
    uniq, counts = np.unique(valid_cats, return_counts=True)
    kept_cats = uniq[counts >= min_cat_freq]
    # Reserve 0=PAD, 1=UNKNOWN, 2=RARE
    cat_to_idx = {int(cid): int(idx + 3) for idx, cid in enumerate(sorted(kept_cats.tolist()))}
    vocab_size = len(cat_to_idx) + 3

    def _mean_std(arr: np.ndarray) -> tuple[float, float]:
        m = float(np.mean(arr))
        s = float(np.std(arr))
        return m, (s if s > 1e-8 else 1.0)

    lp_mean, lp_std = _mean_std(train_log_prices[valid_mask])
    lg_mean, lg_std = _mean_std(train_log_gaps[valid_mask])
    hr_mean, hr_std = _mean_std(train_hours)
    k_mean, k_std = _mean_std(train_cutoffs)

    hist_mean = np.mean(train_hist, axis=0)
    hist_std = np.std(train_hist, axis=0)
    hist_std = np.where(hist_std > 1e-8, hist_std, 1.0)

    return {
        "min_cat_freq": int(min_cat_freq),
        "vocab_size": int(vocab_size),
        "cat_to_idx": cat_to_idx,
        "log_price_mean": lp_mean,
        "log_price_std": lp_std,
        "log_gap_mean": lg_mean,
        "log_gap_std": lg_std,
        "hour_mean": hr_mean,
        "hour_std": hr_std,
        "k_mean": k_mean,
        "k_std": k_std,
        "hist_mean": [float(x) for x in hist_mean],
        "hist_std": [float(x) for x in hist_std],
    }


def _transform_hist_raw(hist_arr: np.ndarray) -> np.ndarray:
    """Apply monotonic log1p to skewed non-negative count/hour history columns."""
    out = hist_arr.astype(np.float32, copy=True)
    # cols: 0=prev_sessions, 1=prev_purchases, 2=prev_buy_rate,
    #       3=prev_events_total, 4=prev_carts_total, 5=hours_since_last_session
    for idx in (0, 1, 3, 4):
        out[:, idx] = np.log1p(np.maximum(out[:, idx], 0.0))
    # hours_since_last_session is -1.0 when no prior session; map >=0 via log1p, keep -1.0 as -1.0
    pos = out[:, 5] >= 0.0
    out[pos, 5] = np.log1p(out[pos, 5])
    return out


def _map_cats_vectorized(raw_cats: np.ndarray, ev_types: np.ndarray, cat_to_idx: dict[int, int]) -> np.ndarray:
    """Map raw category_id matrix (N, MAX_LEN) to vocabulary indices using train-only dict."""
    out = np.full(raw_cats.shape, CAT_UNKNOWN, dtype=np.int64)
    # Positions that are padded get CAT_PAD
    out[ev_types == EVENT_PAD] = CAT_PAD

    valid_mask = ev_types > 0
    vals = raw_cats[valid_mask]
    # Fast lookup via unique values in this array
    uniq, inv = np.unique(vals, return_inverse=True)
    # Known category -> idx (>=3); unseen in train -> CAT_RARE (2)
    mapped_uniq = np.array([cat_to_idx.get(int(c), CAT_RARE) for c in uniq], dtype=np.int64)
    out[valid_mask] = mapped_uniq[inv]
    return out


def encode_single_session(
    events: list[dict[str, Any]],
    vocab_scaler: dict[str, Any],
    user_history: dict[str, float] | None = None,
    max_len: int = MAX_LEN,
) -> dict[str, np.ndarray]:
    """Encode a single session's first <= max_len events using train-only vocab/scaler."""
    if not events:
        raise ValueError("events list must not be empty")
    if len(events) > max_len:
        events = events[:max_len]

    k = len(events)
    ev_type = np.zeros(max_len, dtype=np.int64)
    cat_idx = np.zeros(max_len, dtype=np.int64)
    log_price_s = np.zeros(max_len, dtype=np.float32)
    log_gap_s = np.zeros(max_len, dtype=np.float32)

    cat_to_idx = vocab_scaler["cat_to_idx"]
    prev_ts = None
    last_ts = None

    for i, e in enumerate(events):
        etype = str(e.get("event_type", "view"))
        if etype == "purchase":
            raise ValueError("Leakage error: purchase event found inside input sequence!")
        ev_type[i] = EVENT_MAP.get(etype, EVENT_UNKNOWN)

        raw_cid = e.get("category_id")
        if raw_cid is None:
            cat_idx[i] = CAT_UNKNOWN
        else:
            cat_idx[i] = int(cat_to_idx.get(int(raw_cid), CAT_RARE))

        price = float(e.get("price", 0.0) or 0.0)
        lp = float(np.log1p(max(price, 0.0)))
        log_price_s[i] = (lp - vocab_scaler["log_price_mean"]) / vocab_scaler["log_price_std"]

        ts = pd.Timestamp(e["event_time"])
        gap = 0.0 if prev_ts is None else max(0.0, float((ts - prev_ts).total_seconds()))
        lg = float(np.log1p(gap))
        log_gap_s[i] = (lg - vocab_scaler["log_gap_mean"]) / vocab_scaler["log_gap_std"]
        prev_ts = ts
        last_ts = ts

    hour_utc = float(last_ts.hour) if last_ts is not None else 0.0
    ctx = np.array(
        [
            (hour_utc - vocab_scaler["hour_mean"]) / vocab_scaler["hour_std"],
            (float(k) - vocab_scaler["k_mean"]) / vocab_scaler["k_std"],
        ],
        dtype=np.float32,
    )

    h = user_history or {}
    raw_hist = np.array([[float(h.get(c, -1.0 if c == "hours_since_last_session" else 0.0)) for c in USER_HIST_COLS]], dtype=np.float32)
    hist_t = _transform_hist_raw(raw_hist)[0]
    hist_s = ((hist_t - np.array(vocab_scaler["hist_mean"], dtype=np.float32)) / np.array(vocab_scaler["hist_std"], dtype=np.float32)).astype(np.float32)

    return {
        "event_type": ev_type,
        "category_idx": cat_idx,
        "log_price": log_price_s,
        "log_gap": log_gap_s,
        "length": np.int64(k),
        "ctx": ctx,
        "hist": hist_s,
    }


def extract_raw_sequences_for_split(
    ev_need: pd.DataFrame,
    examples_split: pd.DataFrame,
    feat_split: pd.DataFrame,
    max_len: int = MAX_LEN,
) -> dict[str, np.ndarray]:
    """Extract raw padded arrays (before vocab/scaling) aligned to examples_split."""
    # Align feat_split to examples_split order on (user_session, cutoff_idx)
    merged_meta = examples_split[["user_session", "cutoff_k", "cutoff_idx", "label"]].merge(
        feat_split[["user_session", "cutoff_idx", "hour_utc", "carts_so_far", *USER_HIST_COLS]],
        on=["user_session", "cutoff_idx"],
        how="inner",
    )
    assert len(merged_meta) == len(examples_split), (
        f"Alignment mismatch: {len(merged_meta)} vs {len(examples_split)}"
    )

    # Restrict events to sessions in this split and index <= max_len - 1
    sess_needed = set(merged_meta["user_session"].unique().tolist())
    ev_s = ev_need.loc[ev_need["user_session"].isin(sess_needed)].copy()
    ev_s = ev_s.sort_values(["user_session", "event_idx"], kind="mergesort")

    # Map each session to its slice of padded event arrays of length max_len
    n_sess = len(sess_needed)
    sess_codes, sess_uniques = pd.factorize(ev_s["user_session"], sort=False)
    sess_to_row = {s: i for i, s in enumerate(sess_uniques.tolist())}

    s_ev_type = np.zeros((n_sess, max_len), dtype=np.int64)
    s_cat_raw = np.zeros((n_sess, max_len), dtype=np.int64)
    s_log_price = np.zeros((n_sess, max_len), dtype=np.float32)
    s_log_gap = np.zeros((n_sess, max_len), dtype=np.float32)

    # Safety: check no purchase event ever enters our sequence slots
    idxs = ev_s["event_idx"].to_numpy(dtype=np.int64)
    etypes = ev_s["event_type"].to_numpy()
    cats = ev_s["category_id"].to_numpy(dtype=np.int64)
    prices = ev_s["price"].to_numpy(dtype=np.float64)
    gaps = ev_s["gap_seconds"].to_numpy(dtype=np.float64)

    # Encode event types (purchase stays -1 as sentinel to catch leakage)
    et_codes = np.full(len(ev_s), EVENT_UNKNOWN, dtype=np.int64)
    et_codes[etypes == "view"] = EVENT_MAP["view"]
    et_codes[etypes == "cart"] = EVENT_MAP["cart"]
    et_codes[etypes == "purchase"] = -1

    s_ev_type[sess_codes, idxs] = et_codes
    s_cat_raw[sess_codes, idxs] = cats
    s_log_price[sess_codes, idxs] = np.log1p(np.maximum(prices, 0.0)).astype(np.float32)
    s_log_gap[sess_codes, idxs] = np.log1p(np.maximum(gaps, 0.0)).astype(np.float32)

    # Build per-example rows by copying prefix [0:k] and masking [k:max_len] to 0
    row_idx = np.array([sess_to_row[s] for s in merged_meta["user_session"].tolist()], dtype=np.int64)
    lengths = merged_meta["cutoff_k"].to_numpy(dtype=np.int64)

    ev_type_ex = s_ev_type[row_idx].copy()
    cat_raw_ex = s_cat_raw[row_idx].copy()
    lp_ex = s_log_price[row_idx].copy()
    lg_ex = s_log_gap[row_idx].copy()

    # Zero out everything at pos >= length
    pos = np.arange(max_len)[None, :]
    pad_mask = pos >= lengths[:, None]
    ev_type_ex[pad_mask] = EVENT_PAD
    cat_raw_ex[pad_mask] = 0
    lp_ex[pad_mask] = 0.0
    lg_ex[pad_mask] = 0.0

    # Strict leakage assertion: NO purchase sentinel (-1) inside any example prefix!
    if np.any(ev_type_ex == -1):
        raise AssertionError("LEAKAGE ERROR: Found a purchase event inside a sequence prefix!")

    hist_raw = merged_meta[USER_HIST_COLS].to_numpy(dtype=np.float32)
    return {
        "event_type": ev_type_ex,
        "cat_raw": cat_raw_ex,
        "log_price_raw": lp_ex,
        "log_gap_raw": lg_ex,
        "lengths": lengths,
        "hours": merged_meta["hour_utc"].to_numpy(dtype=np.float32),
        "cutoffs": merged_meta["cutoff_k"].to_numpy(dtype=np.float32),
        "hist_raw": _transform_hist_raw(hist_raw),
        "labels": merged_meta["label"].to_numpy(dtype=np.float32),
        "carts_so_far": merged_meta["carts_so_far"].to_numpy(dtype=np.int8),
        "user_session": merged_meta["user_session"].to_numpy(dtype=str),
    }


def apply_vocab_and_scaler(raw: dict[str, np.ndarray], vs: dict[str, Any]) -> dict[str, np.ndarray]:
    """Transform raw sequence dict into standardized model-ready numpy arrays."""
    ev_type = raw["event_type"]
    valid = ev_type > 0

    cat_idx = _map_cats_vectorized(raw["cat_raw"], ev_type, vs["cat_to_idx"])

    lp_s = np.zeros_like(raw["log_price_raw"], dtype=np.float32)
    lp_s[valid] = (raw["log_price_raw"][valid] - vs["log_price_mean"]) / vs["log_price_std"]

    lg_s = np.zeros_like(raw["log_gap_raw"], dtype=np.float32)
    lg_s[valid] = (raw["log_gap_raw"][valid] - vs["log_gap_mean"]) / vs["log_gap_std"]

    hr_s = (raw["hours"] - vs["hour_mean"]) / vs["hour_std"]
    k_s = (raw["cutoffs"] - vs["k_mean"]) / vs["k_std"]
    ctx = np.stack([hr_s, k_s], axis=1).astype(np.float32)

    h_mean = np.array(vs["hist_mean"], dtype=np.float32)
    h_std = np.array(vs["hist_std"], dtype=np.float32)
    hist_s = ((raw["hist_raw"] - h_mean) / h_std).astype(np.float32)

    return {
        "event_type": ev_type,
        "category_idx": cat_idx,
        "log_price": lp_s,
        "log_gap": lg_s,
        "lengths": raw["lengths"],
        "ctx": ctx,
        "hist": hist_s,
        "labels": raw["labels"],
        "carts_so_far": raw["carts_so_far"],
        "user_session": raw["user_session"],
    }


def prepare_events_prefix(events: pd.DataFrame, needed_sessions: set[str], max_len: int = MAX_LEN) -> pd.DataFrame:
    """Filter events to needed sessions, sort deterministically, keep event_idx < max_len."""
    ev = events.loc[events["user_session"].isin(needed_sessions)].copy()
    ev = ev.sort_values(
        ["user_session", "event_time", "product_id", "event_type"],
        kind="mergesort",
    ).reset_index(drop=True)
    ev["event_idx"] = ev.groupby("user_session", sort=False).cumcount()
    ev = ev.loc[ev["event_idx"] < max_len].copy()
    prev_t = ev.groupby("user_session", sort=False)["event_time"].shift(1)
    ev["gap_seconds"] = (ev["event_time"] - prev_t).dt.total_seconds().fillna(0.0).clip(lower=0.0)
    return ev


def main() -> None:
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading Step 3 splits and Step 4 feature tables...")
    ex_map = {s: pq.read_table(SPLITS_DIR / f"{s}.parquet").to_pandas() for s in SPLITS}
    ft_map = {s: pq.read_table(FEATURES_DIR / f"{s}_features.parquet").to_pandas() for s in SPLITS}

    needed_sessions: set[str] = set()
    for s in SPLITS:
        needed_sessions.update(ex_map[s]["user_session"].unique().tolist())
    print(f"Total unique modeling sessions: {len(needed_sessions):,}")

    print(f"Loading 10% sample events from {SAMPLE_DIR}...")
    dataset = ds.dataset(SAMPLE_DIR, format="parquet", partitioning="hive")
    events = dataset.to_table(
        columns=["event_time", "event_type", "product_id", "category_id", "price", "user_session"]
    ).to_pandas()
    ev_need = prepare_events_prefix(events, needed_sessions, MAX_LEN)
    del events
    print(f"Prepared {len(ev_need):,} prefix event rows (max_len={MAX_LEN}).")

    # 1) Extract raw train arrays and FIT vocab + scaler on TRAIN ONLY
    print("\nExtracting TRAIN raw sequences & fitting vocab/scaler on TRAIN ONLY...")
    raw_train = extract_raw_sequences_for_split(ev_need, ex_map["train"], ft_map["train"], MAX_LEN)
    vs = fit_vocab_and_scaler(
        train_ev_types=raw_train["event_type"],
        train_cats=raw_train["cat_raw"],
        train_log_prices=raw_train["log_price_raw"],
        train_log_gaps=raw_train["log_gap_raw"],
        train_lengths=raw_train["lengths"],
        train_hours=raw_train["hours"],
        train_cutoffs=raw_train["cutoffs"],
        train_hist=raw_train["hist_raw"],
        min_cat_freq=200,
    )
    print(f"  Train-only category vocab size (incl. PAD/UNK/RARE): {vs['vocab_size']}")
    (OUT_DIR / "vocab_scaler.json").write_text(json.dumps(vs, indent=2), encoding="utf-8")

    train_arr = apply_vocab_and_scaler(raw_train, vs)
    np.savez(OUT_DIR / "train_seq.npz", **train_arr)
    print(f"  Saved {OUT_DIR / 'train_seq.npz'} ({len(train_arr['labels']):,} rows)")
    del raw_train, train_arr

    # 2) Transform val, test, test_shifted using TRAIN-ONLY vocab + scaler
    for s in ("val", "test", "test_shifted"):
        print(f"Transforming {s} sequences with train-only vocab/scaler...")
        raw_s = extract_raw_sequences_for_split(ev_need, ex_map[s], ft_map[s], MAX_LEN)
        arr_s = apply_vocab_and_scaler(raw_s, vs)
        np.savez(OUT_DIR / f"{s}_seq.npz", **arr_s)
        print(f"  Saved {OUT_DIR / f'{s}_seq.npz'} ({len(arr_s['labels']):,} rows)")
        del raw_s, arr_s

    print(f"\nDone in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
