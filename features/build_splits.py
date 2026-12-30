"""Step 3: Build leak-free session examples and time-based splits from 10% sample.

Rules:
- Read all 61 partitions of data/sample/events so midnight-spanning sessions stay whole.
- Order events inside each session chronologically (deterministic tie-breaker).
- Take history cut-offs at k in (1, 3, 5, 10), keeping ONLY cut-offs strictly before
  the session's first purchase event (index k-1 < first_purchase_idx).
- Label = 1 if the session has a purchase later, else 0.
- Split strictly by session start date (UTC):
    train:        2019-10-01 to 2019-10-24
    val:          2019-10-25 to 2019-10-31
    test:         2019-11-01 to 2019-11-07
    test_shifted: 2019-11-08 to 2019-11-10  (kept separate due to Nov 8 cart jump)
    (2019-11-11 onward is reserved for Step 8 replay.)
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

SAMPLE_DIR = Path("data/sample/events")
OUT_DIR = Path("data/splits")
SUMMARY_PATH = OUT_DIR / "split_summary.json"
CUTOFFS = (1, 3, 5, 10)
SPLITS = ("train", "val", "test", "test_shifted")

SPLIT_RANGES = {
    "train": ("2019-10-01", "2019-10-24"),
    "val": ("2019-10-25", "2019-10-31"),
    "test": ("2019-11-01", "2019-11-07"),
    "test_shifted": ("2019-11-08", "2019-11-10"),
}


def assign_split(session_start_dates: pd.Series) -> pd.Series:
    """Map 'YYYY-MM-DD' session start date to split name ('replay_or_other' otherwise)."""
    out = pd.Series("replay_or_other", index=session_start_dates.index, dtype="string")
    for name, (lo, hi) in SPLIT_RANGES.items():
        mask = (session_start_dates >= lo) & (session_start_dates <= hi)
        out.loc[mask] = name
    return out


def build_examples_from_events(events: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Build cut-off examples (k=1,3,5,10) strictly before first purchase from events df.

    Returns:
        examples_df: one row per (user_session, cutoff_k) in train/val/test/test_shifted.
        anomalies: counts of notable data quirks for Step 3 reporting.
    """
    required = ["event_time", "event_type", "user_id", "user_session", "product_id"]
    missing = [c for c in required if c not in events.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # Deterministic chronological sort inside each session
    df = events.sort_values(
        ["user_session", "event_time", "product_id", "event_type"],
        kind="mergesort",
    ).reset_index(drop=True)

    # 0-based event position inside each session
    df["event_idx"] = df.groupby("user_session", sort=False).cumcount()
    df["is_purchase"] = df["event_type"] == "purchase"

    # Session-level aggregates
    session_meta = df.groupby("user_session", sort=False).agg(
        user_id=("user_id", "first"),
        n_unique_users=("user_id", "nunique"),
        session_start_time=("event_time", "first"),
        session_end_time=("event_time", "last"),
        session_length=("event_idx", "count"),
        has_purchase=("is_purchase", "any"),
    )
    session_meta["session_start_date"] = session_meta["session_start_time"].dt.strftime("%Y-%m-%d")
    session_meta["session_end_date"] = session_meta["session_end_time"].dt.strftime("%Y-%m-%d")
    session_meta["split"] = assign_split(session_meta["session_start_date"])

    # First purchase index & time per buying session
    first_purch = (
        df.loc[df["is_purchase"], ["user_session", "event_idx", "event_time"]]
        .groupby("user_session", sort=False)
        .first()
        .rename(columns={"event_idx": "first_purchase_idx", "event_time": "first_purchase_time"})
    )
    session_meta = session_meta.join(first_purch, how="left")
    session_meta["label"] = session_meta["has_purchase"].astype(np.int8)

    # Record anomalies across the 4 modeling splits (before dropping replay_or_other)
    in_scope = session_meta.loc[session_meta["split"].isin(SPLITS)]
    durations_min = (in_scope["session_end_time"] - in_scope["session_start_time"]).dt.total_seconds() / 60.0
    anomalies = {
        "total_sessions_all_61_days": int(len(session_meta)),
        "sessions_in_modeling_splits": int(len(in_scope)),
        "multi_user_sessions": int((in_scope["n_unique_users"] > 1).sum()),
        "sessions_starting_with_purchase_dropped": int((in_scope["first_purchase_idx"] == 0).sum()),
        "sessions_spanning_multiple_days": int((in_scope["session_start_date"] != in_scope["session_end_date"]).sum()),
        "sessions_over_100_events": int((in_scope["session_length"] > 100).sum()),
        "sessions_over_500_events": int((in_scope["session_length"] > 500).sum()),
        "max_session_length_events": int(in_scope["session_length"].max()) if len(in_scope) else 0,
        "p99_session_length_events": int(np.percentile(in_scope["session_length"], 99)) if len(in_scope) else 0,
        "max_session_duration_hours": round(float(durations_min.max() / 60.0), 1) if len(in_scope) else 0.0,
        "sessions_over_24h": int((durations_min > 24 * 60).sum()),
    }

    # Build cutoff rows directly from the events at event_idx == k - 1
    cutoff_idxs = [k - 1 for k in CUTOFFS]
    cutoff_events = df.loc[
        df["event_idx"].isin(cutoff_idxs),
        ["user_session", "event_idx", "event_time"],
    ].copy()
    cutoff_events["cutoff_k"] = (cutoff_events["event_idx"] + 1).astype(np.int16)
    cutoff_events = cutoff_events.rename(columns={"event_time": "cutoff_time"})

    # Join session metadata and keep ONLY modeling splits
    examples = cutoff_events.merge(
        in_scope[
            [
                "user_id",
                "split",
                "session_start_time",
                "session_start_date",
                "session_length",
                "first_purchase_idx",
                "first_purchase_time",
                "label",
            ]
        ].reset_index(),
        on="user_session",
        how="inner",
    )

    # STRICT LEAKAGE FILTER:
    # Keep example iff session has NO purchase OR cutoff is STRICTLY before first purchase.
    # History uses indices [0 .. event_idx]; so event_idx < first_purchase_idx guarantees zero leakage.
    no_purchase_mask = examples["first_purchase_idx"].isna()
    before_purchase_mask = examples["event_idx"] < examples["first_purchase_idx"]
    kept_mask = no_purchase_mask | before_purchase_mask
    anomalies["examples_dropped_at_or_after_purchase"] = int((~kept_mask).sum())
    examples = examples.loc[kept_mask].copy()

    # Clean integer dtypes
    examples["first_purchase_idx"] = examples["first_purchase_idx"].fillna(-1).astype(np.int32)
    examples["event_idx"] = examples["event_idx"].astype(np.int32)
    examples["session_length"] = examples["session_length"].astype(np.int32)
    examples = examples.rename(columns={"event_idx": "cutoff_idx"})

    col_order = [
        "user_session",
        "user_id",
        "split",
        "cutoff_k",
        "cutoff_idx",
        "cutoff_time",
        "session_start_time",
        "session_start_date",
        "session_length",
        "first_purchase_idx",
        "first_purchase_time",
        "label",
    ]
    examples = examples[col_order].sort_values(["split", "cutoff_k", "session_start_time", "user_session"]).reset_index(drop=True)
    return examples, anomalies


def summarize_examples(examples: pd.DataFrame, anomalies: dict, elapsed_s: float) -> dict:
    """Compute counts and positive shares by split and by (split, cutoff_k)."""
    by_split: dict[str, dict] = {}
    for split in SPLITS:
        sub = examples.loc[examples["split"] == split]
        n = int(len(sub))
        pos = int(sub["label"].sum())
        uniq_sess = int(sub["user_session"].nunique())
        by_cutoff: dict[str, dict] = {}
        for k in CUTOFFS:
            sk = sub.loc[sub["cutoff_k"] == k]
            kn = int(len(sk))
            kpos = int(sk["label"].sum())
            by_cutoff[str(k)] = {
                "examples": kn,
                "positives": kpos,
                "positive_share_pct": round(100.0 * kpos / kn, 2) if kn else 0.0,
            }
        by_split[split] = {
            "date_range": f"{SPLIT_RANGES[split][0]} to {SPLIT_RANGES[split][1]}",
            "unique_sessions": uniq_sess,
            "total_examples": n,
            "total_positives": pos,
            "positive_share_pct": round(100.0 * pos / n, 2) if n else 0.0,
            "by_cutoff": by_cutoff,
        }

    return {
        "source": str(SAMPLE_DIR),
        "cutoffs": list(CUTOFFS),
        "splits": by_split,
        "anomalies": anomalies,
        "elapsed_seconds": round(elapsed_s, 1),
    }


def main() -> None:
    t0 = time.time()
    print(f"Loading 10% sample events from {SAMPLE_DIR} ...")
    # Read only the 5 columns needed for Step 3 to keep RAM low & speed high
    dataset = ds.dataset(SAMPLE_DIR, format="parquet", partitioning="hive")
    table = dataset.to_table(
        columns=["event_time", "event_type", "product_id", "user_id", "user_session"]
    )
    events = table.to_pandas()
    print(f"Loaded {len(events):,} event rows. Building examples and splits...")

    examples, anomalies = build_examples_from_events(events)

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for split in SPLITS:
        sub = examples.loc[examples["split"] == split]
        out_path = OUT_DIR / f"{split}.parquet"
        pq.write_table(pa.Table.from_pandas(sub, preserve_index=False), out_path, compression="snappy")
        print(f"  Wrote {out_path} ({len(sub):,} examples)")

    summary = summarize_examples(examples, anomalies, time.time() - t0)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== STEP 3 SPLIT SUMMARY ===")
    for split in SPLITS:
        info = summary["splits"][split]
        print(
            f"{split:<13} ({info['date_range']}) | "
            f"sessions: {info['unique_sessions']:>9,} | "
            f"examples: {info['total_examples']:>9,} | "
            f"pos: {info['positive_share_pct']:>5.2f}%"
        )
        for k in CUTOFFS:
            ck = info["by_cutoff"][str(k)]
            print(f"   k={k:<2}: {ck['examples']:>9,} examples | pos={ck['positives']:>7,} ({ck['positive_share_pct']:>5.2f}%)")

    print("\n=== ANOMALIES ===")
    for key, val in anomalies.items():
        print(f"  {key}: {val:,}")
    print(f"\nSaved summary to {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
