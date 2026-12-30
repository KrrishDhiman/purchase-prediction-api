"""Step 3 tests: prove zero future leakage and zero session overlap across splits."""

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest

from features.build_splits import CUTOFFS, SPLITS, build_examples_from_events


def _synthetic_events() -> pd.DataFrame:
    rows = [
        # Session A (train): buys at event index 3 (4th event).
        # Valid cutoffs: k=1 (idx 0 < 3), k=3 (idx 2 < 3). k=5/10 don't exist. Label=1.
        ("2019-10-01 10:00:00", "view", 1, 1, "A"),
        ("2019-10-01 10:01:00", "view", 2, 1, "A"),
        ("2019-10-01 10:02:00", "cart", 2, 1, "A"),
        ("2019-10-01 10:03:00", "purchase", 2, 1, "A"),
        # Session B (val): buys at event index 0 (1st event) -> ALL cutoffs dropped!
        ("2019-10-25 12:00:00", "purchase", 3, 2, "B"),
        ("2019-10-25 12:01:00", "view", 4, 2, "B"),
        # Session C (train, crosses midnight into val!): MUST stay in train by start date.
        # 5 events, no purchase -> k=1, 3, 5, Label=0.
        ("2019-10-24 23:55:00", "view", 1, 3, "C"),
        ("2019-10-24 23:58:00", "view", 2, 3, "C"),
        ("2019-10-25 00:01:00", "view", 3, 3, "C"),
        ("2019-10-25 00:02:00", "view", 4, 3, "C"),
        ("2019-10-25 00:03:00", "view", 5, 3, "C"),
        # Session D (test, Nov 1-7): buys at index 2 (3rd event).
        # ONLY k=1 (idx 0 < 2) allowed; k=3 (idx 2 == 2) MUST be dropped!
        ("2019-11-02 09:00:00", "view", 1, 4, "D"),
        ("2019-11-02 09:01:00", "cart", 1, 4, "D"),
        ("2019-11-02 09:02:00", "purchase", 1, 4, "D"),
        ("2019-11-02 09:03:00", "view", 2, 4, "D"),
        # Session E (test_shifted, Nov 8-10): 1 view, no purchase -> k=1, Label=0.
        ("2019-11-08 08:00:00", "view", 9, 5, "E"),
        # Session F (replay, Nov 11+): must NOT appear in modeling splits.
        ("2019-11-12 08:00:00", "view", 9, 6, "F"),
    ]
    df = pd.DataFrame(rows, columns=["event_time", "event_type", "product_id", "user_id", "user_session"])
    df["event_time"] = pd.to_datetime(df["event_time"])
    return df


def test_synthetic_leakage_and_splits():
    ex, anomalies = build_examples_from_events(_synthetic_events())

    # Session A: k=1, k=3 (label 1)
    a = ex[ex["user_session"] == "A"]
    assert list(a["cutoff_k"]) == [1, 3]
    assert (a["split"] == "train").all()
    assert (a["label"] == 1).all()
    assert (a["cutoff_idx"] < a["first_purchase_idx"]).all()

    # Session B: purchase at event 0 -> completely dropped
    assert "B" not in set(ex["user_session"])
    assert anomalies["sessions_starting_with_purchase_dropped"] == 1

    # Session C: starts Oct 24, ends Oct 25 -> must stay ONLY in train
    c = ex[ex["user_session"] == "C"]
    assert list(c["cutoff_k"]) == [1, 3, 5]
    assert (c["split"] == "train").all()
    assert (c["label"] == 0).all()

    # Session D: buys at idx 2 -> k=3 dropped, only k=1 kept
    d = ex[ex["user_session"] == "D"]
    assert list(d["cutoff_k"]) == [1]
    assert (d["split"] == "test").all()
    assert (d["label"] == 1).all()

    # Session E: Nov 8 -> test_shifted
    e = ex[ex["user_session"] == "E"]
    assert list(e["cutoff_k"]) == [1]
    assert (e["split"] == "test_shifted").all()

    # Session F: Nov 12 -> excluded (reserved for replay)
    assert "F" not in set(ex["user_session"])


def test_real_splits_no_overlap_and_no_future_leakage():
    splits_dir = Path("data/splits")
    if not (splits_dir / "train.parquet").exists():
        pytest.skip("data/splits not built yet")

    seen_sessions: dict[str, str] = {}
    expected_dates = {
        "train": ("2019-10-01", "2019-10-24"),
        "val": ("2019-10-25", "2019-10-31"),
        "test": ("2019-11-01", "2019-11-07"),
        "test_shifted": ("2019-11-08", "2019-11-10"),
    }

    for split in SPLITS:
        df = pq.read_table(splits_dir / f"{split}.parquet").to_pandas()
        assert len(df) > 0, f"{split} should not be empty"
        assert set(df["cutoff_k"].unique()).issubset(set(CUTOFFS))

        # Verify session start dates stay strictly inside the split window
        lo, hi = expected_dates[split]
        assert df["session_start_date"].min() >= lo
        assert df["session_start_date"].max() <= hi

        # Verify NO positive example is at or after the first purchase
        pos = df[df["label"] == 1]
        assert (pos["first_purchase_idx"] > 0).all()
        assert (pos["cutoff_idx"] < pos["first_purchase_idx"]).all()
        assert (pos["cutoff_time"] <= pos["first_purchase_time"]).all()

        # Verify NO negative example has a first_purchase_idx
        neg = df[df["label"] == 0]
        assert (neg["first_purchase_idx"] == -1).all()

        # Verify NO session sits in two splits
        for sess in df["user_session"].unique():
            assert sess not in seen_sessions, f"Session {sess} appears in both {seen_sessions[sess]} and {split}!"
            seen_sessions[sess] = split
