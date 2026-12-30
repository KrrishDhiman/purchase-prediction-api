"""Leakage & parity tests for features/session_features.py."""

import numpy as np
import pandas as pd

from features.session_features import (
    FEATURE_COLUMNS,
    build_features_from_events_and_examples,
    compute_features_for_events,
)


def _make_base_events() -> pd.DataFrame:
    rows = [
        # Prior ENDED session for user 1 (ends 2019-10-01 09:00, BEFORE S1 starts at 10:00)
        ("2019-10-01 08:50:00", "view", 10, 100, 50.0, 1, "P1"),
        ("2019-10-01 08:55:00", "cart", 10, 100, 50.0, 1, "P1"),
        ("2019-10-01 09:00:00", "purchase", 10, 100, 50.0, 1, "P1"),
        # Overlapping session for user 1 (starts 09:30, ends 10:30 — NOT ended before S1 starts at 10:00!)
        ("2019-10-01 09:30:00", "view", 20, 200, 25.0, 1, "O1"),
        ("2019-10-01 10:30:00", "purchase", 20, 200, 25.0, 1, "O1"),
        # Target session S1 for user 1 (starts 10:00, 4 events, purchase at idx 3)
        ("2019-10-01 10:00:00", "view", 1, 10, 0.0, 1, "S1"),
        ("2019-10-01 10:01:00", "view", 2, 10, 100.0, 1, "S1"),
        ("2019-10-01 10:03:00", "cart", 2, 20, 100.0, 1, "S1"),
        ("2019-10-01 10:05:00", "purchase", 2, 20, 100.0, 1, "S1"),
    ]
    df = pd.DataFrame(rows, columns=["event_time", "event_type", "product_id", "category_id", "price", "user_id", "user_session"])
    df["event_time"] = pd.to_datetime(df["event_time"])
    return df


def _make_examples() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"user_session": "S1", "cutoff_idx": 0, "cutoff_k": 1, "split": "train", "label": 1},
            {"user_session": "S1", "cutoff_idx": 2, "cutoff_k": 3, "split": "train", "label": 1},
        ]
    )


def test_changing_events_after_k_and_later_sessions_does_not_change_features():
    base_events = _make_base_events()
    examples = _make_examples()
    base_feats = build_features_from_events_and_examples(base_events, examples)

    # Mutate events AFTER k=3 (idx 3 of S1) AND add a brand-new LATER session for user 1
    mutated = base_events.copy()
    mask_after_k = (mutated["user_session"] == "S1") & (mutated["event_time"] == pd.Timestamp("2019-10-01 10:05:00"))
    mutated.loc[mask_after_k, "price"] = 99999.0
    mutated.loc[mask_after_k, "event_type"] = "cart"

    extra_rows = pd.DataFrame(
        [
            ("2019-10-01 10:06:00", "cart", 999, 999, 555.0, 1, "S1"),
            ("2019-10-02 12:00:00", "purchase", 888, 888, 777.0, 1, "FUTURE_S"),
            ("2019-10-01 09:45:00", "view", 777, 777, 10.0, 1, "STILL_OPEN_O2"),
            ("2019-10-01 10:00:00", "purchase", 777, 777, 10.0, 1, "STILL_OPEN_O2"),  # ends AT start time, not strictly before
        ],
        columns=base_events.columns,
    )
    extra_rows["event_time"] = pd.to_datetime(extra_rows["event_time"])
    mutated = pd.concat([mutated, extra_rows], ignore_index=True)

    mut_feats = build_features_from_events_and_examples(mutated, examples)

    pd.testing.assert_frame_equal(base_feats[FEATURE_COLUMNS], mut_feats[FEATURE_COLUMNS])

    # Also verify O1 (overlapping session) was NOT counted in user history! Only P1 was.
    row_k3 = base_feats[base_feats["cutoff_k"] == 3].iloc[0]
    assert row_k3["prev_sessions"] == 1.0
    assert row_k3["prev_purchases"] == 1.0
    assert row_k3["prev_events_total"] == 3.0
    assert row_k3["prev_carts_total"] == 1.0
    assert np.isclose(row_k3["hours_since_last_session"], 1.0)


def test_batch_matches_serving_feature_function():
    events = _make_base_events()
    examples = _make_examples()
    batch = build_features_from_events_and_examples(events, examples)
    row_k3 = batch[batch["cutoff_k"] == 3].iloc[0]

    s1_prefix = events[(events["user_session"] == "S1")].sort_values("event_time").iloc[:3].to_dict("records")
    hist = {
        "prev_sessions": 1,
        "prev_purchases": 1,
        "prev_events_total": 3,
        "prev_carts_total": 1,
        "last_session_end_time": "2019-10-01 09:00:00",
    }
    served = compute_features_for_events(s1_prefix, user_history=hist)

    for col in FEATURE_COLUMNS:
        assert np.isclose(float(row_k3[col]), float(served[col]), atol=1e-5), (
            f"Mismatch on {col}: batch={row_k3[col]} vs served={served[col]}"
        )
