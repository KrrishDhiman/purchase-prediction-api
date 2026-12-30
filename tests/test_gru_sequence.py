"""Step 5 tests: sequence leakage, train-only vocab/scaler, padding invariance,
batch/single-session parity, and tiny-batch overfit sanity check.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from features.sequence_data import (
    CAT_RARE,
    EVENT_MAP,
    MAX_LEN,
    USER_HIST_COLS,
    apply_vocab_and_scaler,
    encode_single_session,
    extract_raw_sequences_for_split,
    fit_vocab_and_scaler,
    prepare_events_prefix,
)


def _synthetic_data():
    events = pd.DataFrame(
        [
            ("2019-10-01 10:00:00", "view", 1, 100, 50.0, "S1"),
            ("2019-10-01 10:01:00", "view", 2, 100, 100.0, "S1"),
            ("2019-10-01 10:03:00", "cart", 2, 200, 100.0, "S1"),
            ("2019-10-01 10:05:00", "purchase", 2, 200, 100.0, "S1"),  # after k=3
            ("2019-10-02 12:00:00", "view", 3, 999, 25.0, "S2"),  # unseen/rare cat
        ],
        columns=["event_time", "event_type", "product_id", "category_id", "price", "user_session"],
    )
    events["event_time"] = pd.to_datetime(events["event_time"])

    examples = pd.DataFrame(
        [
            {"user_session": "S1", "cutoff_k": 3, "cutoff_idx": 2, "label": 1},
            {"user_session": "S2", "cutoff_k": 1, "cutoff_idx": 0, "label": 0},
        ]
    )
    feats = pd.DataFrame(
        [
            {
                "user_session": "S1",
                "cutoff_idx": 2,
                "hour_utc": 10.0,
                "carts_so_far": 1.0,
                "prev_sessions": 2.0,
                "prev_purchases": 1.0,
                "prev_buy_rate": 0.5,
                "prev_events_total": 6.0,
                "prev_carts_total": 1.0,
                "hours_since_last_session": 3.0,
            },
            {
                "user_session": "S2",
                "cutoff_idx": 0,
                "hour_utc": 12.0,
                "carts_so_far": 0.0,
                "prev_sessions": 0.0,
                "prev_purchases": 0.0,
                "prev_buy_rate": 0.0,
                "prev_events_total": 0.0,
                "prev_carts_total": 0.0,
                "hours_since_last_session": -1.0,
            },
        ]
    )
    return events, examples, feats


def test_events_after_k_do_not_change_sequence_input():
    events, examples, feats = _synthetic_data()
    ev_base = prepare_events_prefix(events, {"S1", "S2"}, MAX_LEN)
    raw_base = extract_raw_sequences_for_split(ev_base, examples, feats, MAX_LEN)

    # Mutate purchase event at idx 3 (after k=3) and add extra event at idx 4
    mutated = events.copy()
    mask = (mutated["user_session"] == "S1") & (mutated["event_type"] == "purchase")
    mutated.loc[mask, "price"] = 99999.0
    mutated.loc[mask, "category_id"] = 777
    extra = pd.DataFrame(
        [("2019-10-01 10:09:00", "cart", 9, 888, 555.0, "S1")],
        columns=events.columns,
    )
    extra["event_time"] = pd.to_datetime(extra["event_time"])
    mutated = pd.concat([mutated, extra], ignore_index=True)

    ev_mut = prepare_events_prefix(mutated, {"S1", "S2"}, MAX_LEN)
    raw_mut = extract_raw_sequences_for_split(ev_mut, examples, feats, MAX_LEN)

    for key in ("event_type", "cat_raw", "log_price_raw", "log_gap_raw", "lengths"):
        assert np.array_equal(raw_base[key], raw_mut[key]), f"Mismatch on {key}"


def test_no_purchase_event_allowed_in_sequence():
    events, examples, feats = _synthetic_data()
    # Deliberately try to include idx 3 (which is a purchase)
    bad_examples = examples.copy()
    bad_examples.loc[bad_examples["user_session"] == "S1", "cutoff_k"] = 4
    bad_examples.loc[bad_examples["user_session"] == "S1", "cutoff_idx"] = 3
    bad_feats = feats.copy()
    bad_feats.loc[bad_feats["user_session"] == "S1", "cutoff_idx"] = 3

    ev = prepare_events_prefix(events, {"S1", "S2"}, MAX_LEN)
    with pytest.raises(AssertionError, match="LEAKAGE ERROR"):
        extract_raw_sequences_for_split(ev, bad_examples, bad_feats, MAX_LEN)

    # Also verify real built sequence files contain ZERO purchase tokens (only 0=PAD, 1=view, 2=cart, 3=unk)
    seq_dir = Path("data/sequences")
    if (seq_dir / "train_seq.npz").exists():
        for s in ("train", "val", "test", "test_shifted"):
            data = np.load(seq_dir / f"{s}_seq.npz")
            vals = set(np.unique(data["event_type"]).tolist())
            assert vals.issubset({0, 1, 2, 3}), f"Unexpected event tokens in {s}: {vals}"


def test_vocab_and_scaling_come_from_train_only():
    events, examples, feats = _synthetic_data()
    ev = prepare_events_prefix(events, {"S1", "S2"}, MAX_LEN)
    raw_train = extract_raw_sequences_for_split(ev, examples.iloc[:1], feats.iloc[:1], MAX_LEN)
    raw_val = extract_raw_sequences_for_split(ev, examples.iloc[1:2], feats.iloc[1:2], MAX_LEN)

    vs = fit_vocab_and_scaler(
        train_ev_types=raw_train["event_type"],
        train_cats=raw_train["cat_raw"],
        train_log_prices=raw_train["log_price_raw"],
        train_log_gaps=raw_train["log_gap_raw"],
        train_lengths=raw_train["lengths"],
        train_hours=raw_train["hours"],
        train_cutoffs=raw_train["cutoffs"],
        train_hist=raw_train["hist_raw"],
        min_cat_freq=1,
    )
    # Category 999 exists ONLY in val (S2), NOT in train (S1)
    assert 100 in vs["cat_to_idx"]
    assert 999 not in vs["cat_to_idx"]

    val_arr = apply_vocab_and_scaler(raw_val, vs)
    assert val_arr["category_idx"][0, 0] == CAT_RARE
    # Mean/std must come from train (S1 has hour=10.0), not val (S2 has hour=12.0)
    assert np.isclose(vs["hour_mean"], 10.0)


def test_batch_and_single_session_inputs_match():
    events, examples, feats = _synthetic_data()
    ev = prepare_events_prefix(events, {"S1", "S2"}, MAX_LEN)
    raw_all = extract_raw_sequences_for_split(ev, examples, feats, MAX_LEN)
    vs = fit_vocab_and_scaler(
        train_ev_types=raw_all["event_type"],
        train_cats=raw_all["cat_raw"],
        train_log_prices=raw_all["log_price_raw"],
        train_log_gaps=raw_all["log_gap_raw"],
        train_lengths=raw_all["lengths"],
        train_hours=raw_all["hours"],
        train_cutoffs=raw_all["cutoffs"],
        train_hist=raw_all["hist_raw"],
        min_cat_freq=1,
    )
    batch = apply_vocab_and_scaler(raw_all, vs)

    s1_events = events[events["user_session"] == "S1"].sort_values("event_time").iloc[:3].to_dict("records")
    s1_hist = {c: float(feats.iloc[0][c]) for c in USER_HIST_COLS}
    single = encode_single_session(s1_events, vs, user_history=s1_hist, max_len=MAX_LEN)

    assert np.array_equal(batch["event_type"][0], single["event_type"])
    assert np.array_equal(batch["category_idx"][0], single["category_idx"])
    assert np.allclose(batch["log_price"][0], single["log_price"], atol=1e-5)
    assert np.allclose(batch["log_gap"][0], single["log_gap"], atol=1e-5)
    assert int(batch["lengths"][0]) == int(single["length"])
    assert np.allclose(batch["ctx"][0], single["ctx"], atol=1e-5)
    assert np.allclose(batch["hist"][0], single["hist"], atol=1e-5)


def test_padding_does_not_change_gru_prediction():
    torch = pytest.importorskip("torch")
    from train.gru_model import SessionGRU

    torch.manual_seed(42)
    model = SessionGRU(cat_vocab_size=20, hidden_size=16, use_history=True)
    model.eval()

    # Sequence of real length 3 padded to length 10 vs exact length 3
    ev_pad = torch.tensor([[1, 2, 1, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.long)
    cat_pad = torch.tensor([[3, 4, 5, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.long)
    lp_pad = torch.tensor([[0.1, -0.2, 0.5, 99.0, -50.0, 12.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    lg_pad = torch.tensor([[0.0, 0.3, -0.4, 88.0, 77.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    lengths = torch.tensor([3], dtype=torch.long)
    ctx = torch.tensor([[0.2, -0.5]], dtype=torch.float32)
    hist = torch.tensor([[0.1, 0.2, 0.3, -0.1, 0.0, 0.4]], dtype=torch.float32)

    with torch.no_grad():
        out_pad = model(ev_pad, cat_pad, lp_pad, lg_pad, lengths, ctx, hist)
        out_short = model(ev_pad[:, :3], cat_pad[:, :3], lp_pad[:, :3], lg_pad[:, :3], lengths, ctx, hist)

    assert torch.allclose(out_pad, out_short, atol=1e-6)


def test_gru_can_overfit_tiny_batch():
    torch = pytest.importorskip("torch")
    from train.gru_model import SessionGRU

    torch.manual_seed(42)
    model = SessionGRU(cat_vocab_size=10, hidden_size=16, head_dim=16, dropout=0.0, use_history=False)
    opt = torch.optim.Adam(model.parameters(), lr=0.03)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    B, T = 8, 5
    ev = torch.tensor(
        [
            [1, 1, 1, 0, 0],
            [1, 2, 1, 0, 0],
            [1, 1, 0, 0, 0],
            [1, 2, 2, 1, 0],
            [1, 1, 1, 1, 1],
            [1, 2, 1, 2, 0],
            [1, 0, 0, 0, 0],
            [2, 1, 1, 0, 0],
        ],
        dtype=torch.long,
    )
    cat = torch.where(ev > 0, torch.tensor(3), torch.tensor(0))
    lp = torch.randn(B, T) * (ev > 0).float()
    lg = torch.randn(B, T) * (ev > 0).float()
    lengths = (ev > 0).sum(dim=1)
    ctx = torch.randn(B, 2)
    y = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.float32)

    initial_loss = float(loss_fn(model(ev, cat, lp, lg, lengths, ctx), y).item())
    for _ in range(120):
        opt.zero_grad()
        loss = loss_fn(model(ev, cat, lp, lg, lengths, ctx), y)
        loss.backward()
        opt.step()
    final_loss = float(loss_fn(model(ev, cat, lp, lg, lengths, ctx), y).item())

    assert final_loss < 0.05, f"GRU failed to overfit tiny batch: {initial_loss:.4f} -> {final_loss:.4f}"
