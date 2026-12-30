"""Stateless GRU predictor reusing training feature/vocab/scaling code directly.

Imports `encode_single_session`, `MAX_LEN`, and `USER_HIST_COLS` from
`features.sequence_data` and `SessionGRU` from `train.gru_model` — zero duplication.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from features.sequence_data import MAX_LEN, USER_HIST_COLS, encode_single_session
from train.gru_model import SessionGRU


def parse_utc_timestamp(raw: Any) -> pd.Timestamp:
    """Parse ISO-8601 timestamp string/value and normalize to timezone-naive UTC.

    Accepts trailing 'Z', explicit offsets (e.g. '+05:30'), or naive UTC timestamps.
    Raises ValueError on invalid/empty/NaT timestamps.
    """
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        raise ValueError("Empty or missing event_time")
    ts = pd.Timestamp(raw)
    if pd.isna(ts):
        raise ValueError(f"Invalid event_time: {raw!r}")
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts


class ServingPredictor:
    def __init__(
        self,
        model_dir: Path = Path("models/gru"),
        vocab_scaler_path: Path = Path("data/sequences/vocab_scaler.json"),
        seeds: tuple[int, ...] = (42, 43, 44),
        num_threads: int | None = None,
    ) -> None:
        if num_threads is None:
            num_threads = int(os.environ.get("TORCH_NUM_THREADS", "1"))
        torch.set_num_threads(max(1, num_threads))
        self.num_threads = torch.get_num_threads()

        self.model_dir = Path(model_dir)
        self.vocab_scaler_path = Path(vocab_scaler_path)
        self.seeds = tuple(seeds)
        self.model_version = os.environ.get("MODEL_VERSION", "gru-b-3seed-v1")

        self.vocab_scaler: dict[str, Any] = {}
        self.models: list[SessionGRU] = []
        self.ready: bool = False

    def load(self) -> None:
        vs = json.loads(self.vocab_scaler_path.read_text(encoding="utf-8"))
        # Convert JSON string keys back to int for exact lookup
        vs["cat_to_idx"] = {int(k): int(v) for k, v in vs["cat_to_idx"].items()}
        self.vocab_scaler = vs

        loaded: list[SessionGRU] = []
        for seed in self.seeds:
            ckpt_path = self.model_dir / f"gru_b_seed{seed}.pt"
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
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
            loaded.append(m)

        self.models = loaded
        self.ready = True

    def _preprocess_events_and_history(
        self,
        events: list[dict[str, Any]],
        user_history: dict[str, Any] | None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any] | None, list[str]]:
        """Validate, normalize, sort, and truncate input events & history."""
        if not events:
            raise ValueError("events list must not be empty")

        warnings: list[str] = []
        normalized: list[dict[str, Any]] = []

        for idx, raw in enumerate(events):
            ts = parse_utc_timestamp(raw.get("event_time"))
            etype = str(raw.get("event_type", "")).strip().lower()
            if not etype:
                etype = "unknown"
                warnings.append(f"event[{idx}]: missing event_type mapped to unknown")

            raw_price = raw.get("price")
            if raw_price is None:
                price = 0.0
                warnings.append("missing_price_filled_with_0")
            else:
                try:
                    price = float(raw_price)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"event[{idx}]: invalid price {raw_price!r}") from exc
                if not np.isfinite(price):
                    raise ValueError(f"event[{idx}]: non-finite price {raw_price!r}")
                if price < 0.0:
                    price = 0.0
                    warnings.append("negative_price_clamped_to_0")

            raw_cat = raw.get("category_id")
            cat_id = None
            if raw_cat is not None:
                try:
                    cat_id = int(raw_cat)
                except (TypeError, ValueError):
                    cat_id = None
                    warnings.append("invalid_category_id_mapped_to_unknown")

            raw_pid = raw.get("product_id", 0)
            try:
                pid = int(raw_pid) if raw_pid is not None else 0
            except (TypeError, ValueError):
                pid = 0

            normalized.append(
                {
                    "event_time": ts,
                    "event_type": etype,
                    "product_id": pid,
                    "category_id": cat_id,
                    "price": price,
                }
            )

        # Sort deterministically by (event_time, product_id, event_type) to handle out-of-order requests
        original_times = [e["event_time"] for e in normalized]
        if original_times != sorted(original_times):
            warnings.append("events_sorted_chronologically")
        normalized.sort(key=lambda e: (e["event_time"], e["product_id"], e["event_type"]))

        # Truncate strictly BEFORE first purchase event
        first_purch_idx = next((i for i, e in enumerate(normalized) if e["event_type"] == "purchase"), None)
        if first_purch_idx is not None:
            if first_purch_idx == 0:
                raise ValueError("session_starts_with_purchase_cannot_score_pre_purchase")
            normalized = normalized[:first_purch_idx]
            warnings.append("truncated_before_purchase")

        # Truncate to first MAX_LEN (10) events
        if len(normalized) > MAX_LEN:
            normalized = normalized[:MAX_LEN]
            warnings.append(f"truncated_to_first_{MAX_LEN}_events")

        # Validate user_history: ignore if last_session_end_time >= current session start
        clean_hist: dict[str, Any] | None = None
        if user_history is not None:
            session_start = normalized[0]["event_time"]
            raw_last_end = user_history.get("last_session_end_time")
            overlap = False
            if raw_last_end is not None:
                last_end_ts = parse_utc_timestamp(raw_last_end)
                if last_end_ts >= session_start:
                    overlap = True
                    warnings.append("overlapping_user_history_ignored")

            if not overlap:
                clean_hist = {
                    c: float(user_history.get(c, -1.0 if c == "hours_since_last_session" else 0.0) or 0.0)
                    for c in USER_HIST_COLS
                }
                # Preserve exact -1.0 sentinel when no prior sessions
                if clean_hist["prev_sessions"] <= 0:
                    clean_hist["prev_sessions"] = 0.0
                    clean_hist["prev_purchases"] = 0.0
                    clean_hist["prev_buy_rate"] = 0.0
                    clean_hist["prev_events_total"] = 0.0
                    clean_hist["prev_carts_total"] = 0.0
                    clean_hist["hours_since_last_session"] = -1.0
                elif "prev_buy_rate" not in user_history or user_history.get("prev_buy_rate") is None:
                    clean_hist["prev_buy_rate"] = clean_hist["prev_purchases"] / clean_hist["prev_sessions"]

        # Deduplicate warnings while preserving order
        warnings = list(dict.fromkeys(warnings))
        return normalized, clean_hist, warnings

    @torch.no_grad()
    def score_encoded(self, enc: dict[str, np.ndarray]) -> float:
        """Score an already-encoded single-session dict using the frozen GRU ensemble."""
        t_ev = torch.from_numpy(enc["event_type"][None, :])
        t_cat = torch.from_numpy(enc["category_idx"][None, :])
        t_lp = torch.from_numpy(enc["log_price"][None, :])
        t_lg = torch.from_numpy(enc["log_gap"][None, :])
        t_len = torch.tensor([int(enc["length"])], dtype=torch.long)
        t_ctx = torch.from_numpy(enc["ctx"][None, :])
        t_hist = torch.from_numpy(enc["hist"][None, :])

        probs = [float(torch.sigmoid(m(t_ev, t_cat, t_lp, t_lg, t_len, t_ctx, t_hist)).item()) for m in self.models]
        return float(sum(probs) / len(probs))

    def score_request(
        self,
        events: list[dict[str, Any]],
        user_history: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self.ready:
            raise RuntimeError("Model is not loaded yet")
        t0 = time.perf_counter()
        normalized, clean_hist, warnings = self._preprocess_events_and_history(events, user_history)
        enc = encode_single_session(normalized, self.vocab_scaler, user_history=clean_hist, max_len=MAX_LEN)
        prob = self.score_encoded(enc)
        server_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "purchase_probability": round(prob, 8),
            "events_used": int(enc["length"]),
            "has_user_history": bool(clean_hist is not None and clean_hist.get("prev_sessions", 0) > 0),
            "model_version": self.model_version,
            "server_ms": round(server_ms, 4),
            "warnings": warnings,
        }
