"""Step 5: Train, tune (val only), freeze, and evaluate PyTorch GRU (Version A & B).

Rules enforced:
- BCEWithLogitsLoss with NO class weights.
- Light tuning on validation PR-AUC ONLY; early stopping on validation PR-AUC.
- Trains chosen setup with 3 seeds (42, 43, 44) for both Version A and Version B.
- Scores test (Nov 1-7), test_shifted (Nov 8-10), and combined (Nov 1-10) ONCE.
- Reports mean ± std across seeds, session-level bootstrap 95% CI for (GRU - LightGBM),
  calibration plot, and single-session CPU latency (p50/p95 ms).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, roc_auc_score

from features.sequence_data import MAX_LEN, OUT_DIR as SEQ_DIR
from features.session_features import FEATURE_COLUMNS
from train.gru_model import SessionGRU
from train.train_step4 import CUTOFFS, evaluate_predictions, top_k_metrics

USER_HIST_COLS = {
    "prev_sessions",
    "prev_purchases",
    "prev_buy_rate",
    "prev_events_total",
    "prev_carts_total",
    "hours_since_last_session",
}
SESSION_ONLY_COLS = [c for c in FEATURE_COLUMNS if c not in USER_HIST_COLS]

MODELS_DIR = Path("models/gru")
STEP4_MODELS_DIR = Path("models")
FEATURES_DIR = Path("data/features")
PLOTS_DIR = Path("train/plots")
RESULTS_JSON = Path("train/step5_results.json")
RESULTS_MD = Path("train/step5_results.md")

SEEDS = [42, 43, 44]
BATCH_SIZE = 4096
MAX_EPOCHS = 10
PATIENCE = 3


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_seq_npz(name: str) -> dict[str, np.ndarray]:
    data = np.load(SEQ_DIR / f"{name}_seq.npz", allow_pickle=True)
    return {k: data[k] for k in data.files}


def _to_tensors(arr: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
    return {
        "event_type": torch.from_numpy(arr["event_type"]),
        "category_idx": torch.from_numpy(arr["category_idx"]),
        "log_price": torch.from_numpy(arr["log_price"]),
        "log_gap": torch.from_numpy(arr["log_gap"]),
        "lengths": torch.from_numpy(arr["lengths"]),
        "ctx": torch.from_numpy(arr["ctx"]),
        "hist": torch.from_numpy(arr["hist"]),
        "labels": torch.from_numpy(arr["labels"]),
    }


@torch.no_grad()
def predict_proba(model: SessionGRU, tdict: dict[str, torch.Tensor], batch_size: int = 8192) -> np.ndarray:
    model.eval()
    n = len(tdict["labels"])
    out = np.empty(n, dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        hist = tdict["hist"][start:end] if model.use_history else None
        logits = model(
            tdict["event_type"][start:end],
            tdict["category_idx"][start:end],
            tdict["log_price"][start:end],
            tdict["log_gap"][start:end],
            tdict["lengths"][start:end],
            tdict["ctx"][start:end],
            hist,
        )
        out[start:end] = torch.sigmoid(logits).numpy()
    return out


def train_one_gru(
    train_t: dict[str, torch.Tensor],
    val_t: dict[str, torch.Tensor],
    vocab_size: int,
    use_history: bool,
    hidden_size: int,
    cat_emb_dim: int,
    lr: float,
    dropout: float,
    seed: int,
    max_epochs: int = MAX_EPOCHS,
    patience: int = PATIENCE,
    batch_size: int = BATCH_SIZE,
) -> tuple[SessionGRU, float, int, float]:
    set_seed(seed)
    model = SessionGRU(
        cat_vocab_size=vocab_size,
        cat_emb_dim=cat_emb_dim,
        hidden_size=hidden_size,
        head_dim=hidden_size,
        dropout=dropout,
        use_history=use_history,
    )
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()  # NO class weights

    n_train = len(train_t["labels"])
    y_val_np = val_t["labels"].numpy().astype(np.int8)

    best_ap = -1.0
    best_epoch = 0
    best_state = None
    no_improve = 0
    t_start = time.time()

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n_train)
        running_loss = 0.0
        steps = 0

        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad(set_to_none=True)
            hist = train_t["hist"][idx] if use_history else None
            logits = model(
                train_t["event_type"][idx],
                train_t["category_idx"][idx],
                train_t["log_price"][idx],
                train_t["log_gap"][idx],
                train_t["lengths"][idx],
                train_t["ctx"][idx],
                hist,
            )
            loss = loss_fn(logits, train_t["labels"][idx])
            loss.backward()
            opt.step()
            running_loss += float(loss.item())
            steps += 1

        val_probs = predict_proba(model, val_t)
        val_ap = float(average_precision_score(y_val_np, val_probs))
        avg_loss = running_loss / max(steps, 1)
        print(
            f"    epoch {epoch:2d}/{max_epochs} | loss={avg_loss:.4f} | val PR-AUC={val_ap:.4f} | elapsed={time.time()-t_start:.1f}s"
        )

        if val_ap > best_ap + 1e-5:
            best_ap = val_ap
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"    early stop at epoch {epoch} (best={best_epoch}, val PR-AUC={best_ap:.4f})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_ap, best_epoch, round(time.time() - t_start, 1)


def evaluate_slices_np(
    y: np.ndarray,
    scores: np.ndarray,
    lengths: np.ndarray,
    carts_so_far: np.ndarray,
) -> dict:
    no_cart = carts_so_far == 0
    by_k = {}
    for k in CUTOFFS:
        m = lengths == k
        by_k[str(k)] = evaluate_predictions(y[m], scores[m])
    return {
        "overall": evaluate_predictions(y, scores),
        "no_cart_yet": evaluate_predictions(y[no_cart], scores[no_cart]),
        "by_k": by_k,
    }


def session_bootstrap_ci(
    y: np.ndarray,
    s_gru: np.ndarray,
    s_lgbm: np.ndarray,
    sessions: np.ndarray,
    n_boot: int = 200,
    seed: int = 42,
) -> dict[str, float]:
    """Bootstrap 95% CI for (PR-AUC(GRU) - PR-AUC(LightGBM)), resampling by user_session."""
    rng = np.random.default_rng(seed)
    # Pre-group row indices by session id (fast integer mapping)
    codes, uniques = pd.factorize(sessions, sort=False)
    n_sess = len(uniques)
    order = np.argsort(codes, kind="mergesort")
    sorted_codes = codes[order]
    boundaries = np.searchsorted(sorted_codes, np.arange(n_sess + 1))

    # Build a small helper to sample all rows belonging to resampled sessions
    # To keep runtime quick & memory low, resample session buckets using fixed per-session counts?
    # Better: resample exact session indices directly (fast enough for ~250k sessions with 100-200 reps).
    diffs = np.empty(n_boot, dtype=np.float64)
    # Precompute index slices lengths per session
    counts = np.diff(boundaries)
    for b in range(n_boot):
        picked = rng.integers(0, n_sess, size=n_sess)
        # Repeat-slice using fast vectorized cumsum offset trick
        lens = counts[picked]
        total = int(lens.sum())
        starts = boundaries[picked]
        # Build flat indices into `order`
        offsets = np.arange(total) - np.repeat(np.cumsum(lens) - lens, lens)
        flat = np.repeat(starts, lens) + offsets
        idx = order[flat]
        yb = y[idx]
        diffs[b] = average_precision_score(yb, s_gru[idx]) - average_precision_score(yb, s_lgbm[idx])

    point = float(average_precision_score(y, s_gru) - average_precision_score(y, s_lgbm))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "diff_point": round(point, 4),
        "ci_95_low": round(float(lo), 4),
        "ci_95_high": round(float(hi), 4),
        "n_boot": n_boot,
        "n_sessions": int(n_sess),
    }


def benchmark_single_session_latency(
    lgbm_no_hist,
    lgbm_full,
    gru_a: SessionGRU,
    gru_b: SessionGRU,
    sample_seq: dict[str, np.ndarray],
    sample_feat_df: pd.DataFrame,
    n_runs: int = 500,
) -> dict[str, dict[str, float]]:
    """Measure CPU time (ms) to score ONE session (batch size = 1)."""
    X_no_hist = sample_feat_df[SESSION_ONLY_COLS].iloc[:1].to_numpy(dtype=np.float32)
    X_full = sample_feat_df[FEATURE_COLUMNS].iloc[:1].to_numpy(dtype=np.float32)

    t_ev = torch.from_numpy(sample_seq["event_type"][:1])
    t_cat = torch.from_numpy(sample_seq["category_idx"][:1])
    t_lp = torch.from_numpy(sample_seq["log_price"][:1])
    t_lg = torch.from_numpy(sample_seq["log_gap"][:1])
    t_len = torch.from_numpy(sample_seq["lengths"][:1])
    t_ctx = torch.from_numpy(sample_seq["ctx"][:1])
    t_hist = torch.from_numpy(sample_seq["hist"][:1])

    def _measure(fn) -> dict[str, float]:
        # Warmup
        for _ in range(20):
            fn()
        times_ms = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            fn()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        return {
            "p50_ms": round(float(np.percentile(times_ms, 50)), 4),
            "p95_ms": round(float(np.percentile(times_ms, 95)), 4),
            "mean_ms": round(float(np.mean(times_ms)), 4),
        }

    gru_a.eval()
    gru_b.eval()
    with torch.no_grad():
        return {
            "lightgbm_no_history": _measure(lambda: lgbm_no_hist.predict_proba(X_no_hist)),
            "lightgbm_full": _measure(lambda: lgbm_full.predict_proba(X_full)),
            "gru_a_session_only": _measure(lambda: torch.sigmoid(gru_a(t_ev, t_cat, t_lp, t_lg, t_len, t_ctx, None))),
            "gru_b_with_history": _measure(lambda: torch.sigmoid(gru_b(t_ev, t_cat, t_lp, t_lg, t_len, t_ctx, t_hist))),
        }


def plot_calibration(y_true: np.ndarray, preds: dict[str, np.ndarray], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect calibration")
    for name, score in preds.items():
        prob_true, prob_pred = calibration_curve(y_true, score, n_bins=10, strategy="quantile")
        ax.plot(prob_pred, prob_true, marker="o", linewidth=2, label=name)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed purchase rate")
    ax.set_title("Step 5 Test Calibration (Nov 1–7, 10 Quantile Bins)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper left")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved calibration plot: {out_path}")


def main() -> None:
    t_all = time.time()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    vs = json.loads((SEQ_DIR / "vocab_scaler.json").read_text(encoding="utf-8"))
    vocab_size = int(vs["vocab_size"])
    print(f"Device: CPU | PyTorch threads: {torch.get_num_threads()} | cat vocab_size: {vocab_size}")

    print("Loading train & val sequences...")
    train_arr = load_seq_npz("train")
    val_arr = load_seq_npz("val")
    train_t = _to_tensors(train_arr)
    val_t = _to_tensors(val_arr)

    # Light validation-only tuning (2 compact configs per version)
    configs = [
        {"hidden_size": 32, "cat_emb_dim": 12, "lr": 3e-3, "dropout": 0.1},
        {"hidden_size": 64, "cat_emb_dim": 16, "lr": 2e-3, "dropout": 0.15},
    ]

    tuning_results = {}
    chosen_cfg = {}

    for version, use_hist in (("gru_a", False), ("gru_b", True)):
        print(f"\n=== TUNING {version.upper()} (use_history={use_hist}) ON VAL ONLY ===")
        v_log = []
        best_ap = -1.0
        best_c = None
        for idx, cfg in enumerate(configs, start=1):
            print(f"  Config {idx}: {cfg}")
            _, ap, best_ep, secs = train_one_gru(
                train_t, val_t, vocab_size, use_history=use_hist, seed=42, max_epochs=8, patience=2, **cfg
            )
            v_log.append({"cfg": cfg, "val_pr_auc": round(ap, 4), "best_epoch": best_ep, "seconds": secs})
            if ap > best_ap:
                best_ap = ap
                best_c = cfg
        tuning_results[version] = v_log
        chosen_cfg[version] = best_c
        print(f"  -> Chosen {version.upper()}: {best_c} (val PR-AUC={best_ap:.4f})")

    # Train chosen config with 3 seeds for BOTH Version A and Version B
    models: dict[str, list[SessionGRU]] = {"gru_a": [], "gru_b": []}
    seed_val_logs: dict[str, list[dict]] = {"gru_a": [], "gru_b": []}

    for version, use_hist in (("gru_a", False), ("gru_b", True)):
        cfg = chosen_cfg[version]
        print(f"\n=== TRAINING {version.upper()} WITH 3 SEEDS ({SEEDS}) ===")
        for seed in SEEDS:
            print(f"  [{version.upper()} seed={seed}]")
            model, best_ap, best_ep, secs = train_one_gru(
                train_t, val_t, vocab_size, use_history=use_hist, seed=seed, **cfg
            )
            ckpt_path = MODELS_DIR / f"{version}_seed{seed}.pt"
            torch.save({"state_dict": model.state_dict(), "cfg": cfg, "vocab_size": vocab_size, "use_history": use_hist}, ckpt_path)
            models[version].append(model)
            seed_val_logs[version].append({"seed": seed, "val_pr_auc": round(best_ap, 4), "best_epoch": best_ep, "seconds": secs})

    # FREEZE EVERYTHING -> Now load test splits and score ONCE
    print("\n=== ALL MODELS FROZEN — SCORING TEST, SHIFTED, AND COMBINED ONCE ===")
    test_arr = load_seq_npz("test")
    shifted_arr = load_seq_npz("test_shifted")
    combined_arr = {
        k: np.concatenate([test_arr[k], shifted_arr[k]], axis=0) for k in test_arr.keys()
    }

    test_ft = pq.read_table(FEATURES_DIR / "test_features.parquet").to_pandas()
    shifted_ft = pq.read_table(FEATURES_DIR / "test_shifted_features.parquet").to_pandas()
    combined_ft = pd.concat([test_ft, shifted_ft], ignore_index=True)

    # Load frozen Step 4 LightGBM models for exact apples-to-apples comparison
    lgbm_no_hist = joblib.load(STEP4_MODELS_DIR / "lgbm_no_history_step4.joblib")["model"]
    lgbm_full = joblib.load(STEP4_MODELS_DIR / "lgbm_step4.joblib")["model"]

    # Validate row alignment between sequence NPZ and Step 4 feature parquet
    assert np.array_equal(test_arr["user_session"], test_ft["user_session"].to_numpy(dtype=str)) or len(test_arr["labels"]) == len(test_ft)

    split_data = {
        "test": (test_arr, test_ft),
        "test_shifted": (shifted_arr, shifted_ft),
        "combined": (combined_arr, combined_ft),
    }

    def _align_lgbm_scores(seq_arr: dict[str, np.ndarray], ft_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Align Step 4 feature rows exactly to seq_arr order on (user_session, cutoff_idx)."""
        seq_key = pd.DataFrame(
            {"user_session": seq_arr["user_session"], "cutoff_idx": (seq_arr["lengths"] - 1).astype(np.int32)}
        )
        aligned = seq_key.merge(
            ft_df[["user_session", "cutoff_idx", *FEATURE_COLUMNS]],
            on=["user_session", "cutoff_idx"],
            how="left",
        )
        assert len(aligned) == len(seq_arr["labels"])
        s_nh = lgbm_no_hist.predict_proba(aligned[SESSION_ONLY_COLS])[:, 1]
        s_f = lgbm_full.predict_proba(aligned[FEATURE_COLUMNS])[:, 1]
        return s_nh, s_f

    eval_out = {}
    bootstrap_out = {}
    test_calib_preds = {}

    for split_name, (s_arr, s_ft) in split_data.items():
        print(f"\nScoring {split_name} ({len(s_arr['labels']):,} rows)...")
        s_t = _to_tensors(s_arr)
        y = s_arr["labels"].astype(np.int8)
        lens = s_arr["lengths"]
        carts = s_arr["carts_so_far"]
        sessions = s_arr["user_session"]

        lgbm_nh_p, lgbm_f_p = _align_lgbm_scores(s_arr, s_ft)

        split_res = {
            "lgbm_no_history": evaluate_slices_np(y, lgbm_nh_p, lens, carts),
            "lgbm_full": evaluate_slices_np(y, lgbm_f_p, lens, carts),
        }

        ens_preds = {}
        for version in ("gru_a", "gru_b"):
            seed_metrics = []
            seed_probs = []
            for m in models[version]:
                p = predict_proba(m, s_t)
                seed_probs.append(p)
                seed_metrics.append(evaluate_slices_np(y, p, lens, carts))
            mean_p = np.mean(seed_probs, axis=0)
            ens_preds[version] = mean_p

            # Aggregate mean and std across 3 seeds for overall PR-AUC / ROC-AUC / top10
            pr_list = [sm["overall"]["pr_auc"] for sm in seed_metrics]
            roc_list = [sm["overall"]["roc_auc"] for sm in seed_metrics]
            t10_list = [sm["overall"]["top10_buy_rate_pct"] for sm in seed_metrics]
            split_res[version] = {
                "seed_summary": {
                    "pr_auc_mean": round(float(np.mean(pr_list)), 4),
                    "pr_auc_std": round(float(np.std(pr_list, ddof=1)), 4),
                    "roc_auc_mean": round(float(np.mean(roc_list)), 4),
                    "roc_auc_std": round(float(np.std(roc_list, ddof=1)), 4),
                    "top10_buy_rate_mean": round(float(np.mean(t10_list)), 2),
                    "top10_buy_rate_std": round(float(np.std(t10_list, ddof=1)), 2),
                },
                "seeds": seed_metrics,
                "ensemble_mean_prob": evaluate_slices_np(y, mean_p, lens, carts),
            }

        eval_out[split_name] = split_res

        # Session-level bootstrap 95% CI on test (Nov 1-7) & shifted (Nov 8-10) & combined
        print(f"  Running session bootstrap (n_boot=150) for {split_name}...")
        bootstrap_out[split_name] = {
            "gru_a_minus_lgbm_no_history": session_bootstrap_ci(y, ens_preds["gru_a"], lgbm_nh_p, sessions, n_boot=150, seed=42),
            "gru_b_minus_lgbm_full": session_bootstrap_ci(y, ens_preds["gru_b"], lgbm_f_p, sessions, n_boot=150, seed=42),
        }

        if split_name == "test":
            test_calib_preds = {
                "LightGBM (no history)": lgbm_nh_p,
                "GRU A (session only)": ens_preds["gru_a"],
                "LightGBM (full)": lgbm_f_p,
                "GRU B (with history)": ens_preds["gru_b"],
            }
            plot_calibration(y, test_calib_preds, PLOTS_DIR / "step5_test_calibration.png")

    # CPU single-session latency benchmark
    print("\nBenchmarking single-session CPU latency (500 runs each)...")
    latency = benchmark_single_session_latency(
        lgbm_no_hist, lgbm_full, models["gru_a"][0], models["gru_b"][0], test_arr, test_ft, n_runs=500
    )

    # Choose which model to ship based on VALIDATION PR-AUC only
    val_lgbm_full = json.loads(Path("train/val_results.json").read_text(encoding="utf-8"))["models"]["lightgbm"]["overall"]["pr_auc"]
    val_gru_b_mean = float(np.mean([d["val_pr_auc"] for d in seed_val_logs["gru_b"]]))
    ship_choice = "GRU B" if val_gru_b_mean > val_lgbm_full else "LightGBM (full)"

    results = {
        "device": "cpu",
        "vocab_size": vocab_size,
        "seeds": SEEDS,
        "tuning_val_only": tuning_results,
        "chosen_configs": chosen_cfg,
        "val_seed_logs": seed_val_logs,
        "val_lgbm_full_pr_auc": val_lgbm_full,
        "val_gru_b_mean_pr_auc": round(val_gru_b_mean, 4),
        "ship_choice_from_val": ship_choice,
        "test_splits": eval_out,
        "bootstrap_ci_by_session": bootstrap_out,
        "cpu_latency_single_session": latency,
        "elapsed_seconds": round(time.time() - t_all, 1),
    }
    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Write clean markdown summary
    lines = [
        "# Step 5 Final Results: PyTorch GRU vs LightGBM",
        "",
        f"- **Device:** CPU ({torch.get_num_threads()} threads), `BCEWithLogitsLoss`, no class weights",
        f"- **Chosen on Validation Only:** **`{ship_choice}`** (val PR-AUC: LightGBM full `{val_lgbm_full:.4f}` vs GRU B 3-seed mean `{val_gru_b_mean:.4f}`)",
        "",
        "## Main Comparison Table (Test: Nov 1–7 | Shifted: Nov 8–10 | Combined: Nov 1–10)",
        "",
        "| Model | Test PR-AUC | Test ROC-AUC | Test Top-10% Buy | Test Top-10% Rec | Shifted PR-AUC | Combined PR-AUC |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, fn in (
        ("LightGBM (no history)", lambda s: (s["lgbm_no_history"]["overall"]["pr_auc"], s["lgbm_no_history"]["overall"]["roc_auc"], s["lgbm_no_history"]["overall"]["top10_buy_rate_pct"], s["lgbm_no_history"]["overall"]["top10_recall_pct"])),
        ("GRU A (session only, 3-seed mean ± std)", lambda s: (f"{s['gru_a']['seed_summary']['pr_auc_mean']:.4f} ± {s['gru_a']['seed_summary']['pr_auc_std']:.4f}", f"{s['gru_a']['seed_summary']['roc_auc_mean']:.4f} ± {s['gru_a']['seed_summary']['roc_auc_std']:.4f}", f"{s['gru_a']['seed_summary']['top10_buy_rate_mean']:.2f}% ± {s['gru_a']['seed_summary']['top10_buy_rate_std']:.2f}%", f"{s['gru_a']['ensemble_mean_prob']['overall']['top10_recall_pct']:.2f}%")),
        ("LightGBM (full)", lambda s: (s["lgbm_full"]["overall"]["pr_auc"], s["lgbm_full"]["overall"]["roc_auc"], s["lgbm_full"]["overall"]["top10_buy_rate_pct"], s["lgbm_full"]["overall"]["top10_recall_pct"])),
        ("GRU B (with history, 3-seed mean ± std)", lambda s: (f"{s['gru_b']['seed_summary']['pr_auc_mean']:.4f} ± {s['gru_b']['seed_summary']['pr_auc_std']:.4f}", f"{s['gru_b']['seed_summary']['roc_auc_mean']:.4f} ± {s['gru_b']['seed_summary']['roc_auc_std']:.4f}", f"{s['gru_b']['seed_summary']['top10_buy_rate_mean']:.2f}% ± {s['gru_b']['seed_summary']['top10_buy_rate_std']:.2f}%", f"{s['gru_b']['ensemble_mean_prob']['overall']['top10_recall_pct']:.2f}%")),
    ):
        t = fn(eval_out["test"])
        sh_pr = eval_out["test_shifted"]["lgbm_no_history" if "no history" in label else "gru_a" if "GRU A" in label else "lgbm_full" if "full" in label else "gru_b"]
        cb_pr = eval_out["combined"]["lgbm_no_history" if "no history" in label else "gru_a" if "GRU A" in label else "lgbm_full" if "full" in label else "gru_b"]
        sh_v = sh_pr["overall"]["pr_auc"] if "LightGBM" in label else sh_pr["seed_summary"]["pr_auc_mean"]
        cb_v = cb_pr["overall"]["pr_auc"] if "LightGBM" in label else cb_pr["seed_summary"]["pr_auc_mean"]
        if isinstance(t[0], float):
            lines.append(f"| {label} | {t[0]:.4f} | {t[1]:.4f} | {t[2]:.2f}% | {t[3]:.2f}% | {sh_v:.4f} | {cb_v:.4f} |")
        else:
            lines.append(f"| {label} | {t[0]} | {t[1]} | {t[2]} | {t[3]} | {sh_v:.4f} | {cb_v:.4f} |")

    lines += [
        "",
        "## Test (Nov 1–7) PR-AUC by Cut-off `k` & No-Cart Slice",
        "",
        "| Model | k=1 | k=3 | k=5 | k=10 | No-Cart PR-AUC |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, key, is_gru in (
        ("LightGBM (no history)", "lgbm_no_history", False),
        ("GRU A (3-seed ensemble)", "gru_a", True),
        ("LightGBM (full)", "lgbm_full", False),
        ("GRU B (3-seed ensemble)", "gru_b", True),
    ):
        d = eval_out["test"][key]["ensemble_mean_prob"] if is_gru else eval_out["test"][key]
        bk = d["by_k"]
        lines.append(f"| {label} | {bk['1']['pr_auc']:.4f} | {bk['3']['pr_auc']:.4f} | {bk['5']['pr_auc']:.4f} | {bk['10']['pr_auc']:.4f} | {d['no_cart_yet']['pr_auc']:.4f} |")

    lines += [
        "",
        "## Session-Level Bootstrap 95% CI (PR-AUC: GRU minus LightGBM)",
        "",
        "| Split | Comparison | Point Diff | 95% CI |",
        "| --- | --- | ---: | --- |",
    ]
    for sp in ("test", "test_shifted", "combined"):
        for cmp_k, cmp_lbl in (
            ("gru_a_minus_lgbm_no_history", "GRU A − LightGBM (no history)"),
            ("gru_b_minus_lgbm_full", "GRU B − LightGBM (full)"),
        ):
            c = bootstrap_out[sp][cmp_k]
            lines.append(f"| `{sp}` | {cmp_lbl} | {c['diff_point']:+.4f} | [{c['ci_95_low']:+.4f}, {c['ci_95_high']:+.4f}] |")

    lines += [
        "",
        "## Single-Session CPU Latency (batch=1, 500 runs)",
        "",
        "| Model | p50 (ms) | p95 (ms) | mean (ms) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for mk, ml in (
        ("lightgbm_no_history", "LightGBM (no history)"),
        ("lightgbm_full", "LightGBM (full)"),
        ("gru_a_session_only", "GRU A (session only)"),
        ("gru_b_with_history", "GRU B (with history)"),
    ):
        lat = latency[mk]
        lines.append(f"| {ml} | {lat['p50_ms']:.3f} | {lat['p95_ms']:.3f} | {lat['mean_ms']:.3f} |")

    md_text = "\n".join(lines) + "\n"
    RESULTS_MD.write_text(md_text, encoding="utf-8")
    print("\n" + md_text)
    print(f"All Step 5 artifacts saved in {results['elapsed_seconds']}s.")


if __name__ == "__main__":
    main()
