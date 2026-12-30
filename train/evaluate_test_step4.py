"""Step 4 (Final): Score frozen models ONCE on test, test_shifted, and combined.

Strict rules followed:
- Loads frozen models from models/logreg_step4.joblib and models/lgbm_step4.joblib.
- Also trains & scores the exact no-history LightGBM ablation (14 session-only
  features, identical hyperparameters & seed=42, early stopping on val only).
- NEVER tunes or modifies any model after seeing test scores.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.calibration import calibration_curve

from features.session_features import FEATURE_COLUMNS
from train.train_step4 import (
    CUTOFFS,
    FEATURES_DIR,
    MODELS_DIR,
    PLOTS_DIR,
    SEED,
    evaluate_model_slices,
    lgbm_pr_auc_eval,
)

USER_HIST_COLS = {
    "prev_sessions",
    "prev_purchases",
    "prev_buy_rate",
    "prev_events_total",
    "prev_carts_total",
    "hours_since_last_session",
}
SESSION_ONLY_COLS = [c for c in FEATURE_COLUMNS if c not in USER_HIST_COLS]

TEST_RESULTS_JSON = Path("train/test_results.json")
TEST_RESULTS_MD = Path("train/test_results.md")

MODEL_LABELS = {
    "baseline_buy_rate": "Baseline: overall buy rate",
    "baseline_has_cart": "Baseline: has added to cart",
    "logistic_regression": "Logistic Regression",
    "lightgbm_no_history": "LightGBM (no user history)",
    "lightgbm": "LightGBM (full, frozen)",
}


def train_no_history_lgbm() -> lgb.LGBMClassifier:
    """Reproduce the exact validation-only no-history LightGBM ablation."""
    train_df = pq.read_table(FEATURES_DIR / "train_features.parquet").to_pandas()
    val_df = pq.read_table(FEATURES_DIR / "val_features.parquet").to_pandas()

    clf = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=1000,
        random_state=SEED,
        n_jobs=-1,
        num_leaves=63,
        learning_rate=0.05,
        min_child_samples=200,
        subsample=0.8,
        colsample_bytree=0.8,
        subsample_freq=1,
        verbose=-1,
    )
    clf.fit(
        train_df[SESSION_ONLY_COLS],
        train_df["label"].to_numpy(dtype=np.int8),
        eval_set=[(val_df[SESSION_ONLY_COLS], val_df["label"].to_numpy(dtype=np.int8))],
        eval_metric=lgbm_pr_auc_eval,
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )
    print(f"Reproduced no-history LightGBM: best_iter={clf.best_iteration_}")
    joblib.dump(
        {"model": clf, "features": SESSION_ONLY_COLS},
        MODELS_DIR / "lgbm_no_history_step4.joblib",
    )
    return clf


def plot_test_calibration(y_true: np.ndarray, preds: dict[str, np.ndarray], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect calibration")
    for name, score in preds.items():
        prob_true, prob_pred = calibration_curve(y_true, score, n_bins=10, strategy="quantile")
        ax.plot(prob_pred, prob_true, marker="o", linewidth=2, label=name)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed purchase rate")
    ax.set_title("Test Calibration Plot (Nov 1–7, 10 Quantile Bins)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper left")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved test calibration plot: {out_path}")


def format_markdown(results: dict) -> str:
    lines = [
        "# Step 4 Final Test Results (Scored Once — Models Frozen)",
        "",
        "No hyperparameters, features, or thresholds were changed after seeing these scores.",
        "",
    ]
    split_titles = {
        "test": "Test: Nov 1–7, 2019 (normal unseen week)",
        "test_shifted": "Shifted Test: Nov 8–10, 2019 (after Nov 8 cart jump)",
        "combined": "Combined: Nov 1–10, 2019",
    }

    for split_key, title in split_titles.items():
        sdata = results["splits"][split_key]
        lines += [
            f"## {title}",
            "",
            "| Model | PR-AUC | ROC-AUC | Top-10% Buy Rate | Top-10% Recall | No-Cart PR-AUC | No-Cart Top-10% Buy Rate |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for mkey, mlabel in MODEL_LABELS.items():
            ov = sdata[mkey]["overall"]
            nc = sdata[mkey]["no_cart_yet"]
            lines.append(
                f"| {mlabel} | {ov['pr_auc']:.4f} | {ov['roc_auc']:.4f} | "
                f"{ov['top10_buy_rate_pct']:.2f}% | {ov['top10_recall_pct']:.2f}% | "
                f"{nc['pr_auc']:.4f} | {nc['top10_buy_rate_pct']:.2f}% |"
            )

        lines += [
            "",
            f"### PR-AUC by Cut-off `k` ({split_key})",
            "",
            "| Model | k=1 | k=3 | k=5 | k=10 |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for mkey, mlabel in MODEL_LABELS.items():
            bk = sdata[mkey]["by_k"]
            lines.append(
                f"| {mlabel} | {bk['1']['pr_auc']:.4f} | {bk['3']['pr_auc']:.4f} | "
                f"{bk['5']['pr_auc']:.4f} | {bk['10']['pr_auc']:.4f} |"
            )
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    t0 = time.time()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load frozen models
    logreg_bundle = joblib.load(MODELS_DIR / "logreg_step4.joblib")
    lgbm_bundle = joblib.load(MODELS_DIR / "lgbm_step4.joblib")
    logreg = logreg_bundle["model"]
    lgbm_full = lgbm_bundle["model"]
    train_pos_rate = float(lgbm_bundle["train_pos_rate"])

    # Reproduce exact no-history ablation model (val-only early stopping)
    lgbm_no_hist = train_no_history_lgbm()

    # Load test splits
    test_df = pq.read_table(FEATURES_DIR / "test_features.parquet").to_pandas()
    shifted_df = pq.read_table(FEATURES_DIR / "test_shifted_features.parquet").to_pandas()
    combined_df = pd.concat([test_df, shifted_df], ignore_index=True)

    splits_map = {
        "test": test_df,
        "test_shifted": shifted_df,
        "combined": combined_df,
    }

    all_results: dict = {
        "train_pos_rate_pct": round(100.0 * train_pos_rate, 2),
        "no_history_best_iteration": int(lgbm_no_hist.best_iteration_),
        "splits": {},
        "elapsed_seconds": 0.0,
    }

    for split_key, df in splits_map.items():
        print(f"\nScoring {split_key} ({len(df):,} rows, pos={df['label'].mean()*100:.2f}%)...")
        s_buy_rate = np.full(len(df), train_pos_rate, dtype=np.float64)
        s_has_cart = (df["carts_so_far"].to_numpy() > 0).astype(np.float64)
        s_logreg = logreg.predict_proba(df[FEATURE_COLUMNS])[:, 1]
        s_no_hist = lgbm_no_hist.predict_proba(df[SESSION_ONLY_COLS])[:, 1]
        s_lgbm = lgbm_full.predict_proba(df[FEATURE_COLUMNS])[:, 1]

        all_results["splits"][split_key] = {
            "baseline_buy_rate": evaluate_model_slices(df, s_buy_rate),
            "baseline_has_cart": evaluate_model_slices(df, s_has_cart),
            "logistic_regression": evaluate_model_slices(df, s_logreg),
            "lightgbm_no_history": evaluate_model_slices(df, s_no_hist),
            "lightgbm": evaluate_model_slices(df, s_lgbm),
        }

        if split_key == "test":
            plot_test_calibration(
                df["label"].to_numpy(dtype=np.int8),
                {
                    "Logistic Regression": s_logreg,
                    "LightGBM (no history)": s_no_hist,
                    "LightGBM (full)": s_lgbm,
                },
                PLOTS_DIR / "test_calibration.png",
            )

    all_results["elapsed_seconds"] = round(time.time() - t0, 1)
    TEST_RESULTS_JSON.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    md = format_markdown(all_results)
    TEST_RESULTS_MD.write_text(md, encoding="utf-8")

    print("\n" + md)
    print(f"Saved {TEST_RESULTS_JSON} and {TEST_RESULTS_MD} in {all_results['elapsed_seconds']}s.")


if __name__ == "__main__":
    main()
