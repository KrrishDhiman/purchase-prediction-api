"""Step 4: Train baselines, Logistic Regression, and LightGBM on train; evaluate on val ONLY.

Strict rules followed:
- Never reads test or test_shifted files.
- Fixed random seed (42), NO class weights.
- Small tuning grid (3 configs) + early stopping on validation PR-AUC only.
- Saves frozen models to models/ so test evaluation later uses the exact same artifacts.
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
import shap
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features.session_features import FEATURE_COLUMNS

SEED = 42
FEATURES_DIR = Path("data/features")
MODELS_DIR = Path("models")
PLOTS_DIR = Path("train/plots")
RESULTS_JSON = Path("train/val_results.json")
RESULTS_MD = Path("train/val_results.md")
CUTOFFS = (1, 3, 5, 10)


def top_k_metrics(y_true: np.ndarray, y_score: np.ndarray, frac: float = 0.10) -> tuple[float, float]:
    """Return (buy_rate_in_top_frac, recall_in_top_frac). Deterministic tie handling."""
    n = len(y_true)
    if n == 0:
        return 0.0, 0.0
    k = max(1, int(np.ceil(n * frac)))
    # Stable descending sort so ties (e.g., constant baseline) are deterministic
    order = np.argsort(-y_score, kind="mergesort")
    top_idx = order[:k]
    top_pos = float(y_true[top_idx].sum())
    total_pos = float(y_true.sum())
    buy_rate = top_pos / k
    recall = (top_pos / total_pos) if total_pos > 0 else 0.0
    return buy_rate, recall


def evaluate_predictions(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    has_both = len(np.unique(y_true)) == 2
    pr_auc = float(average_precision_score(y_true, y_score)) if has_both else 0.0
    roc_auc = float(roc_auc_score(y_true, y_score)) if has_both else 0.5
    top10_br, top10_rec = top_k_metrics(y_true, y_score, frac=0.10)
    return {
        "n": int(len(y_true)),
        "pos_rate_pct": round(100.0 * float(y_true.mean()), 2) if len(y_true) else 0.0,
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "top10_buy_rate_pct": round(100.0 * top10_br, 2),
        "top10_recall_pct": round(100.0 * top10_rec, 2),
    }


def evaluate_model_slices(df_val: pd.DataFrame, scores: np.ndarray) -> dict:
    y = df_val["label"].to_numpy(dtype=np.int8)
    no_cart_mask = (df_val["carts_so_far"].to_numpy() == 0)

    by_k = {}
    for k in CUTOFFS:
        m = df_val["cutoff_k"].to_numpy() == k
        by_k[str(k)] = evaluate_predictions(y[m], scores[m])

    return {
        "overall": evaluate_predictions(y, scores),
        "no_cart_yet": evaluate_predictions(y[no_cart_mask], scores[no_cart_mask]),
        "by_k": by_k,
    }


def lgbm_pr_auc_eval(y_true: np.ndarray, y_pred: np.ndarray):
    ap = average_precision_score(y_true, y_pred)
    return "pr_auc", float(ap), True


def plot_calibration(y_val: np.ndarray, preds: dict[str, np.ndarray], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect calibration")
    for name, score in preds.items():
        prob_true, prob_pred = calibration_curve(y_val, score, n_bins=10, strategy="quantile")
        ax.plot(prob_pred, prob_true, marker="o", linewidth=2, label=name)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed purchase rate")
    ax.set_title("Validation Calibration Plot (10 Quantile Bins)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper left")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved calibration plot: {out_path}")


def plot_shap_summary(
    model: lgb.LGBMClassifier,
    X_val: pd.DataFrame,
    out_path: Path,
    sample_n: int = 20_000,
) -> list[dict[str, float]]:
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(X_val), size=min(sample_n, len(X_val)), replace=False)
    X_sample = X_val.iloc[idx]

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    mean_abs = np.abs(shap_values).mean(axis=0)
    ranking = sorted(
        [{"feature": col, "mean_abs_shap": round(float(val), 4)} for col, val in zip(FEATURE_COLUMNS, mean_abs)],
        key=lambda d: -d["mean_abs_shap"],
    )

    plt.figure(figsize=(9, 6))
    shap.summary_plot(shap_values, X_sample, show=False, max_display=20)
    plt.title("LightGBM Validation SHAP Summary (20k Sample)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved SHAP plot: {out_path}")
    return ranking


def format_markdown_table(results: dict) -> str:
    lines = [
        "# Step 4 Validation Results (Oct 25–31, 2019 — Test Untouched)",
        "",
        "## Overall & No-Cart Comparison",
        "",
        "| Model | Val PR-AUC | Val ROC-AUC | Top-10% Buy Rate | Top-10% Recall | No-Cart PR-AUC | No-Cart Top-10% Buy Rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    labels = {
        "baseline_buy_rate": "Baseline: overall buy rate",
        "baseline_has_cart": "Baseline: has added to cart",
        "logistic_regression": "Logistic Regression",
        "lightgbm": "LightGBM (tuned on val)",
    }
    for key, label in labels.items():
        ov = results["models"][key]["overall"]
        nc = results["models"][key]["no_cart_yet"]
        lines.append(
            f"| {label} | {ov['pr_auc']:.4f} | {ov['roc_auc']:.4f} | "
            f"{ov['top10_buy_rate_pct']:.2f}% | {ov['top10_recall_pct']:.2f}% | "
            f"{nc['pr_auc']:.4f} | {nc['top10_buy_rate_pct']:.2f}% |"
        )

    lines += [
        "",
        "## Validation PR-AUC by Cut-off `k`",
        "",
        "| Model | k=1 | k=3 | k=5 | k=10 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key, label in labels.items():
        bk = results["models"][key]["by_k"]
        lines.append(
            f"| {label} | {bk['1']['pr_auc']:.4f} | {bk['3']['pr_auc']:.4f} | "
            f"{bk['5']['pr_auc']:.4f} | {bk['10']['pr_auc']:.4f} |"
        )

    lines += [
        "",
        "## LightGBM Tuning (Validation Only)",
        "",
        "| Config | Best Iter | Val PR-AUC |",
        "| --- | ---: | ---: |",
    ]
    for t in results["lgbm_tuning"]:
        lines.append(f"| `{json.dumps(t['params'])}` | {t['best_iteration']} | {t['val_pr_auc']:.4f} |")

    lines += [
        "",
        "## Top 10 Features by Mean |SHAP| (LightGBM, 20k val sample)",
        "",
        "| Rank | Feature | Mean |SHAP| |",
        "| ---: | --- | ---: |",
    ]
    for rank, item in enumerate(results["shap_ranking"][:10], start=1):
        lines.append(f"| {rank} | `{item['feature']}` | {item['mean_abs_shap']:.4f} |")

    return "\n".join(lines) + "\n"


def main() -> None:
    t0 = time.time()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading train and val feature tables ONLY (test untouched)...")
    train_df = pq.read_table(FEATURES_DIR / "train_features.parquet").to_pandas()
    val_df = pq.read_table(FEATURES_DIR / "val_features.parquet").to_pandas()

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["label"].to_numpy(dtype=np.int8)
    X_val = val_df[FEATURE_COLUMNS]
    y_val = val_df["label"].to_numpy(dtype=np.int8)

    train_pos_rate = float(y_train.mean())
    print(f"Train: {len(train_df):,} rows (pos={train_pos_rate*100:.2f}%) | Val: {len(val_df):,} rows (pos={y_val.mean()*100:.2f}%)")

    # 1) Baseline: overall buy rate
    s_buy_rate = np.full(len(val_df), train_pos_rate, dtype=np.float64)

    # 2) Baseline: has added to cart
    s_has_cart = (val_df["carts_so_far"].to_numpy() > 0).astype(np.float64)

    # 3) Logistic Regression (no class weights, fixed seed)
    print("\nTraining Logistic Regression...")
    logreg = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(random_state=SEED, max_iter=300, C=1.0)),
        ]
    )
    logreg.fit(X_train, y_train)
    s_logreg = logreg.predict_proba(X_val)[:, 1]
    joblib.dump({"model": logreg, "features": FEATURE_COLUMNS, "train_pos_rate": train_pos_rate}, MODELS_DIR / "logreg_step4.joblib")

    # 4) LightGBM: small tuning grid (3 configs) with early stopping on validation PR-AUC
    configs = [
        {"num_leaves": 31, "learning_rate": 0.05, "min_child_samples": 100, "subsample": 0.8, "colsample_bytree": 0.8},
        {"num_leaves": 63, "learning_rate": 0.05, "min_child_samples": 200, "subsample": 0.8, "colsample_bytree": 0.8},
        {"num_leaves": 15, "learning_rate": 0.05, "min_child_samples": 100, "subsample": 0.8, "colsample_bytree": 0.8},
    ]

    best_model = None
    best_ap = -1.0
    best_scores = None
    tuning_log = []

    print("\nTuning LightGBM on validation PR-AUC (early stopping = 50 rounds)...")
    for idx, params in enumerate(configs, start=1):
        clf = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=1000,
            random_state=SEED,
            n_jobs=-1,
            subsample_freq=1,
            verbose=-1,
            **params,
        )
        clf.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            eval_metric=lgbm_pr_auc_eval,
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )
        scores = clf.predict_proba(X_val)[:, 1]
        ap = float(average_precision_score(y_val, scores))
        print(f"  Config {idx}: {params} -> best_iter={clf.best_iteration_}, val PR-AUC={ap:.4f}")
        tuning_log.append({"params": params, "best_iteration": int(clf.best_iteration_), "val_pr_auc": round(ap, 4)})
        if ap > best_ap:
            best_ap = ap
            best_model = clf
            best_scores = scores

    joblib.dump({"model": best_model, "features": FEATURE_COLUMNS, "train_pos_rate": train_pos_rate}, MODELS_DIR / "lgbm_step4.joblib")

    # Plots
    plot_calibration(
        y_val,
        {"Logistic Regression": s_logreg, "LightGBM": best_scores},
        PLOTS_DIR / "val_calibration.png",
    )
    shap_ranking = plot_shap_summary(best_model, X_val, PLOTS_DIR / "val_shap_summary.png")

    results = {
        "train_pos_rate_pct": round(100.0 * train_pos_rate, 2),
        "val_pos_rate_pct": round(100.0 * float(y_val.mean()), 2),
        "models": {
            "baseline_buy_rate": evaluate_model_slices(val_df, s_buy_rate),
            "baseline_has_cart": evaluate_model_slices(val_df, s_has_cart),
            "logistic_regression": evaluate_model_slices(val_df, s_logreg),
            "lightgbm": evaluate_model_slices(val_df, best_scores),
        },
        "lgbm_tuning": tuning_log,
        "shap_ranking": shap_ranking,
        "elapsed_seconds": round(time.time() - t0, 1),
    }

    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    RESULTS_MD.write_text(format_markdown_table(results), encoding="utf-8")

    print("\n" + RESULTS_MD.read_text(encoding="utf-8"))
    print(f"Frozen models saved in {MODELS_DIR}/ | Elapsed: {results['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
