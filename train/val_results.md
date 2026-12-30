# Step 4 Validation Results (Oct 25–31, 2019 — Test Untouched)

## Overall & No-Cart Comparison

| Model | Val PR-AUC | Val ROC-AUC | Top-10% Buy Rate | Top-10% Recall | No-Cart PR-AUC | No-Cart Top-10% Buy Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline: overall buy rate | 0.0679 | 0.5000 | 6.51% | 9.60% | 0.0608 | 6.46% |
| Baseline: has added to cart | 0.1057 | 0.5545 | 13.46% | 19.83% | 0.0608 | 6.46% |
| Logistic Regression | 0.3172 | 0.7629 | 30.76% | 45.32% | 0.2641 | 25.37% |
| LightGBM (tuned on val) | 0.3465 | 0.7879 | 31.44% | 46.33% | 0.2918 | 26.17% |

## Validation PR-AUC by Cut-off `k`

| Model | k=1 | k=3 | k=5 | k=10 |
| --- | ---: | ---: | ---: | ---: |
| Baseline: overall buy rate | 0.0668 | 0.0717 | 0.0670 | 0.0637 |
| Baseline: has added to cart | 0.0680 | 0.1654 | 0.1430 | 0.1104 |
| Logistic Regression | 0.3146 | 0.3481 | 0.3004 | 0.2485 |
| LightGBM (tuned on val) | 0.3468 | 0.3745 | 0.3223 | 0.2622 |

## LightGBM Tuning (Validation Only)

| Config | Best Iter | Val PR-AUC |
| --- | ---: | ---: |
| `{"num_leaves": 31, "learning_rate": 0.05, "min_child_samples": 100, "subsample": 0.8, "colsample_bytree": 0.8}` | 242 | 0.3461 |
| `{"num_leaves": 63, "learning_rate": 0.05, "min_child_samples": 200, "subsample": 0.8, "colsample_bytree": 0.8}` | 184 | 0.3465 |
| `{"num_leaves": 15, "learning_rate": 0.05, "min_child_samples": 100, "subsample": 0.8, "colsample_bytree": 0.8}` | 607 | 0.3463 |

## Top 10 Features by Mean |SHAP| (LightGBM, 20k val sample)

| Rank | Feature | Mean |SHAP| |
| ---: | --- | ---: |
| 1 | `prev_buy_rate` | 0.2801 |
| 2 | `prev_sessions` | 0.1945 |
| 3 | `hour_utc` | 0.1904 |
| 4 | `hours_since_last_session` | 0.1468 |
| 5 | `max_price` | 0.1423 |
| 6 | `prev_carts_total` | 0.1243 |
| 7 | `min_price` | 0.0922 |
| 8 | `prev_purchases` | 0.0877 |
| 9 | `distinct_categories` | 0.0819 |
| 10 | `carts_so_far` | 0.0610 |
