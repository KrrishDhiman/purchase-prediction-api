# Step 4 Final Test Results (Scored Once — Models Frozen)

No hyperparameters, features, or thresholds were changed after seeing these scores.

## Test: Nov 1–7, 2019 (normal unseen week)

| Model | PR-AUC | ROC-AUC | Top-10% Buy Rate | Top-10% Recall | No-Cart PR-AUC | No-Cart Top-10% Buy Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline: overall buy rate | 0.0559 | 0.5000 | 5.68% | 10.16% | 0.0515 | 5.66% |
| Baseline: has added to cart | 0.0858 | 0.5417 | 10.05% | 17.96% | 0.0515 | 5.66% |
| Logistic Regression | 0.2783 | 0.7608 | 25.36% | 45.34% | 0.2353 | 21.61% |
| LightGBM (no user history) | 0.1464 | 0.6475 | 13.18% | 23.56% | 0.0782 | 9.13% |
| LightGBM (full, frozen) | 0.3065 | 0.7891 | 26.14% | 46.73% | 0.2603 | 22.54% |

### PR-AUC by Cut-off `k` (test)

| Model | k=1 | k=3 | k=5 | k=10 |
| --- | ---: | ---: | ---: | ---: |
| Baseline: overall buy rate | 0.0568 | 0.0576 | 0.0534 | 0.0479 |
| Baseline: has added to cart | 0.0575 | 0.1357 | 0.1149 | 0.0782 |
| Logistic Regression | 0.2841 | 0.3011 | 0.2544 | 0.1831 |
| LightGBM (no user history) | 0.0774 | 0.2311 | 0.2100 | 0.1614 |
| LightGBM (full, frozen) | 0.3078 | 0.3346 | 0.2845 | 0.2049 |

## Shifted Test: Nov 8–10, 2019 (after Nov 8 cart jump)

| Model | PR-AUC | ROC-AUC | Top-10% Buy Rate | Top-10% Recall | No-Cart PR-AUC | No-Cart Top-10% Buy Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline: overall buy rate | 0.0557 | 0.5000 | 4.70% | 8.44% | 0.0430 | 4.61% |
| Baseline: has added to cart | 0.1220 | 0.6147 | 17.04% | 30.62% | 0.0430 | 4.61% |
| Logistic Regression | 0.3199 | 0.7910 | 28.72% | 51.59% | 0.2238 | 18.84% |
| LightGBM (no user history) | 0.2037 | 0.6848 | 18.21% | 32.72% | 0.0573 | 6.33% |
| LightGBM (full, frozen) | 0.3577 | 0.8197 | 29.77% | 53.49% | 0.2575 | 20.26% |

### PR-AUC by Cut-off `k` (test_shifted)

| Model | k=1 | k=3 | k=5 | k=10 |
| --- | ---: | ---: | ---: | ---: |
| Baseline: overall buy rate | 0.0480 | 0.0671 | 0.0643 | 0.0597 |
| Baseline: has added to cart | 0.0525 | 0.2006 | 0.1798 | 0.1446 |
| Logistic Regression | 0.2810 | 0.3867 | 0.3443 | 0.2708 |
| LightGBM (no user history) | 0.0660 | 0.3215 | 0.3031 | 0.2500 |
| LightGBM (full, frozen) | 0.3143 | 0.4246 | 0.3812 | 0.3000 |

## Combined: Nov 1–10, 2019

| Model | PR-AUC | ROC-AUC | Top-10% Buy Rate | Top-10% Recall | No-Cart PR-AUC | No-Cart Top-10% Buy Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline: overall buy rate | 0.0558 | 0.5000 | 5.68% | 10.18% | 0.0487 | 5.67% |
| Baseline: has added to cart | 0.0973 | 0.5661 | 12.62% | 22.60% | 0.0487 | 5.67% |
| Logistic Regression | 0.2924 | 0.7710 | 26.54% | 47.52% | 0.2319 | 20.75% |
| LightGBM (no user history) | 0.1666 | 0.6598 | 14.80% | 26.51% | 0.0718 | 8.29% |
| LightGBM (full, frozen) | 0.3238 | 0.7994 | 27.45% | 49.16% | 0.2593 | 21.82% |

### PR-AUC by Cut-off `k` (combined)

| Model | k=1 | k=3 | k=5 | k=10 |
| --- | ---: | ---: | ---: | ---: |
| Baseline: overall buy rate | 0.0538 | 0.0607 | 0.0570 | 0.0518 |
| Baseline: has added to cart | 0.0556 | 0.1581 | 0.1386 | 0.1043 |
| Logistic Regression | 0.2831 | 0.3326 | 0.2887 | 0.2186 |
| LightGBM (no user history) | 0.0740 | 0.2660 | 0.2460 | 0.1969 |
| LightGBM (full, frozen) | 0.3096 | 0.3679 | 0.3216 | 0.2430 |
