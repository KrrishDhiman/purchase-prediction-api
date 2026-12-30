# Step 5 Final Results: PyTorch GRU vs LightGBM

- **Device:** CPU (10 threads), `BCEWithLogitsLoss`, no class weights
- **Chosen on Validation Only:** **`GRU B`** (val PR-AUC: LightGBM full `0.3465` vs GRU B 3-seed mean `0.3512`)

## Main Comparison Table (Test: Nov 1–7 | Shifted: Nov 8–10 | Combined: Nov 1–10)

| Model | Test PR-AUC | Test ROC-AUC | Test Top-10% Buy | Test Top-10% Rec | Shifted PR-AUC | Combined PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LightGBM (no history) | 0.1464 | 0.6475 | 13.18% | 23.56% | 0.2037 | 0.1666 |
| GRU A (session only, 3-seed mean ± std) | 0.1535 ± 0.0015 | 0.6791 ± 0.0013 | 13.98% ± 0.22% | 25.20% | 0.2160 | 0.1755 |
| LightGBM (full) | 0.3065 | 0.7891 | 26.14% | 46.73% | 0.3577 | 0.3238 |
| GRU B (with history, 3-seed mean ± std) | 0.3144 ± 0.0018 | 0.7981 ± 0.0011 | 26.31% ± 0.06% | 47.17% | 0.3662 | 0.3319 |

## Test (Nov 1–7) PR-AUC by Cut-off `k` & No-Cart Slice

| Model | k=1 | k=3 | k=5 | k=10 | No-Cart PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| LightGBM (no history) | 0.0774 | 0.2311 | 0.2100 | 0.1614 | 0.0782 |
| GRU A (3-seed ensemble) | 0.0922 | 0.2345 | 0.2099 | 0.1565 | 0.0859 |
| LightGBM (full) | 0.3078 | 0.3346 | 0.2845 | 0.2049 | 0.2603 |
| GRU B (3-seed ensemble) | 0.3265 | 0.3365 | 0.2816 | 0.1986 | 0.2717 |

## Session-Level Bootstrap 95% CI (PR-AUC: GRU minus LightGBM)

| Split | Comparison | Point Diff | 95% CI |
| --- | --- | ---: | --- |
| `test` | GRU A − LightGBM (no history) | +0.0090 | [+0.0071, +0.0107] |
| `test` | GRU B − LightGBM (full) | +0.0097 | [+0.0073, +0.0126] |
| `test_shifted` | GRU A − LightGBM (no history) | +0.0152 | [+0.0114, +0.0191] |
| `test_shifted` | GRU B − LightGBM (full) | +0.0111 | [+0.0068, +0.0145] |
| `combined` | GRU A − LightGBM (no history) | +0.0111 | [+0.0093, +0.0128] |
| `combined` | GRU B − LightGBM (full) | +0.0102 | [+0.0084, +0.0123] |

## Single-Session CPU Latency (batch=1, 500 runs)

| Model | p50 (ms) | p95 (ms) | mean (ms) |
| --- | ---: | ---: | ---: |
| LightGBM (no history) | 1.062 | 1.162 | 1.069 |
| LightGBM (full) | 1.072 | 1.144 | 1.071 |
| GRU A (session only) | 0.220 | 0.270 | 0.220 |
| GRU B (with history) | 0.173 | 0.255 | 0.189 |
