# Serving Model Choice & Known Limits (Step 6)

Chosen strictly on **validation (`2019-10-25` to `2019-10-31`, `363,510` rows)** — no test scores were used to choose between single seed and ensemble, and no frozen weights were changed.

## Why 3-Seed Ensemble (`gru_b_seed{42,43,44}.pt`)

| Candidate | Val PR-AUC | Val ROC-AUC | Val Top-10% Buy Rate | Val Top-10% Recall | Checkpoint Size |
| --- | ---: | ---: | ---: | ---: | ---: |
| GRU B (`seed=42`) | `0.3515` | `0.7944` | `31.62%` | `46.59%` | ~51 KB |
| GRU B (`seed=43`) | `0.3505` | `0.7943` | `31.64%` | `46.63%` | ~51 KB |
| GRU B (`seed=44`) | `0.3517` | `0.7940` | `31.69%` | `46.69%` | ~51 KB |
| **GRU B (3-seed ensemble, SERVED)** | **`0.3532`** | **`0.7958`** | **`31.72%`** | **`46.75%`** | **~153 KB total** |

The 3-seed mean-probability ensemble strictly beats every individual seed on all four validation metrics while adding only ~102 KB of weights and sub-millisecond CPU overhead.

## Unseen Intermediate Lengths (`k = 2, 4, 6–9` on Validation)

The frozen GRU B model was trained only on `k ∈ {1, 3, 5, 10}`. Because `k` is passed directly as a continuous context feature, we measured intermediate lengths on validation (`serve/val_model_selection.json`):

| Length `k` | Trained? | Val Rows | Pos Rate | PR-AUC | ROC-AUC | Top-10% Buy Rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `1` | Yes | `199,681` | `6.68%` | `0.3570` | `0.7981` | `31.51%` |
| `2` | No | `124,799` | `8.01%` | `0.4427` | `0.7958` | `40.96%` |
| `3` | Yes | `89,077` | `7.17%` | `0.3783` | `0.8015` | `34.56%` |
| `4` | No | `67,462` | `6.94%` | `0.3304` | `0.7597` | `30.84%` |
| `5` | Yes | `53,243` | `6.70%` | `0.3244` | `0.7852` | `29.93%` |
| `6` | No | `43,039` | `6.58%` | `0.2767` | `0.7446` | `27.11%` |
| `7` | No | `35,614` | `6.51%` | `0.2593` | `0.7351` | `25.86%` |
| `8` | No | `29,782` | `6.44%` | `0.2499` | `0.7332` | `25.48%` |
| `9` | No | `25,215` | `6.37%` | `0.2313` | `0.7244` | `23.99%` |
| `10` | Yes | `21,509` | `6.37%` | `0.2703` | `0.7739` | `25.76%` |

**Known limit:** At `k = 4, 6, 7, 8, 9` (never seen in training), ROC-AUC dips by **~0.03–0.05** compared to adjacent trained lengths (`k = 3, 5, 10`). For production, future retraining should include all `k = 1..10`. Meanwhile, `/score` scores any `1 <= k <= 10` directly, truncates `> 10` events to the first 10, and truncates strictly before any `purchase` event (returning HTTP `422` if the very first event is a `purchase`).

## Stateless User History Contract
Training used prior-ended-session features (`prev_sessions`, `prev_purchases`, `prev_buy_rate`, `prev_events_total`, `prev_carts_total`, `hours_since_last_session`). `/score` stays **stateless** by accepting an optional `user_history` object from the caller. Omitting it (or sending `prev_sessions = 0`) treats the shopper as a **new user** exactly as in training. If `last_session_end_time >= session_start_time`, the history is ignored with a warning to prevent leakage.
