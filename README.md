# Real-Time Purchase Prediction

Given the clicks so far in a shopping session, estimate the chance that the session ends in a purchase.

Built on about 110 million events from the Kaggle dataset [eCommerce behavior data from multi category store](https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store) (October and November 2019).

## Highlights

- **PyTorch GRU: 0.316 PR-AUC** on unseen dates, against 0.086 for an "added to cart" rule
- The top 10% of scores captured **47.17%** of positive examples
- Served on Kubernetes (k3s) on AWS EC2 in a test deployment: **109 requests/s, 90 ms p95, 0 errors** (8 concurrent clients)

## How it works

```mermaid
flowchart LR
    A[Raw CSVs] --> B[Cleaned Parquet]
    B --> C[S3 and Athena: SQL analysis]
    B --> D[Time-based splits]
    D --> E[LightGBM and GRU]
    E --> F[FastAPI in Docker]
    F --> G[Kubernetes]
```

## Data

| Stage | Rows |
| --- | ---: |
| Raw events | 109,950,743 |
| Dropped: no session ID | 12 |
| Dropped: exact duplicates | 130,739 |
| Clean events | 109,819,992 |

Modelling uses a fixed 10% sample of users, keeping each sampled user's full history.

Findings from the full data:

- 6.09% of 23 million sessions end in a purchase.
- 33% of buying sessions have no logged cart event.
- 36% of sessions have a single event, and 0.05% of those end in a purchase.
- Logging is irregular on some days: cart events jump on 8 November, and 15 November has no purchases.

## Method

- **Examples:** each session is scored after its first 1, 3, 5 and 10 events, using only events before the first purchase.
- **Splits by session start date:** train 1-24 October (1.32M examples), validation 25-31 October, test 1-7 November.
- **Test window:** it was planned as 1-10 November. It was shortened before any model was trained, because of the cart jump on 8 November. 8-10 November is reported separately.
- **Features:** current-session behaviour, plus history from the user's earlier, finished sessions.
- **Leakage tests:** changing later events must not change a model's input.

## Results

Test set, 1-7 November (465,207 examples, 5.59% positive). Recall is the share of positive examples found in the top 10%.

| Model | PR-AUC | Buy rate, top 10% | Recall, top 10% |
| --- | ---: | ---: | ---: |
| Overall buy rate | 0.056 | 5.7% | 10% |
| "Has added to cart" rule | 0.086 | 10.1% | 18% |
| Logistic regression | 0.278 | 25.4% | 45% |
| LightGBM | 0.307 | 26.1% | 47% |
| **GRU, 3-seed ensemble (served)** | **0.316** | **26.4%** | **47.17%** |

**User history matters most.** Without it, LightGBM scores 0.146 and the GRU 0.154 (mean of 3 seeds).

The GRU's lead over LightGBM is small. A session-level bootstrap put it above zero.

On 8-10 November and on 1-10 November combined, the GRU also scored above LightGBM.

## Serving and testing

- `POST /score`, `GET /health/live`, `GET /health/ready`
- The service is stateless. The caller sends the session events and, for returning users, a summary of earlier sessions.
- 25 automated tests passed.
- 10,000 predictions from the AWS service matched offline values (largest difference 8e-8).

### AWS test deployment

One `c7i-flex.large` instance with 2 replicas. **It has been shut down; there is no live endpoint.**

| Concurrent clients | Requests/s | Client p95 | Server p95 | Errors |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 27.6 | 84 ms | 2.6 ms | 0 |
| 8 | 109.3 | 90 ms | 3.3 ms | 0 |

Each row is the mean of three 60-second runs after warm-up.

Deleting a pod, a rolling update and a rollback under light load gave 0 failures in 4,433 requests. Autoscaling from 2 to 5 pods was observed on a local `kind` cluster.

## Running it

See [serve/RUN_GUIDE.md](serve/RUN_GUIDE.md) for setup and commands. Data and model files are not included in the repository; download the dataset from Kaggle. Tests run with `pytest`.

## Known limits

- Historical 2019 data, not live traffic.
- User history can only go back to 1 October 2019.
- The models were trained at 1, 3, 5 and 10 events. At 4 and 6-9 events, validation ROC-AUC is lower.
- It predicts who is likely to buy, not who an offer would persuade. That needs an A/B test.
- Single-machine deployment. Maximum throughput was not measured.
- Drift monitoring and a dashboard are not built yet.

**Stack:** Python, PyTorch, LightGBM, SQL, AWS (S3, Athena, EC2), FastAPI, Docker, Kubernetes
