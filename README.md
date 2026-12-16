# Two-Stage Product Recommender (H&M Fashion)

A two-stage product recommendation system trained and evaluated on **31.8 million** real purchases from the [H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data) dataset (`1,371,980` customers, `105,542` products), with leakage-free PySpark pipelines, a PyTorch two-tower retriever indexed in FAISS, an XGBoost ranker, MLflow experiment tracking & model registry, FastAPI online serving, Docker packaging, and GitHub Actions CI.

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline Jobs (Time-Split, Leakage-Free)"]
        A["Raw H&M CSVs\n31.8M tx · 1.37M users · 105K items"] --> B["PySpark ETL\npipelines/prepare.py"]
        B --> C["Retrieval Examples\npipelines/examples.py"]
        B --> D["Point-in-Time Snapshots\npipelines/features.py"]
        C --> E["PyTorch Two-Tower\nIn-batch negatives + logQ\nretrieval/train.py"]
        E --> F["FAISS IndexFlatIP\n+ UserTower weights\nretrieval/export.py"]
        F --> G["Candidate Blending\n100 TT + 4w Repeat + 30 Pop\nranking/candidates.py"]
        D --> G
        G --> H["Spark 23-Feature Join\nranking/features.py"]
        H --> I["XGBRanker (rank:ndcg)\n+ Ablation\nranking/train.py"]
    end

    subgraph Registry["MLflow Tracking & Registry"]
        E -.-> R["12 tracked runs\ntwo-tower-retriever v2\nxgboost-ranker v1"]
        I -.-> R
    end

    subgraph Online["Online Serving Path (FastAPI · CPU)"]
        Q["GET /recommend/{customer_id}?k=10"] --> S1["1. Lookup history & age\n(CSR feature store, 602 MB)"]
        S1 -->|Unknown / cold-start| P["Top-k Recent Popularity"]
        S1 -->|Warm customer| S2["2. UserTower → 128-d vector"]
        S2 --> S3["3. FAISS IndexFlatIP top-100"]
        S3 --> S4["4. Blend + dedup (~123 cands)"]
        S4 --> S5["5. Shared 23-feature builder\n(common/features.py)"]
        S5 --> S6["6. XGBoost score & top-k"]
    end

    F --> Online
    I --> Online
    D --> Online
```

Both offline ranking and online serving call the exact same candidate blending (`ranking.candidates.blend_candidates`) and feature-matrix builder (`common.features.build_feature_matrix`), enforced by an automated offline-vs-online parity test (`rtol=1e-5`, NaNs equal).

## Time-Based Splits (Zero Leakage)

Every feature, history, popularity table, and affinity count for a target week `W` uses only transactions strictly before the first day of `W` (`t_dat < week_start`), enforced by canary leakage tests.

| Window | Dates | Role |
| --- | --- | --- |
| Retrieval training | `2019-08-12` to `2020-08-11` | Two-tower retrieval (`12,295,006` examples) & Spark MLlib ALS |
| Ranker training (4 weeks) | `2020-08-12` to `2020-09-08` | Ranker labels (`9,620,350` rows across `75,963` positive queries) |
| Validation | `2020-09-09` to `2020-09-15` | Early stopping, hyperparameter sweeps, model selection (`72,019` buyers) |
| Held-out Test | `2020-09-16` to `2020-09-22` | Final frozen evaluation, run **once** (`68,984` buyers, `5,572` cold-start) |
| Serving snapshot | As of `2020-09-23` | Production feature store (`1,362,281` warm customers, `105,542` items) |

All metrics average over **every** customer who bought during the target week, including cold-start buyers with zero prior history (who receive the 7-day recent-popularity list).

## Measured Results

### 1. Offline Quality (Validation & Held-Out Final Test Week)

| Method | Val Recall@100 (`72,019` users) | Val NDCG@10 | Test Recall@100 (`68,984` users) | Test NDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| Recent popularity (7d) | 0.0989 | 0.0120 | 0.1181 | 0.0145 |
| Spark MLlib ALS (`rank=64`, implicit) | 0.0570 | 0.0115 | 0.0550 | 0.0106 |
| Two-tower retrieval (`dim=128`, exact FAISS) | 0.0521 | 0.0095 | 0.0481 | 0.0087 |
| Repeat purchases + popularity | 0.1250 | 0.0346 | 0.1435 | 0.0368 |
| Blended candidates (~123 avg/customer) | 0.1101 | — | 0.1139 | — |
| XGBoost ranker (ablation, no two-tower features) | 0.1124 | 0.0428 | 0.1178 | 0.0439 |
| **Two-stage (blended + XGBoost ranker)** | **0.1124** | **0.0433** | **0.1178** | **0.0437** |

**Key findings:**
- **Ranking lift on held-out test week:** The two-stage ranker reaches **NDCG@10 = `0.0437`**, outperforming recent popularity by **+201.5%** (`0.0145`), Spark MLlib ALS by **+312.4%** (`0.0106`), and repeat + popularity by **+18.8%** (`0.0368`).
- **Two-tower ablation & fast-fashion drift:** Two-tower retrieval is the #1 candidate source on `val` (`0.0449` recall vs `0.0433` popular-30 and `0.0317` repeat), expanding blended recall to `0.1101` (`val`) and `0.1139` (`test`). Adding the 3 two-tower features (`tt_score`, `tt_rank`, `src_two_tower`) lifted `val` NDCG@10 by `+1.09%` (`0.0428 → 0.0433`). By the `test` week—5 weeks after retrieval training ended—two-tower standalone recall decayed across weeks (`0.0829` in `ranker_w1` → `0.0449` in `val` → `0.0393` in `test`) due to H&M's seasonal catalog turnover, making the feature-only ablation flat on `test` (`0.0437` vs `0.0439`, `-0.35%`) while confirming that two-tower's primary value is candidate recall expansion and motivating periodic retrieval retraining in production.
- **Top ranker features (`total_gain`):** `ci_same_product_code_cnt` (buying another colour/variant of the same garment), `item_cnt_7d`, `ci_days_since_last`, `cust_days_since_last`, `ci_buy_cnt`, and `item_trend_7d_28d`.

### 2. Two-Tower Retrieval Tuning & LogQ Ablation (MLflow `retrieval` Experiment)

Trained on `12,295,006` examples on Apple M4 MPS (`batch_size=4096`, `AdamW`, `lr=1e-3`):

| Run | `dim` | `temp` | `hist_len` | `logQ` | Epochs | Best Val Recall@100 | Best Val NDCG@10 |
| --- | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| `full-dim128-t005` *(registered v2)* | 128 | 0.05 | 20 | Yes | 4 | **0.0521** | **0.0095** |
| `full-base-dim64-t005` *(v1)* | 64 | 0.05 | 20 | Yes | 4 | 0.0497 | 0.0088 |
| `full-dim64-t003` | 64 | 0.03 | 20 | Yes | 3 | 0.0493 | 0.0084 |
| `full-dim64-t010` | 64 | 0.10 | 20 | Yes | 3 | 0.0486 | 0.0081 |
| `full-dim64-hist10` | 64 | 0.05 | 10 | Yes | 3 | 0.0482 | 0.0083 |
| `full-dim64-nologq` *(ablation)* | 64 | 0.05 | 20 | No | 2 | 0.0221 | 0.0025 |

Enabling logQ sampling-bias correction more than **doubles** Recall@100 (`0.0221 → 0.0497`) and nearly **quadruples** NDCG@10 (`0.0025 → 0.0088`).

### 3. FAISS Exact vs. Approximate Search (`105,542` Items, `dim=128`)

Measured across `1,000` single-query timings and all `72,019` validation buyers on Apple M4 CPU:

| Index | Build time | Mean query | p95 query | Val Recall@100 | Overlap vs. exact |
| --- | ---: | ---: | ---: | ---: | ---: |
| `IndexFlatIP` *(production default)* | 0.005 s | 0.828 ms | 0.968 ms | 0.0521 | 100.0% |
| `IndexHNSWFlat` (`M=32`, `efSearch=64`) | 8.12 s | 0.046 ms | 0.058 ms | 0.0488 | 87.2% |

At `105,542` items, exact inner-product search is already sub-millisecond (`0.97 ms` p95), so exact search is kept in serving; HNSW provides an ~18x search speedup for ~12.8% top-100 overlap loss, which pays off at multi-million item catalogs.

### 4. Online Serving Latency & Load Test

**Hardware:** Apple M4 (10-core CPU, 16 GB RAM), single Uvicorn worker, full `artifacts/serving` bundle (`1,371,980` customers, `105,542` items, `602 MB` CSR `feature_store.npz`, `52 MB` `faiss_flat.index`, `52 MB` `user_tower.pt`, `3.2 MB` `ranker.json`).

**Per-step in-process latency breakdown (`1,000` warm ranked requests, `50` warmup):**

| Step | Mean (ms) | p50 (ms) | p95 (ms) | Share of total |
| --- | ---: | ---: | ---: | ---: |
| 1. `lookup_history` | 0.006 | 0.006 | 0.006 | 0.4% |
| 2. `user_tower` | 0.115 | 0.115 | 0.126 | 8.0% |
| 3. `faiss_search` | 0.847 | 0.840 | 0.898 | 58.6% |
| 4. `blend_candidates` | 0.082 | 0.081 | 0.087 | 5.7% |
| 5. `build_features` | 0.147 | 0.147 | 0.155 | 10.2% |
| 6. `rank_and_sort` | 0.242 | 0.238 | 0.263 | 16.7% |
| **Total end-to-end** | **1.445** | **1.437** | **1.526** | **100%** |

**Live HTTP load test (Locust, `50` concurrent users, spawn rate `10/s`, `1 min` duration, 90% warm / 10% cold-start):**
- **Requests:** `9,472` total, **`0` failures (`0.00%`)**
- **Throughput:** **`158.0 req/s`** sustained
- **Latency:** **p50 = `4 ms`** (`4.59 ms` mean), **p95 = `8 ms`**, **p99 = `13 ms`**

### Serving Trade-Off: Online Scoring vs. Weekly Batch Precomputation

For a weekly purchase horizon on mostly daily-updated purchase histories, many retail teams would precompute top-`k` recommendations in an offline batch job and serve them from Redis/DynamoDB instead of running neural retrieval + GBDT ranking per request. This repository implements the full online request path to demonstrate low-latency two-stage serving (compact CSR feature store, FAISS retrieval, shared feature assembly, and real-time history support where new purchases immediately shift the user-tower embedding without retraining).

## Tech Stack & Repository Layout

| Stage | Tools |
| --- | --- |
| Data prep & features | PySpark (local mode), Parquet, PyArrow |
| Baselines | Spark MLlib ALS, Popularity, Repeat+Popularity |
| Retrieval | PyTorch (two-tower, logQ loss), FAISS (`IndexFlatIP` / `IndexHNSWFlat`) |
| Ranking | XGBoost (`XGBRanker`, `rank:ndcg`, `hist`) |
| Experiment tracking | MLflow (SQLite backend + Model Registry, `12` tracked runs) |
| Serving & load testing | FastAPI, Uvicorn, Docker (`python:3.11-slim`), Locust |
| Tests & CI | pytest (`215` tests on checked-in fixtures), ruff, GitHub Actions |

```text
.
├── common/             # Time splits, 23-feature contract, FAISS row mapping, MLflow helpers
├── pipelines/          # PySpark ETL: prepare.py, examples.py, features.py, history.py
├── evaluation/         # metrics.py (Recall@k, NDCG@k), baselines.py (Pop, Repeat, ALS), evaluate.py
├── retrieval/          # dataset.py, model.py, train.py, export.py, retriever_pyfunc.py
├── ranking/            # candidates.py, features.py, train.py, ranker.py
├── serving/            # artifacts.py (CSR store + bundle), app.py, benchmark.py, locustfile.py, Dockerfile
├── tests/              # 215 tests + tiny checked-in CSV fixtures (runs without GPU or Kaggle)
├── .github/workflows/  # ci.yml (Python 3.11 + Java 17, ruff + pytest)
├── Makefile            # One target per stage
├── pyproject.toml
└── requirements-serving.txt
```

## Quickstart

### 1. Environment & Tests (No Kaggle Data Needed)

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
make lint
make test
```

### 2. Download H&M Data

> **License note:** The [H&M Personalized Fashion Recommendations dataset](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data) is for non-commercial and academic use only ([RelBench license note](https://relbench.stanford.edu/datasets/rel-hm)). Accept the competition rules on Kaggle before downloading; raw CSVs and derived Parquet files are gitignored.

```bash
mkdir -p data/raw
kaggle competitions download -c h-and-m-personalized-fashion-recommendations -f articles.csv -p data/raw
kaggle competitions download -c h-and-m-personalized-fashion-recommendations -f customers.csv -p data/raw
kaggle competitions download -c h-and-m-personalized-fashion-recommendations -f transactions_train.csv -p data/raw
(cd data/raw && for z in *.zip; do unzip -o "$z" && rm -f "$z"; done)
```

### 3. Run the Full Pipeline

```bash
# Develop on a 5% sample first (override DATA_DIR=data/sample for subsequent stages)
make prepare-sample

# Full 31.8M-row pipeline
make prepare
make examples
make features
make baselines SPLIT=val

# Retrieval training, MLflow tracking & FAISS export
make train-retrieval DEVICE=mps
make export-retrieval SPLIT=val

# Candidate generation, 23-feature Spark join, XGBRanker + ablation, one-shot test eval
make candidates DEVICE=mps
make ranker-features
make train-ranker
make eval-test

# Inspect all MLflow runs & registered models
.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### 4. Serve, Benchmark & Containerize

```bash
make bundle-serving
make benchmark
make serve          # GET /health and GET /recommend/{customer_id}?k=10
make load-test      # Locust: 50 concurrent users

# Build and run slim CPU-only Docker image
make docker-build
make docker-run
```

## Resume Bullets (Measured Numbers)

- Built a two-stage recommender on 31.8M H&M transactions (1.37M customers, 105K products) with a PyTorch two-tower retrieval model and an XGBoost ranker, raising NDCG@10 by **201.5%** over a recent-popularity baseline (`0.0437` vs `0.0145`), **312.4%** over Spark MLlib ALS (`0.0106`), and **18.8%** over repeat purchases + popularity (`0.0368`) on a held-out final week (`68,984` buyers).
- Wrote a PySpark pipeline with leakage-free time-based splits and **23** shared training/serving features, and trained retrieval with in-batch negatives and logQ correction (more than doubling Recall@100 from `0.0221` to `0.0497`, peaking at `0.0521` with `dim=128`), reaching blended candidate recall of **0.1139** across two-tower top-100, 4-week repeat purchases, and 7-day top-30 popular items.
- Served recommendations over all 1.37M customers and 105K items through FastAPI, a 602 MB CSR feature store, and FAISS `IndexFlatIP` (`1.53 ms` p95 in-process) at **8 ms p95** (`4 ms` p50, `158 req/s`, `0%` errors) under **50** concurrent Locust users on Apple M4 CPU, with **12** experiments tracked in MLflow and **215** tests passing in GitHub Actions CI.
