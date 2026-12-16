# Two-Stage Product Recommender (H&M Fashion)

A two-stage product recommendation system trained and evaluated on **31.8 million** real purchases from the [H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data) dataset (`1,371,980` customers, `105,542` products), with leakage-free PySpark pipelines, a recency-weighted PyTorch two-tower retriever indexed in FAISS, a 28-day item–item co-purchase graph, an XGBoost ranker over 26 shared features, MLflow experiment tracking & model registry, a FastAPI service with an interactive demo UI, verified Docker container serving, and GitHub Actions CI.

![Offline ranking and retrieval results](docs/results_comparison.png)

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline Jobs (Time-Split, Leakage-Free)"]
        A["Raw H&M CSVs\n31.8M tx · 1.37M users · 105K items"] --> B["PySpark ETL\npipelines/prepare.py"]
        B --> C["Retrieval Examples\npipelines/examples.py"]
        B --> D["Point-in-Time Snapshots\n+ 28d Co-Purchase Graph\npipelines/features.py"]
        C --> E["PyTorch Two-Tower\nRecency pooling + logQ + half-life\nretrieval/train.py"]
        E --> F["FAISS IndexFlatIP\n+ UserTower weights\nretrieval/export.py"]
        F --> G["4-Source Blending (~155 cands)\n100 TT + 40 Co-Purchase\n+ 4w Repeat + 30 Pop\nranking/candidates.py"]
        D --> G
        G --> H["Spark 26-Feature Join\nranking/features.py"]
        H --> I["XGBRanker (rank:ndcg)\n+ Ablation\nranking/train.py"]
    end

    subgraph Registry["MLflow Tracking & Registry"]
        E -.-> R["17 tracked runs\ntwo-tower-retriever v3\nxgboost-ranker v3"]
        I -.-> R
    end

    subgraph Online["Online Serving Path (FastAPI · Docker CPU)"]
        Q["GET /recommend/{customer_id}?k=10\n+ Interactive Demo UI at GET /"] --> S1["1. Lookup history & age\n(CSR feature store, 606 MB)"]
        S1 -->|Unknown / cold-start| P["Top-k Recent Popularity"]
        S1 -->|Warm customer| S2["2. UserTower → 128-d vector"]
        S2 --> S3["3. FAISS IndexFlatIP top-100"]
        S3 --> S4["4. Co-purchase + 4-source blend"]
        S4 --> S5["5. Shared 26-feature builder\n(common/features.py)"]
        S5 --> S6["6. XGBoost score & top-k"]
    end

    F --> Online
    I --> Online
    D --> Online
```

Both offline ranking and online serving call the exact same co-purchase scorer (`ranking.copurchase.score_copurchase`), candidate blender (`ranking.candidates.blend_candidates`), and 26-feature builder (`common.features.build_feature_matrix`), enforced by an automated bit-for-bit offline-vs-online parity test.

## Time-Based Splits (Zero Leakage)

Every feature, history, popularity table, co-purchase graph, and affinity count for a target week `W` uses only transactions strictly before the first day of `W` (`t_dat < week_start`), enforced by canary leakage tests.

| Window | Dates | Role |
| --- | --- | --- |
| Retrieval training | `2019-08-12` to `2020-08-11` | Two-tower retrieval (`12,295,006` examples) & Spark MLlib ALS |
| Ranker training (4 weeks) | `2020-08-12` to `2020-09-08` | Ranker labels (`13,538,477` v2 rows / `84,608` positive queries) |
| Validation | `2020-09-09` to `2020-09-15` | Early stopping, hyperparameter tuning, model selection (`72,019` buyers) |
| Held-out Test | `2020-09-16` to `2020-09-22` | Final frozen evaluation (`68,984` buyers, `5,572` cold-start) |
| Serving snapshot | As of `2020-09-23` | Production feature store (`1,362,281` warm customers, `105,542` items, `444,297` co-purchase edges) |

All metrics average over **every** customer who bought during the target week, including cold-start buyers with zero prior history (who receive the 7-day recent-popularity list).

## Measured Results

### 1. Offline Quality (Validation & Held-Out Final Test Week)

| Method | Val Recall@100 (`72,019`) | Val NDCG@10 | Test Recall@100 (`68,984`) | Test NDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| Recent popularity (7d) | 0.0989 | 0.0120 | 0.1181 | 0.0145 |
| Spark MLlib ALS (`rank=64`, implicit) | 0.0570 | 0.0115 | 0.0550 | 0.0106 |
| Two-tower retrieval v1 (`dim=128`, mean pool) | 0.0521 | 0.0095 | 0.0481 | 0.0087 |
| Two-tower retrieval v2 (`dim=128`, recency + `hl=60d`) | 0.0535 | 0.0094 | 0.0501 | 0.0086 |
| Repeat purchases + popularity | 0.1250 | 0.0346 | 0.1435 | 0.0368 |
| v1 Blended candidates (3 sources, ~123 avg) | 0.1101 | — | 0.1139 | — |
| v1 Two-stage ranker (23 features, `lr=0.05`) | 0.1124 | 0.0433 | 0.1178 | 0.0437 |
| v1 Ranker ablation (no two-tower features) | 0.1124 | 0.0428 | 0.1178 | 0.0439 |
| v2 Blended candidates (4 sources w/ co-purchase, ~155 avg) | 0.1295 | — | 0.1349 | — |
| **v2 Two-stage ranker (26 features, `lr=0.03`, 742 trees)** | **0.1302** | **0.0473** | **0.1374** | **0.0483** |

**Key findings:**
- **Final held-out test ranking lift (v2):** The v2 two-stage ranker reaches **NDCG@10 = `0.0483`** (+10.5% over v1 `0.0437`), outperforming recent popularity by **+233.2%** (`0.0145`), Spark MLlib ALS by **+355.7%** (`0.0106`), and repeat + popularity by **+31.3%** (`0.0368`).
- **v1 → v2 engineering impact:**
  1. **Recency-weighted retrieval (`decay=0.85`, 60-day loss half-life):** directly countered H&M's fast-fashion seasonal drift, lifting standalone two-tower Recall@100 from `0.0521 → 0.0535` on `val` (+2.8%) and `0.0481 → 0.0501` on `test` (+4.2%), and raising `ranker_w1` two-tower recall from `0.0829 → 0.0985` (+18.8%).
  2. **28-day item–item co-purchase 4th candidate source:** expanded blended candidate recall by **+17.6%** on `val` (`0.1101 → 0.1295`) and **+18.4%** on `test` (`0.1139 → 0.1349`), lifting v2 final `val Recall@100` to `0.1302` (beating every baseline including repeat+popularity `0.1250`) while adding only `4 MB` to the serving feature store.
- **Two-tower ablation:** In v1, adding the 3 two-tower features (`tt_score`, `tt_rank`, `src_two_tower`) lifted `val` NDCG@10 by `+1.09%` (`0.0428 → 0.0433`), while on `test` (5 weeks after retrieval training ended) the apples-to-apples ablation was flat (`0.0437` vs `0.0439`, `-0.35%`)—showing that on fast-fashion catalogs, two-tower's primary value is candidate recall expansion (`0.0464` val / `0.0413` test recall) and periodic retrieval retraining is essential in production.
- **Top v2 ranker features (`total_gain`):** `ci_same_product_code_cnt`, `item_cnt_7d`, `item_trend_7d_28d`, `cust_days_since_last`, `ci_days_since_last`, `item_mean_price`, `item_cnt_28d`, `item_department_idx`, and `co_score`.

### 2. Two-Tower Retrieval Tuning & LogQ Ablation (MLflow `retrieval` Experiment)

Trained on `12,295,006` examples on Apple M4 MPS (`batch_size=4096`, `AdamW`, `lr=1e-3`):

| Run | `dim` | `temp` | `hist_len` | `logQ` | Recency (`decay / hl`) | Epochs | Best Val Recall@100 | Best Val NDCG@10 |
| --- | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `full-v2-dim128-recency-d085-hl60` *(v3)* | 128 | 0.05 | 20 | Yes | `0.85 / 60d` | 4 | **0.0535** | 0.0094 |
| `full-dim128-t005` *(v2)* | 128 | 0.05 | 20 | Yes | uniform | 4 | 0.0521 | **0.0095** |
| `full-base-dim64-t005` *(v1)* | 64 | 0.05 | 20 | Yes | uniform | 4 | 0.0497 | 0.0088 |
| `full-dim64-t003` | 64 | 0.03 | 20 | Yes | uniform | 3 | 0.0493 | 0.0084 |
| `full-dim64-t010` | 64 | 0.10 | 20 | Yes | uniform | 3 | 0.0486 | 0.0081 |
| `full-dim64-hist10` | 64 | 0.05 | 10 | Yes | uniform | 3 | 0.0482 | 0.0083 |
| `full-dim64-nologq` *(ablation)* | 64 | 0.05 | 20 | No | uniform | 2 | 0.0221 | 0.0025 |

Enabling logQ sampling-bias correction more than **doubles** Recall@100 (`0.0221 → 0.0497`) and nearly **quadruples** NDCG@10 (`0.0025 → 0.0088`).

### 3. FAISS Exact vs. Approximate Search (`105,542` Items, `dim=128`)

Measured across `1,000` single-query timings and all `72,019` validation buyers on Apple M4 CPU:

| Index | Build time | Mean query | p95 query | Val Recall@100 | Overlap vs. exact |
| --- | ---: | ---: | ---: | ---: | ---: |
| `IndexFlatIP` *(production default)* | 0.005 s | 0.828 ms | 0.968 ms | 0.0521 | 100.0% |
| `IndexHNSWFlat` (`M=32`, `efSearch=64`) | 8.12 s | 0.046 ms | 0.058 ms | 0.0488 | 87.2% |

At `105,542` items, exact inner-product search is already sub-millisecond (`0.97 ms` p95), so exact search is kept in serving; HNSW provides an ~18x search speedup for ~12.8% top-100 overlap loss, which pays off at multi-million item catalogs.

### 4. Online Serving Latency & Docker Load Test

![Serving latency breakdown and HTTP load test](docs/latency_breakdown.png)

**Hardware:** Apple M4 (10-core CPU, 16 GB RAM), single Uvicorn worker, full v2 `artifacts/serving` bundle (`1,371,980` customers, `105,542` items, `606 MB` CSR `feature_store.npz` including the 28-day co-purchase graph, `52 MB` `faiss_flat.index`, `52 MB` `user_tower.pt`, `20 MB` `ranker.json` with 742 trees).

**Per-step in-process latency breakdown (`1,000` warm ranked requests, `50` warmup):**

| Step | Mean (ms) | p50 (ms) | p95 (ms) | Share of total |
| --- | ---: | ---: | ---: | ---: |
| 1. `lookup_history` | 0.006 | 0.006 | 0.008 | 0.2% |
| 2. `user_tower` | 0.125 | 0.118 | 0.174 | 3.9% |
| 3. `faiss_search` | 0.888 | 0.868 | 0.998 | 27.7% |
| 4. `blend_candidates` (4 sources w/ co-purchase) | 0.154 | 0.157 | 0.192 | 4.8% |
| 5. `build_features` (26 features) | 0.181 | 0.181 | 0.200 | 5.6% |
| 6. `rank_and_sort` (742 XGBoost trees) | 1.850 | 1.868 | 2.061 | 57.6% |
| **Total end-to-end** | **3.210** | **3.222** | **3.555** | **100%** |

**Live HTTP load tests (Locust, `50` concurrent users, spawn rate `10/s`, `1 min` duration, 90% warm / 10% cold-start):**

| Deployment | Requests | Failures | Throughput | p50 | p95 | p99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Local Uvicorn (macOS Apple M4 CPU) | 9,440 | 0 (`0.00%`) | 157.7 req/s | 5 ms | 9 ms | 14 ms |
| Docker container (`python:3.11-slim`, Linux ARM64) | 9,319 | 0 (`0.00%`) | 156.1 req/s | 8 ms | 16 ms | 27 ms |

### Serving Trade-Off: Online Scoring vs. Weekly Batch Precomputation

For a weekly purchase horizon on daily-updated histories, many retail teams precompute top-`k` recommendations in an offline batch job and serve them from Redis/DynamoDB instead of scoring per request. This repository implements the full online request path to demonstrate low-latency two-stage serving (compact CSR feature store, FAISS retrieval, co-purchase lookup, shared feature assembly, and real-time history support where new purchases immediately shift the user-tower embedding without retraining).

## Tech Stack & Repository Layout

| Stage | Tools |
| --- | --- |
| Data prep & features | PySpark (local mode), Parquet, PyArrow |
| Baselines | Spark MLlib ALS, Popularity, Repeat+Popularity |
| Retrieval | PyTorch (recency-weighted two-tower, logQ loss), FAISS (`IndexFlatIP` / `IndexHNSWFlat`) |
| Co-purchase & Ranking | Spark damped-cosine co-purchase CSR graph, XGBoost (`XGBRanker`, `rank:ndcg`, `hist`) |
| Experiment tracking | MLflow (SQLite backend + Model Registry, `17` tracked runs) |
| Serving & load testing | FastAPI + built-in demo UI (`GET /`), Uvicorn, Docker (`python:3.11-slim`), Locust |
| Tests & CI | pytest (`271` tests on checked-in fixtures), ruff, GitHub Actions |

```text
.
├── common/             # Time splits, 26-feature contract, FAISS row mapping, MLflow helpers
├── pipelines/          # PySpark ETL: prepare.py, examples.py, features.py (incl. 28d copurchase), history.py
├── evaluation/         # metrics.py, baselines.py (Pop, Repeat, ALS), evaluate.py, charts.py
├── retrieval/          # dataset.py, model.py (recency pooling + weighted logQ), train.py, export.py, retriever_pyfunc.py
├── ranking/            # copurchase.py, candidates.py (4-source blend), features.py, train.py, ranker.py
├── serving/            # artifacts.py (CSR store + bundle), app.py, demo.html, benchmark.py, locustfile.py, Dockerfile
├── docs/               # Measured results_summary.json and generated PNG charts
├── tests/              # 271 tests + tiny checked-in CSV fixtures (runs without GPU or Kaggle)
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

# Recency-weighted retrieval training, MLflow tracking & FAISS export
.venv/bin/python -m retrieval.train --data-dir data --output-dir artifacts/retrieval \
  --dim 128 --recency-decay 0.85 --recency-half-life-days 60 --epochs 4 \
  --device mps --tracking-uri sqlite:///mlflow.db --register-model two-tower-retriever
make export-retrieval SPLIT=val

# 4-source candidates, 26-feature Spark join, XGBRanker + ablation, one-shot test eval
make candidates DEVICE=mps
make ranker-features
make train-ranker
make eval-test

# Inspect all 17 MLflow runs & registered models
.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### 4. Serve, Interactive Demo UI, Benchmark & Docker

```bash
make bundle-serving
make benchmark
make serve          # Interactive demo UI at http://localhost:8000/
                    # API: GET /health, GET /customers/sample, GET /recommend/{customer_id}?k=10&include_timings=true
make load-test      # Locust: 50 concurrent users

# Build and run verified CPU-only Docker image
make docker-build
make docker-run
```

## Resume Bullets (Measured Numbers)

- Built a two-stage recommender on 31.8M H&M transactions (1.37M customers, 105K products) with a recency-weighted PyTorch two-tower retriever, 28-day co-purchase graph, and XGBoost ranker, raising held-out test NDCG@10 (`0.0483`) by **233.2%** over recent popularity (`0.0145`), **355.7%** over Spark MLlib ALS (`0.0106`), and **31.3%** over repeat purchases + popularity (`0.0368`) across `68,984` buyers.
- Engineered a leakage-free PySpark pipeline with time-based splits and **26** bit-for-bit shared training/serving features; trained two-tower retrieval with in-batch negatives, logQ correction (+125% Recall@100), and recency weighting (`0.0535` val Recall@100), lifting 4-source blended candidate recall to **0.1349** and final test Recall@100 to **0.1374**.
- Served real-time recommendations over all 1.37M customers and 105K products through FastAPI, a 606 MB CSR feature store, and FAISS `IndexFlatIP` (`3.56 ms` p95 in-process) at **9 ms p95** local (`158 req/s`) and **16 ms p95** in Docker (`156 req/s`, `0%` errors under **50** concurrent Locust users), with **17** MLflow-tracked runs and **271** tests passing in GitHub Actions CI.
