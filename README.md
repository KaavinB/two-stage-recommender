# Two-Stage Product Recommender (H&M Fashion)

[![CI](https://github.com/KaavinB/two-stage-recommender/actions/workflows/ci.yml/badge.svg)](https://github.com/KaavinB/two-stage-recommender/actions/workflows/ci.yml)

**[Play Next Week's Bag](https://kaavinb.github.io/two-stage-recommender/)**: guess what a real H&M shopper bought in the held-out test week and compare your pick with the model's.

This repository trains, evaluates and serves a two-stage recommender on 31.8 million purchases from the [H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data) dataset (1,371,980 customers, 105,542 articles). PySpark builds point-in-time features, a PyTorch two-tower model and a 28-day co-purchase graph generate about 155 candidates per customer, and an XGBoost ranker orders them using 26 features. MLflow tracks the runs, and a FastAPI service answers requests from the same feature code the ranker was trained on.

On the test week the ranker reaches NDCG@10 of 0.0483, against 0.0368 for repeat purchases plus best sellers and 0.0106 for Spark ALS.

![Offline ranking and retrieval results](docs/results_comparison.png)

## Next Week's Bag

[![Next Week's Bag](docs/og-preview.png)](https://kaavinb.github.io/two-stage-recommender/)

Each round shows a shopper's past purchases and four articles from their candidate pool. They bought one of the four in the week of 16 September 2020. You pick, then see what the ranker picked and what was bought. The site deals eight shoppers at a time from 50 exported rounds.

**How a round works**

- A first visit opens a framed Quick Demo over the first round (Shopper #140). The demo uses six catalogue articles that are never dealt as choices in a real round.
- Tags land in three steps: `Your pick`, `AI pick`, `Bought`. With reduced motion enabled they appear at once.
- `See why` lists each article's rank, candidate sources, sales in the previous week and matches in the shopper's history. Articles can be filtered by candidate source and sorted by ranker or best-seller rank, with FLIP animation on reorder.
- `Score drivers` are exact TreeSHAP contributions from the XGBoost ranker. Each article shows up to four of its largest contributions as signed bars on a scale shared by the round. All 26 features have a plain-English label.
- `Daily 8` seeds the deal from the calendar date, so everyone gets the same eight shoppers in the same order that day. Free play and Daily 8 each keep their own deal, answers and score in `localStorage` across reloads.
- `Copy result` writes a text summary to the clipboard, linking straight to `#daily` for a Daily 8 score. If the browser refuses, the text is shown selected for manual copying.

**How rounds are selected** ([`evaluation/export_game_data.py`](evaluation/export_game_data.py))

- The ranker's history features count every past purchase, so only shoppers whose complete purchase history is 4 to 6 distinct articles are eligible. Everything the ranker knows they bought is on screen.
- Distractors come from the shopper's own candidate pool. No two articles in a round share a colour together with a product name or style code.
- Rounds are stratified by outcome: 20 where the ranker finds a new purchase, 12 where it finds a repeat purchase and 18 where it ranks the purchase below a distractor. Its 64% accuracy in the game reflects that mix and is not a benchmark. The measured results are [below](#measured-results).

**How the site is built**

- `docs/` is served as is by GitHub Pages. The code is ten native ES modules in `docs/js/` (`app`, `daily`, `demo`, `drawers`, `format`, `model`, `reveal`, `shap`, `share`, `state`) with no build step or runtime dependencies. The Archivo font is self-hosted.
- 349 H&M product photos ship as WebP in two sizes, nominally 320×480 and 640×960. The page switches to the smaller size on data saver, on slow connections and when a large photo takes longer than 1.8 seconds.
- `docs/garments.js` draws an SVG garment for any article without a photo.

To run the site locally without the model, use `python -m http.server 8080 --directory docs`.

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline jobs (time-split)"]
        A["Raw H&M CSVs\n31.8M tx · 1.37M users · 105K items"] --> B["PySpark ETL\npipelines/prepare.py"]
        B --> C["Retrieval examples\npipelines/examples.py"]
        B --> D["Point-in-time snapshots\n+ 28d co-purchase graph\npipelines/features.py"]
        C --> E["PyTorch two-tower\nRecency pooling + logQ + half-life\nretrieval/train.py"]
        E --> F["FAISS IndexFlatIP\n+ UserTower weights\nretrieval/export.py"]
        F --> G["4-source blending (~155 candidates)\n100 two-tower + 40 co-purchase\n+ 4w repeat + 30 popular\nranking/candidates.py"]
        D --> G
        G --> H["Spark 26-feature join\nranking/features.py"]
        H --> I["XGBRanker (rank:ndcg)\n+ ablation\nranking/train.py"]
    end

    subgraph Registry["MLflow tracking and registry"]
        E -.-> R["17 tracked runs\ntwo-tower-retriever v3\nxgboost-ranker v3"]
        I -.-> R
    end

    subgraph Online["Online serving path (FastAPI · Docker CPU)"]
        Q["GET /recommend/{customer_id}?k=10"] --> S1["1. Look up history and age\n(CSR feature store, 606 MB)"]
        S1 -->|Unknown / cold-start| P["Top-k recent popularity"]
        S1 -->|Warm customer| S2["2. UserTower: 128-d vector"]
        S2 --> S3["3. FAISS IndexFlatIP top-100"]
        S3 --> S4["4. Co-purchase + 4-source blend"]
        S4 --> S5["5. Shared 26-feature builder\n(common/features.py)"]
        S5 --> S6["6. XGBoost score and top-k"]
    end

    F --> Online
    I --> Online
    D --> Online
```

Offline ranking and online serving call the same co-purchase scorer (`ranking.copurchase.score_copurchase`), candidate blender (`ranking.candidates.blend_candidates`) and feature builder (`common.features.build_feature_matrix`). A test in `tests/test_serving_api.py` asserts that both paths produce identical candidates and identical values for all 26 features.

## Time-Based Splits

Every feature, history, popularity table, co-purchase graph and affinity count for a target week uses only transactions dated before the first day of that week. Tests plant canary purchases on the boundary date and check that they never reach a feature.

| Window | Dates | Role |
| --- | --- | --- |
| Retrieval training | 2019-08-12 to 2020-08-11 | Two-tower retrieval (12,295,006 examples) and Spark MLlib ALS |
| Ranker training (4 weeks) | 2020-08-12 to 2020-09-08 | Ranker labels (13,538,477 v2 rows, 84,608 queries with a positive) |
| Validation | 2020-09-09 to 2020-09-15 | Early stopping, hyperparameter tuning, model selection (72,019 buyers) |
| Held-out test | 2020-09-16 to 2020-09-22 | Final evaluation of the frozen model (68,984 buyers, 5,572 cold-start) |
| Serving snapshot | As of 2020-09-23 | Serving feature store (1,362,281 customers with history, 105,542 articles, 444,297 co-purchase edges) |

Metrics average over every customer who bought during the target week. Cold-start buyers are included and receive the 7-day popularity list.

## Measured Results

### 1. Offline Quality

| Method | Val Recall@100 | Val NDCG@10 | Test Recall@100 | Test NDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| Recent popularity (7d) | 0.0989 | 0.0120 | 0.1181 | 0.0145 |
| Spark MLlib ALS (`rank=64`, implicit) | 0.0570 | 0.0115 | 0.0550 | 0.0106 |
| Two-tower retrieval v1 (`dim=128`, mean pool) | 0.0521 | 0.0095 | 0.0481 | 0.0087 |
| Two-tower retrieval v2 (`dim=128`, recency, 60d half-life) | 0.0535 | 0.0094 | 0.0501 | 0.0086 |
| Repeat purchases + popularity | 0.1250 | 0.0346 | 0.1435 | 0.0368 |
| v1 blended candidates (3 sources, ~123 avg) | 0.1101 | n/a | 0.1139 | n/a |
| v1 two-stage ranker (23 features, `lr=0.05`) | 0.1124 | 0.0433 | 0.1178 | 0.0437 |
| v1 ranker ablation (no two-tower features) | 0.1124 | 0.0428 | 0.1178 | 0.0439 |
| v2 blended candidates (4 sources, ~155 avg) | 0.1295 | n/a | 0.1349 | n/a |
| **v2 two-stage ranker (26 features, `lr=0.03`, 743 trees)** | **0.1302** | **0.0473** | **0.1374** | **0.0483** |

- **Test NDCG@10:** the v2 ranker scores 31.3% above repeat + popularity, 10.5% above the v1 ranker, 233% above recent popularity and 354% above ALS (computed from unrounded scores).
- **Recency-weighted retrieval:** decaying history weights (`0.85` per position) and a 60-day half-life on the training loss raised standalone two-tower Recall@100 from 0.0521 to 0.0535 on val and from 0.0481 to 0.0501 on test. For the first ranker training week it rose from 0.0829 to 0.0985.
- **Co-purchase candidates:** blended recall rose by 17.6% on val and 18.4% on test from v1 to v2. Nearly all of it comes from the fourth source, a 28-day item-item graph that adds 4 MB to the feature store: without it, v2 recall is 0.1097 on val and 0.1145 on test.
- **Recall@100 against the simple rule:** the v2 ranker leads repeat + popularity on val (0.1302 against 0.1250) but trails it on test (0.1374 against 0.1435). Its advantage is in the order of the first ten results.
- **Two-tower ablation (v1):** adding the three two-tower features changed NDCG@10 by +1.09% on val and -0.35% on test, five weeks after retrieval training ended. Two-tower contributes mainly as a candidate source, and would need regular retraining in production.
- **Top v2 features by `total_gain`:** `ci_same_product_code_cnt`, `item_cnt_7d`, `item_trend_7d_28d`, `cust_days_since_last`, `ci_days_since_last`, `item_mean_price`, `item_cnt_28d`, `item_department_idx`, `co_score`.

### 2. Two-Tower Tuning and LogQ Ablation

Trained on 12,295,006 examples on Apple M4 MPS (`batch_size=4096`, AdamW, `lr=1e-3`):

| Run | `dim` | `temp` | `hist_len` | logQ | Recency (decay / half-life) | Epochs | Best val Recall@100 | Best val NDCG@10 |
| --- | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `full-v2-dim128-recency-d085-hl60` (registry v3) | 128 | 0.05 | 20 | Yes | 0.85 / 60d | 4 | **0.0535** | 0.0094 |
| `full-dim128-t005` (registry v2) | 128 | 0.05 | 20 | Yes | uniform | 4 | 0.0521 | **0.0095** |
| `full-base-dim64-t005` (registry v1) | 64 | 0.05 | 20 | Yes | uniform | 4 | 0.0497 | 0.0088 |
| `full-dim64-t003` | 64 | 0.03 | 20 | Yes | uniform | 3 | 0.0493 | 0.0084 |
| `full-dim64-t010` | 64 | 0.10 | 20 | Yes | uniform | 3 | 0.0486 | 0.0081 |
| `full-dim64-hist10` | 64 | 0.05 | 10 | Yes | uniform | 3 | 0.0482 | 0.0083 |
| `full-dim64-nologq` (ablation) | 64 | 0.05 | 20 | No | uniform | 2 | 0.0221 | 0.0025 |

The logQ sampling-bias correction accounts for the largest difference in the table: 2.3 times the Recall@100 and 3.5 times the NDCG@10 of the run without it.

### 3. FAISS Exact vs. Approximate Search

Measured with the v1 `dim=128` embeddings of all 105,542 articles, over 1,000 single-query timings and all 72,019 validation buyers on Apple M4 CPU:

| Index | Build time | Mean query | p95 query | Val Recall@100 | Overlap vs. exact |
| --- | ---: | ---: | ---: | ---: | ---: |
| `IndexFlatIP` (used in serving) | 0.005 s | 0.828 ms | 0.968 ms | 0.0521 | 100.0% |
| `IndexHNSWFlat` (`M=32`, `efSearch=64`) | 8.12 s | 0.046 ms | 0.058 ms | 0.0488 | 87.2% |

Exact search stays under 1 ms at p95 for this catalogue, so serving uses it. HNSW is about 18 times faster but misses 12.8% of the exact top 100, a trade that starts to make sense with millions of items.

### 4. Serving Latency and Load Test

![Serving latency breakdown and HTTP load test](docs/latency_breakdown.png)

Hardware: Apple M4 (10-core CPU, 16 GB RAM), one Uvicorn worker, full v2 bundle in `artifacts/serving` (606 MB `feature_store.npz`, 52 MB `faiss_flat.index`, 52 MB `user_tower.pt`, 20 MB `ranker.json`).

In-process latency per step over 1,000 ranked requests after 50 warmup requests:

| Step | Mean (ms) | p50 (ms) | p95 (ms) | Share of total |
| --- | ---: | ---: | ---: | ---: |
| 1. `lookup_history` | 0.006 | 0.006 | 0.008 | 0.2% |
| 2. `user_tower` | 0.125 | 0.118 | 0.174 | 3.9% |
| 3. `faiss_search` | 0.888 | 0.868 | 0.998 | 27.7% |
| 4. `blend_candidates` (4 sources) | 0.154 | 0.157 | 0.192 | 4.8% |
| 5. `build_features` (26 features) | 0.181 | 0.181 | 0.200 | 5.6% |
| 6. `rank_and_sort` (743 trees) | 1.850 | 1.868 | 2.061 | 57.6% |
| **Total** | **3.210** | **3.222** | **3.555** | **100%** |

HTTP load tests with Locust (50 concurrent users, spawn rate 10/s, 1 minute, 90% warm and 10% cold-start customers):

| Deployment | Requests | Failures | Throughput | p50 | p95 | p99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Local Uvicorn (macOS, Apple M4 CPU) | 9,440 | 0 | 157.7 req/s | 5 ms | 9 ms | 14 ms |
| Docker (`python:3.11-slim`, Linux ARM64) | 9,319 | 0 | 156.1 req/s | 8 ms | 16 ms | 27 ms |

For a weekly purchase horizon, precomputing top-k lists in a batch job and serving them from a key-value store would be simpler and is common in retail. This project scores per request to exercise the full online path: CSR feature lookup, FAISS retrieval, co-purchase scoring, feature assembly and ranking.

## Serving API

| Request | Returns |
| --- | --- |
| `GET /recommend/{customer_id}?k=10[&include_timings=true][&include_metadata=true]` | Top `k` article ids (1 to 100) and their `source`: `ranked`, or `popular` for unknown and cold-start customers |
| `GET /customers/sample?limit=12` | Customer ids with and without a purchase history (up to 50 of each) |
| `GET /health` | `{"status": "ok"}` once the models are loaded |
| `GET /` | The Next Week's Bag site from `docs/`, or `serving/demo.html` if `docs/index.html` is missing |

`include_timings` adds `timings_ms`, the milliseconds spent in each step plus the total. `include_metadata` adds `item_details`, one entry per article in the same order as `items`:

```json
{
  "customer_id": "00000dba...",
  "items": ["0779781015"],
  "source": "ranked",
  "item_details": [
    {
      "article_id": "0779781015",
      "prod_name": "Vermont essential slacks",
      "product_type_name": "Trousers",
      "colour_group_name": "Dark Green",
      "graphical_appearance_name": "Solid",
      "department_name": "Trouser",
      "index_group_name": "Ladieswear",
      "detail_desc": "Ankle-length trousers in a slightly stretchy weave made from a viscose blend. ...",
      "price_display": "$24.31"
    }
  ]
}
```

The metadata comes from `item_metadata.parquet`, which `make bundle-serving` writes for all 105,542 articles. Unknown fields are omitted. A bundle built before that file existed still serves, with only `article_id` in each entry.

When the site is served by FastAPI, the `For developers` panel (`#developers` in `docs/index.html`) on `The model` tab connects to the API. It lists sample customers, sends requests with timings and metadata enabled, and draws the latency of each step. On GitHub Pages, where there is no API, the panel shows how to run it.

By default the service loads both models from the bundle in `SERVING_BUNDLE_DIR`. Setting `MLFLOW_TRACKING_URI`, `MLFLOW_RETRIEVAL_MODEL` and `MLFLOW_RANKER_MODEL` loads them from the MLflow Model Registry instead.

## Testing and CI

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs two jobs on every push and pull request:

| Job | Environment | Runs |
| --- | --- | --- |
| `lint-and-test` | Ubuntu, Python 3.11, Java 17, CPU PyTorch | `ruff check`, `ruff format --check`, `pytest` |
| `browser-tests` | `mcr.microsoft.com/playwright:v1.65.2-noble` | [`tests/browser/smoke.mjs`](tests/browser/smoke.mjs) in Chromium, Firefox and WebKit |

- **pytest:** 372 tests on small checked-in CSV fixtures, with no GPU or Kaggle data. 142 of them cover the game exporter, the published site and the serving API. The rest cover metrics, the Spark pipeline, leakage, retrieval and ranking.
- **Playwright:** five scenarios with 224 checks per engine: the Quick Demo, the three-step reveal, `See why` and `Score drivers`, Daily 8 with reloads and `Copy result`, and the API explorer against a mock API. Layout is checked at viewports from 320×568 to 1440×720. A scenario also fails on any console error, HTTP error or request to another host.

```bash
make lint
make test

# Once, to install the browsers
npm ci --prefix tests/browser
npx --prefix tests/browser playwright install chromium firefox webkit

make test-browser
```

## Tech Stack and Repository Layout

| Stage | Tools |
| --- | --- |
| Data prep and features | PySpark (local mode), Parquet, PyArrow |
| Baselines | Spark MLlib ALS, popularity, repeat + popularity |
| Retrieval | PyTorch two-tower with logQ loss, FAISS (`IndexFlatIP`, `IndexHNSWFlat`) |
| Co-purchase and ranking | Damped-cosine item-item graph in Spark, XGBoost (`XGBRanker`, `rank:ndcg`, `hist`) |
| Experiment tracking | MLflow (SQLite backend, Model Registry) |
| Serving and load testing | FastAPI, Uvicorn, Docker, Locust |
| Site | Native ES modules, CSS, GitHub Pages |
| Tests and CI | pytest, ruff, Playwright, GitHub Actions |

```text
.
├── common/             # Time windows, 26-feature contract, FAISS row mapping, MLflow helpers
├── pipelines/          # PySpark ETL: prepare.py, examples.py, features.py, history.py
├── evaluation/         # Metrics, baselines, charts, game exporters (export_game_data.py, export_game_images.py)
├── retrieval/          # Two-tower dataset, model, training, FAISS export, MLflow pyfunc
├── ranking/            # Co-purchase scorer, candidate blending, Spark features, XGBoost training
├── serving/            # FastAPI app, feature store and bundle, benchmark, Locust file, Dockerfile
├── docs/               # GitHub Pages site, also served at GET /
│   ├── index.html, styles.css, garments.js
│   ├── js/             # Ten ES modules; app.js is the entry point
│   ├── images/         # 349 photos and manifest.json, with larger versions in hd/
│   ├── fonts/          # Self-hosted Archivo
│   ├── game_data.json  # 50 rounds with scores, ranks, signals and SHAP contributions
│   └── results_summary.json, *.png    # Measured results, charts and the preview card
├── tests/              # pytest suite and CSV fixtures
│   └── browser/        # Playwright smoke suite
├── .github/workflows/  # ci.yml
├── Makefile            # One target per stage
├── pyproject.toml
└── requirements-serving.txt
```

## Quickstart

### 1. Environment and Tests

Needs Python 3.11 and a Java 11 or 17 JDK for PySpark. No Kaggle data is required.

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
make lint
make test
```

### 2. Download the H&M Data

> **License note:** the [H&M Personalized Fashion Recommendations dataset](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data) is for non-commercial and academic use only. Accept the [competition rules](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/rules) on Kaggle before downloading. Raw CSVs and derived Parquet files are gitignored.

```bash
mkdir -p data/raw
kaggle competitions download -c h-and-m-personalized-fashion-recommendations -f articles.csv -p data/raw
kaggle competitions download -c h-and-m-personalized-fashion-recommendations -f customers.csv -p data/raw
kaggle competitions download -c h-and-m-personalized-fashion-recommendations -f transactions_train.csv -p data/raw
(cd data/raw && for z in *.zip; do unzip -o "$z" && rm -f "$z"; done)
```

### 3. Run the Pipeline

`make prepare-sample` builds a 5% customer sample in `data/sample`. Pass `DATA_DIR=data/sample` to the later targets to use it.

```bash
# Features and baselines on the full 31.8M rows
make prepare
make examples
make features
make baselines SPLIT=val

# Retrieval training and FAISS export
.venv/bin/python -m retrieval.train --data-dir data --output-dir artifacts/retrieval \
  --dim 128 --recency-decay 0.85 --recency-half-life-days 60 --epochs 4 \
  --device mps --tracking-uri sqlite:///mlflow.db --register-model two-tower-retriever
make export-retrieval SPLIT=val

# Candidates, ranker features, ranker training and one evaluation on the test week
make candidates DEVICE=mps
make ranker-features
.venv/bin/python -m ranking.train --data-dir data --output-dir artifacts/ranking \
  --n-estimators 800 --learning-rate 0.03 --early-stopping-rounds 50 \
  --tracking-uri sqlite:///mlflow.db --register-model xgboost-ranker
make eval-test

# Browse runs and registered models
.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db
```

The two training commands spell out the v2 settings. `make train-retrieval` and `make train-ranker` run the same modules with their default hyperparameters. Use `--device cuda` or `--device cpu` on machines without Apple MPS.

### 4. Serve, Benchmark and Load Test

```bash
make bundle-serving   # Writes artifacts/serving
make benchmark        # In-process latency per step
make serve            # Site and API at http://localhost:8000/
make load-test        # Locust with 50 users, against the running server

make docker-build     # CPU-only image containing the bundle and the site
make docker-run
```

### 5. Rebuild the Game and Charts

```bash
make export-game GAME_FEATURE_DIR=data/ranker_features GAME_MODEL_DIR=artifacts/ranking
make export-game-images
make charts
```

`make export-game-images` downloads missing photos from Kaggle and rewrites both manifests. It does not delete photos the new rounds no longer use. `tests/test_game.py` fails while any are left in `docs/images/`.
