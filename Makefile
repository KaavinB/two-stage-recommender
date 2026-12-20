# End-to-end workflow of the two-stage recommender. Override any variable on the command line,
# e.g. `make train-retrieval DATA_DIR=data/sample` or `make serve PORT=9000`.
PYTHON ?= .venv/bin/python
DATA_DIR ?= data
SAMPLE_DIR ?= data/sample
SAMPLE_FRAC ?= 0.05
SPLIT ?= val
TRACKING_URI ?= sqlite:///mlflow.db
RETRIEVAL_DIR ?= artifacts/retrieval
RANKING_DIR ?= artifacts/ranking
SERVING_DIR ?= artifacts/serving
RESULTS_DIR ?= artifacts/results
RETRIEVAL_MODEL ?= two-tower-retriever
RANKER_MODEL ?= xgboost-ranker
DEVICE ?= auto
HOST ?= 0.0.0.0
PORT ?= 8000
USERS ?= 50
SPAWN_RATE ?= 10
DURATION ?= 1m
IMAGE ?= recommender-serving
GAME_FEATURE_DIR ?= $(DATA_DIR)/ranker_features_v2
GAME_MODEL_DIR ?= artifacts/ranking_v2_final
GAME_ROUNDS ?= 50

.PHONY: lint test test-browser prepare prepare-sample examples features baselines train-retrieval \
	sweep-retrieval export-retrieval candidates ranker-features train-ranker eval-test \
	bundle-serving serve benchmark load-test charts export-game export-game-images docker-build docker-run

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

test:
	$(PYTHON) -m pytest -v

# The docs/ site in Chromium, Firefox and WebKit. Once first: npm ci --prefix tests/browser
# and npx --prefix tests/browser playwright install chromium firefox webkit
test-browser:
	npm --prefix tests/browser run test:all

# Raw CSVs in $(DATA_DIR)/raw -> items, users and interactions Parquet tables.
prepare:
	$(PYTHON) -m pipelines.prepare --data-dir $(DATA_DIR)

# A per-customer sample of the raw CSVs, written to its own data directory.
prepare-sample:
	mkdir -p $(SAMPLE_DIR)
	[ -e $(SAMPLE_DIR)/raw ] || ln -s $(abspath $(DATA_DIR))/raw $(SAMPLE_DIR)/raw
	$(PYTHON) -m pipelines.prepare --data-dir $(SAMPLE_DIR) --sample-frac $(SAMPLE_FRAC)

examples:
	$(PYTHON) -m pipelines.examples --data-dir $(DATA_DIR)

features:
	$(PYTHON) -m pipelines.features --data-dir $(DATA_DIR)

baselines:
	mkdir -p $(RESULTS_DIR)
	$(PYTHON) -m evaluation.evaluate --data-dir $(DATA_DIR) --split $(SPLIT) \
		--output $(RESULTS_DIR)/$(SPLIT)_baselines.json

train-retrieval:
	$(PYTHON) -m retrieval.train --data-dir $(DATA_DIR) --output-dir $(RETRIEVAL_DIR) \
		--device $(DEVICE) --tracking-uri $(TRACKING_URI) --register-model $(RETRIEVAL_MODEL)

sweep-retrieval:
	$(PYTHON) -m retrieval.train --sweep --data-dir $(DATA_DIR) --output-dir $(RETRIEVAL_DIR) \
		--device $(DEVICE) --tracking-uri $(TRACKING_URI) --register-model $(RETRIEVAL_MODEL)

export-retrieval:
	$(PYTHON) -m retrieval.export --checkpoint $(RETRIEVAL_DIR)/best_checkpoint.pt \
		--data-dir $(DATA_DIR) --output-dir $(RETRIEVAL_DIR) --split $(SPLIT) --benchmark-hnsw

candidates:
	$(PYTHON) -m ranking.candidates --data-dir $(DATA_DIR) --retrieval-dir $(RETRIEVAL_DIR) \
		--device $(DEVICE)

# Ranker features of every target week, plus the serving snapshot's affinity tables.
ranker-features:
	$(PYTHON) -m ranking.features --data-dir $(DATA_DIR) --export-serving-affinities

train-ranker:
	$(PYTHON) -m ranking.train --data-dir $(DATA_DIR) --output-dir $(RANKING_DIR) \
		--tracking-uri $(TRACKING_URI) --register-model $(RANKER_MODEL)

# Score the frozen ranker once on the test week; run only after model selection on val.
eval-test:
	$(PYTHON) -m ranking.train --eval-test --data-dir $(DATA_DIR) --output-dir $(RANKING_DIR) \
		--tracking-uri $(TRACKING_URI)

bundle-serving:
	$(PYTHON) -m serving.artifacts --data-dir $(DATA_DIR) --retrieval-dir $(RETRIEVAL_DIR) \
		--ranking-dir $(RANKING_DIR) --output-dir $(SERVING_DIR)

serve:
	SERVING_BUNDLE_DIR=$(SERVING_DIR) $(PYTHON) -m uvicorn serving.app:app \
		--host $(HOST) --port $(PORT)

benchmark:
	$(PYTHON) -m serving.benchmark --bundle-dir $(SERVING_DIR) \
		--customer-ids-file $(SERVING_DIR)/test_customer_ids.txt \
		--output $(RESULTS_DIR)/step_latency.json

# Needs a running server (`make serve` or `make docker-run`).
load-test:
	mkdir -p $(RESULTS_DIR)
	LOCUST_CUSTOMER_IDS_FILE=$(SERVING_DIR)/test_customer_ids.txt $(PYTHON) -m locust \
		-f serving/locustfile.py --host http://localhost:$(PORT) --headless \
		-u $(USERS) -r $(SPAWN_RATE) -t $(DURATION) --csv $(RESULTS_DIR)/locust

charts:
	$(PYTHON) -m evaluation.charts --summary-json docs/results_summary.json --output-dir docs

# Held-out test-week shoppers scored by the frozen ranker, as rounds of the docs/ site's game.
export-game:
	$(PYTHON) -m evaluation.export_game_data --data-dir $(DATA_DIR) \
		--feature-dir $(GAME_FEATURE_DIR) --model-dir $(GAME_MODEL_DIR) \
		--output docs/game_data.json --n-rounds $(GAME_ROUNDS)

# Fetch and resize the H&M product photos referenced by docs/game_data.json into docs/images/.
export-game-images:
	$(PYTHON) -m evaluation.export_game_images --game-json docs/game_data.json \
		--output-dir docs/images

docker-build:
	docker build -f serving/Dockerfile -t $(IMAGE) .

docker-run:
	docker run --rm -p $(PORT):8000 $(IMAGE)
