import json
import os
import re
import shutil
import struct
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import replace
from datetime import date
from pathlib import Path

import mlflow
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import xgboost as xgb
from fastapi.testclient import TestClient

from common.config import COPURCHASE_CANDIDATE_K, SERVING_AS_OF_DATE, SERVING_SNAPSHOT, DataPaths
from common.features import (
    CANDIDATE_SIGNALS,
    MISSING_ATTRIBUTE_IDX,
    RANKER_FEATURE_NAMES,
    build_feature_matrix,
)
from common.tracking import mlflow_run
from evaluation import export_game_data as game
from evaluation.baselines import load_popular_items, load_user_histories, top_up
from evaluation.charts import generate_charts
from evaluation.charts import main as charts_main
from ranking.candidates import (
    CANDIDATE_SCHEMA,
    POPULAR_CANDIDATE_K,
    TWO_TOWER_K,
    blend_candidates,
)
from ranking.copurchase import load_copurchase_graph, score_copurchase
from ranking.features import build_candidate_features, export_serving_affinities, load_ranker_split
from ranking.ranker import model_feature_indices, xgboost_threads
from ranking.train import (
    ABLATION_FEATURE_INDICES,
    ABLATION_FEATURE_NAMES,
    load_ranker,
    rank_candidates,
    register_ranker_model,
)
from retrieval.dataset import load_metadata, load_user_ages
from retrieval.export import load_faiss_index, retrieve_two_tower_scores
from retrieval.model import UserTower, load_user_tower_artifact
from retrieval.train import TrainConfig, register_retrieval_model, train_retrieval
from serving.app import ItemDetail, create_app, load_store_from_env
from serving.artifacts import (
    ARTICLE_FIELDS,
    FEATURE_STORE_FILE,
    ITEM_METADATA_FILE,
    REQUEST_STEPS,
    TEST_CUSTOMER_IDS_FILE,
    ArtifactStore,
    KeyedRows,
    export_serving_bundle,
    price_display,
)
from serving.benchmark import main as benchmark_main

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RETRIEVAL_CONFIG = TrainConfig(dim=8, batch_size=32, epochs=1, device="cpu")
RETRIEVER_NAME = "two-tower-retriever"
RANKER_NAME = "xgboost-ranker"
N_TEST_CUSTOMER_IDS = 30
COLOUR_COUNT_COLUMN = RANKER_FEATURE_NAMES.index("ci_same_colour_group_cnt")
LEAN_SERVING_SCRIPT = """
import importlib.abc, json, sys

blocked = set(sys.argv[1].split(","))

class NotInstalled(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] in blocked:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None

sys.meta_path.insert(0, NotInstalled())
from fastapi.testclient import TestClient
from serving.app import create_app

with TestClient(create_app()) as client:
    response = client.get(f"/recommend/{sys.argv[2]}", params={"k": 5})
print(json.dumps(response.json()))
"""
# Packages the serving image does not install (or copy): requirements-serving.txt and Dockerfile.
NOT_IN_SERVING_IMAGE = ("pyspark", "pandas", "sklearn", "matplotlib", "pipelines")


@contextmanager
def mlflow_sandbox(root):
    """Point MLflow at a throwaway SQLite DB under ``root`` and reset its global URI after."""
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(root)  # runs store artifacts under ./mlruns
        tracking_uri = f"sqlite:///{root / 'mlflow.db'}"
        patch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
        try:
            yield tracking_uri
        finally:
            mlflow.set_tracking_uri(None)


def read_rows(path):
    return pq.read_table(path).to_pylist()


def fit_ranker(X, qid, feature_names):
    """A small XGBRanker that early-stops on held-out queries, so it keeps more trees than its
    best iteration uses. Labels lean on ``item_cnt_28d`` so the trees split on real values."""
    rng = np.random.default_rng(7)
    popular = X[:, list(feature_names).index("item_cnt_28d")] > 0
    y = (rng.random(len(X)) < np.where(popular, 0.6, 0.2)).astype(np.int32)
    train = qid % 2 == 0
    with xgboost_threads(None) as n_jobs:
        ranker = xgb.XGBRanker(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.3,
            early_stopping_rounds=5,
            eval_metric="ndcg@10",
            random_state=0,
            n_jobs=n_jobs,
        )
        ranker.fit(
            X[train],
            y[train],
            qid=qid[train],
            eval_set=[(X[~train], y[~train])],
            eval_qid=[qid[~train]],
            verbose=False,
        )
    ranker.get_booster().feature_names = list(feature_names)
    return ranker


@pytest.fixture(scope="module")
def serving_data(spark, fixture_data, tmp_path_factory):
    """A copy of the fixture data whose serving snapshot also holds the affinity tables."""
    paths = DataPaths(tmp_path_factory.mktemp("serving") / "data")
    shutil.copytree(fixture_data.data_dir, paths.data_dir)
    export_serving_affinities(spark, paths.data_dir)
    return paths


@pytest.fixture(scope="module")
def retrieval_dir(serving_data, tmp_path_factory):
    output_dir = tmp_path_factory.mktemp("retrieval")
    train_retrieval(serving_data.data_dir, output_dir, RETRIEVAL_CONFIG, tracking_uri=None)
    return output_dir


@pytest.fixture(scope="module")
def offline(spark, serving_data, retrieval_dir, tmp_path_factory):
    """Every warm serving customer's candidates and ranker features, built the offline way:
    two-tower retrieval and blending as ``ranking.candidates`` runs them, then Spark joins."""
    snapshot = serving_data.snapshot(SERVING_SNAPSHOT)
    histories = load_user_histories(snapshot, "hist")
    repeat_items = load_user_histories(snapshot, "repeat_items_28d")
    popular = load_popular_items(snapshot)
    ages = load_user_ages(serving_data.data_dir)
    user_tower, config = load_user_tower_artifact(retrieval_dir / "user_tower.pt")
    index = load_faiss_index(retrieval_dir / "faiss_flat.index")
    graph = load_copurchase_graph(
        snapshot.copurchase, load_metadata(serving_data.data_dir)["n_items"]
    )
    candidates = {}
    for customer in sorted(customer for customer, hist in histories.items() if hist):
        pairs = retrieve_two_tower_scores(
            user_tower, index, histories, ages, [customer], TWO_TOWER_K, config["hist_len"]
        )[customer]
        candidates[customer] = blend_candidates(
            pairs,
            repeat_items.get(customer, []),
            popular,
            POPULAR_CANDIDATE_K,
            score_copurchase(graph, histories[customer], k=COPURCHASE_CANDIDATE_K),
        )

    root = tmp_path_factory.mktemp("offline")
    rows = [
        {"customer_idx": customer, "item_idx": record.item_idx, "label": 0}
        | {name: getattr(record, name) for name in CANDIDATE_SIGNALS}
        for customer, records in candidates.items()
        for record in records
    ]
    pq.write_table(pa.Table.from_pylist(rows, schema=CANDIDATE_SCHEMA), root / "candidates.parquet")
    features = build_candidate_features(
        spark.read.parquet(str(root / "candidates.parquet")),
        spark.read.parquet(str(serving_data.interactions)),
        spark.read.parquet(str(serving_data.items)),
        spark.read.parquet(str(serving_data.users)),
        spark.read.parquet(str(snapshot.item_stats)),
        spark.read.parquet(str(snapshot.customer_stats)),
        date.fromisoformat(SERVING_AS_OF_DATE),
    )
    features.write.parquet(str(root / "features" / SERVING_SNAPSHOT))
    return {
        "candidates": candidates,
        "split": load_ranker_split(root / "features", [SERVING_SNAPSHOT]),
        "popular": popular,
    }


@pytest.fixture(scope="module")
def ranking_dir(offline, tmp_path_factory):
    split = offline["split"]
    output_dir = tmp_path_factory.mktemp("ranking")
    fit_ranker(split.X, split.qid, RANKER_FEATURE_NAMES).save_model(output_dir / "ranker.json")
    return output_dir


@pytest.fixture(scope="module")
def bundle_dir(serving_data, retrieval_dir, ranking_dir, tmp_path_factory):
    output_dir = tmp_path_factory.mktemp("bundle")
    export_serving_bundle(
        serving_data.data_dir,
        output_dir,
        retrieval_dir,
        ranking_dir,
        n_test_customer_ids=N_TEST_CUSTOMER_IDS,
    )
    return output_dir


@pytest.fixture(scope="module")
def store(bundle_dir):
    return ArtifactStore.load(bundle_dir)


@pytest.fixture(scope="module")
def client(store):
    with TestClient(create_app(store)) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def customer_ids(serving_data):
    return {row["customer_idx"]: row["customer_id"] for row in read_rows(serving_data.users)}


@pytest.fixture(scope="module")
def article_ids(serving_data):
    return {row["item_idx"]: row["article_id"] for row in read_rows(serving_data.items)}


@pytest.fixture(scope="module")
def warm_customer_ids(offline, customer_ids):
    return [customer_ids[customer] for customer in offline["candidates"]]


@pytest.fixture(scope="module")
def cold_start_customer_id(offline, customer_ids):
    cold_start = sorted(set(customer_ids) - set(offline["candidates"]))
    return customer_ids[cold_start[0]]


@pytest.fixture(scope="module")
def popular_article_ids(offline, article_ids):
    return [article_ids[item] for item in offline["popular"]]


@pytest.fixture(scope="module")
def game_item_details(serving_data, article_ids):
    """``article_id`` -> the article's fields and serving-snapshot price as the game exporter
    shows them, with empty fields left out."""
    articles = game.load_articles(serving_data.raw_articles)
    mean_prices = {
        row["item_idx"]: row["item_mean_price"]
        for row in read_rows(serving_data.snapshot(SERVING_SNAPSHOT).item_stats)
    }
    shown = {
        article_id: {
            "article_id": article_id,
            **articles[article_id],
            "price_display": game.price_display(mean_prices.get(item)),
        }
        for item, article_id in article_ids.items()
    }
    return {
        article_id: {name: value for name, value in fields.items() if value}
        for article_id, fields in shown.items()
    }


def test_health_reports_ok(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.parametrize("k", [10, 100])
def test_warm_customers_get_offline_ranking_of_their_candidates(
    client, offline, ranking_dir, customer_ids, article_ids, k
):
    split = offline["split"]
    ranker = load_ranker(ranking_dir / "ranker.json")
    # Trees past the early-stopping best iteration must not count, offline or online.
    assert ranker.get_booster().num_boosted_rounds() > ranker.best_iteration + 1
    with xgboost_threads(None):
        scores = ranker.predict(split.X[:, model_feature_indices(ranker, split.feature_names)])
    expected = {
        customer_ids[customer]: [article_ids[item] for item in top_up(items, offline["popular"], k)]
        for customer, items in rank_candidates(split, scores).items()
    }

    responses = {
        customer_id: client.get(f"/recommend/{customer_id}", params={"k": k}).json()
        for customer_id in expected
    }

    assert {customer_id: body["items"] for customer_id, body in responses.items()} == expected
    assert {body["source"] for body in responses.values()} == {"ranked"}
    assert {body["customer_id"] for body in responses.values()} == set(expected)


def test_ranked_items_are_k_distinct_article_ids_with_leading_zeros(
    client, warm_customer_ids, article_ids
):
    response = client.get(f"/recommend/{warm_customer_ids[0]}", params={"k": 12})
    items = response.json()["items"]

    assert response.status_code == 200
    assert len(items) == len(set(items)) == 12
    assert set(items) <= set(article_ids.values())
    assert all(isinstance(item, str) and len(item) == 10 for item in items)
    assert any(item.startswith("0") for item in items)


@pytest.mark.parametrize(
    "make_id",
    [
        lambda known: "not-a-customer",
        lambda known: known + "0",
        lambda known: known[:-1],
        lambda known: known.upper(),
    ],
    ids=["unknown", "known-plus-suffix", "known-prefix", "known-uppercased"],
)
def test_unknown_customers_get_popular_items(
    client, warm_customer_ids, popular_article_ids, make_id
):
    customer_id = make_id(warm_customer_ids[0])

    body = client.get(f"/recommend/{customer_id}", params={"k": 5}).json()

    assert body == {
        "customer_id": customer_id,
        "items": popular_article_ids[:5],
        "source": "popular",
    }


def test_cold_start_customer_gets_popular_items(
    client, cold_start_customer_id, popular_article_ids
):
    body = client.get(f"/recommend/{cold_start_customer_id}", params={"k": 5}).json()

    assert body["source"] == "popular"
    assert body["items"] == popular_article_ids[:5]
    assert len(set(body["items"])) == 5


@pytest.mark.parametrize("k", [0, -5, 101])
def test_out_of_range_k_is_rejected(client, warm_customer_ids, k):
    response = client.get(f"/recommend/{warm_customer_ids[0]}", params={"k": k})

    assert response.status_code == 422


def candidate_signals(records):
    """``[len(records), 1 + len(CANDIDATE_SIGNALS)]``: each record's item and candidate signals."""
    return np.array(
        [
            [record.item_idx, *(getattr(record, name) for name in CANDIDATE_SIGNALS)]
            for record in records
        ],
        dtype=np.float64,
    )


def test_online_candidates_and_all_26_features_match_offline_bit_for_bit(
    store, offline, customer_ids
):
    online_candidates = {}
    for customer in offline["candidates"]:
        found = store.lookup_customer(customer_ids[customer])
        two_tower_pairs = store.retrieve(store.user_vector(found.hist, found.age_bucket))
        online_candidates[customer] = store.blend(two_tower_pairs, customer, found.hist)

    online_X = np.vstack(
        [
            store.build_features(customer, sorted(records, key=lambda record: record.item_idx))
            for customer, records in online_candidates.items()
        ]
    )

    for customer, records in online_candidates.items():
        np.testing.assert_array_equal(
            candidate_signals(records), candidate_signals(offline["candidates"][customer])
        )
    assert online_X.shape == (len(offline["split"].y), 26)
    np.testing.assert_array_equal(online_X, offline["split"].X)
    assert any(
        record.src_copurchase for records in online_candidates.values() for record in records
    )


def test_online_features_match_offline_spark_features(store, offline):
    split = offline["split"]
    online = np.vstack(
        [
            store.build_features(customer, sorted(records, key=lambda record: record.item_idx))
            for customer, records in offline["candidates"].items()
        ]
    )

    assert store.ranker_feature_names == RANKER_FEATURE_NAMES
    np.testing.assert_allclose(online, split.X, rtol=1e-5, equal_nan=True)


def test_missing_colour_code_never_counts_as_a_colour_match(store, offline, serving_data):
    split = offline["split"]
    blank_colour = {
        row["item_idx"] for row in read_rows(serving_data.items) if row["colour_group_idx"] == 0
    }
    # Customers who bought a blank-colour item: a plain "same code" count would be positive.
    bought_blank_colour = {
        row["customer_idx"]
        for row in read_rows(serving_data.interactions)
        if row["item_idx"] in blank_colour and row["t_dat"] < date.fromisoformat(SERVING_AS_OF_DATE)
    }
    records = {
        (customer, record.item_idx): record
        for customer, customer_records in offline["candidates"].items()
        for record in customer_records
    }
    rows = np.isin(split.customer_idx, list(bought_blank_colour)) & np.isin(
        split.item_idx, list(blank_colour)
    )
    pairs = list(zip(split.customer_idx[rows].tolist(), split.item_idx[rows].tolist(), strict=True))

    online = [
        float(store.build_features(customer, [records[(customer, item)]])[0, COLOUR_COUNT_COLUMN])
        for customer, item in pairs
    ]

    assert pairs
    assert online == split.X[rows, COLOUR_COUNT_COLUMN].tolist() == [0.0] * len(pairs)


def test_missing_attribute_code_is_zero_even_where_an_affinity_table_lists_it(store, offline):
    customer, records = next(iter(offline["candidates"].items()))
    candidate_colours = store.features.item_attributes["colour_group_idx"][
        [record.item_idx for record in records]
    ]
    listed_colour = int(candidate_colours[candidate_colours != MISSING_ATTRIBUTE_IDX][0])
    offsets = np.zeros(store.features.n_users + 2, dtype=np.int64)
    offsets[customer + 1 :] = 2
    lists_missing_code = KeyedRows(
        offsets,
        np.array([MISSING_ATTRIBUTE_IDX, listed_colour], dtype=np.int32),
        {"ci_same_colour_group_cnt": np.array([5, 7], dtype=np.int32)},
    )
    features = replace(
        store.features,
        attribute_counts=store.features.attribute_counts
        | {"cust_colour_group_counts": lists_missing_code},
    )

    counts = build_feature_matrix(features.base_signals(customer, records))[:, COLOUR_COUNT_COLUMN]

    assert MISSING_ATTRIBUTE_IDX in candidate_colours
    assert counts.tolist() == np.where(candidate_colours == listed_colour, 7.0, 0.0).tolist()


def test_ablation_ranker_reads_only_its_own_feature_columns(
    store, offline, bundle_dir, tmp_path, warm_customer_ids
):
    split = offline["split"]
    ablation_bundle = tmp_path / "bundle"
    shutil.copytree(bundle_dir, ablation_bundle)
    fit_ranker(
        split.X[:, list(ABLATION_FEATURE_INDICES)], split.qid, ABLATION_FEATURE_NAMES
    ).save_model(ablation_bundle / "ranker.json")
    customer, records = next(iter(offline["candidates"].items()))

    ablation_store = ArtifactStore.load(ablation_bundle)

    np.testing.assert_array_equal(
        ablation_store.build_features(customer, records),
        store.build_features(customer, records)[:, list(ABLATION_FEATURE_INDICES)],
    )
    assert ablation_store.recommend(warm_customer_ids[0], 10).source == "ranked"


def test_store_rejects_a_user_tower_for_another_catalogue(store):
    dim = store.user_tower.item_emb.embedding_dim
    n_age_buckets = store.user_tower.age_emb.num_embeddings - 1
    other_catalogue = UserTower(
        torch.nn.Embedding(store.features.n_items + 2, dim), n_age_buckets, dim
    )

    with pytest.raises(ValueError, match="user tower knows"):
        ArtifactStore(store.features, other_catalogue, store.hist_len, store.index, store.ranker)


def test_bundle_lists_known_warm_and_cold_start_customers_for_load_tests(
    bundle_dir, warm_customer_ids, cold_start_customer_id, customer_ids
):
    listed = (bundle_dir / TEST_CUSTOMER_IDS_FILE).read_text().split()
    cold_start = set(customer_ids.values()) - set(warm_customer_ids)

    assert len(listed) == len(set(listed)) == N_TEST_CUSTOMER_IDS
    assert set(listed) <= set(customer_ids.values())
    assert set(listed) & set(warm_customer_ids)
    assert set(listed) & cold_start


def test_bundle_metadata_describes_snapshot_and_models(bundle_dir, serving_data, ranking_dir):
    metadata = json.loads((bundle_dir / "bundle_metadata.json").read_text())
    data_metadata = json.loads(serving_data.metadata.read_text())

    assert metadata["snapshot"] == SERVING_SNAPSHOT
    assert metadata["as_of"] == SERVING_AS_OF_DATE
    assert (metadata["n_items"], metadata["n_users"]) == (
        data_metadata["n_items"],
        data_metadata["n_users"],
    )
    assert metadata["hist_len"] == RETRIEVAL_CONFIG.hist_len
    assert metadata["feature_names"] == list(RANKER_FEATURE_NAMES)
    assert metadata["ranker_source"] == str(ranking_dir)
    copurchase = read_rows(serving_data.snapshot(SERVING_SNAPSHOT).copurchase)
    assert metadata["candidate_sources"] == {
        "two_tower_k": TWO_TOWER_K,
        "copurchase_k": COPURCHASE_CANDIDATE_K,
        "popular_k": POPULAR_CANDIDATE_K,
    }
    assert metadata["n_copurchase_edges"] == len(copurchase) > 0
    assert metadata["n_copurchase_seed_items"] == len({row["seed_item_idx"] for row in copurchase})
    assert metadata["n_named_items"] == data_metadata["n_items"]


def test_export_requires_the_serving_affinity_tables(
    serving_data, retrieval_dir, ranking_dir, tmp_path
):
    data_dir = tmp_path / "data"
    shutil.copytree(serving_data.data_dir, data_dir)
    shutil.rmtree(DataPaths(data_dir).snapshot(SERVING_SNAPSHOT).root / "customer_item_stats")

    with pytest.raises(FileNotFoundError, match="export-serving-affinities"):
        export_serving_bundle(data_dir, tmp_path / "bundle", retrieval_dir, ranking_dir)
    assert not (tmp_path / "bundle").exists()


def test_export_requires_the_serving_copurchase_table(
    serving_data, retrieval_dir, ranking_dir, tmp_path
):
    data_dir = tmp_path / "data"
    shutil.copytree(serving_data.data_dir, data_dir)
    shutil.rmtree(DataPaths(data_dir).snapshot(SERVING_SNAPSHOT).copurchase)

    with pytest.raises(FileNotFoundError, match="--only-copurchase"):
        export_serving_bundle(data_dir, tmp_path / "bundle", retrieval_dir, ranking_dir)
    assert not (tmp_path / "bundle").exists()


def test_export_without_raw_articles_keeps_item_ids_and_prices(
    serving_data, retrieval_dir, ranking_dir, store, warm_customer_ids, tmp_path
):
    data_dir = tmp_path / "data"
    shutil.copytree(serving_data.data_dir, data_dir)
    DataPaths(data_dir).raw_articles.unlink()

    metadata = export_serving_bundle(data_dir, tmp_path / "bundle", retrieval_dir, ranking_dir)

    items = store.recommend(warm_customer_ids[0], 10).items
    details = ArtifactStore.load(tmp_path / "bundle").item_details(items)
    assert metadata["n_named_items"] == 0
    assert details == [named | dict.fromkeys(ARTICLE_FIELDS) for named in store.item_details(items)]
    assert all(detail["price_display"] for detail in details)


@pytest.mark.parametrize(
    ("mean_price", "expected"),
    [(0.0508305, "$29.99"), (0.0169322, "$9.99"), (None, None), (float("nan"), None)],
)
def test_price_display_scales_kaggle_prices_back_to_retail_prices(mean_price, expected):
    assert price_display(mean_price) == expected


def test_home_page_is_html_wired_to_the_api_that_loads_only_its_own_files(client):
    response = client.get("/")

    resources = re.findall(r'<(?:script|link|img)\b[^>]*\b(?:src|href)="([^"]+)"', response.text)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "/customers/sample" in response.text
    assert "include_timings=true" in response.text
    assert resources
    assert [url for url in resources if "//" in url] == []


def test_customer_sample_lists_known_warm_and_cold_start_customers(
    client, warm_customer_ids, customer_ids
):
    cold_start = set(customer_ids.values()) - set(warm_customer_ids)

    first, second = client.get("/customers/sample"), client.get("/customers/sample")

    body = first.json()
    assert first.status_code == 200
    assert body == second.json()
    assert len(body["warm"]) == len(set(body["warm"])) == 12
    assert set(body["warm"]) <= set(warm_customer_ids)
    assert set(body["cold_start"]) == cold_start
    assert {client.get(f"/recommend/{cid}").json()["source"] for cid in body["warm"]} == {"ranked"}
    assert {client.get(f"/recommend/{cid}").json()["source"] for cid in body["cold_start"]} == {
        "popular"
    }


@pytest.mark.parametrize("limit", [0, 51])
def test_out_of_range_sample_limit_is_rejected(client, limit):
    assert client.get("/customers/sample", params={"limit": limit}).status_code == 422


def test_include_timings_reports_every_step_and_the_total_of_a_ranked_request(
    client, warm_customer_ids
):
    url = f"/recommend/{warm_customer_ids[0]}"

    timed = client.get(url, params={"k": 5, "include_timings": "true"}).json()
    untimed = client.get(url, params={"k": 5}).json()

    timings = timed["timings_ms"]
    assert timed["source"] == "ranked"
    assert list(timings) == [*REQUEST_STEPS, "total"]
    assert min(timings.values()) >= 0
    assert timings["total"] >= sum(timings[step] for step in REQUEST_STEPS)
    assert "timings_ms" not in untimed
    assert untimed["items"] == timed["items"]


def test_popular_request_timings_cover_only_the_history_lookup(client):
    body = client.get("/recommend/not-a-customer", params={"include_timings": "true"}).json()

    assert body["source"] == "popular"
    assert list(body["timings_ms"]) == ["lookup_history", "total"]


@pytest.mark.parametrize(
    "metadata_param", [{}, {"include_metadata": "false"}], ids=["default", "false"]
)
def test_recommendations_leave_out_item_details_unless_requested(
    client, warm_customer_ids, metadata_param
):
    url = f"/recommend/{warm_customer_ids[0]}"

    plain = client.get(url, params={"k": 5, **metadata_param}).json()
    detailed = client.get(url, params={"k": 5, "include_metadata": "true"}).json()

    assert "item_details" not in plain
    assert plain["items"] == detailed["items"]


@pytest.mark.parametrize("source", ["ranked", "popular"])
def test_item_details_describe_every_recommended_article_in_order(
    client, warm_customer_ids, cold_start_customer_id, game_item_details, source
):
    customer_id = {"ranked": warm_customer_ids[0], "popular": cold_start_customer_id}[source]

    body = client.get(
        f"/recommend/{customer_id}", params={"k": 12, "include_metadata": "true"}
    ).json()

    details = body["item_details"]
    assert body["source"] == source
    assert len(body["items"]) == 12
    assert details == [game_item_details[article_id] for article_id in body["items"]]
    assert {field for detail in details for field in detail} == set(ItemDetail.model_fields)


def test_bundle_without_item_metadata_serves_bare_article_ids_as_details(
    bundle_dir, store, warm_customer_ids, tmp_path
):
    old_bundle = tmp_path / "bundle"
    shutil.copytree(bundle_dir, old_bundle)
    (old_bundle / ITEM_METADATA_FILE).unlink()

    with TestClient(create_app(ArtifactStore.load(old_bundle))) as old_client:
        body = old_client.get(
            f"/recommend/{warm_customer_ids[0]}", params={"include_metadata": "true"}
        ).json()

    assert body["items"] == store.recommend(warm_customer_ids[0], 10).items
    assert body["item_details"] == [{"article_id": article_id} for article_id in body["items"]]


def test_app_loads_the_bundle_named_by_the_environment(
    bundle_dir, store, warm_customer_ids, monkeypatch
):
    monkeypatch.setenv("SERVING_BUNDLE_DIR", str(bundle_dir))
    for name in ("MLFLOW_RETRIEVAL_MODEL", "MLFLOW_RANKER_MODEL"):
        monkeypatch.delenv(name, raising=False)

    with TestClient(create_app()) as env_client:
        body = env_client.get(f"/recommend/{warm_customer_ids[0]}").json()

    assert body["items"] == store.recommend(warm_customer_ids[0], 10).items


@pytest.mark.parametrize(
    "environ",
    [
        {"MLFLOW_TRACKING_URI": "sqlite:///x.db", "MLFLOW_RETRIEVAL_MODEL": RETRIEVER_NAME},
        {"MLFLOW_RETRIEVAL_MODEL": RETRIEVER_NAME, "MLFLOW_RANKER_MODEL": RANKER_NAME},
    ],
    ids=["one-model-name", "no-tracking-uri"],
)
def test_partial_registry_configuration_is_an_error(bundle_dir, environ):
    with pytest.raises(ValueError, match="MLFLOW_TRACKING_URI, MLFLOW_RETRIEVAL_MODEL"):
        load_store_from_env({"SERVING_BUNDLE_DIR": str(bundle_dir), **environ})


@pytest.fixture(scope="module")
def registry(retrieval_dir, ranking_dir, offline, bundle_dir, tmp_path_factory):
    """Both fixture models registered in a throwaway MLflow DB, and a bundle directory holding
    only the feature store and item metadata, so a store built from it can only get its models
    from MLflow."""
    root = tmp_path_factory.mktemp("registry")
    features_only = root / "features_only"
    features_only.mkdir()
    for name in (FEATURE_STORE_FILE, ITEM_METADATA_FILE):
        shutil.copy(bundle_dir / name, features_only / name)
    with mlflow_sandbox(root) as tracking_uri:
        with mlflow_run(tracking_uri, "serving", "register-serving-models"):
            register_retrieval_model(retrieval_dir, RETRIEVER_NAME, TWO_TOWER_K)
            register_ranker_model(
                load_ranker(ranking_dir / "ranker.json"), offline["split"].X, RANKER_NAME
            )
        yield {"tracking_uri": tracking_uri, "root": root, "features_only": features_only}


def test_registry_models_recommend_like_the_bundle(registry, store, warm_customer_ids):
    registry_store = ArtifactStore.from_mlflow(
        registry["features_only"], registry["tracking_uri"], RETRIEVER_NAME, RANKER_NAME
    )

    assert registry_store.retrieval_source == f"models:/{RETRIEVER_NAME}/1"
    assert registry_store.ranker_source == f"models:/{RANKER_NAME}/1"
    assert [registry_store.recommend(cid, 10).items for cid in warm_customer_ids] == [
        store.recommend(cid, 10).items for cid in warm_customer_ids
    ]


def test_registry_store_serves_the_bundle_item_metadata(registry, store, warm_customer_ids):
    items = store.recommend(warm_customer_ids[0], 10).items

    registry_store = ArtifactStore.from_mlflow(
        registry["features_only"], registry["tracking_uri"], RETRIEVER_NAME, RANKER_NAME
    )

    details = registry_store.item_details(items)
    assert details == store.item_details(items)
    assert all(detail["prod_name"] for detail in details)


def test_app_serves_registry_models_named_by_the_environment(
    registry, store, warm_customer_ids, monkeypatch
):
    monkeypatch.setenv("SERVING_BUNDLE_DIR", str(registry["features_only"]))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", registry["tracking_uri"])
    monkeypatch.setenv("MLFLOW_RETRIEVAL_MODEL", RETRIEVER_NAME)
    monkeypatch.setenv("MLFLOW_RANKER_MODEL", RANKER_NAME)
    monkeypatch.setenv("MLFLOW_RANKER_VERSION", "1")

    with TestClient(create_app()) as env_client:
        body = env_client.get(f"/recommend/{warm_customer_ids[0]}").json()

    assert body["items"] == store.recommend(warm_customer_ids[0], 10).items


def serve_in_lean_interpreter(customer_id, environ, cwd, blocked):
    """The response body of one request served by ``create_app()`` in a fresh interpreter in
    which the ``blocked`` packages cannot be imported, as if they were not installed."""
    result = subprocess.run(
        [sys.executable, "-c", LEAN_SERVING_SCRIPT, ",".join(blocked), customer_id],
        capture_output=True,
        text=True,
        cwd=cwd,
        env={**os.environ, **environ, "PYTHONPATH": str(PROJECT_ROOT)},
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.splitlines()[-1])


def test_bundle_serving_runs_without_spark_pandas_sklearn_or_mlflow(
    bundle_dir, store, warm_customer_ids, tmp_path
):
    environ = {
        "SERVING_BUNDLE_DIR": str(bundle_dir),
        "MLFLOW_RETRIEVAL_MODEL": "",
        "MLFLOW_RANKER_MODEL": "",
    }

    body = serve_in_lean_interpreter(
        warm_customer_ids[0], environ, tmp_path, (*NOT_IN_SERVING_IMAGE, "mlflow")
    )

    assert body["source"] == "ranked"
    assert body["items"] == store.recommend(warm_customer_ids[0], 5).items


def test_registry_serving_runs_without_spark_pandas_or_sklearn(registry, store, warm_customer_ids):
    environ = {
        "SERVING_BUNDLE_DIR": str(registry["features_only"]),
        "MLFLOW_TRACKING_URI": registry["tracking_uri"],
        "MLFLOW_RETRIEVAL_MODEL": RETRIEVER_NAME,
        "MLFLOW_RANKER_MODEL": RANKER_NAME,
    }

    body = serve_in_lean_interpreter(
        warm_customer_ids[0], environ, registry["root"], NOT_IN_SERVING_IMAGE
    )

    assert body["source"] == "ranked"
    assert body["items"] == store.recommend(warm_customer_ids[0], 5).items


def test_benchmark_reports_mean_p50_and_p95_of_every_step(bundle_dir, tmp_path, capsys):
    output = tmp_path / "step_latency.json"

    benchmark_main(
        [
            "--bundle-dir",
            str(bundle_dir),
            "--n-requests",
            "20",
            "--n-warmup",
            "2",
            "--output",
            str(output),
        ]
    )

    report = json.loads(output.read_text())
    steps = report["steps"]
    assert list(steps) == [*REQUEST_STEPS, "total"]
    assert all(
        set(stats) == {"mean_ms", "p50_ms", "p95_ms"} and min(stats.values()) >= 0
        for stats in steps.values()
    )
    assert steps["total"]["mean_ms"] >= sum(steps[name]["mean_ms"] for name in REQUEST_STEPS)
    assert report["n_requests"] == 20
    assert "| total |" in capsys.readouterr().out


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
CHART_SUMMARY = {
    "test_ndcg_at_10": {
        "values": {"Popularity": 0.0145, "Repeat + Pop": 0.0368, "Two-Stage": 0.0437},
        "highlight": ["Two-Stage"],
        "lift_reference": "Repeat + Pop",
    },
    "val_recall_at_100": {"values": {"dim=64": 0.0497, "Blended candidates": 0.1101}},
    "step_latency": {
        "lookup_history": {"p50_ms": 0.006, "p95_ms": 0.007},
        "faiss_search": {"p50_ms": 0.84, "p95_ms": 0.9},
        "total": {"p50_ms": 1.44, "p95_ms": 1.53},
    },
    "http_latency": {
        "Local Uvicorn": {"p50_ms": 4, "p95_ms": 8, "p99_ms": 13, "requests_per_s": 158.0},
        "Docker": {"p50_ms": 5, "p95_ms": 9, "p99_ms": 15, "requests_per_s": 150.0},
    },
}


def png_size(path):
    """``(width, height)`` from a PNG's IHDR chunk, after checking its signature."""
    data = path.read_bytes()
    assert data.startswith(PNG_SIGNATURE)
    return struct.unpack(">II", data[16:24])


def test_charts_cli_renders_results_and_latency_charts_at_200_dpi(tmp_path):
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(json.dumps(CHART_SUMMARY))

    charts_main(["--summary-json", str(summary_path), "--output-dir", str(tmp_path / "docs")])

    assert png_size(tmp_path / "docs" / "results_comparison.png") == (2600, 1120)
    assert png_size(tmp_path / "docs" / "latency_breakdown.png") == (2600, 1040)


def test_charts_render_a_single_load_test_run(tmp_path):
    summary = CHART_SUMMARY | {"http_latency": {"Docker": CHART_SUMMARY["http_latency"]["Docker"]}}

    paths = generate_charts(summary, tmp_path)

    assert [path.name for path in paths] == ["results_comparison.png", "latency_breakdown.png"]
    assert all(png_size(path)[0] == 2600 for path in paths)


@pytest.mark.parametrize(
    "broken",
    [
        {"test_ndcg_at_10": {"values": {"Popularity": 0.0145}, "highlight": ["Two-Stage"]}},
        {"step_latency": {"faiss_search": {"p50_ms": 0.84, "p95_ms": 0.9}}},
        {"http_latency": {}},
    ],
    ids=["unknown-highlight", "no-total-step", "no-load-test-run"],
)
def test_charts_reject_an_invalid_summary_before_writing(tmp_path, broken):
    with pytest.raises(ValueError, match="invalid chart summary"):
        generate_charts(CHART_SUMMARY | broken, tmp_path / "docs")
    assert not (tmp_path / "docs").exists()
