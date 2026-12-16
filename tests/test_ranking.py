import json
import math
import shutil
import subprocess
import sys
from collections import defaultdict
from contextlib import contextmanager
from datetime import date
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from common.config import COPURCHASE_CANDIDATE_K, TARGET_WEEKS, DataPaths
from common.features import (
    ABLATION_EXCLUDE_FEATURES,
    ATTRIBUTE_AFFINITIES,
    BASE_SIGNAL_NAMES,
    CUSTOMER_ITEM_STATS_TABLE,
    ITEM_ATTRIBUTE_FEATURES,
    MISSING_DAYS_SINCE,
    RANKER_FEATURE_NAMES,
    build_feature_matrix,
)
from evaluation.baselines import load_ground_truth, load_popular_items, load_user_histories
from pipelines.features import run_features
from ranking.candidates import (
    CANDIDATE_METRICS_FILE,
    CANDIDATE_SCHEMA,
    POPULAR_CANDIDATE_K,
    blend_candidates,
    generate_candidates_for_week,
)
from ranking.copurchase import load_copurchase_graph, score_copurchase
from ranking.features import (
    CANDIDATE_SIGNALS,
    RankerSplit,
    export_serving_affinities,
    load_ranker_split,
    run_ranker_features,
)
from ranking.train import (
    RankerConfig,
    evaluate_test_split,
    load_ranker,
    rank_candidates,
    score_and_evaluate,
    train_ranker,
    xgboost_threads,
)
from ranking.train import main as train_main
from retrieval.dataset import load_metadata
from retrieval.train import TrainConfig, train_retrieval

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_WEEKS = ("ranker_w1", "ranker_w2", "ranker_w3", "ranker_w4")
FIXTURE_TWO_TOWER_K = 20
FIXTURE_RETRIEVAL_CONFIG = TrainConfig(dim=8, batch_size=32, epochs=1, device="cpu")
FIXTURE_RANKER_CONFIG = RankerConfig(n_estimators=20, max_depth=4, early_stopping_rounds=5)
REGISTERED_NAME = "xgboost_ranker"
CI_FEATURES = (
    "ci_buy_cnt",
    "ci_days_since_last",
    "ci_same_product_code_cnt",
    "ci_same_product_type_cnt",
    "ci_same_colour_group_cnt",
)
ABLATION_NAMES = [name for name in RANKER_FEATURE_NAMES if name not in ABLATION_EXCLUDE_FEATURES]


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


def sources(record):
    """The record's source flags in candidate order: two-tower, co-purchase, repeat, popular."""
    return record.src_two_tower, record.src_copurchase, record.src_repeat, record.src_popular


def test_blend_orders_two_tower_then_new_repeat_then_new_popular_items():
    records = blend_candidates(
        [(5, 0.9), (7, 0.8), (3, 0.7)], repeat_items=[7, 11], popular_items=[3, 11, 12, 5, 13]
    )

    assert [record.item_idx for record in records] == [5, 7, 3, 11, 12, 13]


def test_blend_flags_every_source_that_produced_an_item():
    records = blend_candidates(
        [(5, 0.9), (7, 0.8), (3, 0.7)],
        repeat_items=[7, 11],
        popular_items=[3, 11, 12, 5, 13],
        popular_k=4,
    )

    assert {record.item_idx: sources(record) for record in records} == {
        5: (1, 0, 0, 1),
        7: (1, 0, 1, 0),
        3: (1, 0, 0, 1),
        11: (0, 0, 1, 1),
        12: (0, 0, 0, 1),
    }


def test_blend_ranks_two_tower_items_from_one_and_leaves_others_without_scores():
    records = blend_candidates([(5, 0.9), (7, 0.8)], repeat_items=[11], popular_items=[])

    assert [(r.item_idx, r.tt_score, r.tt_rank) for r in records[:2]] == [
        (5, 0.9, 1.0),
        (7, 0.8, 2.0),
    ]
    assert records[2].item_idx == 11
    assert math.isnan(records[2].tt_score)
    assert math.isnan(records[2].tt_rank)


def test_blend_keeps_first_score_of_repeated_two_tower_item_and_drops_padding():
    records = blend_candidates(
        [(5, 0.9), (0, 0.85), (5, 0.8), (7, 0.7)], repeat_items=[0], popular_items=[0, 7]
    )

    assert [(r.item_idx, r.tt_score, r.tt_rank, sources(r)) for r in records] == [
        (5, 0.9, 1.0, (1, 0, 0, 0)),
        (7, 0.7, 2.0, (1, 0, 0, 1)),
    ]


def test_blend_gives_cold_start_customer_only_unscored_popular_items():
    records = blend_candidates([], repeat_items=[], popular_items=list(range(1, 41)))

    assert [record.item_idx for record in records] == list(range(1, POPULAR_CANDIDATE_K + 1))
    assert {sources(record) for record in records} == {(0, 0, 0, 1)}
    assert all(math.isnan(r.tt_score) and math.isnan(r.tt_rank) for r in records)
    assert all(math.isnan(r.co_score) and math.isnan(r.co_rank) for r in records)


def test_blend_puts_unseen_copurchase_items_between_two_tower_and_repeat_items():
    records = blend_candidates(
        [(5, 0.9), (7, 0.8)],
        repeat_items=[7, 11, 9],
        popular_items=[3, 12, 9],
        copurchase_pairs=[(9, 0.6), (5, 0.5), (3, 0.4)],
    )

    assert [record.item_idx for record in records] == [5, 7, 9, 3, 11, 12]


def test_blend_ranks_distinct_copurchase_items_and_flags_every_overlapping_source():
    records = blend_candidates(
        [(5, 0.9)],
        repeat_items=[9],
        popular_items=[3, 12],
        copurchase_pairs=[(0, 0.7), (9, 0.6), (5, 0.5), (9, 0.45), (3, 0.4)],
    )

    by_item = {record.item_idx: record for record in records}
    assert {
        item: (record.co_score, record.co_rank, sources(record))
        for item, record in by_item.items()
        if item != 12
    } == {
        5: (0.5, 2.0, (1, 1, 0, 0)),
        9: (0.6, 1.0, (0, 1, 1, 0)),
        3: (0.4, 3.0, (0, 1, 0, 1)),
    }
    assert sources(by_item[12]) == (0, 0, 0, 1)
    assert math.isnan(by_item[12].co_score) and math.isnan(by_item[12].co_rank)


# (seed, neighbour, co_score, co_rank), deliberately not in rank order. Seed 2's neighbours tie.
COPURCHASE_ROWS = [(2, 7, 0.3, 1), (1, 6, 0.2, 2), (1, 5, 0.4, 1), (2, 5, 0.3, 2), (3, 8, 0.9, 1)]
COPURCHASE_TABLE_SCHEMA = pa.schema(
    [
        ("seed_item_idx", pa.int32()),
        ("neighbor_item_idx", pa.int32()),
        ("co_score", pa.float32()),
        ("co_rank", pa.int32()),
    ]
)


def write_copurchase(path, rows):
    path.mkdir(parents=True)
    columns = zip(*rows, strict=True) if rows else ([],) * 4
    table = pa.table(dict(zip(COPURCHASE_TABLE_SCHEMA.names, columns, strict=True)))
    pq.write_table(table.cast(COPURCHASE_TABLE_SCHEMA), path / "part-00000.parquet")
    return path


@pytest.fixture
def copurchase_graph(tmp_path):
    return load_copurchase_graph(write_copurchase(tmp_path / "copurchase", COPURCHASE_ROWS), 10)


def test_copurchase_graph_lists_each_seeds_neighbours_in_rank_order(copurchase_graph):
    # Rows 0..10: seed 1 owns entries 0-1, seed 2 entries 2-3, seed 3 entry 4.
    assert copurchase_graph.n_items == 10
    assert copurchase_graph.offsets.tolist() == [0, 0, 2, 4, 5, 5, 5, 5, 5, 5, 5, 5]
    assert copurchase_graph.neighbors.tolist() == [5, 6, 7, 5, 8]
    assert copurchase_graph.scores.tolist() == pytest.approx([0.4, 0.2, 0.3, 0.3, 0.9])


def test_score_copurchase_weights_each_seed_by_decay_to_its_position(copurchase_graph):
    scored = score_copurchase(copurchase_graph, [1, 2], decay=0.5)

    # Item 5 gets 0.4 from seed 1 and 0.5 * 0.3 from seed 2.
    assert scored == [(5, pytest.approx(0.55)), (6, pytest.approx(0.2)), (7, pytest.approx(0.15))]


def test_score_copurchase_breaks_score_ties_by_item_idx(copurchase_graph):
    assert score_copurchase(copurchase_graph, [2]) == [
        (5, pytest.approx(0.3)),
        (7, pytest.approx(0.3)),
    ]


def test_score_copurchase_uses_the_first_distinct_seeds_and_keeps_the_top_k(copurchase_graph):
    scored = score_copurchase(copurchase_graph, [0, 1, 1, 2, 3], k=2, decay=0.5, max_seeds=2)

    # Padding and the repeated 1 are skipped, so seeds are 1 and 2; seed 3 is past max_seeds.
    assert scored == [(5, pytest.approx(0.55)), (6, pytest.approx(0.2))]


@pytest.mark.parametrize("seed_items", [[], [0, 0], [4]], ids=["cold-start", "padding", "no-pairs"])
def test_score_copurchase_without_known_pairs_gives_no_candidates(copurchase_graph, seed_items):
    assert score_copurchase(copurchase_graph, seed_items) == []


@pytest.mark.parametrize(
    "kwargs",
    [{"seed_items": [11]}, {"seed_items": [1], "k": -1}, {"seed_items": [1], "decay": 0.0}],
    ids=["seed-outside-catalogue", "negative-k", "zero-decay"],
)
def test_score_copurchase_rejects_invalid_arguments(copurchase_graph, kwargs):
    with pytest.raises(ValueError):
        score_copurchase(copurchase_graph, **kwargs)


def test_copurchase_graph_rejects_a_repeated_pair(tmp_path):
    path = write_copurchase(tmp_path / "copurchase", [(1, 5, 0.4, 1), (1, 5, 0.3, 2)])

    with pytest.raises(ValueError, match="unique"):
        load_copurchase_graph(path, 10)


def test_missing_copurchase_table_names_the_backfill_command(tmp_path):
    with pytest.raises(FileNotFoundError, match="--only-copurchase"):
        load_copurchase_graph(tmp_path / "copurchase", 10)


class FirstColumnScorer:
    def predict(self, X):
        return X[:, 0]


def make_split(rows):
    """A one-week ``RankerSplit`` from ``(customer_idx, item_idx, score)`` rows sorted by
    customer then item; the score is the first feature column."""
    customers = np.array([customer for customer, _, _ in rows], dtype=np.int64)
    X = np.zeros((len(rows), len(RANKER_FEATURE_NAMES)), dtype=np.float32)
    X[:, 0] = [score for _, _, score in rows]
    return RankerSplit(
        X=X,
        y=np.zeros(len(rows), dtype=np.int32),
        customer_idx=customers,
        item_idx=np.array([item for _, item, _ in rows], dtype=np.int64),
        qid=np.unique(customers, return_inverse=True)[1].astype(np.int64),
        feature_names=RANKER_FEATURE_NAMES,
    )


def test_rank_candidates_orders_by_score_then_item_idx():
    split = make_split([(1, 10, 0.2), (1, 11, 0.9), (1, 12, 0.9), (2, 13, 0.5)])

    ranked = rank_candidates(split, split.X[:, 0])

    assert ranked == {1: [11, 12, 10], 2: [13]}


def test_score_and_evaluate_scores_every_customer_and_falls_back_to_popular():
    split = make_split([(1, 10, 0.9), (1, 11, 0.2), (2, 13, 0.5)])
    # Customer 1's purchase is ranked second, behind a candidate; customer 3 has no candidates
    # and is served the popular items.
    ground_truth = {1: {11}, 2: {13}, 3: {40}}

    metrics = score_and_evaluate(FirstColumnScorer(), split, ground_truth, popular_items=[40, 41])

    assert metrics == pytest.approx(
        {
            "n_customers": 3,
            "recall@100": 1.0,
            "ndcg@10": (1 / math.log2(3) + 1 + 1) / 3,
            "n_without_candidates": 1,
        }
    )


def test_score_and_evaluate_ranks_ranked_candidates_above_popular_top_up():
    split = make_split([(1, 10, 0.9)])

    metrics = score_and_evaluate(FirstColumnScorer(), split, {1: {41}}, popular_items=[41, 10])

    # Recommendations are [10, 41]: the popular item fills in after the candidate.
    assert metrics["ndcg@10"] == pytest.approx(1 / math.log2(3))


INTERACTIONS_SCHEMA = "customer_idx INT, item_idx INT, t_dat DATE, price FLOAT, channel INT"
ITEMS_SCHEMA = (
    "item_idx INT, product_code_idx INT, product_type_idx INT, colour_group_idx INT, "
    "department_idx INT, index_group_idx INT, garment_group_idx INT"
)
# Val week starts 2020-09-09. Columns: item_idx, product_code, product_type, colour_group.
# Item 20 is the canary, bought by customer 1 exactly on the week start; items 12 and 21 have a
# missing (0) product code and item 11 and 21 a missing colour group.
CANARY_ITEMS = [(10, 1, 1, 1), (11, 1, 2, 0), (12, 0, 2, 2), (13, 1, 3, 1), (20, 1, 1, 1)]
CANARY_ITEMS += [(21, 0, 3, 0)]
CANARY_INTERACTIONS = [
    (1, 10, "2020-09-05"),
    (1, 11, "2020-08-20"),
    (1, 12, "2020-01-15"),
    (1, 20, "2020-09-09"),
    (1, 10, "2020-09-12"),
    (2, 12, "2020-09-01"),
]
CANARY_CANDIDATES = [(1, 10, 1), (1, 13, 0), (1, 20, 1), (1, 21, 0), (2, 12, 0), (2, 21, 0)]


@pytest.fixture(scope="module")
def canary_data(spark, tmp_path_factory):
    paths = DataPaths(tmp_path_factory.mktemp("ranking_canary"))
    interactions = [
        (customer, item, date.fromisoformat(day), 0.01, 1)
        for customer, item, day in CANARY_INTERACTIONS
    ]
    spark.createDataFrame(interactions, INTERACTIONS_SCHEMA).write.parquet(str(paths.interactions))
    items = [(item, code, kind, colour, 1, 1, 1) for item, code, kind, colour in CANARY_ITEMS]
    spark.createDataFrame(items, ITEMS_SCHEMA).write.parquet(str(paths.items))
    spark.createDataFrame([(1, 3), (2, 0)], "customer_idx INT, age_bucket INT").write.parquet(
        str(paths.users)
    )
    run_features(spark, paths.data_dir, weeks=["val"], include_serving=False)
    candidates = pa.table(
        {
            "customer_idx": [customer for customer, _, _ in CANARY_CANDIDATES],
            "item_idx": [item for _, item, _ in CANARY_CANDIDATES],
            "tt_score": [math.nan] * len(CANARY_CANDIDATES),
            "tt_rank": [math.nan] * len(CANARY_CANDIDATES),
            "src_two_tower": [0] * len(CANARY_CANDIDATES),
            "co_score": [math.nan] * len(CANARY_CANDIDATES),
            "co_rank": [math.nan] * len(CANARY_CANDIDATES),
            "src_copurchase": [0] * len(CANARY_CANDIDATES),
            "src_repeat": [0] * len(CANARY_CANDIDATES),
            "src_popular": [1] * len(CANARY_CANDIDATES),
            "label": [label for _, _, label in CANARY_CANDIDATES],
        },
        schema=CANDIDATE_SCHEMA,
    )
    (paths.candidates / "val").mkdir(parents=True)
    pq.write_table(candidates, paths.candidates / "val" / "part-00000.parquet")
    run_ranker_features(spark, paths.data_dir, splits=["val"])
    return paths


@pytest.fixture(scope="module")
def canary_ci_features(canary_data):
    split = load_ranker_split(canary_data.ranker_features, ["val"])
    columns = [RANKER_FEATURE_NAMES.index(name) for name in CI_FEATURES]
    return {
        (customer, item): tuple(row.tolist())
        for customer, item, row in zip(
            split.customer_idx.tolist(), split.item_idx.tolist(), split.X[:, columns], strict=True
        )
    }


def test_customer_item_features_ignore_purchases_from_week_start_on(canary_ci_features):
    # Columns: buy count, days since last purchase, same product code / type / colour counts.
    assert {pair: canary_ci_features[pair] for pair in [(1, 10), (1, 13), (1, 20)]} == {
        (1, 10): (1, 4, 2, 1, 1),
        (1, 13): (0, MISSING_DAYS_SINCE, 2, 0, 1),
        (1, 20): (0, MISSING_DAYS_SINCE, 2, 1, 1),
    }


def test_missing_attribute_code_never_matches_another_missing_code(canary_ci_features):
    assert {pair: canary_ci_features[pair] for pair in [(1, 21), (2, 12), (2, 21)]} == {
        (1, 21): (0, MISSING_DAYS_SINCE, 0, 0, 0),
        (2, 12): (1, 8, 0, 1, 1),
        (2, 21): (0, MISSING_DAYS_SINCE, 0, 0, 0),
    }


def test_exported_affinities_cover_only_requested_customers_before_as_of(
    spark, canary_data, tmp_path
):
    counts = export_serving_affinities(
        spark, canary_data.data_dir, output_dir=tmp_path, as_of="2020-09-09", customer_idxs=[1]
    )

    ci_stats = sorted(
        (row["customer_idx"], row["item_idx"], row["ci_buy_cnt"])
        for row in read_rows(tmp_path / CUSTOMER_ITEM_STATS_TABLE)
    )
    code_counts = read_rows(tmp_path / "cust_product_code_counts")
    assert ci_stats == [(1, 10, 1), (1, 11, 1), (1, 12, 1)]
    assert code_counts == [
        {"customer_idx": 1, "product_code_idx": 1, "ci_same_product_code_cnt": 2}
    ]
    assert counts[CUSTOMER_ITEM_STATS_TABLE] == 3


def test_serving_export_defaults_to_the_serving_snapshot_date(spark, canary_data):
    with pytest.raises(ValueError, match="output_dir"):
        export_serving_affinities(spark, canary_data.data_dir, as_of="2020-09-09")


@pytest.fixture(scope="module")
def pipeline(spark, fixture_data, tmp_path_factory):
    """Fixture data run through a tiny retrieval model, candidates and ranker features."""
    root = tmp_path_factory.mktemp("ranking_pipeline")
    train_retrieval(
        fixture_data.data_dir, root / "retrieval", FIXTURE_RETRIEVAL_CONFIG, tracking_uri=None
    )
    candidate_metrics = {
        split: generate_candidates_for_week(
            fixture_data.data_dir,
            root / "retrieval",
            split,
            output_dir=root / "candidates",
            two_tower_k=FIXTURE_TWO_TOWER_K,
        )
        for split in TARGET_WEEKS
    }
    feature_counts = run_ranker_features(
        spark,
        fixture_data.data_dir,
        candidates_dir=root / "candidates",
        output_dir=root / "features",
    )
    return {
        "root": root,
        "candidates_dir": root / "candidates",
        "feature_dir": root / "features",
        "candidate_metrics": candidate_metrics,
        "feature_counts": feature_counts,
    }


def cold_start_customers(data_paths, split):
    snapshot = data_paths.snapshot(split)
    with_history = {
        customer for customer, hist in load_user_histories(snapshot, "hist").items() if hist
    }
    return set(load_ground_truth(snapshot)) - with_history


@pytest.mark.parametrize("split", ["val", "test"])
def test_candidates_cover_every_customer_and_cold_start_gets_only_popular(
    pipeline, fixture_data, split
):
    rows = read_rows(pipeline["candidates_dir"] / split)
    cold_start = cold_start_customers(fixture_data, split)
    cold_rows = [row for row in rows if row["customer_idx"] in cold_start]

    assert {row["customer_idx"] for row in rows} == set(
        load_ground_truth(fixture_data.snapshot(split))
    )
    assert cold_start
    assert pipeline["candidate_metrics"][split]["n_cold_start"] == len(cold_start)
    assert {row["customer_idx"] for row in cold_rows} == cold_start
    assert {
        (row["src_two_tower"], row["src_copurchase"], row["src_repeat"], row["src_popular"])
        for row in cold_rows
    } == {(0, 0, 0, 1)}
    assert all(math.isnan(row["tt_score"]) and math.isnan(row["tt_rank"]) for row in cold_rows)
    assert all(math.isnan(row["co_score"]) and math.isnan(row["co_rank"]) for row in cold_rows)


@pytest.mark.parametrize("split", ["val", "test"])
def test_copurchase_candidates_are_the_scored_neighbours_of_each_customers_history(
    pipeline, fixture_data, split
):
    snapshot = fixture_data.snapshot(split)
    graph = load_copurchase_graph(
        snapshot.copurchase, load_metadata(fixture_data.data_dir)["n_items"]
    )
    histories = load_user_histories(snapshot, "hist")
    rows = read_rows(pipeline["candidates_dir"] / split)
    copurchase_rows = sorted(
        (row for row in rows if row["src_copurchase"]),
        key=lambda row: (row["customer_idx"], row["co_rank"]),
    )
    offline = defaultdict(list)
    for row in copurchase_rows:
        offline[row["customer_idx"]].append((row["item_idx"], row["co_score"], row["co_rank"]))

    expected = {
        customer: [
            (item, float(np.float32(score)), float(rank))
            for rank, (item, score) in enumerate(
                score_copurchase(graph, histories.get(customer, [])), 1
            )
        ]
        for customer in load_ground_truth(snapshot)
    }

    assert dict(offline) == {customer: pairs for customer, pairs in expected.items() if pairs}
    assert offline
    assert any(row["src_copurchase"] and not row["src_two_tower"] for row in rows)
    assert pipeline["candidate_metrics"][split]["copurchase_k"] == COPURCHASE_CANDIDATE_K


@pytest.mark.parametrize("split", list(TARGET_WEEKS))
def test_candidate_labels_mark_exactly_the_purchased_candidates(pipeline, fixture_data, split):
    ground_truth = load_ground_truth(fixture_data.snapshot(split))
    rows = read_rows(pipeline["candidates_dir"] / split)

    assert [row["label"] for row in rows] == [
        int(row["item_idx"] in ground_truth[row["customer_idx"]]) for row in rows
    ]


@pytest.mark.parametrize("split", list(TARGET_WEEKS))
def test_candidate_recall_is_share_of_purchases_found_by_the_blend(pipeline, fixture_data, split):
    ground_truth = load_ground_truth(fixture_data.snapshot(split))
    hits = {customer: 0 for customer in ground_truth}
    for row in read_rows(pipeline["candidates_dir"] / split):
        hits[row["customer_idx"]] += row["label"]
    metrics = pipeline["candidate_metrics"][split]
    source_recalls = [
        metrics["two_tower_recall"],
        metrics["copurchase_recall"],
        metrics["repeat_recall"],
        metrics["popular_recall"],
    ]

    expected = np.mean([hits[customer] / len(items) for customer, items in ground_truth.items()])
    assert metrics["candidate_recall"] == pytest.approx(expected)
    assert all(0.0 <= recall <= metrics["candidate_recall"] <= 1.0 for recall in source_recalls)
    assert metrics["n_customers"] == len(ground_truth)
    assert metrics["n_customers_with_positive"] == sum(1 for hit in hits.values() if hit)


def test_candidate_metrics_file_keeps_every_week(pipeline):
    stored = json.loads((pipeline["candidates_dir"] / CANDIDATE_METRICS_FILE).read_text())

    assert stored == pipeline["candidate_metrics"]


@pytest.mark.parametrize("split", list(TARGET_WEEKS))
def test_feature_tables_hold_keys_label_and_every_base_signal(pipeline, split):
    table = pq.read_table(pipeline["feature_dir"] / split)

    assert table.column_names == ["customer_idx", "item_idx", "label", *BASE_SIGNAL_NAMES]
    assert pipeline["feature_counts"][split] == pipeline["candidate_metrics"][split]["n_rows"]
    assert table.num_rows == pipeline["candidate_metrics"][split]["n_rows"]


def test_require_positive_keeps_only_customers_with_a_purchased_candidate(pipeline, fixture_data):
    every_customer = load_ranker_split(pipeline["feature_dir"], ["val"])
    with_positive = load_ranker_split(pipeline["feature_dir"], ["val"], require_positive=True)
    customers_with_purchase = {
        customer
        for customer, label in zip(every_customer.customer_idx, every_customer.y, strict=True)
        if label
    }

    assert set(every_customer.customer_idx.tolist()) == set(
        load_ground_truth(fixture_data.snapshot("val"))
    )
    assert set(with_positive.customer_idx.tolist()) == customers_with_purchase
    assert customers_with_purchase < set(every_customer.customer_idx.tolist())
    assert every_customer.X.shape == (len(every_customer.y), len(RANKER_FEATURE_NAMES))
    assert every_customer.X.dtype == np.float32


def test_training_queries_are_one_per_week_and_customer_in_xgboost_order(pipeline):
    weeks = [
        load_ranker_split(pipeline["feature_dir"], [week], require_positive=True)
        for week in TRAIN_WEEKS
    ]

    train = load_ranker_split(pipeline["feature_dir"], TRAIN_WEEKS, require_positive=True)

    customers_per_query = {}
    for qid, customer in zip(train.qid.tolist(), train.customer_idx.tolist(), strict=True):
        customers_per_query.setdefault(qid, set()).add(customer)
    assert np.all(np.diff(train.qid) >= 0)
    assert train.n_queries == sum(week.n_queries for week in weeks)
    assert all(len(customers) == 1 for customers in customers_per_query.values())
    assert len(set(train.customer_idx.tolist())) < train.n_queries
    assert np.array_equal(train.y, np.concatenate([week.y for week in weeks]))


def serving_feature_matrix(data_paths, split, affinity_dir, candidate_rows):
    """Assemble ranker inputs the way serving does: plain lookups in the snapshot tables and
    the exported affinity tables, then ``build_feature_matrix``."""
    snapshot = data_paths.snapshot(split)
    items = {row["item_idx"]: row for row in read_rows(data_paths.items)}
    ages = {row["customer_idx"]: row["age_bucket"] for row in read_rows(data_paths.users)}
    item_stats = {row.pop("item_idx"): row for row in read_rows(snapshot.item_stats)}
    customer_stats = {row.pop("customer_idx"): row for row in read_rows(snapshot.customer_stats)}
    ci_stats = {
        (row.pop("customer_idx"), row.pop("item_idx")): row
        for row in read_rows(affinity_dir / CUSTOMER_ITEM_STATS_TABLE)
    }
    attribute_counts = {
        affinity: {
            (row["customer_idx"], row[affinity.item_column]): row[affinity.feature]
            for row in read_rows(affinity_dir / affinity.table)
        }
        for affinity in ATTRIBUTE_AFFINITIES
    }

    signals = {name: [] for name in BASE_SIGNAL_NAMES}
    for row in candidate_rows:
        customer, item = row["customer_idx"], row["item_idx"]
        values = dict.fromkeys(BASE_SIGNAL_NAMES)
        values |= {name: row[name] for name in CANDIDATE_SIGNALS}
        values |= {
            feature: items[item][column] for feature, column in ITEM_ATTRIBUTE_FEATURES.items()
        }
        values |= item_stats.get(item, {}) | customer_stats.get(customer, {})
        values |= ci_stats.get((customer, item), {})
        values["cust_age_bucket"] = ages.get(customer)
        for affinity, counts in attribute_counts.items():
            values[affinity.feature] = counts.get((customer, items[item][affinity.item_column]))
        for name in BASE_SIGNAL_NAMES:
            signals[name].append(values[name])
    return build_feature_matrix(
        {name: np.array(values, dtype=np.float64) for name, values in signals.items()}
    )


def test_serving_assembly_reproduces_offline_ranker_features(
    spark, pipeline, fixture_data, tmp_path
):
    export_serving_affinities(
        spark, fixture_data.data_dir, output_dir=tmp_path, as_of=TARGET_WEEKS["test"][0]
    )
    offline = load_ranker_split(pipeline["feature_dir"], ["test"])
    candidate_rows = sorted(
        read_rows(pipeline["candidates_dir"] / "test"),
        key=lambda row: (row["customer_idx"], row["item_idx"]),
    )

    serving_X = serving_feature_matrix(fixture_data, "test", tmp_path, candidate_rows)

    assert [(row["customer_idx"], row["item_idx"]) for row in candidate_rows] == list(
        zip(offline.customer_idx.tolist(), offline.item_idx.tolist(), strict=True)
    )
    np.testing.assert_allclose(offline.X, serving_X, rtol=1e-5, equal_nan=True)
    co_columns = [RANKER_FEATURE_NAMES.index(n) for n in ("co_score", "co_rank", "src_copurchase")]
    assert serving_X.shape[1] == len(RANKER_FEATURE_NAMES) == 26
    np.testing.assert_array_equal(offline.X[:, co_columns], serving_X[:, co_columns])
    assert (offline.X[:, RANKER_FEATURE_NAMES.index("src_copurchase")] == 1).any()


@pytest.fixture(scope="module")
def trained_ranker(pipeline, fixture_data):
    """The fixture ranker and its ablation, tracked and registered in a throwaway MLflow DB,
    then evaluated once on the test week."""
    root = pipeline["root"]
    with mlflow_sandbox(root) as tracking_uri:
        metadata = train_ranker(
            fixture_data.data_dir,
            pipeline["feature_dir"],
            root / "ranking",
            FIXTURE_RANKER_CONFIG,
            tracking_uri=tracking_uri,
            register_model_name=REGISTERED_NAME,
        )
        test_results = evaluate_test_split(
            fixture_data.data_dir, pipeline["feature_dir"], root / "ranking", tracking_uri
        )
        yield {
            "metadata": metadata,
            "test_results": test_results,
            "model_dir": root / "ranking",
            "tracking_uri": tracking_uri,
        }


def val_inputs(pipeline, fixture_data):
    snapshot = fixture_data.snapshot("val")
    split = load_ranker_split(pipeline["feature_dir"], ["val"])
    return split, load_ground_truth(snapshot), load_popular_items(snapshot)


def test_saved_ranker_reloads_and_reproduces_its_val_metrics(
    trained_ranker, pipeline, fixture_data
):
    split, ground_truth, popular = val_inputs(pipeline, fixture_data)

    ranker = load_ranker(trained_ranker["model_dir"] / "ranker.json")

    assert ranker.get_booster().feature_names == list(RANKER_FEATURE_NAMES)
    assert score_and_evaluate(ranker, split, ground_truth, popular) == pytest.approx(
        trained_ranker["metadata"]["val_metrics"]
    )


def test_ablation_ranker_drops_exactly_the_two_tower_features(
    trained_ranker, pipeline, fixture_data
):
    split, ground_truth, popular = val_inputs(pipeline, fixture_data)
    indices = [RANKER_FEATURE_NAMES.index(name) for name in ABLATION_NAMES]

    ablation = load_ranker(trained_ranker["model_dir"] / "ranker_ablation.json")

    assert ablation.get_booster().feature_names == ABLATION_NAMES
    assert len(ABLATION_NAMES) == 23
    assert score_and_evaluate(ablation, split, ground_truth, popular, indices) == pytest.approx(
        trained_ranker["metadata"]["ablation"]["val_metrics"]
    )


def test_val_metrics_cover_every_val_customer_and_report_the_two_tower_lift(
    trained_ranker, fixture_data
):
    metadata = trained_ranker["metadata"]
    full, ablation = metadata["val_metrics"], metadata["ablation"]["val_metrics"]

    assert full["n_customers"] == len(load_ground_truth(fixture_data.snapshot("val")))
    rates = [full["recall@100"], full["ndcg@10"], ablation["recall@100"], ablation["ndcg@10"]]
    assert all(0.0 <= rate <= 1.0 for rate in rates)
    assert metadata["val_two_tower_ndcg_lift"] == pytest.approx(
        full["ndcg@10"] - ablation["ndcg@10"]
    )
    assert json.loads((trained_ranker["model_dir"] / "ranker_metadata.json").read_text()) == (
        metadata
    )


def test_training_logs_ranker_and_ablation_runs_to_mlflow(trained_ranker):
    client = mlflow.MlflowClient(tracking_uri=trained_ranker["tracking_uri"])
    metadata = trained_ranker["metadata"]

    run = client.get_run(metadata["mlflow_run_id"])
    child = client.get_run(metadata["ablation"]["mlflow_run_id"])
    artifacts = {artifact.path for artifact in client.list_artifacts(run.info.run_id, "ranking")}

    assert run.info.status == child.info.status == "FINISHED"
    assert run.data.params["n_features"] == str(len(RANKER_FEATURE_NAMES))
    assert run.data.params["n_train_rows"] == str(metadata["n_train_rows"])
    assert run.data.params["n_train_queries"] == str(metadata["n_train_queries"])
    assert run.data.params["git_commit"]
    assert run.data.metrics["val_ndcg_at_10"] == pytest.approx(metadata["val_metrics"]["ndcg@10"])
    assert run.data.metrics["val_recall_at_100"] == pytest.approx(
        metadata["val_metrics"]["recall@100"]
    )
    assert run.data.metrics["best_iteration"] == metadata["best_iteration"]
    assert run.data.metrics["val_two_tower_ndcg_lift"] == pytest.approx(
        metadata["val_two_tower_ndcg_lift"]
    )
    assert run.data.metrics["ablation_val_ndcg_at_10"] == pytest.approx(
        metadata["ablation"]["val_metrics"]["ndcg@10"]
    )
    assert child.data.tags["mlflow.parentRunId"] == run.info.run_id
    assert child.data.params["n_features"] == str(len(ABLATION_NAMES))
    assert {
        "ranking/ranker.json",
        "ranking/ranker_metadata.json",
        "ranking/feature_importances.json",
    } <= artifacts


def test_registered_ranker_loads_and_predicts_like_the_saved_model(
    trained_ranker, pipeline, fixture_data
):
    version = trained_ranker["metadata"]["registered_model_version"]
    client = mlflow.MlflowClient(tracking_uri=trained_ranker["tracking_uri"])
    mlflow.set_tracking_uri(trained_ranker["tracking_uri"])
    X = load_ranker_split(pipeline["feature_dir"], ["val"]).X[:8]
    saved = load_ranker(trained_ranker["model_dir"] / "ranker.json")

    with xgboost_threads(None):
        registered = mlflow.pyfunc.load_model(f"models:/{REGISTERED_NAME}/{version}")
        predictions = registered.predict(pd.DataFrame(X, columns=list(RANKER_FEATURE_NAMES)))
        expected = saved.predict(X)

    assert (
        client.get_model_version(REGISTERED_NAME, version).run_id
        == (trained_ranker["metadata"]["mlflow_run_id"])
    )
    np.testing.assert_allclose(np.asarray(predictions), expected, rtol=1e-6)


def test_test_evaluation_scores_every_test_customer_including_cold_start(
    trained_ranker, fixture_data
):
    results = trained_ranker["test_results"]
    ground_truth = load_ground_truth(fixture_data.snapshot("test"))

    assert cold_start_customers(fixture_data, "test") <= set(ground_truth)
    assert results["ranker"]["n_customers"] == len(ground_truth)
    assert results["ablation"]["n_customers"] == len(ground_truth)
    assert results["test_two_tower_ndcg_lift"] == pytest.approx(
        results["ranker"]["ndcg@10"] - results["ablation"]["ndcg@10"]
    )
    assert json.loads((trained_ranker["model_dir"] / "test_results.json").read_text()) == results
    assert mlflow.MlflowClient(trained_ranker["tracking_uri"]).get_run(
        results["mlflow_run_id"]
    ).data.metrics["test_ndcg_at_10"] == pytest.approx(results["ranker"]["ndcg@10"])


def test_eval_test_cli_scores_a_model_dir_without_ablation(
    trained_ranker, pipeline, fixture_data, tmp_path
):
    shutil.copy(trained_ranker["model_dir"] / "ranker.json", tmp_path / "ranker.json")

    train_main(
        [
            "--eval-test",
            "--data-dir",
            str(fixture_data.data_dir),
            "--feature-dir",
            str(pipeline["feature_dir"]),
            "--output-dir",
            str(tmp_path),
            "--no-mlflow",
        ]
    )

    results = json.loads((tmp_path / "test_results.json").read_text())
    assert results["ablation"] is None
    assert results["ranker"] == pytest.approx(trained_ranker["test_results"]["ranker"])


@pytest.mark.skipif(sys.platform != "darwin", reason="the OpenMP import-order guard is macOS-only")
def test_retrieval_refuses_to_load_after_xgboost_on_macos():
    result = subprocess.run(
        [sys.executable, "-c", "import xgboost, retrieval"],
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
        check=False,
    )

    assert result.returncode != 0
    assert "xgboost imported before torch" in result.stderr
