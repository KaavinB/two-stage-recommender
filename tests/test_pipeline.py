import csv
import json
import math
import os
from collections import Counter
from datetime import date
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from common.config import (
    COPURCHASE_DAMPING,
    HISTORY_LEN,
    ITEM_CAT_COLS,
    ITEM_CAT_IDX_COLS,
    N_AGE_BUCKETS,
    RETRIEVAL_TRAIN_WINDOW,
    TARGET_WEEKS,
    age_to_bucket,
)
from evaluation.baselines import fit_and_recommend_als, load_ground_truth, load_popular_items
from evaluation.evaluate import main as evaluate_main
from evaluation.evaluate import run_evaluation
from pipelines import spark_session
from pipelines.examples import build_retrieval_examples
from pipelines.features import build_copurchase, build_snapshot
from pipelines.history import daily_baskets
from pipelines.prepare import age_bucket_expr, run_prepare
from pipelines.spark_session import ensure_compatible_java_home, java_major_version

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def read_csv(name):
    with (FIXTURES_DIR / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def read_rows(path):
    return pq.read_table(path).to_pylist()


RAW_ARTICLES = read_csv("articles.csv")
RAW_CUSTOMERS = read_csv("customers.csv")
RAW_TRANSACTIONS = read_csv("transactions_train.csv")


def test_items_keep_article_ids_as_strings_with_leading_zeros(fixture_data):
    items = pq.read_table(fixture_data.items)
    article_ids = set(items.column("article_id").to_pylist())

    assert items.schema.field("article_id").type == pa.string()
    assert {"0108775015", "0108775044", "0012345678"} <= article_ids
    assert article_ids == {row["article_id"] for row in RAW_ARTICLES}


def test_item_idx_is_dense_from_one_in_article_id_order(fixture_data):
    items = sorted(read_rows(fixture_data.items), key=lambda row: row["item_idx"])

    assert [row["item_idx"] for row in items] == list(range(1, len(RAW_ARTICLES) + 1))
    assert [row["article_id"] for row in items] == sorted(row["article_id"] for row in RAW_ARTICLES)


@pytest.mark.parametrize(
    ("raw_col", "idx_col"),
    [("product_code", "product_code_idx"), *zip(ITEM_CAT_COLS, ITEM_CAT_IDX_COLS, strict=True)],
)
def test_item_categories_get_sorted_one_based_codes(fixture_data, raw_col, idx_col):
    idx_by_article = {row["article_id"]: row[idx_col] for row in read_rows(fixture_data.items)}
    pairs = {(row[raw_col], idx_by_article[row["article_id"]]) for row in RAW_ARTICLES}
    non_blank = sorted(pair for pair in pairs if pair[0].strip())

    assert [idx for _, idx in non_blank] == list(range(1, len(non_blank) + 1))


def test_blank_category_value_gets_code_zero(fixture_data):
    idx_by_article = {
        row["article_id"]: row["colour_group_idx"] for row in read_rows(fixture_data.items)
    }
    blank_articles = [row["article_id"] for row in RAW_ARTICLES if not row["colour_group_name"]]

    assert blank_articles
    assert {idx_by_article[article_id] for article_id in blank_articles} == {0}


def test_missing_age_maps_to_bucket_zero(fixture_data):
    bucket_by_id = {row["customer_id"]: row["age_bucket"] for row in read_rows(fixture_data.users)}
    blank_age_ids = [row["customer_id"] for row in RAW_CUSTOMERS if not row["age"]]

    assert blank_age_ids
    assert {bucket_by_id[customer_id] for customer_id in blank_age_ids} == {0}


def test_users_age_buckets_match_python_bucketing(fixture_data):
    bucket_by_id = {row["customer_id"]: row["age_bucket"] for row in read_rows(fixture_data.users)}
    expected = {row["customer_id"]: age_to_bucket(row["age"]) for row in RAW_CUSTOMERS}

    assert bucket_by_id == expected
    assert set(expected.values()) == set(range(N_AGE_BUCKETS + 1))


@pytest.mark.parametrize(
    ("age", "bucket"),
    [
        (None, 0),
        ("", 0),
        ("unknown", 0),
        ("-1", 0),
        (math.nan, 0),
        (-3, 0),
        (19, 1),
        ("19.9", 1),
        (20, 2),
        ("24", 2),
        (25, 3),
        (29.5, 3),
        (30, 4),
        (39, 4),
        ("40", 5),
        ("49.0", 5),
        (50, 6),
        (59, 6),
        (60, 7),
        ("85", 7),
    ],
)
def test_age_to_bucket_boundaries(age, bucket):
    assert age_to_bucket(age) == bucket


def test_spark_age_bucketing_matches_age_to_bucket(spark):
    raw_ages = [None, "", "   ", "abc", "-5", "NaN", "Infinity", "1e2", "4 9", ".5", "5.", "49\n"]
    raw_ages += ["0", "19", "19.99", "20", " 25 ", "29", "30", "39.9", "40", "49", "50", "59"]
    raw_ages += ["60", "61.0", "120"]
    df = spark.createDataFrame([(age,) for age in raw_ages], "age STRING")

    spark_buckets = [
        row["bucket"] for row in df.select(age_bucket_expr(df["age"]).alias("bucket")).collect()
    ]

    assert spark_buckets == [age_to_bucket(age) for age in raw_ages]


def test_metadata_describes_written_tables(fixture_data):
    metadata = json.loads(fixture_data.metadata.read_text())

    assert metadata["n_items"] == len(RAW_ARTICLES)
    assert metadata["n_users"] == len(RAW_CUSTOMERS)
    assert metadata["n_product_codes"] == len({row["product_code"] for row in RAW_ARTICLES})
    assert metadata["cat_sizes"] == [
        len({row[col] for row in RAW_ARTICLES if row[col]}) for col in ITEM_CAT_COLS
    ]
    assert metadata["n_age_buckets"] == 7
    assert metadata["n_interactions"] == len(RAW_TRANSACTIONS)
    assert metadata["sample_frac"] is None
    assert metadata["seed"] == 7


def test_interactions_keep_every_transaction_with_indexed_ids(fixture_data):
    item_idx = {row["article_id"]: row["item_idx"] for row in read_rows(fixture_data.items)}
    customer_idx = {
        row["customer_id"]: row["customer_idx"] for row in read_rows(fixture_data.users)
    }
    interactions = pq.read_table(fixture_data.interactions)
    expected = Counter(
        (
            customer_idx[row["customer_id"]],
            item_idx[row["article_id"]],
            date.fromisoformat(row["t_dat"]),
            int(row["sales_channel_id"]),
        )
        for row in RAW_TRANSACTIONS
    )

    actual = Counter(
        (row["customer_idx"], row["item_idx"], row["t_dat"], row["channel"])
        for row in interactions.to_pylist()
    )

    assert interactions.column_names == ["customer_idx", "item_idx", "t_dat", "price", "channel"]
    assert actual == expected


def sampled_customers(spark, paths, seed):
    run_prepare(spark, paths.data_dir, sample_frac=0.5, seed=seed)
    return sorted((row["customer_id"], row["customer_idx"]) for row in read_rows(paths.users))


def test_sample_frac_selects_the_same_customers_for_the_same_seed(spark, make_raw_data_dir):
    first = sampled_customers(spark, make_raw_data_dir("first"), seed=7)
    second = sampled_customers(spark, make_raw_data_dir("second"), seed=7)
    other_seed = sampled_customers(spark, make_raw_data_dir("other_seed"), seed=8)

    assert first == second
    assert first != other_seed


def test_sample_keeps_full_catalogue_and_dense_customer_idx(spark, make_raw_data_dir):
    paths = make_raw_data_dir("sample")

    metadata = run_prepare(spark, paths.data_dir, sample_frac=0.5, seed=7)

    users = read_rows(paths.users)
    customer_idxs = sorted(row["customer_idx"] for row in users)

    assert 0 < len(users) < len(RAW_CUSTOMERS)
    assert customer_idxs == list(range(1, len(users) + 1))
    assert metadata["n_users"] == len(users)
    assert metadata["n_items"] == len(RAW_ARTICLES)
    assert metadata["sample_frac"] == 0.5
    assert {row["customer_idx"] for row in read_rows(paths.interactions)} <= set(customer_idxs)


def test_prepare_rejects_invalid_sample_frac(spark, tmp_path):
    with pytest.raises(ValueError):
        run_prepare(spark, tmp_path, sample_frac=0.0)


def test_retrieval_examples_cover_only_the_training_window(fixture_data):
    examples = read_rows(fixture_data.retrieval_train)
    start, end = (date.fromisoformat(day) for day in RETRIEVAL_TRAIN_WINDOW)
    age_bucket = {row["customer_idx"]: row["age_bucket"] for row in read_rows(fixture_data.users)}

    assert examples
    assert all(start <= row["t_dat"] <= end for row in examples)
    assert all(1 <= len(row["hist"]) <= HISTORY_LEN for row in examples)
    assert all(row["age_bucket"] == age_bucket[row["customer_idx"]] for row in examples)


def test_examples_and_snapshot_build_identical_history(spark):
    rows = [(1, item, date(2020, 8, day)) for day in range(1, 14) for item in (day, 100 + day)]
    rows.append((1, 999, date(2020, 9, 9)))
    interactions = spark.createDataFrame(
        [(*row, 0.01, 1) for row in rows],
        "customer_idx INT, item_idx INT, t_dat DATE, price FLOAT, channel INT",
    )
    users = spark.createDataFrame([(1, 2)], "customer_idx INT, age_bucket INT")

    example = build_retrieval_examples(interactions, users, "2020-09-09", "2020-09-09").first()
    snapshot = build_snapshot(interactions, daily_baskets(interactions), "2020-09-09", None)

    assert len(example["hist"]) == HISTORY_LEN
    assert snapshot.user_history.first()["hist"] == example["hist"]


def copurchase_rows(spark, purchases, as_of=date(2020, 9, 9)):
    """``build_copurchase`` of (customer_idx, item_idx, t_dat) purchases, keyed by
    (seed, neighbour)."""
    interactions = spark.createDataFrame(
        [(*purchase, 0.01, 1) for purchase in purchases],
        "customer_idx INT, item_idx INT, t_dat DATE, price FLOAT, channel INT",
    )
    return {
        (row["seed_item_idx"], row["neighbor_item_idx"]): (row["co_score"], row["co_rank"])
        for row in build_copurchase(interactions, as_of).collect()
    }


def test_copurchase_score_is_damped_cosine_and_ties_rank_by_item_idx(spark):
    day = date(2020, 9, 1)
    baskets = {1: [10, 11], 2: [10, 11], 3: [10, 12], 4: [10, 13]}
    purchases = [(customer, item, day) for customer, items in baskets.items() for item in items]

    rows = copurchase_rows(spark, purchases)

    # Item 10 has 4 buyers, item 11 two, items 12 and 13 one each.
    strong = 2 / (math.sqrt(4 * 2) + COPURCHASE_DAMPING)
    weak = 1 / (math.sqrt(4 * 1) + COPURCHASE_DAMPING)
    assert rows == {
        (10, 11): (pytest.approx(strong, rel=1e-6), 1),
        (10, 12): (pytest.approx(weak, rel=1e-6), 2),
        (10, 13): (pytest.approx(weak, rel=1e-6), 3),
        (11, 10): (pytest.approx(strong, rel=1e-6), 1),
        (12, 10): (pytest.approx(weak, rel=1e-6), 1),
        (13, 10): (pytest.approx(weak, rel=1e-6), 1),
    }


def test_copurchase_counts_only_each_customers_twenty_newest_distinct_items(spark):
    # 21 distinct items: 200 is the newest, then 101..120 on one day, kept in item_idx order.
    purchases = [(1, item, date(2020, 9, 1)) for item in range(101, 121)]
    purchases.append((1, 200, date(2020, 9, 5)))

    rows = copurchase_rows(spark, purchases)

    assert {seed for seed, _ in rows} == {200, *range(101, 120)}


def test_copurchase_keeps_each_items_twenty_best_neighbours(spark):
    day = date(2020, 9, 1)
    purchases = [(1, item, day) for item in range(1, 21)]
    purchases += [(2, item, day) for item in (1, 21, 22)]

    rows = copurchase_rows(spark, purchases)

    # Item 1's 21 neighbours all score the same, so the lowest item_idx values are kept.
    neighbours = sorted(
        (rank, neighbour) for (seed, neighbour), (_, rank) in rows.items() if seed == 1
    )
    assert neighbours == list(enumerate(range(2, 22), start=1))


@pytest.mark.parametrize("week", ["val", "test"])
def test_ground_truth_includes_cold_start_customers(fixture_data, week):
    start, end = (date.fromisoformat(day) for day in TARGET_WEEKS[week])
    interactions = read_rows(fixture_data.interactions)
    seen_before = {row["customer_idx"] for row in interactions if row["t_dat"] < start}
    bought_in_week = {row["customer_idx"] for row in interactions if start <= row["t_dat"] <= end}

    ground_truth = load_ground_truth(fixture_data.snapshot(week))

    assert set(ground_truth) == bought_in_week
    assert len(bought_in_week - seen_before) >= 3


def test_serving_snapshot_includes_test_week_purchases(fixture_data):
    test_start = date.fromisoformat(TARGET_WEEKS["test"][0])
    test_week_customers = {
        row["customer_idx"]
        for row in read_rows(fixture_data.interactions)
        if row["t_dat"] >= test_start
    }
    serving = fixture_data.snapshot("serving")

    serving_customers = {row["customer_idx"] for row in read_rows(serving.user_history)}

    assert test_week_customers <= serving_customers
    assert not serving.ground_truth.exists()


def test_popular_7d_is_ranked_by_count(fixture_data):
    popular = sorted(
        read_rows(fixture_data.snapshot("val").popular_7d), key=lambda r: r["pop_rank"]
    )
    counts = [row["pop_count"] for row in popular]

    assert popular
    assert [row["pop_rank"] for row in popular] == list(range(1, len(popular) + 1))
    assert counts == sorted(counts, reverse=True)


def test_baselines_produce_valid_metrics_on_val(spark, fixture_data):
    n_val_customers = len(load_ground_truth(fixture_data.snapshot("val")))

    results = run_evaluation(fixture_data.data_dir, "val", ["popularity", "repeat", "als"], spark)

    assert {method: metrics["n_customers"] for method, metrics in results.items()} == {
        "popularity": n_val_customers,
        "repeat": n_val_customers,
        "als": n_val_customers,
    }
    scores = [metrics[name] for metrics in results.values() for name in ("recall@100", "ndcg@10")]
    assert all(0.0 <= score <= 1.0 for score in scores)


def test_als_gives_cold_start_customers_popular_items(spark, fixture_data):
    snapshot = fixture_data.snapshot("val")
    ground_truth = load_ground_truth(snapshot)
    popular = load_popular_items(snapshot)
    train_start, train_end = (date.fromisoformat(day) for day in RETRIEVAL_TRAIN_WINDOW)
    trained = {
        row["customer_idx"]
        for row in read_rows(fixture_data.interactions)
        if train_start <= row["t_dat"] <= train_end
    }
    cold_start = set(ground_truth) - trained

    recommendations = fit_and_recommend_als(
        spark, fixture_data.data_dir, list(ground_truth), popular, k=100, rank=8, max_iter=5
    )

    assert cold_start
    assert set(recommendations) == set(ground_truth)
    assert all(recommendations[customer] == popular[:100] for customer in cold_start)
    assert all(len(set(recs)) == len(recs) > 0 for recs in recommendations.values())


def test_evaluate_cli_prints_table_and_writes_json(fixture_data, tmp_path, capsys):
    output = tmp_path / "results" / "val_baselines.json"

    evaluate_main(
        [
            "--data-dir",
            str(fixture_data.data_dir),
            "--split",
            "val",
            "--methods",
            "popularity",
            "repeat",
            "--output",
            str(output),
        ]
    )

    payload = json.loads(output.read_text())
    assert payload["split"] == "val"
    assert set(payload["results"]) == {"popularity", "repeat"}
    assert "| method | n_customers | recall@100 | ndcg@10 |" in capsys.readouterr().out


def fake_jdk(root, version):
    java = root / "bin" / "java"
    java.parent.mkdir(parents=True)
    java.write_text(f"#!/bin/sh\necho 'openjdk version \"{version}\" 2024-01-16' >&2\n")
    java.chmod(0o755)
    return root


@pytest.mark.parametrize(
    ("version", "major"), [("1.8.0_292", 8), ("11.0.28", 11), ("17.0.2", 17), ("25.0.1", 25)]
)
def test_java_major_version_reads_the_version_banner(tmp_path, version, major):
    assert java_major_version(fake_jdk(tmp_path, version)) == major


def test_compatible_java_home_from_ci_is_kept(tmp_path, monkeypatch):
    ci_jdk = str(fake_jdk(tmp_path / "jdk17", "17.0.2"))
    fallback = str(fake_jdk(tmp_path / "jdk11", "11.0.28"))
    monkeypatch.setenv("JAVA_HOME", ci_jdk)
    monkeypatch.setattr(spark_session, "FALLBACK_JAVA_HOMES", (fallback,))

    assert ensure_compatible_java_home() == ci_jdk
    assert os.environ["JAVA_HOME"] == ci_jdk


def test_too_new_java_home_switches_to_fallback(tmp_path, monkeypatch):
    fallback = str(fake_jdk(tmp_path / "jdk11", "11.0.28"))
    monkeypatch.setenv("JAVA_HOME", str(fake_jdk(tmp_path / "jdk25", "25.0.1")))
    monkeypatch.setattr(spark_session, "FALLBACK_JAVA_HOMES", (fallback,))

    assert ensure_compatible_java_home() == fallback
    assert os.environ["JAVA_HOME"] == fallback


def test_unset_java_home_uses_fallback(tmp_path, monkeypatch):
    fallback = str(fake_jdk(tmp_path / "jdk11", "11.0.28"))
    monkeypatch.delenv("JAVA_HOME", raising=False)
    monkeypatch.setattr(spark_session, "FALLBACK_JAVA_HOMES", (fallback,))

    assert ensure_compatible_java_home() == fallback
    assert os.environ["JAVA_HOME"] == fallback


def test_too_new_java_home_without_fallback_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("JAVA_HOME", str(fake_jdk(tmp_path / "jdk25", "25.0.1")))
    monkeypatch.setattr(spark_session, "FALLBACK_JAVA_HOMES", (str(tmp_path / "missing"),))

    with pytest.raises(RuntimeError, match="Java 11 or 17"):
        ensure_compatible_java_home()
