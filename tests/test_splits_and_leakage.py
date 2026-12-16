import shutil
from collections import defaultdict
from datetime import date

import pyarrow.parquet as pq
import pytest

from common.config import (
    ORDERED_WINDOWS,
    SERVING_AS_OF_DATE,
    DataPaths,
    validate_windows,
)
from pipelines.examples import build_retrieval_examples
from pipelines.features import run_features

INTERACTIONS_SCHEMA = "customer_idx INT, item_idx INT, t_dat DATE, price FLOAT, channel INT"


def make_interactions(spark, rows):
    """Rows of (customer_idx, item_idx, ISO day[, price, channel])."""
    full_rows = [
        (customer, item, date.fromisoformat(day), *(rest or (0.01, 1)))
        for customer, item, day, *rest in rows
    ]
    return spark.createDataFrame(full_rows, INTERACTIONS_SCHEMA)


def examples_by_target(spark, rows):
    interactions = make_interactions(spark, rows)
    users = spark.createDataFrame([(1, 3)], "customer_idx INT, age_bucket INT")
    examples = build_retrieval_examples(interactions, users, "2020-01-01", "2020-12-31")
    return {row["target"]: row["hist"] for row in examples.collect()}


def test_ordered_windows_are_chronological():
    names = [name for name, _, _ in ORDERED_WINDOWS]
    bounds = [
        (date.fromisoformat(start), date.fromisoformat(end)) for _, start, end in ORDERED_WINDOWS
    ]

    assert names == [
        "retrieval_train",
        "ranker_w1",
        "ranker_w2",
        "ranker_w3",
        "ranker_w4",
        "val",
        "test",
    ]
    assert all(start <= end for start, end in bounds)
    assert all(
        prev_end < next_start
        for (_, prev_end), (next_start, _) in zip(bounds[:-1], bounds[1:], strict=True)
    )
    assert bounds[-1][1] < date.fromisoformat(SERVING_AS_OF_DATE)


def test_validate_windows_accepts_configured_windows():
    validate_windows()


@pytest.mark.parametrize(
    "windows",
    [
        [("a", "2020-01-01", "2020-01-07"), ("b", "2020-01-05", "2020-01-10")],
        [("a", "2020-01-01", "2020-01-07"), ("b", "2020-01-07", "2020-01-10")],
        [("a", "2020-01-08", "2020-01-01")],
    ],
    ids=["overlapping", "sharing-a-day", "reversed"],
)
def test_validate_windows_rejects_bad_windows(windows):
    with pytest.raises(ValueError):
        validate_windows(windows)


def test_examples_history_excludes_same_day_and_future_purchases(spark):
    hist_by_target = examples_by_target(
        spark,
        [
            (1, 1, "2020-01-01"),
            (1, 2, "2020-01-01"),
            (1, 3, "2020-01-05"),
            (1, 4, "2020-01-05"),
            (1, 5, "2020-01-09"),
        ],
    )

    assert hist_by_target == {3: [2, 1], 4: [2, 1], 5: [4, 3, 2, 1]}


def test_examples_history_spans_previous_ten_shopping_days(spark):
    rows = [(1, day, f"2020-01-{day:02d}") for day in range(1, 13)]

    hist_by_target = examples_by_target(spark, rows)

    assert hist_by_target[12] == [11, 10, 9, 8, 7, 6, 5, 4, 3, 2]


def test_examples_history_is_capped_at_twenty_newest_items(spark):
    rows = [(1, 10 * day + offset, f"2020-01-0{day}") for day in (1, 2, 3) for offset in range(8)]
    rows.append((1, 99, "2020-01-04"))

    hist_by_target = examples_by_target(spark, rows)

    assert hist_by_target[99] == [*range(37, 29, -1), *range(27, 19, -1), 17, 16, 15, 14]


def test_fixture_examples_only_use_strictly_earlier_purchases(fixture_data):
    purchases = defaultdict(list)
    for row in pq.read_table(fixture_data.interactions).to_pylist():
        purchases[row["customer_idx"]].append((row["t_dat"], row["item_idx"]))
    examples = pq.read_table(fixture_data.retrieval_train).to_pylist()

    leaks = [
        example
        for example in examples
        if not set(example["hist"])
        <= {item for day, item in purchases[example["customer_idx"]] if day < example["t_dat"]}
    ]

    assert examples
    assert leaks == []


# Val week starts 2020-09-09: its 7-day popularity window is 09-02..09-08 and its 28-day
# window is 08-12..09-08. Items 99 and 98 are canaries bought exactly on the week start.
CANARY_INTERACTIONS = [
    (1, 10, "2020-09-05", 0.02, 2),
    (1, 11, "2020-08-20", 0.03, 1),
    (1, 12, "2020-01-15", 0.04, 1),
    (2, 10, "2020-09-08", 0.02, 1),
    (1, 99, "2020-09-09", 1.00, 2),
    (3, 98, "2020-09-09", 1.00, 2),
    (2, 13, "2020-09-15", 0.05, 1),
    (2, 14, "2020-09-16", 0.05, 1),
]
CANARY_ITEMS = {98, 99}


@pytest.fixture(scope="module")
def canary_snapshot(spark, tmp_path_factory):
    paths = DataPaths(tmp_path_factory.mktemp("canary"))
    interactions = make_interactions(spark, CANARY_INTERACTIONS)
    interactions.write.parquet(str(paths.interactions))
    run_features(spark, paths.data_dir, weeks=["val"], include_serving=False)
    snapshot = paths.snapshot("val")
    return {
        table: {row.pop(key): row for row in pq.read_table(path).to_pylist()}
        for table, path, key in [
            ("user_history", snapshot.user_history, "customer_idx"),
            ("popular_7d", snapshot.popular_7d, "item_idx"),
            ("item_stats", snapshot.item_stats, "item_idx"),
            ("customer_stats", snapshot.customer_stats, "customer_idx"),
            ("ground_truth", snapshot.ground_truth, "customer_idx"),
        ]
    }


def test_week_start_canary_is_absent_from_history_popularity_and_item_stats(canary_snapshot):
    history_items = {
        item
        for row in canary_snapshot["user_history"].values()
        for item in row["hist"] + row["repeat_items_28d"]
    }

    assert history_items == {10, 11, 12}
    assert set(canary_snapshot["popular_7d"]) == {10}
    assert set(canary_snapshot["item_stats"]) == {10, 11, 12}
    assert not CANARY_ITEMS & (history_items | set(canary_snapshot["item_stats"]))


def test_customers_whose_first_purchase_is_on_week_start_have_no_features(canary_snapshot):
    assert set(canary_snapshot["user_history"]) == {1, 2}
    assert set(canary_snapshot["customer_stats"]) == {1, 2}


def test_customer_stats_ignore_week_start_purchase(canary_snapshot):
    assert canary_snapshot["customer_stats"][1] == pytest.approx(
        {
            "cust_cnt_28d": 2,
            "cust_cnt_365d": 3,
            "cust_mean_price": 0.03,
            "cust_days_since_last": 4,
            "cust_online_share": 1 / 3,
        }
    )


def test_item_stats_and_popularity_count_only_days_before_week_start(canary_snapshot):
    assert canary_snapshot["popular_7d"] == {10: {"pop_count": 2, "pop_rank": 1}}
    assert canary_snapshot["item_stats"][10]["item_cnt_7d"] == 2
    assert canary_snapshot["item_stats"][10]["item_cnt_28d"] == 2
    assert canary_snapshot["item_stats"][11]["item_cnt_7d"] == 0
    assert canary_snapshot["item_stats"][11]["item_cnt_28d"] == 1
    assert canary_snapshot["item_stats"][12]["item_cnt_28d"] == 0


def test_user_history_lists_are_newest_first(canary_snapshot):
    assert canary_snapshot["user_history"] == {
        1: {"hist": [10, 11, 12], "repeat_items_28d": [10, 11]},
        2: {"hist": [10], "repeat_items_28d": [10]},
    }


def test_ground_truth_covers_the_whole_week_including_cold_start_customers(canary_snapshot):
    assert canary_snapshot["ground_truth"] == {
        1: {"actual_items": [99]},
        2: {"actual_items": [13]},
        3: {"actual_items": [98]},
    }


# Val week starts 2020-09-09, so its co-purchase window is 2020-08-12..2020-09-08. Items 98 and 99
# are canaries bought on the week start (98 also by a customer with in-window purchases); items
# 20 and 21 were bought together one day before the window opens.
COPURCHASE_INTERACTIONS = [
    (1, 10, "2020-09-05"),
    (1, 11, "2020-09-05"),
    (2, 10, "2020-08-12"),
    (2, 12, "2020-08-12"),
    (1, 98, "2020-09-09"),
    (3, 98, "2020-09-09"),
    (3, 99, "2020-09-09"),
    (4, 20, "2020-08-11"),
    (4, 21, "2020-08-11"),
]


@pytest.fixture(scope="module")
def copurchase_data(spark, tmp_path_factory):
    paths = DataPaths(tmp_path_factory.mktemp("copurchase_canary"))
    make_interactions(spark, COPURCHASE_INTERACTIONS).write.parquet(str(paths.interactions))
    run_features(spark, paths.data_dir, weeks=["val"], include_serving=False)
    return paths


def copurchase_pairs(path):
    return {
        (row["seed_item_idx"], row["neighbor_item_idx"]) for row in pq.read_table(path).to_pylist()
    }


def test_copurchase_only_pairs_items_bought_in_the_28_days_before_week_start(copurchase_data):
    pairs = copurchase_pairs(copurchase_data.snapshot("val").copurchase)

    assert pairs == {(10, 11), (11, 10), (10, 12), (12, 10)}
    assert not {item for pair in pairs for item in pair} & {98, 99, 20, 21}


def test_copurchase_backfill_rewrites_only_the_copurchase_table(spark, copurchase_data, tmp_path):
    paths = DataPaths(tmp_path)
    shutil.copytree(copurchase_data.interactions, paths.interactions)

    counts = run_features(
        spark, paths.data_dir, weeks=["val"], include_serving=False, only_copurchase=True
    )

    assert counts == {"val": {"copurchase": 4}}
    assert {path.name for path in paths.snapshot("val").root.iterdir()} == {"copurchase"}
    assert copurchase_pairs(paths.snapshot("val").copurchase) == copurchase_pairs(
        copurchase_data.snapshot("val").copurchase
    )
