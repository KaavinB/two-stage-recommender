import math

import numpy as np
import pytest

from common.features import (
    ABLATION_EXCLUDE_FEATURES,
    BASE_SIGNAL_NAMES,
    MISSING_CO_RANK,
    MISSING_DAYS_SINCE,
    MISSING_TT_RANK,
    RANKER_FEATURE_NAMES,
    build_feature_matrix,
    compute_item_trend,
)
from common.mapping import faiss_row_to_item_idx, faiss_rows_to_item_idxs, item_idx_to_faiss_row
from evaluation.baselines import RecentPopularityBaseline, RepeatPlusPopularityBaseline, top_up
from evaluation.metrics import evaluate_recommendations, ndcg_at_k, recall_at_k

IDCG_TWO_RELEVANT = 1 + 1 / math.log2(3)


@pytest.mark.parametrize(
    ("recommended", "relevant", "k", "expected"),
    [
        ([1, 2, 3], {1, 2, 3}, 3, 1.0),
        ([5, 1, 6, 2], {1, 2, 3, 4}, 2, 0.25),
        ([7, 8, 9], {1}, 3, 0.0),
        ([1], {1, 2}, 100, 0.5),
        ([1, 1, 1], {1, 2}, 3, 0.5),
    ],
    ids=["perfect", "partial-cut-at-k", "no-hits", "short-list", "duplicates-count-once"],
)
def test_recall_at_k(recommended, relevant, k, expected):
    assert recall_at_k(recommended, relevant, k) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("recommended", "relevant", "k", "expected"),
    [
        ([1, 2], {1, 2}, 2, 1.0),
        ([7, 8, 1], {1, 2}, 3, (1 / math.log2(4)) / IDCG_TWO_RELEVANT),
        ([7, 8, 9], {1, 2}, 3, 0.0),
        ([1, 1, 2], {1, 2}, 3, (1 + 1 / math.log2(4)) / IDCG_TWO_RELEVANT),
        ([7, 1], {1}, 1, 0.0),
        ([1], {1, 2, 3}, 1, 1.0),
    ],
    ids=[
        "perfect",
        "hit-at-rank-3",
        "no-hits",
        "repeat-earns-no-gain",
        "hit-beyond-k",
        "ideal-limited-by-k",
    ],
)
def test_ndcg_at_k(recommended, relevant, k, expected):
    assert ndcg_at_k(recommended, relevant, k) == pytest.approx(expected)


@pytest.mark.parametrize("metric", [recall_at_k, ndcg_at_k])
@pytest.mark.parametrize(("relevant", "k"), [({1}, 0), ({1}, -1), (set(), 10)])
def test_metrics_reject_invalid_inputs(metric, relevant, k):
    with pytest.raises(ValueError):
        metric([1, 2], relevant, k)


def test_evaluate_recommendations_averages_over_every_customer_including_cold_start():
    ground_truth = {1: {10, 11}, 2: {20}, 3: {30}}
    recommendations = {1: [10, 99], 2: [21, 22], 3: [30, 31]}
    requested = []

    def recommend(customer_idx):
        requested.append(customer_idx)
        return recommendations[customer_idx]

    result = evaluate_recommendations(ground_truth, recommend, recall_ks=(2,), ndcg_ks=(2,))

    assert requested == [1, 2, 3]
    assert result == {
        "n_customers": 3,
        "recall@2": pytest.approx((0.5 + 0.0 + 1.0) / 3),
        "ndcg@2": pytest.approx((1 / IDCG_TWO_RELEVANT + 0.0 + 1.0) / 3),
    }


def test_evaluate_recommendations_rejects_empty_ground_truth():
    with pytest.raises(ValueError):
        evaluate_recommendations({}, lambda customer_idx: [1])


def test_recent_popularity_recommends_same_top_k_to_everyone():
    baseline = RecentPopularityBaseline([3, 7, 8, 9])

    assert baseline.recommend(1, 3) == [3, 7, 8]
    assert baseline.recommend(2, 3) == [3, 7, 8]


def test_repeat_plus_popularity_dedupes_history_then_tops_up_with_popular_items():
    baseline = RepeatPlusPopularityBaseline({1: [5, 3, 5, 9]}, [3, 7, 8, 9, 10])

    assert baseline.recommend(1, 5) == [5, 3, 9, 7, 8]
    assert baseline.recommend(1, 2) == [5, 3]


def test_repeat_plus_popularity_falls_back_to_popular_items_for_cold_start():
    baseline = RepeatPlusPopularityBaseline({1: [5]}, [3, 7, 8])

    assert baseline.recommend(2, 2) == [3, 7]


def test_top_up_rejects_non_positive_k():
    with pytest.raises(ValueError):
        top_up([1], [2], 0)


def test_faiss_row_and_item_idx_are_offset_by_one():
    assert faiss_row_to_item_idx(0) == 1
    assert faiss_row_to_item_idx(41) == 42
    assert item_idx_to_faiss_row(1) == 0
    assert item_idx_to_faiss_row(42) == 41


@pytest.mark.parametrize(
    ("convert", "value"),
    [(faiss_row_to_item_idx, -1), (item_idx_to_faiss_row, 0), (item_idx_to_faiss_row, -3)],
)
def test_scalar_mapping_rejects_out_of_range_ids(convert, value):
    with pytest.raises(ValueError):
        convert(value)


def test_faiss_rows_to_item_idxs_maps_missing_rows_to_padding():
    rows = np.array([[3, 0, -1], [-1, -1, 7]], dtype=np.int64)

    item_idxs = faiss_rows_to_item_idxs(rows)

    np.testing.assert_array_equal(item_idxs, [[4, 1, 0], [0, 0, 8]])
    assert item_idxs.dtype == np.int64


def test_faiss_rows_to_item_idxs_rejects_invalid_rows():
    with pytest.raises(ValueError):
        faiss_rows_to_item_idxs(np.array([2, -2]))
    with pytest.raises(TypeError):
        faiss_rows_to_item_idxs(np.array([1.0, 2.0]))


def test_ranker_feature_names_are_the_frozen_contract():
    assert RANKER_FEATURE_NAMES == (
        "tt_score",
        "tt_rank",
        "src_two_tower",
        "co_score",
        "co_rank",
        "src_copurchase",
        "src_repeat",
        "src_popular",
        "item_cnt_7d",
        "item_cnt_28d",
        "item_trend_7d_28d",
        "item_mean_price",
        "item_product_type_idx",
        "item_colour_group_idx",
        "item_department_idx",
        "cust_age_bucket",
        "cust_cnt_28d",
        "cust_cnt_365d",
        "cust_mean_price",
        "cust_days_since_last",
        "cust_online_share",
        "ci_buy_cnt",
        "ci_days_since_last",
        "ci_same_product_code_cnt",
        "ci_same_product_type_cnt",
        "ci_same_colour_group_cnt",
    )
    assert ABLATION_EXCLUDE_FEATURES == ("tt_score", "tt_rank", "src_two_tower")


def test_compute_item_trend_compares_last_week_with_average_week():
    trend = compute_item_trend(np.array([8, 0, 3]), np.array([16, 0, 3]))

    assert trend.dtype == np.float32
    np.testing.assert_allclose(trend, [2.0, 0.0, 4.0], rtol=1e-5)


SIGNALS = {
    "tt_score": 0.5,
    "tt_rank": 3,
    "src_two_tower": 1,
    "co_score": 0.25,
    "co_rank": 2,
    "src_copurchase": 1,
    "src_repeat": 0,
    "src_popular": 1,
    "item_cnt_7d": 8,
    "item_cnt_28d": 16,
    "item_mean_price": 0.025,
    "item_product_type_idx": 4,
    "item_colour_group_idx": 2,
    "item_department_idx": 7,
    "cust_age_bucket": 3,
    "cust_cnt_28d": 5,
    "cust_cnt_365d": 40,
    "cust_mean_price": 0.03,
    "cust_days_since_last": 6,
    "cust_online_share": 0.75,
    "ci_buy_cnt": 2,
    "ci_days_since_last": 10,
    "ci_same_product_code_cnt": 1,
    "ci_same_product_type_cnt": 3,
    "ci_same_colour_group_cnt": 4,
}


def test_build_feature_matrix_puts_each_signal_in_its_named_column():
    matrix = build_feature_matrix({name: [value] for name, value in SIGNALS.items()})

    assert matrix.shape == (1, len(RANKER_FEATURE_NAMES))
    assert matrix.dtype == np.float32
    row = dict(zip(RANKER_FEATURE_NAMES, matrix[0].tolist(), strict=True))
    assert row == pytest.approx({**SIGNALS, "item_trend_7d_28d": 2.0}, rel=1e-5)


def test_build_feature_matrix_fills_missing_signals_with_sentinels():
    signals = {name: [math.nan] for name in BASE_SIGNAL_NAMES} | {"tt_rank": [None]}

    row = dict(zip(RANKER_FEATURE_NAMES, build_feature_matrix(signals)[0].tolist(), strict=True))

    assert row["tt_rank"] == MISSING_TT_RANK
    assert row["co_rank"] == MISSING_CO_RANK
    assert row["cust_days_since_last"] == MISSING_DAYS_SINCE
    assert row["ci_days_since_last"] == MISSING_DAYS_SINCE
    assert row["item_trend_7d_28d"] == 0.0
    assert math.isnan(row["tt_score"])
    assert math.isnan(row["co_score"])
    assert math.isnan(row["item_mean_price"])
    assert math.isnan(row["cust_mean_price"])
    assert math.isnan(row["cust_online_share"])
    zero_filled = [
        "src_two_tower",
        "src_copurchase",
        "src_repeat",
        "src_popular",
        "item_cnt_7d",
        "item_cnt_28d",
        "item_product_type_idx",
        "item_colour_group_idx",
        "item_department_idx",
        "cust_age_bucket",
        "cust_cnt_28d",
        "cust_cnt_365d",
        "ci_buy_cnt",
        "ci_same_product_code_cnt",
        "ci_same_product_type_cnt",
        "ci_same_colour_group_cnt",
    ]
    assert {name: row[name] for name in zero_filled} == dict.fromkeys(zero_filled, 0.0)


def test_build_feature_matrix_broadcasts_scalar_customer_signals_to_every_candidate():
    signals = SIGNALS | {"item_cnt_7d": [1, 2, 3], "item_cnt_28d": [4, 4, 4]}

    matrix = build_feature_matrix(signals)

    assert matrix.shape == (3, len(RANKER_FEATURE_NAMES))
    np.testing.assert_array_equal(
        matrix[:, RANKER_FEATURE_NAMES.index("cust_cnt_365d")], [40, 40, 40]
    )
    np.testing.assert_allclose(
        matrix[:, RANKER_FEATURE_NAMES.index("item_trend_7d_28d")], [1, 2, 3], rtol=1e-5
    )


def test_build_feature_matrix_rejects_missing_signal():
    signals = {name: value for name, value in SIGNALS.items() if name != "ci_buy_cnt"}

    with pytest.raises(ValueError, match="ci_buy_cnt"):
        build_feature_matrix(signals)


def test_build_feature_matrix_rejects_signals_of_different_lengths():
    signals = SIGNALS | {"item_cnt_7d": [1, 2, 3], "item_cnt_28d": [4, 4]}

    with pytest.raises(ValueError, match="inconsistent lengths"):
        build_feature_matrix(signals)
