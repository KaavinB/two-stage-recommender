"""Ranker feature contract shared by offline ranking and online serving.

Both sides gather the same *base signals* per (customer, candidate item) pair and call
``build_feature_matrix``, which fills missing values, derives ``item_trend_7d_28d`` and
returns the columns in ``RANKER_FEATURE_NAMES`` order. Keeping that logic in one function
is what guarantees there is no training/serving skew.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

RANKER_FEATURE_NAMES: tuple[str, ...] = (
    # Retrieval and candidate sources
    "tt_score",
    "tt_rank",
    "src_two_tower",
    "co_score",
    "co_rank",
    "src_copurchase",
    "src_repeat",
    "src_popular",
    # Item
    "item_cnt_7d",
    "item_cnt_28d",
    "item_trend_7d_28d",
    "item_mean_price",
    "item_product_type_idx",
    "item_colour_group_idx",
    "item_department_idx",
    # Customer
    "cust_age_bucket",
    "cust_cnt_28d",
    "cust_cnt_365d",
    "cust_mean_price",
    "cust_days_since_last",
    "cust_online_share",
    # Customer x item
    "ci_buy_cnt",
    "ci_days_since_last",
    "ci_same_product_code_cnt",
    "ci_same_product_type_cnt",
    "ci_same_colour_group_cnt",
)
ABLATION_EXCLUDE_FEATURES: tuple[str, ...] = ("tt_score", "tt_rank", "src_two_tower")

MISSING_TT_RANK = 1000.0
MISSING_CO_RANK = 1000.0
MISSING_DAYS_SINCE = 999.0

DERIVED_FEATURE_NAMES: tuple[str, ...] = ("item_trend_7d_28d",)
BASE_SIGNAL_NAMES: tuple[str, ...] = tuple(
    name for name in RANKER_FEATURE_NAMES if name not in DERIVED_FEATURE_NAMES
)

# Value that replaces a missing (NaN/None) base signal. NaN means "leave missing" so the
# gradient-boosted ranker uses its learned default direction (e.g. price of a never-sold item).
FEATURE_FILL_VALUES: dict[str, float] = {
    "tt_score": math.nan,
    "tt_rank": MISSING_TT_RANK,
    "src_two_tower": 0.0,
    "co_score": math.nan,
    "co_rank": MISSING_CO_RANK,
    "src_copurchase": 0.0,
    "src_repeat": 0.0,
    "src_popular": 0.0,
    "item_cnt_7d": 0.0,
    "item_cnt_28d": 0.0,
    "item_mean_price": math.nan,
    "item_product_type_idx": 0.0,
    "item_colour_group_idx": 0.0,
    "item_department_idx": 0.0,
    "cust_age_bucket": 0.0,
    "cust_cnt_28d": 0.0,
    "cust_cnt_365d": 0.0,
    "cust_mean_price": math.nan,
    "cust_days_since_last": MISSING_DAYS_SINCE,
    "cust_online_share": math.nan,
    "ci_buy_cnt": 0.0,
    "ci_days_since_last": MISSING_DAYS_SINCE,
    "ci_same_product_code_cnt": 0.0,
    "ci_same_product_type_cnt": 0.0,
    "ci_same_colour_group_cnt": 0.0,
}
if set(FEATURE_FILL_VALUES) != set(BASE_SIGNAL_NAMES):
    raise RuntimeError("FEATURE_FILL_VALUES must define exactly one value per base signal")

# Where each base signal comes from; offline feature building and serving read the same columns.
# Signals of a blended candidate (``ranking.candidates.CandidateRecord`` fields).
CANDIDATE_SIGNALS: tuple[str, ...] = (
    "tt_score",
    "tt_rank",
    "src_two_tower",
    "co_score",
    "co_rank",
    "src_copurchase",
    "src_repeat",
    "src_popular",
)
# Item signals copied from the ``items`` table: feature name -> items column.
ITEM_ATTRIBUTE_FEATURES: dict[str, str] = {
    "item_product_type_idx": "product_type_idx",
    "item_colour_group_idx": "colour_group_idx",
    "item_department_idx": "department_idx",
}
# Columns of a snapshot's ``item_stats`` and ``customer_stats`` tables (named as the signals).
ITEM_STATS_COLUMNS: tuple[str, ...] = ("item_cnt_7d", "item_cnt_28d", "item_mean_price")
CUSTOMER_STATS_COLUMNS: tuple[str, ...] = (
    "cust_cnt_28d",
    "cust_cnt_365d",
    "cust_mean_price",
    "cust_days_since_last",
    "cust_online_share",
)

# Customer x item affinities, aggregated from purchases strictly before a snapshot's as-of date
# and stored as snapshot tables, so serving looks up exactly what offline feature building joins.
# ``customer_item_stats`` holds (customer_idx, item_idx, *CUSTOMER_ITEM_STATS_COLUMNS).
CUSTOMER_ITEM_STATS_TABLE = "customer_item_stats"
CUSTOMER_ITEM_STATS_COLUMNS: tuple[str, ...] = ("ci_buy_cnt", "ci_days_since_last")
# Category code of a missing/blank item attribute (see ``pipelines.prepare.encode_categorical``).
MISSING_ATTRIBUTE_IDX = 0


@dataclass(frozen=True)
class AttributeAffinity:
    """``feature`` counts the customer's past purchases whose item shares the candidate's
    ``item_column`` code.

    Stored as ``(customer_idx, <item_column>, <feature>)`` rows in snapshot table ``table``.
    Purchases with the missing code are never counted, so a missing code matches nothing.
    """

    feature: str
    item_column: str
    table: str


ATTRIBUTE_AFFINITIES: tuple[AttributeAffinity, ...] = (
    AttributeAffinity("ci_same_product_code_cnt", "product_code_idx", "cust_product_code_counts"),
    AttributeAffinity("ci_same_product_type_cnt", "product_type_idx", "cust_product_type_counts"),
    AttributeAffinity("ci_same_colour_group_cnt", "colour_group_idx", "cust_colour_group_counts"),
)
AFFINITY_TABLES: tuple[str, ...] = (
    CUSTOMER_ITEM_STATS_TABLE,
    *(affinity.table for affinity in ATTRIBUTE_AFFINITIES),
)


class SignalSource(Protocol):
    """Anything indexable by column name: a dict of arrays, a pandas DataFrame, etc."""

    def __contains__(self, key: object) -> bool: ...

    def __getitem__(self, key: str) -> Any: ...


def compute_item_trend(cnt_7d: Any, cnt_28d: Any) -> Any:
    """Ratio of last-week sales to the average week of the last four weeks, in float32."""
    cnt_7d = np.asarray(cnt_7d, dtype=np.float32)
    cnt_28d = np.asarray(cnt_28d, dtype=np.float32)
    return cnt_7d / (cnt_28d / np.float32(4.0) + np.float32(1e-6))


def build_feature_matrix(signals: SignalSource) -> np.ndarray:
    """Assemble the ``(N, len(RANKER_FEATURE_NAMES))`` float32 ranker input.

    ``signals`` must provide every name in ``BASE_SIGNAL_NAMES`` as a 1-D array of length N or
    as a scalar, which is broadcast (e.g. one customer's features for all their candidates).
    Missing values (NaN/None) are replaced by ``FEATURE_FILL_VALUES``; any extra keys, including
    a precomputed trend, are ignored.
    """
    missing = [name for name in BASE_SIGNAL_NAMES if name not in signals]
    if missing:
        raise ValueError(f"missing base signals: {missing}")

    raw = {name: np.asarray(signals[name], dtype=np.float32) for name in BASE_SIGNAL_NAMES}
    not_vectors = [name for name, values in raw.items() if values.ndim > 1]
    if not_vectors:
        raise ValueError(f"signals must be scalars or 1-D arrays: {not_vectors}")
    lengths = {values.shape[0] for values in raw.values() if values.ndim == 1}
    if len(lengths) > 1:
        raise ValueError(f"signals have inconsistent lengths: {sorted(lengths)}")
    n_rows = lengths.pop() if lengths else 1

    columns = {
        name: np.broadcast_to(
            np.where(np.isnan(values), np.float32(FEATURE_FILL_VALUES[name]), values), (n_rows,)
        )
        for name, values in raw.items()
    }
    columns["item_trend_7d_28d"] = compute_item_trend(
        columns["item_cnt_7d"], columns["item_cnt_28d"]
    )
    return np.column_stack([columns[name] for name in RANKER_FEATURE_NAMES]).astype(
        np.float32, copy=False
    )
