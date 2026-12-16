"""Non-personalised and classic baselines the two-stage model must beat.

Popularity and repeat baselines run on snapshot Parquet via PyArrow, without Spark. Only the ALS
baseline imports PySpark, when it runs, so the PyArrow loaders here also serve the lean serving
image, which does not install Spark.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from datetime import date
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING

import pyarrow.parquet as pq

from common.config import RETRIEVAL_TRAIN_WINDOW, DataPaths, SnapshotPaths

if TYPE_CHECKING:
    from pyspark.sql import SparkSession


def load_ground_truth(snapshot: SnapshotPaths) -> dict[int, set[int]]:
    table = pq.read_table(snapshot.ground_truth, columns=["customer_idx", "actual_items"])
    return {
        customer_idx: set(items)
        for customer_idx, items in zip(
            table.column("customer_idx").to_pylist(),
            table.column("actual_items").to_pylist(),
            strict=True,
        )
    }


def load_popular_items(snapshot: SnapshotPaths) -> list[int]:
    """Items of ``popular_7d`` in rank order (most popular first)."""
    table = pq.read_table(snapshot.popular_7d, columns=["item_idx", "pop_rank"])
    ranked = sorted(
        zip(table.column("pop_rank").to_pylist(), table.column("item_idx").to_pylist(), strict=True)
    )
    return [item_idx for _, item_idx in ranked]


def load_user_histories(
    snapshot: SnapshotPaths, column: str = "repeat_items_28d"
) -> dict[int, list[int]]:
    """Per-customer newest-first item lists from a ``user_history`` array column."""
    table = pq.read_table(snapshot.user_history, columns=["customer_idx", column])
    return dict(
        zip(
            table.column("customer_idx").to_pylist(),
            table.column(column).to_pylist(),
            strict=True,
        )
    )


def _check_k(k: int) -> None:
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")


def top_up(ranked: Iterable[int], fallback: Iterable[int], k: int) -> list[int]:
    """First ``k`` distinct items of ``ranked`` followed by ``fallback``."""
    _check_k(k)
    result: list[int] = []
    seen: set[int] = set()
    for item in chain(ranked, fallback):
        if item not in seen:
            seen.add(item)
            result.append(item)
            if len(result) == k:
                break
    return result


class RecentPopularityBaseline:
    """Recommend last week's best sellers to everyone."""

    def __init__(self, popular_items: Sequence[int]) -> None:
        self._popular_items = list(popular_items)

    def recommend(self, customer_idx: int, k: int) -> list[int]:
        _check_k(k)
        return self._popular_items[:k]


class RepeatPlusPopularityBaseline:
    """Recommend a customer's own recent purchases, then fill with best sellers."""

    def __init__(
        self, user_histories: Mapping[int, Sequence[int]], popular_items: Sequence[int]
    ) -> None:
        self._user_histories = user_histories
        self._popular_items = list(popular_items)

    def recommend(self, customer_idx: int, k: int) -> list[int]:
        history = self._user_histories.get(customer_idx, ())
        return top_up(history, self._popular_items, k)


def fit_and_recommend_als(
    spark: SparkSession,
    data_dir: Path,
    eval_customer_idxs: Sequence[int],
    popular_items: Sequence[int],
    k: int = 100,
    rank: int = 64,
    reg_param: float = 0.01,
    alpha: float = 40.0,
    max_iter: int = 15,
    seed: int = 42,
) -> dict[int, list[int]]:
    """Implicit-feedback ALS fitted on ``RETRIEVAL_TRAIN_WINDOW`` purchase counts.

    Every customer in ``eval_customer_idxs`` gets ``k`` items: ALS's ranking, topped up with
    ``popular_items`` when ALS returns fewer (or nothing, for customers unseen in training).
    """
    from pyspark.ml.recommendation import ALS
    from pyspark.sql import functions as F

    _check_k(k)
    start, end = (date.fromisoformat(day) for day in RETRIEVAL_TRAIN_WINDOW)
    purchase_counts = (
        spark.read.parquet(str(DataPaths(data_dir).interactions))
        .where(F.col("t_dat").between(F.lit(start), F.lit(end)))
        .groupBy("customer_idx", "item_idx")
        .agg(F.count(F.lit(1)).cast("float").alias("n"))
    )
    als = ALS(
        userCol="customer_idx",
        itemCol="item_idx",
        ratingCol="n",
        implicitPrefs=True,
        coldStartStrategy="drop",
        rank=rank,
        regParam=reg_param,
        alpha=alpha,
        maxIter=max_iter,
        seed=seed,
    )
    model = als.fit(purchase_counts)

    customers = list(dict.fromkeys(int(customer_idx) for customer_idx in eval_customer_idxs))
    requested = spark.createDataFrame([(c,) for c in customers], "customer_idx INT")
    als_ranked = {
        row["customer_idx"]: [rec["item_idx"] for rec in row["recommendations"]]
        for row in model.recommendForUserSubset(requested, k).collect()
    }
    return {
        customer_idx: top_up(als_ranked.get(customer_idx, ()), popular_items, k)
        for customer_idx in customers
    }
