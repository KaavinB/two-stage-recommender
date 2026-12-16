"""Point-in-time feature snapshots, one per target week plus one for serving.

A snapshot built "as of" a week's start date only reads interactions strictly before that
date; the week's own purchases appear only in its ``ground_truth`` table.

Usage: ``python -m pipelines.features --data-dir data [--weeks val test] [--no-serving]``
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from pyspark.sql import Column, DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from common.config import (
    POPULAR_TOP_K,
    POPULARITY_LOOKBACK_DAYS,
    REPEAT_LOOKBACK_DAYS,
    SERVING_AS_OF_DATE,
    SERVING_SNAPSHOT,
    SHOPPING_DAYS_LOOKBACK,
    TARGET_WEEKS,
    DataPaths,
)
from pipelines.history import daily_baskets, history_from_baskets
from pipelines.spark_session import create_spark_session

ONLINE_CHANNEL = 2
CUSTOMER_LONG_LOOKBACK_DAYS = 365


@dataclass(frozen=True)
class SnapshotTables:
    user_history: DataFrame
    popular_7d: DataFrame
    item_stats: DataFrame
    customer_stats: DataFrame
    ground_truth: DataFrame | None


def _since(as_of: date, days: int) -> Column:
    """First date of the ``days``-day window ending the day before ``as_of``."""
    return F.lit(as_of - timedelta(days=days))


def build_user_history(baskets: DataFrame, past: DataFrame, as_of: date) -> DataFrame:
    """``hist`` (same construction as retrieval examples) and newest-first ``repeat_items_28d``."""
    newest_first = Window.partitionBy("customer_idx").orderBy(F.desc("t_dat"))
    history = (
        baskets.where(F.col("t_dat") < F.lit(as_of))
        .withColumn("day_rank", F.row_number().over(newest_first))
        .where(F.col("day_rank") <= SHOPPING_DAYS_LOOKBACK)
        .groupBy("customer_idx")
        .agg(F.sort_array(F.collect_list(F.struct("t_dat", "basket"))).alias("days"))
        .select("customer_idx", history_from_baskets(F.col("days.basket")).alias("hist"))
    )
    repeat = (
        past.where(F.col("t_dat") >= _since(as_of, REPEAT_LOOKBACK_DAYS))
        .groupBy("customer_idx", "item_idx")
        .agg(F.datediff(F.lit(as_of), F.max("t_dat")).alias("days_ago"))
        .groupBy("customer_idx")
        .agg(F.sort_array(F.collect_list(F.struct("days_ago", "item_idx"))).alias("recent"))
        .select("customer_idx", F.col("recent.item_idx").alias("repeat_items_28d"))
    )
    return history.join(repeat, on="customer_idx", how="left").select(
        "customer_idx",
        "hist",
        F.coalesce("repeat_items_28d", F.array().cast("array<int>")).alias("repeat_items_28d"),
    )


def build_popular(past: DataFrame, as_of: date) -> DataFrame:
    """Top ``POPULAR_TOP_K`` items of the last 7 days, ranked by (count desc, item_idx asc)."""
    by_count = Window.orderBy(F.desc("pop_count"), F.asc("item_idx"))
    return (
        past.where(F.col("t_dat") >= _since(as_of, POPULARITY_LOOKBACK_DAYS))
        .groupBy("item_idx")
        .agg(F.count(F.lit(1)).cast("int").alias("pop_count"))
        .withColumn("pop_rank", F.row_number().over(by_count))
        .where(F.col("pop_rank") <= POPULAR_TOP_K)
        .select("item_idx", "pop_count", "pop_rank")
    )


def build_item_stats(past: DataFrame, as_of: date) -> DataFrame:
    return past.groupBy("item_idx").agg(
        F.count(F.when(F.col("t_dat") >= _since(as_of, POPULARITY_LOOKBACK_DAYS), 1))
        .cast("int")
        .alias("item_cnt_7d"),
        F.count(F.when(F.col("t_dat") >= _since(as_of, REPEAT_LOOKBACK_DAYS), 1))
        .cast("int")
        .alias("item_cnt_28d"),
        F.avg("price").alias("item_mean_price"),
    )


def build_customer_stats(past: DataFrame, as_of: date) -> DataFrame:
    return past.groupBy("customer_idx").agg(
        F.count(F.when(F.col("t_dat") >= _since(as_of, REPEAT_LOOKBACK_DAYS), 1))
        .cast("int")
        .alias("cust_cnt_28d"),
        F.count(F.when(F.col("t_dat") >= _since(as_of, CUSTOMER_LONG_LOOKBACK_DAYS), 1))
        .cast("int")
        .alias("cust_cnt_365d"),
        F.avg("price").alias("cust_mean_price"),
        F.datediff(F.lit(as_of), F.max("t_dat")).alias("cust_days_since_last"),
        F.avg(F.when(F.col("channel") == ONLINE_CHANNEL, 1.0).otherwise(0.0)).alias(
            "cust_online_share"
        ),
    )


def build_ground_truth(interactions: DataFrame, start: date, end: date) -> DataFrame:
    """Every customer who bought in ``[start, end]``, including ones with no earlier purchases."""
    return (
        interactions.where(F.col("t_dat").between(F.lit(start), F.lit(end)))
        .groupBy("customer_idx")
        .agg(F.array_sort(F.collect_set("item_idx")).alias("actual_items"))
    )


def build_snapshot(
    interactions: DataFrame,
    baskets: DataFrame,
    as_of: str,
    target_end: str | None,
) -> SnapshotTables:
    """Feature tables from interactions strictly before ``as_of``.

    ``baskets`` must be ``daily_baskets(interactions)``. When ``target_end`` is given, the
    ground truth covers ``[as_of, target_end]``.
    """
    as_of_date = date.fromisoformat(as_of)
    past = interactions.where(F.col("t_dat") < F.lit(as_of_date))
    ground_truth = (
        None
        if target_end is None
        else build_ground_truth(interactions, as_of_date, date.fromisoformat(target_end))
    )
    return SnapshotTables(
        user_history=build_user_history(baskets, past, as_of_date),
        popular_7d=build_popular(past, as_of_date),
        item_stats=build_item_stats(past, as_of_date),
        customer_stats=build_customer_stats(past, as_of_date),
        ground_truth=ground_truth,
    )


def run_features(
    spark: SparkSession,
    data_dir: Path,
    weeks: Sequence[str] | None = None,
    include_serving: bool = True,
) -> dict[str, dict[str, int]]:
    """Write snapshots for ``weeks`` (default: all target weeks) and optionally ``serving``.

    Returns the row count of every written table, keyed by snapshot then table name.
    """
    selected = list(TARGET_WEEKS) if weeks is None else list(dict.fromkeys(weeks))
    unknown = [week for week in selected if week not in TARGET_WEEKS]
    if unknown:
        raise ValueError(f"unknown weeks {unknown}; expected some of {list(TARGET_WEEKS)}")
    plan: list[tuple[str, str, str | None]] = [(week, *TARGET_WEEKS[week]) for week in selected]
    if include_serving:
        plan.append((SERVING_SNAPSHOT, SERVING_AS_OF_DATE, None))

    paths = DataPaths(data_dir)
    interactions = spark.read.parquet(str(paths.interactions)).cache()
    baskets = daily_baskets(interactions).cache()
    counts: dict[str, dict[str, int]] = {}
    try:
        for name, as_of, target_end in plan:
            snapshot_paths = paths.snapshot(name)
            tables = build_snapshot(interactions, baskets, as_of, target_end)
            outputs = {
                snapshot_paths.user_history: tables.user_history,
                snapshot_paths.popular_7d: tables.popular_7d,
                snapshot_paths.item_stats: tables.item_stats,
                snapshot_paths.customer_stats: tables.customer_stats,
            }
            if tables.ground_truth is not None:
                outputs[snapshot_paths.ground_truth] = tables.ground_truth
            counts[name] = {}
            for path, table in outputs.items():
                table.write.mode("overwrite").parquet(str(path))
                counts[name][path.name] = spark.read.parquet(str(path)).count()
    finally:
        baskets.unpersist()
        interactions.unpersist()
    return counts


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--weeks", nargs="+", choices=list(TARGET_WEEKS), default=None)
    parser.add_argument("--no-serving", action="store_true", help="skip the serving snapshot")
    args = parser.parse_args(argv)

    spark = create_spark_session("features")
    try:
        counts = run_features(spark, args.data_dir, args.weeks, not args.no_serving)
    finally:
        spark.stop()
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
