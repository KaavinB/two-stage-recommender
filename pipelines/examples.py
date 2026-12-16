"""Two-tower training examples: (recent purchase history, age bucket) -> purchased item.

Usage: ``python -m pipelines.examples --data-dir data``
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from common.config import RETRIEVAL_TRAIN_WINDOW, SHOPPING_DAYS_LOOKBACK, DataPaths
from pipelines.history import daily_baskets, history_from_baskets
from pipelines.spark_session import create_spark_session


def build_retrieval_examples(
    interactions: DataFrame,
    users: DataFrame,
    start: str = RETRIEVAL_TRAIN_WINDOW[0],
    end: str = RETRIEVAL_TRAIN_WINDOW[1],
) -> DataFrame:
    """One row per item a customer bought on a day in ``[start, end]``.

    ``hist`` holds items from the customer's previous ``SHOPPING_DAYS_LOOKBACK`` shopping days,
    strictly before ``t_dat``, so neither same-day basket mates nor future purchases leak in.
    """
    earlier_days = (
        Window.partitionBy("customer_idx").orderBy("t_dat").rowsBetween(-SHOPPING_DAYS_LOOKBACK, -1)
    )
    with_history = daily_baskets(interactions).withColumn(
        "hist", history_from_baskets(F.collect_list("basket").over(earlier_days))
    )
    # The date filter must come after the window so early targets still see older history.
    in_window = with_history.where(F.size("hist") > 0).where(
        F.col("t_dat").between(F.lit(date.fromisoformat(start)), F.lit(date.fromisoformat(end)))
    )
    return (
        in_window.select("customer_idx", "hist", "t_dat", F.explode("basket").alias("target"))
        .join(users.select("customer_idx", "age_bucket"), on="customer_idx")
        .select("customer_idx", "hist", "age_bucket", "target", "t_dat")
    )


def run_examples(spark: SparkSession, data_dir: Path) -> int:
    """Write ``retrieval_train`` and return its number of examples."""
    paths = DataPaths(data_dir)
    interactions = spark.read.parquet(str(paths.interactions))
    users = spark.read.parquet(str(paths.users))
    build_retrieval_examples(interactions, users).write.mode("overwrite").parquet(
        str(paths.retrieval_train)
    )
    return spark.read.parquet(str(paths.retrieval_train)).count()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args(argv)

    spark = create_spark_session("examples")
    try:
        n_examples = run_examples(spark, args.data_dir)
    finally:
        spark.stop()
    print(f"wrote {n_examples} retrieval examples")


if __name__ == "__main__":
    main()
