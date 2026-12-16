"""Raw H&M CSVs -> indexed ``items``, ``users`` and ``interactions`` Parquet tables.

Usage: ``python -m pipelines.prepare --data-dir data [--sample-frac 0.05 --seed 7]``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from pyspark.sql import Column, DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from common.config import (
    AGE_BUCKET_EDGES,
    AGE_PATTERN,
    ITEM_CAT_COLS,
    ITEM_CAT_IDX_COLS,
    N_AGE_BUCKETS,
    DataPaths,
)
from pipelines.spark_session import create_spark_session

USER_CAT_COLS: tuple[str, ...] = ("club_member_status", "fashion_news_frequency")
USER_CAT_IDX_COLS: tuple[str, ...] = ("club_member_status_idx", "fashion_news_frequency_idx")
# Users are sampled by hashing customer_id, in steps of 1 / SAMPLE_RESOLUTION.
SAMPLE_RESOLUTION = 1_000_000


def age_bucket_expr(age: Column) -> Column:
    """Spark twin of ``common.config.age_to_bucket`` for a raw string age column."""
    text = F.trim(age)
    value = text.cast("double")
    bucket = F.when(value < AGE_BUCKET_EDGES[0], 1)
    for index, edge in enumerate(AGE_BUCKET_EDGES[1:], start=2):
        bucket = bucket.when(value < edge, index)
    bucket = bucket.otherwise(N_AGE_BUCKETS)
    # \z (absolute end of input): Java's $ would also match before a trailing newline.
    return F.when(text.rlike(f"^{AGE_PATTERN}" + r"\z"), bucket).otherwise(0).cast("int")


def sample_mask(customer_id: Column, sample_frac: float, seed: int) -> Column:
    """Deterministic per-customer Bernoulli(sample_frac) draw that ignores Spark partitioning."""
    draw = F.pmod(F.xxhash64(customer_id, F.lit(seed)), F.lit(SAMPLE_RESOLUTION))
    return draw < F.lit(round(sample_frac * SAMPLE_RESOLUTION))


def encode_categorical(df: DataFrame, col: str, idx_col: str) -> DataFrame:
    """Add ``idx_col``: 1-based codes in sorted order of distinct values, 0 for null/blank."""
    non_blank = F.when(F.trim(F.col(col)) != "", F.col(col))
    codes = (
        df.select(non_blank.alias(col))
        .where(F.col(col).isNotNull())
        .distinct()
        .withColumn(idx_col, F.row_number().over(Window.orderBy(col)))
    )
    return df.join(codes, on=col, how="left").fillna(0, subset=[idx_col])


def _read_csv(spark: SparkSession, path: Path) -> DataFrame:
    # escape='"' parses RFC 4180 doubled quotes inside quoted fields such as prod_name.
    return spark.read.csv(str(path), header=True, escape='"')


def _require_unique_ids(df: DataFrame, id_col: str, table: str) -> None:
    n_rows, n_distinct = df.agg(F.count(F.lit(1)), F.countDistinct(id_col)).first()
    if n_rows != n_distinct:
        raise ValueError(f"{table}.{id_col} must be non-null and unique")


def build_items(articles: DataFrame) -> DataFrame:
    """Full catalogue with ``item_idx`` 1..N in ``article_id`` order (0 is padding)."""
    items = articles.withColumn("item_idx", F.row_number().over(Window.orderBy("article_id")))
    items = encode_categorical(items, "product_code", "product_code_idx")
    for col, idx_col in zip(ITEM_CAT_COLS, ITEM_CAT_IDX_COLS, strict=True):
        items = encode_categorical(items, col, idx_col)
    return items.select("article_id", "item_idx", "product_code_idx", *ITEM_CAT_IDX_COLS)


def build_users(customers: DataFrame, sample_frac: float | None, seed: int) -> DataFrame:
    """Users with dense ``customer_idx`` 1..M over the (optionally sampled) customers.

    Categorical codes are computed on the full table so they do not depend on the sample.
    """
    users = customers
    for col, idx_col in zip(USER_CAT_COLS, USER_CAT_IDX_COLS, strict=True):
        users = encode_categorical(users, col, idx_col)
    if sample_frac is not None and sample_frac < 1.0:
        users = users.where(sample_mask(F.col("customer_id"), sample_frac, seed))
    users = users.withColumn("customer_idx", F.row_number().over(Window.orderBy("customer_id")))
    return users.select(
        "customer_id",
        "customer_idx",
        age_bucket_expr(F.col("age")).alias("age_bucket"),
        *USER_CAT_IDX_COLS,
    )


def build_interactions(transactions: DataFrame, items: DataFrame, users: DataFrame) -> DataFrame:
    """Typed transactions keyed by ``customer_idx``/``item_idx``; unknown ids are dropped."""
    tx = transactions.select(
        F.to_date("t_dat").alias("t_dat"),
        "customer_id",
        "article_id",
        F.col("price").cast("float").alias("price"),
        F.col("sales_channel_id").cast("int").alias("channel"),
    )
    return (
        tx.join(items.select("article_id", "item_idx"), on="article_id")
        .join(users.select("customer_id", "customer_idx"), on="customer_id")
        .select("customer_idx", "item_idx", "t_dat", "price", "channel")
    )


def _max_or_zero(value: Any) -> int:
    return int(value) if value is not None else 0


def run_prepare(
    spark: SparkSession,
    data_dir: Path,
    sample_frac: float | None = None,
    seed: int = 7,
) -> dict[str, Any]:
    """Write ``items``, ``users``, ``interactions`` and ``metadata.json``; return the metadata."""
    if sample_frac is not None and not 0.0 < sample_frac <= 1.0:
        raise ValueError(f"sample_frac must be in (0, 1], got {sample_frac}")
    paths = DataPaths(data_dir)

    # Every column is read as a string (no inferSchema) so article_id keeps its leading zeros.
    articles = _read_csv(spark, paths.raw_articles)
    customers = _read_csv(spark, paths.raw_customers)
    transactions = _read_csv(spark, paths.raw_transactions)
    _require_unique_ids(articles, "article_id", "articles")
    _require_unique_ids(customers, "customer_id", "customers")

    build_items(articles).write.mode("overwrite").parquet(str(paths.items))
    build_users(customers, sample_frac, seed).write.mode("overwrite").parquet(str(paths.users))
    items = spark.read.parquet(str(paths.items))
    users = spark.read.parquet(str(paths.users))
    build_interactions(transactions, items, users).write.mode("overwrite").parquet(
        str(paths.interactions)
    )
    interactions = spark.read.parquet(str(paths.interactions))

    item_row = items.agg(
        F.max("item_idx"), F.max("product_code_idx"), *(F.max(c) for c in ITEM_CAT_IDX_COLS)
    ).first()
    user_row = users.agg(F.max("customer_idx"), *(F.max(c) for c in USER_CAT_IDX_COLS)).first()
    n_users = _max_or_zero(user_row[0])
    if n_users == 0:
        raise ValueError(f"sample_frac={sample_frac} with seed={seed} selected no customers")

    metadata: dict[str, Any] = {
        "n_items": _max_or_zero(item_row[0]),
        "n_users": n_users,
        "n_product_codes": _max_or_zero(item_row[1]),
        "cat_sizes": [_max_or_zero(value) for value in item_row[2:]],
        "n_age_buckets": N_AGE_BUCKETS,
        "user_cat_sizes": {
            col: _max_or_zero(value)
            for col, value in zip(USER_CAT_IDX_COLS, user_row[1:], strict=True)
        },
        "n_interactions": interactions.count(),
        "sample_frac": sample_frac,
        "seed": seed,
    }
    paths.metadata.write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--sample-frac", type=float, default=None)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)

    spark = create_spark_session("prepare")
    try:
        metadata = run_prepare(spark, args.data_dir, args.sample_frac, args.seed)
    finally:
        spark.stop()
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
