"""Point-in-time ranker features for blended candidates, built in Spark.

For target week ``split`` every feature of a (customer, candidate item) pair reads only
interactions strictly before the week's start: item and customer statistics come from the
week's snapshot, and customer x item affinities are aggregated here from the same past
purchases. ``export_serving_affinities`` writes those affinities as of the serving date with
the very same Spark expressions, and ``load_ranker_split`` turns the written base signals into
the ranker input with ``common.features.build_feature_matrix``, exactly as serving does.

Usage: ``python -m ranking.features --data-dir data [--candidates-dir data/candidates]
[--output-dir data/ranker_features] [--weeks ranker_w1 ... val test]
[--export-serving-affinities]``
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from common.config import (
    SERVING_AS_OF_DATE,
    SERVING_SNAPSHOT,
    TARGET_WEEKS,
    DataPaths,
    snapshot_as_of,
)
from common.features import (
    ATTRIBUTE_AFFINITIES,
    BASE_SIGNAL_NAMES,
    CUSTOMER_ITEM_STATS_TABLE,
    ITEM_ATTRIBUTE_FEATURES,
    MISSING_ATTRIBUTE_IDX,
    RANKER_FEATURE_NAMES,
    build_feature_matrix,
)
from pipelines.spark_session import create_spark_session

KEY_COLUMNS: tuple[str, ...] = ("customer_idx", "item_idx", "label")
CANDIDATE_SIGNALS: tuple[str, ...] = (
    "tt_score",
    "tt_rank",
    "src_two_tower",
    "src_repeat",
    "src_popular",
)
FEATURE_TABLE_COLUMNS: tuple[str, ...] = (*KEY_COLUMNS, *BASE_SIGNAL_NAMES)
ITEM_STATS_COLUMNS: tuple[str, ...] = ("item_cnt_7d", "item_cnt_28d", "item_mean_price")
CUSTOMER_STATS_COLUMNS: tuple[str, ...] = (
    "cust_cnt_28d",
    "cust_cnt_365d",
    "cust_mean_price",
    "cust_days_since_last",
    "cust_online_share",
)


def past_interactions(
    interactions: DataFrame, as_of: date, customers: DataFrame | None = None
) -> DataFrame:
    """Purchases strictly before ``as_of``, limited to the ``customer_idx`` values of
    ``customers`` when given."""
    past = interactions.where(F.col("t_dat") < F.lit(as_of))
    if customers is not None:
        past = past.join(
            customers.select("customer_idx").distinct(), on="customer_idx", how="left_semi"
        )
    return past


def build_affinity_tables(past: DataFrame, items: DataFrame, as_of: date) -> dict[str, DataFrame]:
    """Customer x item affinity tables keyed by name (``common.features.AFFINITY_TABLES``).

    Only purchases in ``past`` strictly before ``as_of`` count; ``ci_days_since_last`` is the
    number of days from the last of them to ``as_of``.
    """
    past = past.where(F.col("t_dat") < F.lit(as_of))
    tables = {
        CUSTOMER_ITEM_STATS_TABLE: past.groupBy("customer_idx", "item_idx").agg(
            F.count(F.lit(1)).cast("int").alias("ci_buy_cnt"),
            F.datediff(F.lit(as_of), F.max("t_dat")).alias("ci_days_since_last"),
        )
    }
    purchases = past.select("customer_idx", "item_idx").join(
        items.select("item_idx", *(affinity.item_column for affinity in ATTRIBUTE_AFFINITIES)),
        on="item_idx",
    )
    for affinity in ATTRIBUTE_AFFINITIES:
        tables[affinity.table] = (
            purchases.where(F.col(affinity.item_column) != MISSING_ATTRIBUTE_IDX)
            .groupBy("customer_idx", affinity.item_column)
            .agg(F.count(F.lit(1)).cast("int").alias(affinity.feature))
        )
    return tables


def build_candidate_features(
    candidates: DataFrame,
    interactions: DataFrame,
    items: DataFrame,
    users: DataFrame,
    item_stats: DataFrame,
    customer_stats: DataFrame,
    as_of: date,
) -> DataFrame:
    """``customer_idx``, ``item_idx``, ``label`` and every base signal of each candidate row.

    ``item_stats`` and ``customer_stats`` must come from the snapshot built as of ``as_of``.
    Signals a candidate has no data for (a cold-start customer, an item never bought, ...) are
    left null for ``build_feature_matrix`` to fill.
    """
    past = past_interactions(interactions, as_of, candidates)
    affinities = build_affinity_tables(past, items, as_of)
    item_attributes = items.select(
        "item_idx",
        *(affinity.item_column for affinity in ATTRIBUTE_AFFINITIES),
        *(F.col(column).alias(feature) for feature, column in ITEM_ATTRIBUTE_FEATURES.items()),
    )
    features = (
        candidates.select(*KEY_COLUMNS, *CANDIDATE_SIGNALS)
        .join(item_attributes, on="item_idx", how="left")
        .join(item_stats.select("item_idx", *ITEM_STATS_COLUMNS), on="item_idx", how="left")
        .join(
            users.select("customer_idx", F.col("age_bucket").alias("cust_age_bucket")),
            on="customer_idx",
            how="left",
        )
        .join(
            customer_stats.select("customer_idx", *CUSTOMER_STATS_COLUMNS),
            on="customer_idx",
            how="left",
        )
        .join(affinities[CUSTOMER_ITEM_STATS_TABLE], on=["customer_idx", "item_idx"], how="left")
    )
    for affinity in ATTRIBUTE_AFFINITIES:
        features = features.join(
            affinities[affinity.table], on=["customer_idx", affinity.item_column], how="left"
        )
    return features.select(*FEATURE_TABLE_COLUMNS)


def run_ranker_features(
    spark: SparkSession,
    data_dir: Path,
    splits: Sequence[str] | None = None,
    candidates_dir: Path | None = None,
    output_dir: Path | None = None,
) -> dict[str, int]:
    """Write ``<output_dir>/<split>`` feature tables for ``splits`` (default: every target week)
    from ``<candidates_dir>/<split>`` and return their row counts.

    ``candidates_dir`` and ``output_dir`` default to ``DataPaths.candidates`` and
    ``DataPaths.ranker_features``.
    """
    selected = list(TARGET_WEEKS) if splits is None else list(dict.fromkeys(splits))
    unknown = [split for split in selected if split not in TARGET_WEEKS]
    if unknown:
        raise ValueError(f"unknown splits {unknown}; expected some of {list(TARGET_WEEKS)}")
    paths = DataPaths(data_dir)
    candidates_dir = paths.candidates if candidates_dir is None else Path(candidates_dir)
    output_dir = paths.ranker_features if output_dir is None else Path(output_dir)

    interactions = spark.read.parquet(str(paths.interactions)).cache()
    items = spark.read.parquet(str(paths.items))
    users = spark.read.parquet(str(paths.users))
    counts: dict[str, int] = {}
    try:
        for split in selected:
            snapshot = paths.snapshot(split)
            features = build_candidate_features(
                spark.read.parquet(str(candidates_dir / split)),
                interactions,
                items,
                users,
                spark.read.parquet(str(snapshot.item_stats)),
                spark.read.parquet(str(snapshot.customer_stats)),
                date.fromisoformat(snapshot_as_of(split)),
            )
            features.write.mode("overwrite").parquet(str(output_dir / split))
            counts[split] = spark.read.parquet(str(output_dir / split)).count()
    finally:
        interactions.unpersist()
    return counts


def export_serving_affinities(
    spark: SparkSession,
    data_dir: Path,
    output_dir: Path | None = None,
    as_of: str = SERVING_AS_OF_DATE,
    customer_idxs: Sequence[int] | None = None,
) -> dict[str, int]:
    """Write the customer x item affinity tables as of ``as_of`` and return their row counts.

    Tables go to ``<output_dir>/<table>`` (default: the ``serving`` snapshot, which requires
    ``as_of == SERVING_AS_OF_DATE``). They are built by the same code as offline features, over
    every customer or only ``customer_idxs``.
    """
    paths = DataPaths(data_dir)
    if output_dir is None:
        if as_of != SERVING_AS_OF_DATE:
            raise ValueError(
                f"the serving snapshot is as of {SERVING_AS_OF_DATE}; pass an output_dir to "
                f"export affinities as of {as_of}"
            )
        output_dir = paths.snapshot(SERVING_SNAPSHOT).root
    output_dir = Path(output_dir)
    as_of_date = date.fromisoformat(as_of)
    customers = (
        None
        if customer_idxs is None
        else spark.createDataFrame(
            [(int(customer),) for customer in dict.fromkeys(customer_idxs)], "customer_idx INT"
        )
    )
    past = past_interactions(spark.read.parquet(str(paths.interactions)), as_of_date, customers)
    tables = build_affinity_tables(past, spark.read.parquet(str(paths.items)), as_of_date)
    counts: dict[str, int] = {}
    for name, table in tables.items():
        table.write.mode("overwrite").parquet(str(output_dir / name))
        counts[name] = spark.read.parquet(str(output_dir / name)).count()
    return counts


@dataclass(frozen=True)
class RankerSplit:
    """Ranker rows of one or more weeks, sorted by ``(qid, item_idx)``.

    ``X`` is ``[N, len(feature_names)]`` float32, ``y`` the 0/1 labels and ``qid`` the query
    (one per week and customer), non-decreasing as XGBoost requires.
    """

    X: np.ndarray
    y: np.ndarray
    customer_idx: np.ndarray
    item_idx: np.ndarray
    qid: np.ndarray
    feature_names: tuple[str, ...]

    @property
    def n_queries(self) -> int:
        return len(np.unique(self.qid))


def _read_split_table(feature_dir: Path, split: str, require_positive: bool) -> pa.Table:
    table = pq.read_table(Path(feature_dir) / split, columns=list(FEATURE_TABLE_COLUMNS))
    for column in KEY_COLUMNS:
        if table.column(column).null_count:
            raise ValueError(f"{split}: column {column!r} must not contain nulls")
    if require_positive:
        positives = table.group_by("customer_idx").aggregate([("label", "max")])
        with_positive = positives.filter(pc.greater(positives.column("label_max"), 0))
        table = table.filter(
            pc.is_in(
                table.column("customer_idx"),
                value_set=with_positive.column("customer_idx").combine_chunks(),
            )
        )
    return table.sort_by([("customer_idx", "ascending"), ("item_idx", "ascending")])


def _float32_values(column: pa.ChunkedArray) -> np.ndarray:
    """Column values as float32 with nulls as NaN."""
    return column.cast(pa.float64()).to_numpy().astype(np.float32)


def load_ranker_split(
    feature_dir: Path, splits: Sequence[str], require_positive: bool = False
) -> RankerSplit:
    """Ranker input for the feature tables of ``splits``, one query per (split, customer).

    With ``require_positive`` only queries with at least one purchased candidate are kept:
    the others carry no learning signal, so this is for fitting and early stopping only, never
    for evaluation. ``X`` is built by ``build_feature_matrix``, the function serving uses.
    """
    if not splits:
        raise ValueError("splits must name at least one feature table")
    customers, items, labels, qids = [], [], [], []
    signals: dict[str, list[np.ndarray]] = {name: [] for name in BASE_SIGNAL_NAMES}
    n_queries = 0
    for split in splits:
        table = _read_split_table(feature_dir, split, require_positive)
        split_customers = table.column("customer_idx").to_numpy().astype(np.int64)
        split_items = table.column("item_idx").to_numpy().astype(np.int64)
        duplicate = (split_customers[1:] == split_customers[:-1]) & (
            split_items[1:] == split_items[:-1]
        )
        if duplicate.any():
            raise ValueError(f"{split} lists a (customer_idx, item_idx) candidate more than once")
        unique_customers, query_of_row = np.unique(split_customers, return_inverse=True)
        customers.append(split_customers)
        items.append(split_items)
        labels.append(table.column("label").to_numpy().astype(np.int32))
        qids.append(query_of_row.astype(np.int64) + n_queries)
        n_queries += len(unique_customers)
        for name in BASE_SIGNAL_NAMES:
            signals[name].append(_float32_values(table.column(name)))

    return RankerSplit(
        X=build_feature_matrix({name: np.concatenate(parts) for name, parts in signals.items()}),
        y=np.concatenate(labels),
        customer_idx=np.concatenate(customers),
        item_idx=np.concatenate(items),
        qid=np.concatenate(qids),
        feature_names=RANKER_FEATURE_NAMES,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--candidates-dir", type=Path, default=None, help="default: <data-dir>/candidates"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None, help="default: <data-dir>/ranker_features"
    )
    parser.add_argument(
        "--weeks",
        nargs="*",
        choices=list(TARGET_WEEKS),
        default=None,
        help="target weeks to build (default: all; pass none to only export affinities)",
    )
    parser.add_argument(
        "--export-serving-affinities",
        action="store_true",
        help=f"also write affinity tables as of {SERVING_AS_OF_DATE} to the serving snapshot",
    )
    args = parser.parse_args(argv)

    spark = create_spark_session("ranker-features")
    try:
        result: dict[str, dict[str, int]] = {}
        if args.weeks != []:
            result["ranker_features"] = run_ranker_features(
                spark, args.data_dir, args.weeks, args.candidates_dir, args.output_dir
            )
        if args.export_serving_affinities:
            result["serving_affinities"] = export_serving_affinities(spark, args.data_dir)
    finally:
        spark.stop()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
