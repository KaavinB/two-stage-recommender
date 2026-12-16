"""Evaluate baselines on one target week's snapshot.

Usage: ``python -m evaluation.evaluate --data-dir data --split val --methods popularity repeat als
[--output artifacts/results/val_baselines.json]``
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path

from pyspark.sql import SparkSession

from common.config import TARGET_WEEKS, DataPaths, SnapshotPaths
from evaluation.baselines import (
    RecentPopularityBaseline,
    RepeatPlusPopularityBaseline,
    fit_and_recommend_als,
    load_ground_truth,
    load_popular_items,
    load_user_histories,
)
from evaluation.metrics import evaluate_recommendations
from pipelines.spark_session import create_spark_session

METHODS: tuple[str, ...] = ("popularity", "repeat", "als")
RECALL_KS: tuple[int, ...] = (100,)
NDCG_KS: tuple[int, ...] = (10,)
MAX_K = max(RECALL_KS + NDCG_KS)


def _recommender(
    method: str,
    data_dir: Path,
    snapshot: SnapshotPaths,
    ground_truth: dict[int, set[int]],
    popular_items: list[int],
    spark: SparkSession | None,
) -> Callable[[int], Sequence[int]]:
    if method == "popularity":
        popularity = RecentPopularityBaseline(popular_items)
        return lambda customer_idx: popularity.recommend(customer_idx, MAX_K)
    if method == "repeat":
        repeat = RepeatPlusPopularityBaseline(load_user_histories(snapshot), popular_items)
        return lambda customer_idx: repeat.recommend(customer_idx, MAX_K)
    if method == "als" and spark is not None:
        recommendations = fit_and_recommend_als(
            spark, data_dir, list(ground_truth), popular_items, k=MAX_K
        )
        return recommendations.__getitem__
    raise ValueError(f"cannot build {method!r} recommendations (als needs a SparkSession)")


def run_evaluation(
    data_dir: Path,
    split: str,
    methods: Sequence[str],
    spark: SparkSession | None = None,
) -> dict[str, dict[str, float]]:
    """Metrics per method for every customer who bought during ``split``."""
    if split not in TARGET_WEEKS:
        raise ValueError(f"split must be one of {list(TARGET_WEEKS)}, got {split!r}")
    unknown = [method for method in methods if method not in METHODS]
    if unknown:
        raise ValueError(f"unknown methods {unknown}; expected some of {METHODS}")
    if "als" in methods and spark is None:
        raise ValueError("the als method needs a SparkSession")
    snapshot = DataPaths(data_dir).snapshot(split)
    ground_truth = load_ground_truth(snapshot)
    popular_items = load_popular_items(snapshot)
    return {
        method: evaluate_recommendations(
            ground_truth,
            _recommender(method, data_dir, snapshot, ground_truth, popular_items, spark),
            recall_ks=RECALL_KS,
            ndcg_ks=NDCG_KS,
        )
        for method in methods
    }


def format_results_table(results: dict[str, dict[str, float]]) -> str:
    metric_names = [f"recall@{k}" for k in RECALL_KS] + [f"ndcg@{k}" for k in NDCG_KS]
    lines = [
        "| method | n_customers | " + " | ".join(metric_names) + " |",
        "|---|---:|" + "---:|" * len(metric_names),
    ]
    for method, metrics in results.items():
        values = " | ".join(f"{metrics[name]:.4f}" for name in metric_names)
        lines.append(f"| {method} | {int(metrics['n_customers'])} | {values} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--split", choices=list(TARGET_WEEKS), default="val")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--output", type=Path, default=None, help="write results as JSON")
    args = parser.parse_args(argv)
    methods = list(dict.fromkeys(args.methods))

    spark = create_spark_session("evaluate") if "als" in methods else None
    try:
        results = run_evaluation(args.data_dir, args.split, methods, spark)
    finally:
        if spark is not None:
            spark.stop()

    print(format_results_table(results))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        payload = {"split": args.split, "results": results}
        args.output.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
