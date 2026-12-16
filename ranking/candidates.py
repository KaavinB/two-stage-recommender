"""Blend two-tower, repeat-purchase and popular candidates for every customer of a target week.

Each customer's candidates are the union of the two-tower top ``TWO_TOWER_K``, the items they
bought in the previous 4 weeks and last week's ``POPULAR_CANDIDATE_K`` best sellers. Serving
calls ``blend_candidates`` with the same inputs, so offline and online candidates match.

Usage: ``python -m ranking.candidates --data-dir data --retrieval-dir artifacts/retrieval
[--output-dir data/candidates] [--weeks ranker_w1 ranker_w2 ranker_w3 ranker_w4 val test]
[--device auto]``
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from array import array
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from common.config import TARGET_WEEKS, DataPaths
from common.mapping import PADDING_ITEM_IDX
from evaluation.baselines import load_user_histories
from evaluation.metrics import recall_at_k
from retrieval.dataset import load_user_ages
from retrieval.export import (
    FLAT_INDEX_FILE,
    USER_TOWER_FILE,
    load_eval_split,
    load_faiss_index,
    retrieve_two_tower_scores,
)
from retrieval.model import load_user_tower_artifact
from retrieval.train import select_device

TWO_TOWER_K = 100
POPULAR_CANDIDATE_K = 30
CANDIDATE_METRICS_FILE = "candidate_metrics.json"
CANDIDATES_PART_FILE = "part-00000.parquet"
CANDIDATE_SCHEMA = pa.schema(
    [
        ("customer_idx", pa.int32()),
        ("item_idx", pa.int32()),
        ("tt_score", pa.float32()),
        ("tt_rank", pa.float32()),
        ("src_two_tower", pa.int8()),
        ("src_repeat", pa.int8()),
        ("src_popular", pa.int8()),
        ("label", pa.int8()),
    ]
)
# ``array`` typecode and NumPy dtype that hold each column compactly while it is being built.
_COLUMN_STORAGE: dict[str, tuple[str, type[np.generic]]] = {
    "customer_idx": ("i", np.int32),
    "item_idx": ("i", np.int32),
    "tt_score": ("f", np.float32),
    "tt_rank": ("f", np.float32),
    "src_two_tower": ("b", np.int8),
    "src_repeat": ("b", np.int8),
    "src_popular": ("b", np.int8),
    "label": ("b", np.int8),
}
_SOURCE_RECALLS: tuple[str, ...] = ("two_tower_recall", "repeat_recall", "popular_recall")


@dataclass(frozen=True, slots=True)
class CandidateRecord:
    """One candidate item of one customer and the sources that produced it.

    ``tt_score`` and ``tt_rank`` are NaN when the two-tower did not retrieve the item;
    ``common.features.build_feature_matrix`` turns a NaN ``tt_rank`` into ``MISSING_TT_RANK``.
    """

    item_idx: int
    tt_score: float
    tt_rank: float
    src_two_tower: int
    src_repeat: int
    src_popular: int


def _distinct_items(items: Iterable[int]) -> dict[int, None]:
    """Insertion-ordered set of the non-padding items."""
    return dict.fromkeys(item for item in map(int, items) if item != PADDING_ITEM_IDX)


def blend_candidates(
    two_tower_pairs: Sequence[tuple[int, float]],
    repeat_items: Sequence[int],
    popular_items: Sequence[int],
    popular_k: int = POPULAR_CANDIDATE_K,
) -> list[CandidateRecord]:
    """Union of a customer's three candidate sources, deduplicated by ``item_idx``.

    ``two_tower_pairs`` are ``(item_idx, score)`` best first (empty for cold-start customers),
    ``repeat_items`` the customer's newest-first ``repeat_items_28d`` and ``popular_items`` the
    week's best sellers, of which the first ``popular_k`` are used.

    Candidates come in a fixed order: two-tower items, then repeat items not retrieved, then
    popular items not seen yet. ``tt_rank`` is an item's 1-based rank among the distinct
    two-tower items; an item listed twice keeps its first (best) score and rank. Every ``src_*``
    flag is 1 when that source produced the item, so an item can carry several. Padding
    (``item_idx == 0``) is never a candidate.
    """
    if popular_k < 0:
        raise ValueError(f"popular_k must be non-negative, got {popular_k}")
    two_tower: dict[int, tuple[float, float]] = {}
    for item_idx, score in two_tower_pairs:
        item_idx = int(item_idx)
        if item_idx != PADDING_ITEM_IDX and item_idx not in two_tower:
            two_tower[item_idx] = (float(score), float(len(two_tower) + 1))
    repeat = _distinct_items(repeat_items)
    popular = _distinct_items(popular_items[:popular_k])

    records = []
    for item_idx in dict.fromkeys(chain(two_tower, repeat, popular)):
        tt_score, tt_rank = two_tower.get(item_idx, (math.nan, math.nan))
        records.append(
            CandidateRecord(
                item_idx=item_idx,
                tt_score=tt_score,
                tt_rank=tt_rank,
                src_two_tower=int(item_idx in two_tower),
                src_repeat=int(item_idx in repeat),
                src_popular=int(item_idx in popular),
            )
        )
    return records


def _recall(items: Sequence[int], relevant: Collection[int]) -> float:
    """Share of ``relevant`` found anywhere in ``items`` (recall@len(items)); 0 when empty."""
    return recall_at_k(items, relevant, max(len(items), 1))


def _write_candidates(columns: dict[str, array], split_dir: Path) -> None:
    table = pa.table(
        {
            name: pa.array(np.frombuffer(values, dtype=_COLUMN_STORAGE[name][1]))
            for name, values in columns.items()
        },
        schema=CANDIDATE_SCHEMA,
    )
    if split_dir.exists():
        shutil.rmtree(split_dir)
    split_dir.mkdir(parents=True)
    pq.write_table(table, split_dir / CANDIDATES_PART_FILE)


def _update_metrics_file(path: Path, split: str, metrics: dict[str, Any]) -> None:
    """Store ``metrics`` under ``split`` in ``path``, keeping other weeks' entries."""
    all_metrics = json.loads(path.read_text()) if path.exists() else {}
    all_metrics[split] = metrics
    ordered = {week: all_metrics[week] for week in TARGET_WEEKS if week in all_metrics}
    path.write_text(json.dumps(ordered, indent=2) + "\n")


def generate_candidates_for_week(
    data_dir: Path,
    retrieval_dir: Path,
    split: str,
    output_dir: Path | None = None,
    two_tower_k: int = TWO_TOWER_K,
    popular_k: int = POPULAR_CANDIDATE_K,
    device: str = "cpu",
    batch_size: int = 4096,
) -> dict[str, Any]:
    """Write the labeled candidates of every ground-truth customer of ``split`` and return
    candidate-recall metrics.

    Rows (``CANDIDATE_SCHEMA``) go to ``<output_dir>/<split>`` (default
    ``<data_dir>/candidates/<split>``) and the metrics are also stored under ``split`` in
    ``<output_dir>/candidate_metrics.json``. Every customer gets candidates, cold-start ones
    (no purchase history) only popular items. Recalls average over all customers, each being
    the share of the customer's purchased items that the candidate set (or a single source)
    contains.
    """
    if split not in TARGET_WEEKS:
        raise ValueError(f"split must be one of {list(TARGET_WEEKS)}, got {split!r}")
    if two_tower_k < 1:
        raise ValueError(f"two_tower_k must be positive, got {two_tower_k}")
    if popular_k < 0:
        raise ValueError(f"popular_k must be non-negative, got {popular_k}")
    data_dir, retrieval_dir = Path(data_dir), Path(retrieval_dir)
    output_dir = DataPaths(data_dir).candidates if output_dir is None else Path(output_dir)

    eval_split = load_eval_split(data_dir, split)
    if not eval_split.ground_truth:
        raise ValueError(f"{split} has no ground-truth customers")
    repeat_items = load_user_histories(DataPaths(data_dir).snapshot(split), "repeat_items_28d")
    user_tower, tower_config = load_user_tower_artifact(
        retrieval_dir / USER_TOWER_FILE, map_location=device
    )
    customers = sorted(eval_split.ground_truth)
    two_tower = retrieve_two_tower_scores(
        user_tower,
        load_faiss_index(retrieval_dir / FLAT_INDEX_FILE),
        eval_split.user_histories,
        load_user_ages(data_dir),
        customers,
        k=two_tower_k,
        hist_len=int(tower_config["hist_len"]),
        batch_size=batch_size,
        device=device,
    )
    popular = eval_split.popular_items[:popular_k]

    columns = {name: array(typecode) for name, (typecode, _) in _COLUMN_STORAGE.items()}
    totals = dict.fromkeys(("candidate_recall", *_SOURCE_RECALLS), 0.0)
    n_with_positive = 0
    for customer in customers:
        actual = eval_split.ground_truth[customer]
        pairs = two_tower.get(customer, [])
        repeat = repeat_items.get(customer, [])
        records = blend_candidates(pairs, repeat, popular, popular_k)
        labels = [int(record.item_idx in actual) for record in records]
        n_with_positive += any(labels)

        columns["customer_idx"].extend([customer] * len(records))
        columns["item_idx"].extend(record.item_idx for record in records)
        columns["tt_score"].extend(record.tt_score for record in records)
        columns["tt_rank"].extend(record.tt_rank for record in records)
        columns["src_two_tower"].extend(record.src_two_tower for record in records)
        columns["src_repeat"].extend(record.src_repeat for record in records)
        columns["src_popular"].extend(record.src_popular for record in records)
        columns["label"].extend(labels)

        totals["candidate_recall"] += _recall([record.item_idx for record in records], actual)
        totals["two_tower_recall"] += _recall([item for item, _ in pairs], actual)
        totals["repeat_recall"] += _recall(repeat, actual)
        totals["popular_recall"] += _recall(popular, actual)

    n_customers = len(customers)
    n_rows = len(columns["item_idx"])
    metrics: dict[str, Any] = {
        "split": split,
        "two_tower_k": two_tower_k,
        "popular_k": popular_k,
        "n_customers": n_customers,
        "n_cold_start": sum(1 for customer in customers if customer not in two_tower),
        "n_customers_with_positive": n_with_positive,
        "n_rows": n_rows,
        "mean_candidates_per_customer": n_rows / n_customers,
    } | {name: total / n_customers for name, total in totals.items()}

    _write_candidates(columns, output_dir / split)
    _update_metrics_file(output_dir / CANDIDATE_METRICS_FILE, split, metrics)
    return metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--retrieval-dir", type=Path, default=Path("artifacts/retrieval"))
    parser.add_argument(
        "--output-dir", type=Path, default=None, help="default: <data-dir>/candidates"
    )
    parser.add_argument(
        "--weeks", nargs="+", choices=list(TARGET_WEEKS), default=list(TARGET_WEEKS)
    )
    parser.add_argument("--device", default="cpu", help="auto, cpu, mps or cuda")
    parser.add_argument("--two-tower-k", type=int, default=TWO_TOWER_K)
    parser.add_argument("--popular-k", type=int, default=POPULAR_CANDIDATE_K)
    parser.add_argument("--batch-size", type=int, default=4096)
    args = parser.parse_args(argv)

    device = str(select_device(args.device))
    results = {
        week: generate_candidates_for_week(
            args.data_dir,
            args.retrieval_dir,
            week,
            output_dir=args.output_dir,
            two_tower_k=args.two_tower_k,
            popular_k=args.popular_k,
            device=device,
            batch_size=args.batch_size,
        )
        for week in dict.fromkeys(args.weeks)
    }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
