"""Blend two-tower, co-purchase, repeat-purchase and popular candidates for every customer of a
target week.

Each customer's candidates are the union of the two-tower top ``TWO_TOWER_K``, the
``COPURCHASE_CANDIDATE_K`` items most often bought together with their recent purchases in the
4 weeks before the target week, the items they bought in those 4 weeks and last week's
``POPULAR_CANDIDATE_K`` best sellers. Serving calls ``blend_candidates`` with the same inputs,
so offline and online candidates match.

Usage: ``python -m ranking.candidates --data-dir data --retrieval-dir artifacts/retrieval
[--output-dir data/candidates] [--weeks ranker_w1 ranker_w2 ranker_w3 ranker_w4 val test]
[--device auto] [--two-tower-k 100] [--copurchase-k 40] [--popular-k 30]``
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

from common.config import COPURCHASE_CANDIDATE_K, TARGET_WEEKS, DataPaths
from common.features import CANDIDATE_SIGNALS
from common.mapping import PADDING_ITEM_IDX
from evaluation.baselines import load_user_histories
from evaluation.metrics import recall_at_k
from ranking.copurchase import load_copurchase_graph, score_copurchase
from retrieval.dataset import load_metadata, load_user_ages
from retrieval.export import (
    FLAT_INDEX_FILE,
    USER_TOWER_FILE,
    load_eval_split,
    load_faiss_index,
    retrieve_two_tower_scores,
)
from retrieval.model import load_user_tower_artifact, select_device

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
        ("co_score", pa.float32()),
        ("co_rank", pa.float32()),
        ("src_copurchase", pa.int8()),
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
    "co_score": ("f", np.float32),
    "co_rank": ("f", np.float32),
    "src_copurchase": ("b", np.int8),
    "src_repeat": ("b", np.int8),
    "src_popular": ("b", np.int8),
    "label": ("b", np.int8),
}
_SOURCE_RECALLS: tuple[str, ...] = (
    "two_tower_recall",
    "copurchase_recall",
    "repeat_recall",
    "popular_recall",
)
_NO_SCORE = (math.nan, math.nan)


@dataclass(frozen=True, slots=True)
class CandidateRecord:
    """One candidate item of one customer and the sources that produced it.

    ``tt_score`` and ``tt_rank`` are NaN when the two-tower did not retrieve the item, and
    ``co_score`` and ``co_rank`` when it is no co-purchase candidate;
    ``common.features.build_feature_matrix`` turns a NaN rank into ``MISSING_TT_RANK`` or
    ``MISSING_CO_RANK``.
    """

    item_idx: int
    tt_score: float
    tt_rank: float
    src_two_tower: int
    src_repeat: int
    src_popular: int
    co_score: float = math.nan
    co_rank: float = math.nan
    src_copurchase: int = 0


def _distinct_items(items: Iterable[int]) -> dict[int, None]:
    """Insertion-ordered set of the non-padding items."""
    return dict.fromkeys(item for item in map(int, items) if item != PADDING_ITEM_IDX)


def _scores_and_ranks(pairs: Iterable[tuple[int, float]]) -> dict[int, tuple[float, float]]:
    """``item_idx -> (score, 1-based rank)`` of the distinct non-padding items of best-first
    ``(item_idx, score)`` pairs; an item listed twice keeps its first score and rank."""
    ranked: dict[int, tuple[float, float]] = {}
    for item_idx, score in pairs:
        item_idx = int(item_idx)
        if item_idx != PADDING_ITEM_IDX and item_idx not in ranked:
            ranked[item_idx] = (float(score), float(len(ranked) + 1))
    return ranked


def blend_candidates(
    two_tower_pairs: Sequence[tuple[int, float]],
    repeat_items: Sequence[int],
    popular_items: Sequence[int],
    popular_k: int = POPULAR_CANDIDATE_K,
    copurchase_pairs: Sequence[tuple[int, float]] = (),
) -> list[CandidateRecord]:
    """Union of a customer's four candidate sources, deduplicated by ``item_idx``.

    ``two_tower_pairs`` and ``copurchase_pairs`` are ``(item_idx, score)`` best first (both
    empty for cold-start customers), ``repeat_items`` the customer's newest-first
    ``repeat_items_28d`` and ``popular_items`` the week's best sellers, of which the first
    ``popular_k`` are used.

    Candidates come in a fixed order: two-tower items, then co-purchase items not retrieved,
    then repeat items not seen yet, then popular items not seen yet. ``tt_rank`` and
    ``co_rank`` are an item's 1-based rank among the distinct two-tower and co-purchase items;
    an item listed twice keeps its first (best) score and rank. Every ``src_*`` flag is 1 when
    that source produced the item, so an item can carry several. Padding (``item_idx == 0``) is
    never a candidate.
    """
    if popular_k < 0:
        raise ValueError(f"popular_k must be non-negative, got {popular_k}")
    two_tower = _scores_and_ranks(two_tower_pairs)
    copurchase = _scores_and_ranks(copurchase_pairs)
    repeat = _distinct_items(repeat_items)
    popular = _distinct_items(popular_items[:popular_k])

    records = []
    for item_idx in dict.fromkeys(chain(two_tower, copurchase, repeat, popular)):
        tt_score, tt_rank = two_tower.get(item_idx, _NO_SCORE)
        co_score, co_rank = copurchase.get(item_idx, _NO_SCORE)
        records.append(
            CandidateRecord(
                item_idx=item_idx,
                tt_score=tt_score,
                tt_rank=tt_rank,
                src_two_tower=int(item_idx in two_tower),
                src_repeat=int(item_idx in repeat),
                src_popular=int(item_idx in popular),
                co_score=co_score,
                co_rank=co_rank,
                src_copurchase=int(item_idx in copurchase),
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
    copurchase_k: int = COPURCHASE_CANDIDATE_K,
) -> dict[str, Any]:
    """Write the labeled candidates of every ground-truth customer of ``split`` and return
    candidate-recall metrics.

    Rows (``CANDIDATE_SCHEMA``) go to ``<output_dir>/<split>`` (default
    ``<data_dir>/candidates/<split>``) and the metrics are also stored under ``split`` in
    ``<output_dir>/candidate_metrics.json``. Every customer gets candidates, cold-start ones
    (no purchase history) only popular items. Co-purchase candidates are scored from the
    customer's snapshot ``hist`` on the snapshot's ``copurchase`` graph. Recalls average over
    all customers, each being the share of the customer's purchased items that the candidate
    set (or a single source) contains.
    """
    if split not in TARGET_WEEKS:
        raise ValueError(f"split must be one of {list(TARGET_WEEKS)}, got {split!r}")
    if two_tower_k < 1:
        raise ValueError(f"two_tower_k must be positive, got {two_tower_k}")
    if popular_k < 0:
        raise ValueError(f"popular_k must be non-negative, got {popular_k}")
    if copurchase_k < 0:
        raise ValueError(f"copurchase_k must be non-negative, got {copurchase_k}")
    data_dir, retrieval_dir = Path(data_dir), Path(retrieval_dir)
    output_dir = DataPaths(data_dir).candidates if output_dir is None else Path(output_dir)

    eval_split = load_eval_split(data_dir, split)
    if not eval_split.ground_truth:
        raise ValueError(f"{split} has no ground-truth customers")
    snapshot = DataPaths(data_dir).snapshot(split)
    repeat_items = load_user_histories(snapshot, "repeat_items_28d")
    copurchase_graph = load_copurchase_graph(
        snapshot.copurchase, int(load_metadata(data_dir)["n_items"])
    )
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
        copurchase_pairs = score_copurchase(
            copurchase_graph, eval_split.user_histories.get(customer, []), k=copurchase_k
        )
        repeat = repeat_items.get(customer, [])
        records = blend_candidates(pairs, repeat, popular, popular_k, copurchase_pairs)
        labels = [int(record.item_idx in actual) for record in records]
        n_with_positive += any(labels)

        columns["customer_idx"].extend([customer] * len(records))
        for name in ("item_idx", *CANDIDATE_SIGNALS):
            columns[name].extend(getattr(record, name) for record in records)
        columns["label"].extend(labels)

        totals["candidate_recall"] += _recall([record.item_idx for record in records], actual)
        totals["two_tower_recall"] += _recall([item for item, _ in pairs], actual)
        totals["copurchase_recall"] += _recall([item for item, _ in copurchase_pairs], actual)
        totals["repeat_recall"] += _recall(repeat, actual)
        totals["popular_recall"] += _recall(popular, actual)

    n_customers = len(customers)
    n_rows = len(columns["item_idx"])
    metrics: dict[str, Any] = {
        "split": split,
        "two_tower_k": two_tower_k,
        "copurchase_k": copurchase_k,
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
    parser.add_argument("--copurchase-k", type=int, default=COPURCHASE_CANDIDATE_K)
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
            copurchase_k=args.copurchase_k,
        )
        for week in dict.fromkeys(args.weeks)
    }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
