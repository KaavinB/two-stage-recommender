"""Item-item co-purchase candidates: the snapshot's ``copurchase`` table as a CSR graph, and the
scoring that turns a customer's newest-first history into candidate items.

Offline candidate generation and online serving both call ``score_copurchase`` on a graph
loaded by ``load_copurchase_graph``, so their co-purchase candidates match exactly. This module
needs only NumPy and PyArrow, which the lean serving image installs.
"""

from __future__ import annotations

import operator
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from common.config import COPURCHASE_CANDIDATE_K, COPURCHASE_MAX_SEEDS, COPURCHASE_SEED_DECAY
from common.mapping import PADDING_ITEM_IDX

COPURCHASE_COLUMNS: tuple[str, ...] = ("seed_item_idx", "neighbor_item_idx", "co_score", "co_rank")
_COPURCHASE_HINT = (
    "write it with `python -m pipelines.features --data-dir <data-dir> --only-copurchase`"
)


@dataclass(frozen=True)
class CoPurchaseGraph:
    """Each seed item's co-purchased neighbours in CSR layout, best first.

    The neighbours of ``item_idx`` are ``neighbors[offsets[item_idx]:offsets[item_idx + 1]]``
    with their ``co_score`` in ``scores``; ``offsets`` has ``n_items + 2`` entries so that rows
    ``0..n_items`` exist (row 0, padding, is always empty).
    """

    offsets: np.ndarray
    neighbors: np.ndarray
    scores: np.ndarray

    def __post_init__(self) -> None:
        offsets = self.offsets
        problems = []
        if offsets.ndim != 1 or len(offsets) < 2:
            problems.append("offsets must be a 1-D array of at least 2 entries")
        elif offsets[0] != 0 or (np.diff(offsets) < 0).any():
            problems.append("offsets must start at 0 and never decrease")
        elif offsets[1] != 0:
            problems.append("padding (item_idx 0) must have no neighbours")
        elif not len(self.neighbors) == len(self.scores) == int(offsets[-1]):
            problems.append(
                f"neighbors ({len(self.neighbors)}) and scores ({len(self.scores)}) must hold "
                f"offsets[-1] = {int(offsets[-1])} entries"
            )
        if problems:
            raise ValueError(f"invalid co-purchase graph: {'; '.join(problems)}")

    @property
    def n_items(self) -> int:
        return len(self.offsets) - 2

    def neighbors_of(self, item_idx: int) -> tuple[np.ndarray, np.ndarray]:
        """``(neighbor item_idxs, co_scores)`` of ``item_idx``, best first."""
        start, stop = self.offsets[item_idx], self.offsets[item_idx + 1]
        return self.neighbors[start:stop], self.scores[start:stop]


def load_copurchase_graph(path: Path, n_items: int) -> CoPurchaseGraph:
    """The ``copurchase`` table written by ``pipelines.features`` as a ``CoPurchaseGraph``.

    Every seed's neighbours are kept in ``co_rank`` order. Item indices must lie in
    ``[1, n_items]`` and each ``(seed, neighbour)`` pair may appear once.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"missing co-purchase table {path}; {_COPURCHASE_HINT}")
    table = pq.read_table(path, columns=list(COPURCHASE_COLUMNS))
    for column in COPURCHASE_COLUMNS:
        if table.column(column).null_count:
            raise ValueError(f"column {column!r} must not contain nulls")
    seeds = table.column("seed_item_idx").to_numpy().astype(np.int64)
    neighbors = table.column("neighbor_item_idx").to_numpy().astype(np.int64)
    for name, values in (("seed_item_idx", seeds), ("neighbor_item_idx", neighbors)):
        if len(values) and (values.min() < 1 or values.max() > n_items):
            raise ValueError(f"column {name!r} must lie in [1, {n_items}]")
    order = np.lexsort((table.column("co_rank").to_numpy(), seeds))
    seeds, neighbors = seeds[order], neighbors[order]
    pair_order = np.lexsort((neighbors, seeds))
    sorted_seeds, sorted_neighbors = seeds[pair_order], neighbors[pair_order]
    if (
        (sorted_seeds[1:] == sorted_seeds[:-1]) & (sorted_neighbors[1:] == sorted_neighbors[:-1])
    ).any():
        raise ValueError("(seed_item_idx, neighbor_item_idx) pairs must be unique")

    offsets = np.zeros(n_items + 2, dtype=np.int64)
    np.cumsum(np.bincount(seeds, minlength=n_items + 1), out=offsets[1:])
    scores = table.column("co_score").to_numpy().astype(np.float32)[order]
    return CoPurchaseGraph(offsets, neighbors.astype(np.int32), scores)


def score_copurchase(
    graph: CoPurchaseGraph,
    seed_items: Sequence[int],
    k: int = COPURCHASE_CANDIDATE_K,
    decay: float = COPURCHASE_SEED_DECAY,
    max_seeds: int = COPURCHASE_MAX_SEEDS,
) -> list[tuple[int, float]]:
    """Top ``k`` co-purchase candidates of a customer as ``(item_idx, score)``, best first.

    The seeds are the first ``max_seeds`` distinct non-padding items of ``seed_items`` (a
    newest-first history). The seed at position ``p`` adds ``decay ** p * co_score`` to each of
    its neighbours; candidates are sorted by descending total, ties by ascending ``item_idx``.
    A customer without a history gets no candidates.
    """
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")
    if not 0.0 < decay <= 1.0:
        raise ValueError(f"decay must be in (0, 1], got {decay}")
    if max_seeds < 1:
        raise ValueError(f"max_seeds must be positive, got {max_seeds}")
    seeds = list(
        dict.fromkeys(item for item in map(operator.index, seed_items) if item != PADDING_ITEM_IDX)
    )[:max_seeds]
    totals: dict[int, float] = {}
    for position, seed in enumerate(seeds):
        if not 0 < seed <= graph.n_items:
            raise ValueError(f"seed item_idx {seed} is outside [1, {graph.n_items}]")
        weight = decay**position
        neighbors, scores = graph.neighbors_of(seed)
        for neighbor, score in zip(neighbors.tolist(), scores.tolist(), strict=True):
            totals[neighbor] = totals.get(neighbor, 0.0) + weight * score
    ranked = sorted(totals.items(), key=lambda pair: (-pair[1], pair[0]))
    return ranked[:k]
