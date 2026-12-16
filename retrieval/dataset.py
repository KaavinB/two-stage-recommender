"""Two-tower training data and catalogue loaders over the pipeline's Parquet tables.

Training examples live in compact contiguous NumPy arrays and are batched with vectorised
indexing, so tens of millions of rows iterate without a per-row Python ``DataLoader``.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Iterator, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import torch

from common.config import HISTORY_LEN, ITEM_CAT_IDX_COLS, RETRIEVAL_TRAIN_WINDOW, DataPaths
from common.mapping import PADDING_ITEM_IDX

_EPOCH = date(1970, 1, 1)


def _pad_ragged(
    values: np.ndarray, lengths: np.ndarray, hist_len: int, dtype: type[np.integer]
) -> np.ndarray:
    """Rows of a flattened ragged array, cut to their first ``hist_len`` items, right-padded."""
    n_rows = len(lengths)
    padded = np.full((n_rows, hist_len), PADDING_ITEM_IDX, dtype=dtype)
    kept = np.minimum(lengths, hist_len)
    row_starts = np.cumsum(lengths) - lengths
    rows = np.repeat(np.arange(n_rows), kept)
    cols = np.arange(int(kept.sum())) - np.repeat(np.cumsum(kept) - kept, kept)
    padded[rows, cols] = values[np.repeat(row_starts, kept) + cols]
    return padded


def pad_histories(histories: Sequence[Sequence[int]], hist_len: int = HISTORY_LEN) -> np.ndarray:
    """``[len(histories), hist_len]`` int64 matrix of newest-first purchase histories.

    Each history keeps its first (newest) ``hist_len`` items and is right-padded with
    ``PADDING_ITEM_IDX``: the layout the user tower is trained on and served with.
    """
    if hist_len < 1:
        raise ValueError(f"hist_len must be positive, got {hist_len}")
    lengths = np.fromiter((len(history) for history in histories), np.int64, len(histories))
    values = np.fromiter(itertools.chain.from_iterable(histories), np.int64, int(lengths.sum()))
    if (values < PADDING_ITEM_IDX).any():
        raise ValueError("history items must be item_idx values >= 0")
    return _pad_ragged(values, lengths, hist_len, np.int64)


def load_metadata(data_dir: Path) -> dict[str, Any]:
    return json.loads(DataPaths(data_dir).metadata.read_text())


def _non_null_numpy(column: pa.Array | pa.ChunkedArray, name: str) -> np.ndarray:
    if column.null_count:
        raise ValueError(f"column {name!r} must not contain nulls")
    return column.to_numpy()


def load_item_catalog(data_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """``item_ids`` [n_items] (exactly ``1..n_items``) and their ``item_cats`` [n_items, 5].

    Row ``r`` of both arrays describes ``item_idx = r + 1``, which is also FAISS row ``r``.
    """
    metadata = load_metadata(data_dir)
    n_items = int(metadata["n_items"])
    table = pq.read_table(
        DataPaths(data_dir).items, columns=["item_idx", *ITEM_CAT_IDX_COLS]
    ).sort_by("item_idx")
    item_ids = _non_null_numpy(table.column("item_idx"), "item_idx").astype(np.int64)
    if not np.array_equal(item_ids, np.arange(1, n_items + 1)):
        raise ValueError(f"items.item_idx must be exactly 1..{n_items} (metadata n_items)")
    item_cats = np.column_stack(
        [_non_null_numpy(table.column(col), col) for col in ITEM_CAT_IDX_COLS]
    ).astype(np.int64)
    cat_sizes = np.asarray(metadata["cat_sizes"], dtype=np.int64)
    if ((item_cats < 0) | (item_cats > cat_sizes)).any():
        raise ValueError(f"item category codes must lie in [0, cat_sizes={cat_sizes.tolist()}]")
    return item_ids, np.ascontiguousarray(item_cats)


def load_user_ages(data_dir: Path) -> dict[int, int]:
    """``customer_idx -> age_bucket`` for every customer in ``users``."""
    table = pq.read_table(DataPaths(data_dir).users, columns=["customer_idx", "age_bucket"])
    return dict(
        zip(
            table.column("customer_idx").to_pylist(),
            table.column("age_bucket").to_pylist(),
            strict=True,
        )
    )


def compute_log_q(targets: np.ndarray, n_items: int) -> torch.Tensor:
    """Log probability that each item is drawn as an in-batch negative, indexed by ``item_idx``.

    In-batch negatives are other examples' targets, so item ``i`` is drawn with probability
    ``count(i) / len(targets)``. Entry 0 (padding) is 0, and items absent from ``targets`` are
    floored at one occurrence so every entry stays finite.
    """
    targets = np.asarray(targets)
    if targets.size == 0:
        raise ValueError("targets must not be empty")
    if not np.issubdtype(targets.dtype, np.integer):
        raise TypeError(f"targets must be integers, got dtype {targets.dtype}")
    if targets.min() < 1 or targets.max() > n_items:
        raise ValueError(f"targets must be item_idx values in [1, {n_items}]")
    counts = np.bincount(targets.ravel(), minlength=n_items + 1)[1:]
    log_q = np.zeros(n_items + 1, dtype=np.float64)
    log_q[1:] = np.log(np.maximum(counts, 1) / targets.size)
    return torch.from_numpy(log_q.astype(np.float32))


class RetrievalExamples:
    """``retrieval_train`` held as contiguous arrays.

    ``hist`` is ``[N, hist_len]`` int32 (newest first, right-padded with 0), ``age`` is ``[N]``
    int16 and ``target`` is ``[N]`` int32. A ``hist_len`` below ``HISTORY_LEN`` keeps each
    history's newest items, exactly as ``pad_histories`` truncates at inference time.
    ``days_before_end`` is ``[N]`` int16: how many days each purchase precedes the last day of
    ``RETRIEVAL_TRAIN_WINDOW`` (0 on that day, never negative).
    """

    def __init__(self, data_dir: Path, hist_len: int = HISTORY_LEN) -> None:
        if not 1 <= hist_len <= HISTORY_LEN:
            raise ValueError(f"hist_len must be in [1, {HISTORY_LEN}], got {hist_len}")
        dataset = ds.dataset(DataPaths(data_dir).retrieval_train, format="parquet")
        n_rows = dataset.count_rows()
        if n_rows == 0:
            raise ValueError("retrieval_train has no examples")
        self.hist_len = hist_len
        self.hist = np.empty((n_rows, hist_len), dtype=np.int32)
        self.age = np.empty(n_rows, dtype=np.int16)
        self.target = np.empty(n_rows, dtype=np.int32)
        self.days_before_end = np.empty(n_rows, dtype=np.int16)
        window_end = (date.fromisoformat(RETRIEVAL_TRAIN_WINDOW[1]) - _EPOCH).days

        offset = 0
        for batch in dataset.to_batches(columns=["hist", "age_bucket", "target", "t_dat"]):
            end = offset + batch.num_rows
            hist = batch.column("hist")
            if hist.null_count:
                raise ValueError("column 'hist' must not contain nulls")
            lengths = pc.list_value_length(hist).to_numpy().astype(np.int64)
            values = _non_null_numpy(pc.list_flatten(hist), "hist")
            self.hist[offset:end] = _pad_ragged(values, lengths, hist_len, np.int32)
            self.age[offset:end] = _non_null_numpy(batch.column("age_bucket"), "age_bucket")
            self.target[offset:end] = _non_null_numpy(batch.column("target"), "target")
            days = _non_null_numpy(pc.cast(batch.column("t_dat"), pa.int32()), "t_dat")
            self.days_before_end[offset:end] = np.clip(
                window_end - days.astype(np.int64), 0, np.iinfo(np.int16).max
            )
            offset = end
        self._validate(load_metadata(data_dir))

    def _validate(self, metadata: dict[str, Any]) -> None:
        n_items, n_age_buckets = int(metadata["n_items"]), int(metadata["n_age_buckets"])
        if self.target.min() < 1 or self.target.max() > n_items:
            raise ValueError(f"targets must be item_idx values in [1, {n_items}]")
        if self.hist.min() < 0 or self.hist.max() > n_items:
            raise ValueError(f"history items must be item_idx values in [0, {n_items}]")
        if (self.hist[:, 0] == PADDING_ITEM_IDX).any():
            raise ValueError("every example needs a non-empty history")
        if self.age.min() < 0 or self.age.max() > n_age_buckets:
            raise ValueError(f"age buckets must lie in [0, {n_age_buckets}]")

    def __len__(self) -> int:
        return len(self.target)

    def recency_weights(self, half_life_days: float | None) -> np.ndarray | None:
        """``[N]`` float32 weights that halve every ``half_life_days`` before the end of the
        training window (1 for its last day), or None when ``half_life_days`` is None."""
        if half_life_days is None:
            return None
        if not half_life_days > 0:
            raise ValueError(f"half_life_days must be positive, got {half_life_days}")
        return np.power(0.5, self.days_before_end / float(half_life_days)).astype(np.float32)

    def iter_batches(
        self,
        batch_size: int,
        shuffle: bool = True,
        seed: int = 42,
        drop_last: bool = False,
        sample_weights: np.ndarray | None = None,
    ) -> Iterator[tuple[torch.Tensor, ...]]:
        """One epoch of ``(hist, age, target)`` int64 tensors; every example appears once.

        With ``[N]`` ``sample_weights`` (e.g. ``recency_weights``) each batch also yields its
        examples' weights as a float32 tensor: ``(hist, age, target, weights)``.
        """
        if batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        n_rows = len(self)
        if sample_weights is not None and np.shape(sample_weights) != (n_rows,):
            raise ValueError(
                f"sample_weights must have shape ({n_rows},), got {np.shape(sample_weights)}"
            )
        order = np.random.default_rng(seed).permutation(n_rows) if shuffle else np.arange(n_rows)
        stop = n_rows - n_rows % batch_size if drop_last else n_rows
        for start in range(0, stop, batch_size):
            rows = order[start : start + batch_size]
            batch = (
                torch.from_numpy(self.hist[rows].astype(np.int64)),
                torch.from_numpy(self.age[rows].astype(np.int64)),
                torch.from_numpy(self.target[rows].astype(np.int64)),
            )
            if sample_weights is not None:
                weights = np.asarray(sample_weights)[rows].astype(np.float32)
                batch += (torch.from_numpy(weights),)
            yield batch
