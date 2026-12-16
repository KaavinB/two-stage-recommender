"""Conversion between FAISS row ids (0-based) and ``item_idx`` (1-based; 0 is padding)."""

from __future__ import annotations

import operator

import numpy as np

PADDING_ITEM_IDX = 0
FAISS_MISSING_ROW = -1


def faiss_row_to_item_idx(row: int) -> int:
    row = operator.index(row)
    if row < 0:
        raise ValueError(f"FAISS row must be >= 0, got {row}")
    return row + 1


def item_idx_to_faiss_row(item_idx: int) -> int:
    item_idx = operator.index(item_idx)
    if item_idx < 1:
        raise ValueError(f"item_idx must be >= 1 (0 is padding), got {item_idx}")
    return item_idx - 1


def faiss_rows_to_item_idxs(rows: np.ndarray) -> np.ndarray:
    """Vectorised ``faiss_row_to_item_idx``; FAISS's ``-1`` (no result) becomes padding ``0``."""
    rows = np.asarray(rows)
    if not np.issubdtype(rows.dtype, np.integer):
        raise TypeError(f"FAISS rows must be integers, got dtype {rows.dtype}")
    if (rows < FAISS_MISSING_ROW).any():
        raise ValueError("FAISS rows must be >= -1")
    return np.where(rows >= 0, rows.astype(np.int64) + 1, PADDING_ITEM_IDX).astype(np.int64)
