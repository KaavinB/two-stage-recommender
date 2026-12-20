"""Compact in-memory serving store and the exporter that writes the serving bundle it loads.

A serving bundle is one directory holding

* ``feature_store.npz``: every snapshot table a request reads, as flat NumPy arrays: dense
  arrays indexed by ``item_idx`` or ``customer_idx`` and per-customer (and, for the item-item
  co-purchase graph, per-item) rows in CSR layout;
* the models: ``user_tower.pt``, ``faiss_flat.index`` and ``ranker.json``;
* ``item_metadata.parquet``: every item's display fields (name, type, colour, ... and retail
  price), read only for requests that ask for item details;
* ``bundle_metadata.json`` and ``test_customer_ids.txt`` (customers for load tests).

Loading the bundle is a handful of ``np.load`` calls plus one small Parquet table, so a server
starts in seconds. A request assembles exactly the base signals offline feature building joins
(``ranking.features.build_candidate_features``) and passes them through the same
``common.features.build_feature_matrix``. This module imports neither PySpark nor pandas, and
MLflow only when models come from the Model Registry.

Usage: ``python -m serving.artifacts --data-dir data --retrieval-dir artifacts/retrieval
--ranking-dir artifacts/ranking --output-dir artifacts/serving [--snapshot serving]
[--tracking-uri sqlite:///mlflow.db --retrieval-model two-tower-retriever
--ranker-model xgboost-ranker] [--n-locust-ids 2000]``
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import faiss
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pa_csv
import pyarrow.parquet as pq
import xgboost as xgb

from common.config import (
    COPURCHASE_CANDIDATE_K,
    SERVING_SNAPSHOT,
    SNAPSHOT_NAMES,
    DataPaths,
    snapshot_as_of,
)
from common.features import (
    ATTRIBUTE_AFFINITIES,
    CANDIDATE_SIGNALS,
    CUSTOMER_ITEM_STATS_COLUMNS,
    CUSTOMER_ITEM_STATS_TABLE,
    CUSTOMER_STATS_COLUMNS,
    ITEM_ATTRIBUTE_FEATURES,
    ITEM_STATS_COLUMNS,
    MISSING_ATTRIBUTE_IDX,
    RANKER_FEATURE_NAMES,
    build_feature_matrix,
)
from common.mapping import PADDING_ITEM_IDX
from evaluation.baselines import top_up
from ranking.candidates import (
    POPULAR_CANDIDATE_K,
    TWO_TOWER_K,
    CandidateRecord,
    blend_candidates,
)
from ranking.copurchase import CoPurchaseGraph, load_copurchase_graph, score_copurchase
from ranking.ranker import (
    RANKER_FILE,
    booster_scores,
    load_booster,
    model_feature_indices,
    xgboost_threads,
)
from retrieval.dataset import pad_histories
from retrieval.export import (
    FLAT_INDEX_FILE,
    USER_TOWER_FILE,
    encode_users_batched,
    load_faiss_index,
    search_index,
)
from retrieval.model import UserTower, load_user_tower_artifact

if TYPE_CHECKING:
    from mlflow import MlflowClient

FEATURE_STORE_FILE = "feature_store.npz"
ITEM_METADATA_FILE = "item_metadata.parquet"
BUNDLE_METADATA_FILE = "bundle_metadata.json"
TEST_CUSTOMER_IDS_FILE = "test_customer_ids.txt"
MLMODEL_FILE = "MLmodel"
DEFAULT_N_TEST_CUSTOMER_IDS = 2000
# Share of load-test customers drawn from known customers without a purchase history.
COLD_START_TEST_SHARE = 0.1
# Most customers ``ArtifactStore.sample_customer_ids`` returns per group.
MAX_SAMPLE_CUSTOMERS = 50

# Steps of a ranked request, in order, as keys of ``RecommendationResult.timings_ms``.
REQUEST_STEPS: tuple[str, ...] = (
    "lookup_history",
    "user_tower",
    "faiss_search",
    "blend_candidates",
    "build_features",
    "rank_and_sort",
)
TOTAL_TIMING = "total"

# ``items`` columns serving reads: attribute features plus the codes affinities match on.
ITEM_ATTRIBUTE_COLUMNS: tuple[str, ...] = tuple(
    dict.fromkeys(
        [
            *ITEM_ATTRIBUTE_FEATURES.values(),
            *(affinity.item_column for affinity in ATTRIBUTE_AFFINITIES),
        ]
    )
)
# Display fields and price scale of articles, as ``evaluation.export_game_data`` shows them in
# the "Next Week's Bag" game; that module pulls in Spark, which serving never imports.
ARTICLE_FIELDS: tuple[str, ...] = (
    "prod_name",
    "product_type_name",
    "colour_group_name",
    "graphical_appearance_name",
    "department_name",
    "index_group_name",
    "detail_desc",
)
# The Kaggle dataset divides every price by 590; multiplying back recovers the retail price
# points (0.0508305 * 590 = 29.99). The currency is not published.
PRICE_SCALE = 590
ITEM_DETAIL_FIELDS: tuple[str, ...] = ("article_id", *ARTICLE_FIELDS, "price_display")
ITEM_METADATA_SCHEMA = pa.schema([(name, pa.string()) for name in ITEM_DETAIL_FIELDS])
_AFFINITY_SNAPSHOT_HINT = (
    "write it with `python -m ranking.features --data-dir <data-dir> --weeks "
    "--export-serving-affinities` (or `ranking.features.export_serving_affinities`)"
)


@dataclass(frozen=True)
class RaggedRows:
    """Variable-length rows in CSR layout: row ``r`` is ``values[offsets[r]:offsets[r + 1]]``."""

    offsets: np.ndarray
    values: np.ndarray

    def row(self, row: int) -> np.ndarray:
        return self.values[self.offsets[row] : self.offsets[row + 1]]

    def lengths(self) -> np.ndarray:
        return np.diff(self.offsets)


@dataclass(frozen=True)
class KeyedRows:
    """Rows of ascending ``keys`` in CSR layout, each key with one value per ``columns`` array.

    Row ``r`` spans ``offsets[r]:offsets[r + 1]`` of ``keys`` and of every column.
    """

    offsets: np.ndarray
    keys: np.ndarray
    columns: dict[str, np.ndarray]

    def lookup(self, row: int, query: np.ndarray) -> dict[str, np.ndarray]:
        """Every column's value for each key of ``query`` in ``row``, as float32 with NaN where
        the row lacks the key. Binary search, so ``O(len(query) * log(row length))``."""
        start, stop = int(self.offsets[row]), int(self.offsets[row + 1])
        found = np.zeros(len(query), dtype=bool)
        positions = np.zeros(len(query), dtype=np.int64)
        if stop > start:
            keys = self.keys[start:stop]
            positions = np.searchsorted(keys, query)
            inside = positions < len(keys)
            found[inside] = keys[positions[inside]] == query[inside]
        values = {}
        for name, column in self.columns.items():
            value = np.full(len(query), np.nan, dtype=np.float32)
            value[found] = column[start + positions[found]]
            values[name] = value
        return values


@dataclass(frozen=True)
class FeatureStore:
    """Everything a request reads from one feature snapshot, as flat NumPy arrays.

    Item arrays are indexed by ``item_idx`` and customer arrays by ``customer_idx``; index 0 is
    padding in both. Statistics are float32 with NaN where the snapshot has no row, so
    ``build_feature_matrix`` fills them exactly as it fills the nulls of offline left joins.
    Customer ids are kept sorted as UTF-8 bytes (``customer_idxs[i]`` belongs to
    ``customer_ids[i]``) and found by binary search, which takes a fraction of a dict's memory.
    """

    item_article_ids: np.ndarray
    item_attributes: dict[str, np.ndarray]
    item_stats: dict[str, np.ndarray]
    customer_ids: np.ndarray
    customer_idxs: np.ndarray
    cust_age_bucket: np.ndarray
    customer_stats: dict[str, np.ndarray]
    hist: RaggedRows
    repeat_items: RaggedRows
    customer_item_stats: KeyedRows
    attribute_counts: dict[str, KeyedRows]
    popular_items: np.ndarray
    copurchase: CoPurchaseGraph

    def __post_init__(self) -> None:
        sizes = [
            (f"item array {name}", array, self.n_items + 1) for name, array in self._item_arrays()
        ]
        sizes.append(("copurchase offsets", self.copurchase.offsets, self.n_items + 2))
        sizes += [
            (f"customer array {name}", array, self.n_users + 1)
            for name, array in (
                ("cust_age_bucket", self.cust_age_bucket),
                *self.customer_stats.items(),
            )
        ]
        sizes.append(("customer_idxs", self.customer_idxs, len(self.customer_ids)))
        for name, rows in self._customer_rows():
            sizes.append((f"{name} offsets", rows.offsets, self.n_users + 2))
            n_entries = int(rows.offsets[-1]) if len(rows.offsets) else 0
            entries = (
                [rows.values]
                if isinstance(rows, RaggedRows)
                else [rows.keys, *rows.columns.values()]
            )
            sizes += [(f"{name} entries", entry, n_entries) for entry in entries]
        problems = [
            f"{name} has {len(array)} entries, expected {expected}"
            for name, array, expected in sizes
            if len(array) != expected
        ]
        if problems:
            raise ValueError(f"inconsistent feature store: {'; '.join(problems)}")

    @property
    def n_items(self) -> int:
        return len(self.item_article_ids) - 1

    @property
    def n_users(self) -> int:
        return len(self.cust_age_bucket) - 1

    def _item_arrays(self) -> Iterator[tuple[str, np.ndarray]]:
        yield from self.item_attributes.items()
        yield from self.item_stats.items()

    def _customer_rows(self) -> Iterator[tuple[str, RaggedRows | KeyedRows]]:
        yield "hist", self.hist
        yield "repeat_items", self.repeat_items
        yield CUSTOMER_ITEM_STATS_TABLE, self.customer_item_stats
        yield from self.attribute_counts.items()

    def customer_idx(self, customer_id: str) -> int | None:
        """The ``customer_idx`` of ``customer_id``, or None for an unknown customer.

        The binary search only proposes a position; the exact ``bytes`` comparison decides, so
        prefixes, extensions and NUL-padded variants of a stored id never match it.
        """
        key = customer_id.encode("utf-8", "surrogatepass")
        position = int(np.searchsorted(self.customer_ids, key))
        if position == len(self.customer_ids) or bytes(self.customer_ids[position]) != key:
            return None
        return int(self.customer_idxs[position])

    def customer_ids_of(self, customer_idxs: Sequence[int]) -> list[str]:
        """The ``customer_id`` of each known ``customer_idx``."""
        ids_by_idx = np.zeros(self.n_users + 1, dtype=self.customer_ids.dtype)
        ids_by_idx[self.customer_idxs] = self.customer_ids
        return [raw.decode("utf-8") for raw in ids_by_idx[np.asarray(customer_idxs, np.int64)]]

    def known_customers(self, with_history: bool) -> np.ndarray:
        """Ascending ``customer_idx`` of the known customers with (or without) a non-empty
        ``hist``."""
        known = np.zeros(self.n_users + 1, dtype=bool)
        known[self.customer_idxs] = True
        return np.flatnonzero(known & ((self.hist.lengths() > 0) == with_history))

    def spread_customer_ids(self, with_history: bool, n: int) -> list[str]:
        """Up to ``n`` ids of known customers with (or without) a non-empty ``hist``, evenly
        spaced over all of them in sorted id order; the same on every call."""
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}")
        has_history = self.hist.lengths()[self.customer_idxs] > 0
        positions = np.flatnonzero(has_history == with_history)
        if len(positions) > n:
            positions = positions[np.linspace(0, len(positions) - 1, n).round().astype(np.int64)]
        return [bytes(raw).decode("utf-8") for raw in self.customer_ids[positions]]

    def base_signals(
        self, customer_idx: int, candidates: Sequence[CandidateRecord]
    ) -> dict[str, np.ndarray]:
        """Every base signal of ``customer_idx``'s ``candidates``, as offline feature building
        joins them from the same snapshot tables (nulls as NaN, customer signals as scalars)."""
        n_candidates = len(candidates)
        items = np.fromiter((c.item_idx for c in candidates), np.int64, n_candidates)
        signals = {
            name: np.fromiter((getattr(c, name) for c in candidates), np.float32, n_candidates)
            for name in CANDIDATE_SIGNALS
        }
        for feature, column in ITEM_ATTRIBUTE_FEATURES.items():
            signals[feature] = self.item_attributes[column][items]
        for name in ITEM_STATS_COLUMNS:
            signals[name] = self.item_stats[name][items]
        signals["cust_age_bucket"] = self.cust_age_bucket[customer_idx]
        for name in CUSTOMER_STATS_COLUMNS:
            signals[name] = self.customer_stats[name][customer_idx]
        signals |= self.customer_item_stats.lookup(customer_idx, items)
        for affinity in ATTRIBUTE_AFFINITIES:
            codes = self.item_attributes[affinity.item_column][items]
            counts = self.attribute_counts[affinity.table].lookup(customer_idx, codes)
            # A missing attribute code never matches anything, not even another missing code.
            signals[affinity.feature] = np.where(
                codes == MISSING_ATTRIBUTE_IDX, np.float32(0.0), counts[affinity.feature]
            )
        return signals

    def to_arrays(self) -> dict[str, np.ndarray]:
        arrays = {
            "item_article_ids": self.item_article_ids,
            "customer_ids": self.customer_ids,
            "customer_idxs": self.customer_idxs,
            "cust_age_bucket": self.cust_age_bucket,
            "popular_items": self.popular_items,
            "copurchase.offsets": self.copurchase.offsets,
            "copurchase.neighbors": self.copurchase.neighbors,
            "copurchase.scores": self.copurchase.scores,
        }
        arrays |= {f"item_attributes.{k}": v for k, v in self.item_attributes.items()}
        arrays |= {f"item_stats.{k}": v for k, v in self.item_stats.items()}
        arrays |= {f"customer_stats.{k}": v for k, v in self.customer_stats.items()}
        for name, rows in self._customer_rows():
            arrays[f"{name}.offsets"] = rows.offsets
            if isinstance(rows, RaggedRows):
                arrays[f"{name}.values"] = rows.values
            else:
                arrays[f"{name}.keys"] = rows.keys
                arrays |= {f"{name}.{k}": v for k, v in rows.columns.items()}
        return arrays

    @classmethod
    def from_arrays(cls, arrays: Mapping[str, np.ndarray]) -> FeatureStore:
        def get(name: str) -> np.ndarray:
            if name not in arrays:
                raise ValueError(f"the feature store lacks array {name!r}; re-export the bundle")
            return arrays[name]

        def ragged(name: str) -> RaggedRows:
            return RaggedRows(get(f"{name}.offsets"), get(f"{name}.values"))

        def keyed(name: str, columns: Sequence[str]) -> KeyedRows:
            return KeyedRows(
                get(f"{name}.offsets"),
                get(f"{name}.keys"),
                {column: get(f"{name}.{column}") for column in columns},
            )

        return cls(
            item_article_ids=get("item_article_ids"),
            item_attributes={c: get(f"item_attributes.{c}") for c in ITEM_ATTRIBUTE_COLUMNS},
            item_stats={c: get(f"item_stats.{c}") for c in ITEM_STATS_COLUMNS},
            customer_ids=get("customer_ids"),
            customer_idxs=get("customer_idxs"),
            cust_age_bucket=get("cust_age_bucket"),
            customer_stats={c: get(f"customer_stats.{c}") for c in CUSTOMER_STATS_COLUMNS},
            hist=ragged("hist"),
            repeat_items=ragged("repeat_items"),
            customer_item_stats=keyed(CUSTOMER_ITEM_STATS_TABLE, CUSTOMER_ITEM_STATS_COLUMNS),
            attribute_counts={
                affinity.table: keyed(affinity.table, (affinity.feature,))
                for affinity in ATTRIBUTE_AFFINITIES
            },
            popular_items=get("popular_items"),
            copurchase=CoPurchaseGraph(
                get("copurchase.offsets"), get("copurchase.neighbors"), get("copurchase.scores")
            ),
        )

    def save(self, path: Path) -> None:
        np.savez(Path(path), **self.to_arrays())

    @classmethod
    def load(cls, path: Path) -> FeatureStore:
        with np.load(Path(path), allow_pickle=False) as npz:
            return cls.from_arrays({name: npz[name] for name in npz.files})


def _int_column(table: pa.Table, column: str, low: int, high: int) -> np.ndarray:
    """``column`` as int64, which must be non-null and within ``[low, high]``."""
    values = table.column(column)
    if values.null_count:
        raise ValueError(f"column {column!r} must not contain nulls")
    array = values.to_numpy().astype(np.int64)
    if len(array) and (array.min() < low or array.max() > high):
        raise ValueError(f"column {column!r} must lie in [{low}, {high}]")
    return array


def _float32_column(column: pa.ChunkedArray) -> np.ndarray:
    """Values as float32 with nulls as NaN, converted as ``ranking.features`` converts them."""
    return column.cast(pa.float64()).to_numpy().astype(np.float32)


def _require_unique(keys: np.ndarray, description: str) -> None:
    if len(np.unique(keys)) != len(keys):
        raise ValueError(f"{description} must be unique")


def _read_table(path: Path, columns: Sequence[str]) -> pa.Table:
    if not Path(path).exists():
        raise FileNotFoundError(f"missing table {path}")
    return pq.read_table(path, columns=list(columns))


def _csr_offsets(owners: np.ndarray, n_rows: int) -> np.ndarray:
    """``int64[n_rows + 2]`` offsets of rows ``0..n_rows`` whose entries are owned by the
    ascending ``owners``."""
    offsets = np.zeros(n_rows + 2, dtype=np.int64)
    np.cumsum(np.bincount(owners, minlength=n_rows + 1), out=offsets[1:])
    return offsets


def _ragged_rows(table: pa.Table, column: str, n_users: int, n_items: int) -> RaggedRows:
    """Each customer's ``column`` item list, in its stored (newest-first) order."""
    table = table.sort_by("customer_idx")
    owners = _int_column(table, "customer_idx", 1, n_users)
    _require_unique(owners, f"customer_idx of {column!r} rows")
    lists = table.column(column)
    if lists.null_count:
        raise ValueError(f"column {column!r} must not contain null lists")
    flat = pa.table({column: pc.list_flatten(lists)})
    values = _int_column(flat, column, 1, n_items).astype(np.int32)
    lengths = pc.list_value_length(lists).to_numpy().astype(np.int64)
    return RaggedRows(_csr_offsets(np.repeat(owners, lengths), n_users), values)


def _narrowest_int(values: np.ndarray, high: int = 0) -> np.ndarray:
    """Integer ``values`` in the smallest dtype that holds them and ``high`` exactly."""
    low = int(values.min()) if len(values) else 0
    high = max(high, int(values.max()) if len(values) else 0)
    return values.astype(np.result_type(np.min_scalar_type(low), np.min_scalar_type(high)))


def _keyed_rows(
    table: pa.Table, key_column: str, value_columns: Sequence[str], n_users: int, max_key: int
) -> KeyedRows:
    """Per-customer rows of ``table`` sorted by ``key_column``.

    Keys and the integer value columns are stored in the narrowest dtype that holds them (keys
    up to ``max_key``, so every lookup key fits): exact, and at full scale it saves hundreds
    of megabytes over int32/float32 (e.g. ``ci_days_since_last`` fits in 2 bytes).
    """
    owners = _int_column(table, "customer_idx", 1, n_users)
    keys = _int_column(table, key_column, 0, max_key)
    order = np.lexsort((keys, owners))
    owners, keys = owners[order], keys[order]
    if ((owners[1:] == owners[:-1]) & (keys[1:] == keys[:-1])).any():
        raise ValueError(f"(customer_idx, {key_column}) rows must be unique")
    columns = {}
    for name in value_columns:
        values = table.column(name)
        if values.null_count:
            raise ValueError(f"column {name!r} must not contain nulls")
        columns[name] = _narrowest_int(values.cast(pa.int64()).to_numpy()[order])
    return KeyedRows(_csr_offsets(owners, n_users), _narrowest_int(keys, max_key), columns)


def build_feature_store(data_dir: Path, snapshot: str = SERVING_SNAPSHOT) -> FeatureStore:
    """The feature store of ``snapshot`` from the Parquet tables under ``data_dir``.

    Besides the snapshot's own tables (``copurchase`` included), the snapshot directory must
    hold the customer x item affinity tables written by
    ``ranking.features.export_serving_affinities``.
    """
    if snapshot not in SNAPSHOT_NAMES:
        raise ValueError(f"unknown snapshot {snapshot!r}; expected one of {SNAPSHOT_NAMES}")
    paths = DataPaths(data_dir)
    snapshot_paths = paths.snapshot(snapshot)
    metadata = json.loads(paths.metadata.read_text())
    n_items, n_users = int(metadata["n_items"]), int(metadata["n_users"])
    for table in (CUSTOMER_ITEM_STATS_TABLE, *(a.table for a in ATTRIBUTE_AFFINITIES)):
        if not (snapshot_paths.root / table).exists():
            raise FileNotFoundError(
                f"snapshot {snapshot!r} has no {table!r} table; {_AFFINITY_SNAPSHOT_HINT}"
            )

    items = _read_table(paths.items, ["item_idx", "article_id", *ITEM_ATTRIBUTE_COLUMNS])
    item_idx = _int_column(items, "item_idx", 1, n_items)
    if len(item_idx) != n_items:
        raise ValueError(f"items must hold every item_idx 1..{n_items} exactly once")
    _require_unique(item_idx, "items.item_idx")
    article_ids = items.column("article_id").to_pylist()
    if any(not article_id for article_id in article_ids):
        raise ValueError("items.article_id must be non-empty")
    item_article_ids = np.zeros(n_items + 1, dtype=f"<U{max(map(len, article_ids))}")
    item_article_ids[item_idx] = article_ids
    item_attributes = {}
    for column in ITEM_ATTRIBUTE_COLUMNS:
        values = np.zeros(n_items + 1, dtype=np.int32)
        values[item_idx] = _int_column(items, column, 0, np.iinfo(np.int32).max)
        item_attributes[column] = values

    item_stats_table = _read_table(snapshot_paths.item_stats, ["item_idx", *ITEM_STATS_COLUMNS])
    stats_items = _int_column(item_stats_table, "item_idx", 1, n_items)
    _require_unique(stats_items, "item_stats.item_idx")
    item_stats = {}
    for name in ITEM_STATS_COLUMNS:
        values = np.full(n_items + 1, np.nan, dtype=np.float32)
        values[stats_items] = _float32_column(item_stats_table.column(name))
        item_stats[name] = values

    users = _read_table(paths.users, ["customer_id", "customer_idx", "age_bucket"])
    customer_idx = _int_column(users, "customer_idx", 1, n_users)
    _require_unique(customer_idx, "users.customer_idx")
    encoded_ids = np.array(
        [cid.encode("utf-8") for cid in users.column("customer_id").to_pylist()], dtype=np.bytes_
    )
    id_order = np.argsort(encoded_ids, kind="stable")
    customer_ids = encoded_ids[id_order]
    _require_unique(customer_ids, "users.customer_id")
    cust_age_bucket = np.zeros(n_users + 1, dtype=np.int8)
    cust_age_bucket[customer_idx] = _int_column(users, "age_bucket", 0, np.iinfo(np.int8).max)

    customer_stats_table = _read_table(
        snapshot_paths.customer_stats, ["customer_idx", *CUSTOMER_STATS_COLUMNS]
    )
    stats_customers = _int_column(customer_stats_table, "customer_idx", 1, n_users)
    _require_unique(stats_customers, "customer_stats.customer_idx")
    customer_stats = {}
    for name in CUSTOMER_STATS_COLUMNS:
        values = np.full(n_users + 1, np.nan, dtype=np.float32)
        values[stats_customers] = _float32_column(customer_stats_table.column(name))
        customer_stats[name] = values

    user_history = _read_table(
        snapshot_paths.user_history, ["customer_idx", "hist", "repeat_items_28d"]
    )
    customer_item_stats = _keyed_rows(
        _read_table(
            snapshot_paths.root / CUSTOMER_ITEM_STATS_TABLE,
            ["customer_idx", "item_idx", *CUSTOMER_ITEM_STATS_COLUMNS],
        ),
        "item_idx",
        CUSTOMER_ITEM_STATS_COLUMNS,
        n_users,
        n_items,
    )
    attribute_counts = {
        affinity.table: _keyed_rows(
            _read_table(
                snapshot_paths.root / affinity.table,
                ["customer_idx", affinity.item_column, affinity.feature],
            ),
            affinity.item_column,
            (affinity.feature,),
            n_users,
            int(item_attributes[affinity.item_column].max()),
        )
        for affinity in ATTRIBUTE_AFFINITIES
    }
    popular = _read_table(snapshot_paths.popular_7d, ["item_idx", "pop_rank"]).sort_by("pop_rank")

    return FeatureStore(
        item_article_ids=item_article_ids,
        item_attributes=item_attributes,
        item_stats=item_stats,
        customer_ids=customer_ids,
        customer_idxs=customer_idx[id_order].astype(np.int32),
        cust_age_bucket=cust_age_bucket,
        customer_stats=customer_stats,
        hist=_ragged_rows(user_history, "hist", n_users, n_items),
        repeat_items=_ragged_rows(user_history, "repeat_items_28d", n_users, n_items),
        customer_item_stats=customer_item_stats,
        attribute_counts=attribute_counts,
        popular_items=_int_column(popular, "item_idx", 1, n_items).astype(np.int32),
        copurchase=load_copurchase_graph(snapshot_paths.copurchase, n_items),
    )


def price_display(mean_price: float | None) -> str | None:
    """A Kaggle mean price as the retail price it scales back to (``$29.99``); None when the
    snapshot has no price."""
    if mean_price is None or not math.isfinite(mean_price):
        return None
    return f"${mean_price * PRICE_SCALE:.2f}"


def _read_article_fields(path: Path) -> pa.Table:
    """``article_id`` and ``ARTICLE_FIELDS`` of the raw articles CSV as text (so ids keep their
    leading zeros), trimmed, with empty values as nulls."""
    columns = ["article_id", *ARTICLE_FIELDS]
    articles = pa_csv.read_csv(
        path,
        parse_options=pa_csv.ParseOptions(newlines_in_values=True),
        convert_options=pa_csv.ConvertOptions(
            column_types=dict.fromkeys(columns, pa.string()), include_columns=columns
        ),
    )
    cleaned = {"article_id": articles.column("article_id")}
    for name in ARTICLE_FIELDS:
        text = pc.utf8_trim_whitespace(articles.column(name))
        cleaned[name] = pc.if_else(pc.equal(text, ""), pa.scalar(None, pa.string()), text)
    return pa.table(cleaned)


def build_item_metadata(
    data_dir: Path, item_article_ids: np.ndarray, snapshot: str = SERVING_SNAPSHOT
) -> pa.Table:
    """``ITEM_METADATA_SCHEMA`` rows of the items ``1..`` of ``item_article_ids`` (index 0 is
    padding), in ``item_idx`` order.

    The ``ARTICLE_FIELDS`` come from ``data/raw/articles.csv`` and stay null for an article it
    lacks, or for every article without that file; ``price_display`` is the snapshot's
    ``item_mean_price`` as a retail price.
    """
    paths = DataPaths(data_dir)
    article_ids = pa.array(item_article_ids[1:].tolist(), pa.string())
    columns: dict[str, pa.Array | pa.ChunkedArray] = {"article_id": article_ids}
    if paths.raw_articles.exists():
        articles = _read_article_fields(paths.raw_articles)
        rows = pc.index_in(article_ids, value_set=articles.column("article_id").combine_chunks())
        columns |= {name: articles.column(name).take(rows) for name in ARTICLE_FIELDS}
    else:
        columns |= {name: pa.nulls(len(article_ids), pa.string()) for name in ARTICLE_FIELDS}

    item_stats = _read_table(paths.snapshot(snapshot).item_stats, ["item_idx", "item_mean_price"])
    mean_prices = np.full(len(item_article_ids), np.nan)
    mean_prices[_int_column(item_stats, "item_idx", 1, len(article_ids))] = (
        item_stats.column("item_mean_price").cast(pa.float64()).to_numpy()
    )
    columns["price_display"] = pa.array(
        [price_display(price) for price in mean_prices[1:].tolist()], pa.string()
    )
    return pa.table(columns, schema=ITEM_METADATA_SCHEMA)


@dataclass(frozen=True)
class ItemMetadata:
    """Display fields of catalogue articles: ``table`` holds one row per article and ``rows``
    maps each ``article_id`` to its row.

    The table stays in Arrow memory with its repetitive text dictionary-encoded, so the full
    catalogue costs a few megabytes; only the rows a request asks for become Python objects.
    """

    table: pa.Table
    rows: dict[str, int]

    @classmethod
    def from_table(cls, table: pa.Table) -> ItemMetadata:
        article_ids = table.column("article_id").to_pylist()
        rows = {article_id: row for row, article_id in enumerate(article_ids)}
        if len(rows) != len(article_ids):
            raise ValueError("item metadata article_id must be unique")
        return cls(table, rows)

    @classmethod
    def empty(cls) -> ItemMetadata:
        return cls.from_table(ITEM_METADATA_SCHEMA.empty_table())

    @classmethod
    def load(cls, path: Path) -> ItemMetadata:
        """The table at ``path``, or no articles when the file is missing (bundles exported
        before item metadata existed)."""
        if not Path(path).exists():
            return cls.empty()
        return cls.from_table(pq.read_table(path, read_dictionary=ITEM_DETAIL_FIELDS[1:]))

    def details(self, article_ids: Sequence[str]) -> list[dict[str, str | None]]:
        """Each article's fields, in the order of ``article_ids``; just ``{"article_id": id}``
        for an id without a row."""
        rows = [self.rows.get(article_id) for article_id in article_ids]
        known = pa.array([row for row in rows if row is not None], pa.int64())
        records = iter(self.table.take(known).to_pylist())
        return [
            {"article_id": article_id} if row is None else next(records)
            for article_id, row in zip(article_ids, rows, strict=True)
        ]


@dataclass(frozen=True)
class ModelFiles:
    """Local copies of the three serving models and where each came from."""

    user_tower: Path
    faiss_index: Path
    ranker: Path
    retrieval_source: str
    ranker_source: str


def local_model_files(retrieval_dir: Path, ranking_dir: Path) -> ModelFiles:
    """The models exported by ``retrieval.export`` and ``ranking.train``."""
    retrieval_dir, ranking_dir = Path(retrieval_dir), Path(ranking_dir)
    files = ModelFiles(
        user_tower=retrieval_dir / USER_TOWER_FILE,
        faiss_index=retrieval_dir / FLAT_INDEX_FILE,
        ranker=ranking_dir / RANKER_FILE,
        retrieval_source=str(retrieval_dir),
        ranker_source=str(ranking_dir),
    )
    missing = [p for p in (files.user_tower, files.faiss_index, files.ranker) if not p.exists()]
    if missing:
        raise FileNotFoundError(f"missing model files: {[str(path) for path in missing]}")
    return files


def _resolve_model_version(client: MlflowClient, name: str, version: str | None) -> str:
    if version is not None and version != "latest":
        return str(version)
    versions = client.search_model_versions(filter_string=f"name = '{name}'")
    if not versions:
        raise ValueError(f"the Model Registry has no versions of model {name!r}")
    return str(max(int(model_version.version) for model_version in versions))


def _download_registered_model(
    tracking_uri: str, name: str, version: str | None, dst_dir: Path
) -> tuple[Path, dict[str, Any], str]:
    """Download a registered model version; return its directory, MLmodel flavors and URI.

    The MLmodel file is read as plain YAML: ``mlflow.models.Model.load`` imports pandas, which
    the serving image (``mlflow-skinny``) does not install.
    """
    import yaml
    from mlflow import MlflowClient
    from mlflow.artifacts import download_artifacts

    resolved = _resolve_model_version(MlflowClient(tracking_uri=tracking_uri), name, version)
    uri = f"models:/{name}/{resolved}"
    local_dir = Path(
        download_artifacts(artifact_uri=uri, dst_path=str(dst_dir), tracking_uri=tracking_uri)
    )
    mlmodel = yaml.safe_load((local_dir / MLMODEL_FILE).read_text())
    return local_dir, mlmodel.get("flavors", {}), uri


def download_registered_models(
    tracking_uri: str,
    retrieval_model_name: str,
    ranker_model_name: str,
    dst_dir: Path,
    retrieval_version: str | None = None,
    ranker_version: str | None = None,
) -> ModelFiles:
    """Download both models from the MLflow Model Registry into ``dst_dir``.

    The retriever is the pyfunc ``retrieval.train.register_retrieval_model`` logs (its
    ``user_tower`` and ``faiss_index`` artifacts) and the ranker the XGBoost model
    ``ranking.train.register_ranker_model`` logs. A version of None or ``latest`` picks the
    highest registered version.
    """
    dst_dir = Path(dst_dir)
    retrieval_dir, retrieval_flavors, retrieval_uri = _download_registered_model(
        tracking_uri, retrieval_model_name, retrieval_version, dst_dir / "retrieval"
    )
    ranker_dir, ranker_flavors, ranker_uri = _download_registered_model(
        tracking_uri, ranker_model_name, ranker_version, dst_dir / "ranker"
    )
    try:
        artifacts = retrieval_flavors["python_function"]["artifacts"]
        user_tower = retrieval_dir / artifacts["user_tower"]["path"]
        faiss_index = retrieval_dir / artifacts["faiss_index"]["path"]
    except KeyError as error:
        raise ValueError(
            f"{retrieval_uri} is not a two-tower retriever pyfunc with user_tower and "
            f"faiss_index artifacts (missing {error})"
        ) from error
    if "xgboost" not in ranker_flavors:
        raise ValueError(f"{ranker_uri} is not an MLflow XGBoost model")
    return ModelFiles(
        user_tower=user_tower,
        faiss_index=faiss_index,
        ranker=ranker_dir / ranker_flavors["xgboost"]["data"],
        retrieval_source=retrieval_uri,
        ranker_source=ranker_uri,
    )


class CustomerLookup(NamedTuple):
    customer_idx: int
    hist: np.ndarray
    age_bucket: int


@dataclass(frozen=True)
class RecommendationResult:
    """Up to ``k`` distinct ``article_id`` strings, best first, and per-step latencies.

    ``source`` is ``ranked`` when the two-stage model ranked the customer's candidates and
    ``popular`` for an unknown customer or one without a purchase history.
    """

    customer_id: str
    items: list[str]
    source: Literal["ranked", "popular"]
    timings_ms: dict[str, float]


@contextmanager
def _timed(timings: dict[str, float], step: str) -> Iterator[None]:
    start = time.perf_counter()
    try:
        yield
    finally:
        timings[step] = (time.perf_counter() - start) * 1000.0


class ArtifactStore:
    """The serving models, feature store and item metadata held in memory, with one method per
    request step.

    Safe to share between request threads: every method only reads the arrays and models.
    """

    def __init__(
        self,
        features: FeatureStore,
        user_tower: UserTower,
        hist_len: int,
        index: faiss.Index,
        ranker: xgb.Booster,
        device: str = "cpu",
        retrieval_source: str = "",
        ranker_source: str = "",
        item_metadata: ItemMetadata | None = None,
    ) -> None:
        dim = user_tower.item_emb.embedding_dim
        n_tower_items = user_tower.item_emb.num_embeddings - 1
        problems = [
            message
            for ok, message in (
                (hist_len >= 1, f"hist_len must be positive, got {hist_len}"),
                (
                    n_tower_items == features.n_items,
                    f"the user tower knows {n_tower_items} items, the feature store "
                    f"{features.n_items}",
                ),
                (
                    index.ntotal == features.n_items,
                    f"the FAISS index holds {index.ntotal} items, the feature store "
                    f"{features.n_items}",
                ),
                (index.d == dim, f"the FAISS index has dim {index.d}, the user tower {dim}"),
            )
            if not ok
        ]
        if problems:
            raise ValueError(f"incompatible serving artifacts: {'; '.join(problems)}")
        self.features = features
        self.user_tower = user_tower.to(device).eval()
        self.hist_len = int(hist_len)
        self.index = index
        self.ranker = ranker
        self.device = device
        self.retrieval_source = retrieval_source
        self.ranker_source = ranker_source
        self.item_metadata = item_metadata if item_metadata is not None else ItemMetadata.empty()
        self.ranker_feature_names: tuple[str, ...] = tuple(ranker.feature_names or ())
        self._ranker_feature_indices = model_feature_indices(ranker, RANKER_FEATURE_NAMES)

    @classmethod
    def from_features(
        cls,
        features: FeatureStore,
        model_files: ModelFiles,
        device: str = "cpu",
        item_metadata: ItemMetadata | None = None,
    ) -> ArtifactStore:
        """``features`` served with the models in ``model_files``."""
        user_tower, config = load_user_tower_artifact(model_files.user_tower, map_location=device)
        return cls(
            features,
            user_tower,
            int(config["hist_len"]),
            load_faiss_index(model_files.faiss_index),
            load_booster(model_files.ranker),
            device=device,
            retrieval_source=model_files.retrieval_source,
            ranker_source=model_files.ranker_source,
            item_metadata=item_metadata,
        )

    @classmethod
    def load(cls, bundle_dir: Path, device: str = "cpu") -> ArtifactStore:
        """The bundle written by ``export_serving_bundle``; a bundle without item metadata
        serves item details that hold only the ``article_id``."""
        bundle_dir = Path(bundle_dir)
        features = FeatureStore.load(bundle_dir / FEATURE_STORE_FILE)
        return cls.from_features(
            features,
            local_model_files(bundle_dir, bundle_dir),
            device,
            ItemMetadata.load(bundle_dir / ITEM_METADATA_FILE),
        )

    @classmethod
    def from_mlflow(
        cls,
        feature_bundle_dir: Path,
        tracking_uri: str,
        retrieval_model_name: str,
        ranker_model_name: str,
        retrieval_version: str | None = None,
        ranker_version: str | None = None,
        device: str = "cpu",
    ) -> ArtifactStore:
        """The bundle's feature store and item metadata with both models from the MLflow Model
        Registry."""
        feature_bundle_dir = Path(feature_bundle_dir)
        features = FeatureStore.load(feature_bundle_dir / FEATURE_STORE_FILE)
        item_metadata = ItemMetadata.load(feature_bundle_dir / ITEM_METADATA_FILE)
        with tempfile.TemporaryDirectory(prefix="serving-models-") as tmp:
            model_files = download_registered_models(
                tracking_uri,
                retrieval_model_name,
                ranker_model_name,
                Path(tmp),
                retrieval_version,
                ranker_version,
            )
            return cls.from_features(features, model_files, device, item_metadata)

    def item_details(self, article_ids: Sequence[str]) -> list[dict[str, str | None]]:
        """The ``ITEM_DETAIL_FIELDS`` of each of ``article_ids``, in order; just
        ``{"article_id": id}`` for an article without metadata."""
        return self.item_metadata.details(article_ids)

    def lookup_customer(self, customer_id: str) -> CustomerLookup | None:
        """The customer's index, newest-first history and age bucket; None for an unknown
        customer or one without a purchase history."""
        customer_idx = self.features.customer_idx(customer_id)
        if customer_idx is None:
            return None
        hist = self.features.hist.row(customer_idx)
        if len(hist) == 0:
            return None
        return CustomerLookup(customer_idx, hist, int(self.features.cust_age_bucket[customer_idx]))

    def user_vector(self, hist: np.ndarray, age_bucket: int) -> np.ndarray:
        """``[1, dim]`` float32 user vector, encoded exactly as offline retrieval encodes."""
        padded = pad_histories([hist], self.hist_len)
        return encode_users_batched(
            self.user_tower, padded, np.array([age_bucket]), batch_size=1, device=self.device
        )

    def retrieve(self, user_vec: np.ndarray, k: int = TWO_TOWER_K) -> list[tuple[int, float]]:
        """The two-tower top ``k`` as ``(item_idx, score)``, best first."""
        scores, item_idxs = search_index(self.index, user_vec, k)
        return [
            (item, score)
            for item, score in zip(item_idxs[0].tolist(), scores[0].tolist(), strict=True)
            if item != PADDING_ITEM_IDX
        ]

    def blend(
        self,
        two_tower_pairs: Sequence[tuple[int, float]],
        customer_idx: int,
        hist: Sequence[int],
        popular_k: int = POPULAR_CANDIDATE_K,
        copurchase_k: int = COPURCHASE_CANDIDATE_K,
    ) -> list[CandidateRecord]:
        """The customer's candidates from all four sources, blended exactly as
        ``ranking.candidates.generate_candidates_for_week`` blends them offline; co-purchase
        candidates are scored from the newest-first ``hist``."""
        return blend_candidates(
            two_tower_pairs,
            self.features.repeat_items.row(customer_idx),
            self.features.popular_items,
            popular_k,
            score_copurchase(self.features.copurchase, hist, k=copurchase_k),
        )

    def build_features(
        self, customer_idx: int, candidates: Sequence[CandidateRecord]
    ) -> np.ndarray:
        """``[len(candidates), n_ranker_features]`` float32 ranker input, columns in the order
        the ranker was trained on."""
        matrix = build_feature_matrix(self.features.base_signals(customer_idx, candidates))
        return matrix[:, self._ranker_feature_indices]

    def score_candidates(self, features: np.ndarray) -> np.ndarray:
        with xgboost_threads(None):
            return booster_scores(self.ranker, features)

    @cached_property
    def _customer_samples(self) -> dict[str, list[str]]:
        return {
            "warm": self.features.spread_customer_ids(True, MAX_SAMPLE_CUSTOMERS),
            "cold_start": self.features.spread_customer_ids(False, MAX_SAMPLE_CUSTOMERS),
        }

    def sample_customer_ids(self, limit: int) -> dict[str, list[str]]:
        """Up to ``limit`` known customers with a purchase history (``warm``) and without one
        (``cold_start``), spread over all known ids and the same on every call. The samples
        are computed on the first call; later calls only slice them."""
        if not 1 <= limit <= MAX_SAMPLE_CUSTOMERS:
            raise ValueError(f"limit must be in [1, {MAX_SAMPLE_CUSTOMERS}], got {limit}")
        return {group: ids[:limit] for group, ids in self._customer_samples.items()}

    def recommend(self, customer_id: str, k: int = 10) -> RecommendationResult:
        """Run the request steps for ``customer_id`` and return their top ``k`` article ids.

        Candidates are ranked by descending score with ties broken by ascending ``item_idx``,
        as ``ranking.train.rank_candidates`` ranks them offline; popular items fill the list
        only when there are fewer than ``k`` candidates.
        """
        if k < 1:
            raise ValueError(f"k must be positive, got {k}")
        timings: dict[str, float] = {}
        with _timed(timings, TOTAL_TIMING):
            with _timed(timings, "lookup_history"):
                found = self.lookup_customer(customer_id)
            if found is None:
                source: Literal["ranked", "popular"] = "popular"
                item_idxs = self.features.popular_items[:k].tolist()
            else:
                source = "ranked"
                with _timed(timings, "user_tower"):
                    user_vec = self.user_vector(found.hist, found.age_bucket)
                with _timed(timings, "faiss_search"):
                    two_tower_pairs = self.retrieve(user_vec)
                with _timed(timings, "blend_candidates"):
                    candidates = self.blend(two_tower_pairs, found.customer_idx, found.hist)
                with _timed(timings, "build_features"):
                    features = self.build_features(found.customer_idx, candidates)
                with _timed(timings, "rank_and_sort"):
                    scores = self.score_candidates(features).astype(np.float64)
                    candidate_items = np.fromiter(
                        (c.item_idx for c in candidates), np.int64, len(candidates)
                    )
                    ranked = candidate_items[np.lexsort((candidate_items, -scores))]
                    item_idxs = top_up(ranked.tolist(), self.features.popular_items.tolist(), k)
            items = self.features.item_article_ids[np.asarray(item_idxs, np.int64)].tolist()
        return RecommendationResult(customer_id, items, source, timings)


def sample_test_customer_ids(features: FeatureStore, n: int, seed: int = 42) -> list[str]:
    """Up to ``n`` distinct known customers in random order: customers with a purchase history,
    plus about ``COLD_START_TEST_SHARE`` of known customers without one."""
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    rng = np.random.default_rng(seed)
    warm, cold = features.known_customers(with_history=True), features.known_customers(False)
    n_cold = min(len(cold), round(n * COLD_START_TEST_SHARE))
    n_warm = min(len(warm), n - n_cold)
    chosen = np.concatenate(
        [rng.choice(warm, n_warm, replace=False), rng.choice(cold, n_cold, replace=False)]
    )
    rng.shuffle(chosen)
    return features.customer_ids_of(chosen)


def export_serving_bundle(
    data_dir: Path,
    output_dir: Path,
    retrieval_dir: Path | None = None,
    ranking_dir: Path | None = None,
    snapshot: str = SERVING_SNAPSHOT,
    tracking_uri: str | None = None,
    retrieval_model_name: str | None = None,
    ranker_model_name: str | None = None,
    retrieval_version: str | None = None,
    ranker_version: str | None = None,
    n_test_customer_ids: int = DEFAULT_N_TEST_CUSTOMER_IDS,
    seed: int = 42,
) -> dict[str, Any]:
    """Write the serving bundle of ``snapshot`` to ``output_dir`` and return its metadata.

    Models come from ``retrieval_dir`` and ``ranking_dir`` or, when both model names are given,
    from the Model Registry at ``tracking_uri`` (latest versions unless pinned). Features and
    models are checked for compatibility by building an ``ArtifactStore`` before anything is
    written to ``output_dir``. Item metadata covers every item; without
    ``data/raw/articles.csv`` it holds only ids and prices (``n_named_items`` counts the items
    with a ``prod_name``).
    """
    use_registry = retrieval_model_name is not None or ranker_model_name is not None
    if use_registry and None in (tracking_uri, retrieval_model_name, ranker_model_name):
        raise ValueError(
            "loading models from the Model Registry needs tracking_uri, retrieval_model_name "
            "and ranker_model_name"
        )
    if not use_registry and (retrieval_dir is None or ranking_dir is None):
        raise ValueError("pass retrieval_dir and ranking_dir, or registered model names")
    output_dir = Path(output_dir)
    features = build_feature_store(data_dir, snapshot)
    item_metadata = build_item_metadata(data_dir, features.item_article_ids, snapshot)

    with tempfile.TemporaryDirectory(prefix="serving-models-") as tmp:
        if use_registry:
            model_files = download_registered_models(
                tracking_uri,
                retrieval_model_name,
                ranker_model_name,
                Path(tmp),
                retrieval_version,
                ranker_version,
            )
        else:
            model_files = local_model_files(retrieval_dir, ranking_dir)
        store = ArtifactStore.from_features(features, model_files)

        output_dir.mkdir(parents=True, exist_ok=True)
        features.save(output_dir / FEATURE_STORE_FILE)
        pq.write_table(item_metadata, output_dir / ITEM_METADATA_FILE)
        shutil.copyfile(model_files.user_tower, output_dir / USER_TOWER_FILE)
        shutil.copyfile(model_files.faiss_index, output_dir / FLAT_INDEX_FILE)
        shutil.copyfile(model_files.ranker, output_dir / RANKER_FILE)

    test_ids = sample_test_customer_ids(features, n_test_customer_ids, seed)
    (output_dir / TEST_CUSTOMER_IDS_FILE).write_text("".join(f"{cid}\n" for cid in test_ids))
    metadata: dict[str, Any] = {
        "snapshot": snapshot,
        "as_of": snapshot_as_of(snapshot),
        "n_items": features.n_items,
        "n_users": features.n_users,
        "n_customers_with_history": len(features.known_customers(with_history=True)),
        "hist_len": store.hist_len,
        "feature_names": list(store.ranker_feature_names),
        "popular_top_k": len(features.popular_items),
        "candidate_sources": {
            "two_tower_k": TWO_TOWER_K,
            "copurchase_k": COPURCHASE_CANDIDATE_K,
            "popular_k": POPULAR_CANDIDATE_K,
        },
        "n_copurchase_edges": len(features.copurchase.neighbors),
        "n_copurchase_seed_items": int((np.diff(features.copurchase.offsets) > 0).sum()),
        "n_named_items": item_metadata.num_rows - item_metadata.column("prod_name").null_count,
        "retrieval_source": model_files.retrieval_source,
        "ranker_source": model_files.ranker_source,
        "n_test_customer_ids": len(test_ids),
    }
    (output_dir / BUNDLE_METADATA_FILE).write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--retrieval-dir", type=Path, default=Path("artifacts/retrieval"))
    parser.add_argument("--ranking-dir", type=Path, default=Path("artifacts/ranking"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/serving"))
    parser.add_argument("--snapshot", choices=SNAPSHOT_NAMES, default=SERVING_SNAPSHOT)
    parser.add_argument("--tracking-uri", default=None, help="MLflow tracking URI")
    parser.add_argument("--retrieval-model", default=None, help="registered retriever name")
    parser.add_argument("--ranker-model", default=None, help="registered ranker name")
    parser.add_argument("--retrieval-version", default=None, help="default: latest")
    parser.add_argument("--ranker-version", default=None, help="default: latest")
    parser.add_argument("--n-locust-ids", type=int, default=DEFAULT_N_TEST_CUSTOMER_IDS)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if (args.retrieval_model is None) != (args.ranker_model is None):
        parser.error("--retrieval-model and --ranker-model go together")
    if args.retrieval_model is not None and args.tracking_uri is None:
        parser.error("registered models need --tracking-uri")

    metadata = export_serving_bundle(
        args.data_dir,
        args.output_dir,
        retrieval_dir=args.retrieval_dir,
        ranking_dir=args.ranking_dir,
        snapshot=args.snapshot,
        tracking_uri=args.tracking_uri,
        retrieval_model_name=args.retrieval_model,
        ranker_model_name=args.ranker_model,
        retrieval_version=args.retrieval_version,
        ranker_version=args.ranker_version,
        n_test_customer_ids=args.n_locust_ids,
        seed=args.seed,
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
