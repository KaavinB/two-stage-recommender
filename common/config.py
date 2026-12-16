"""Time windows, model constants and on-disk layout shared by every stage of the recommender.

All dates are ISO ``YYYY-MM-DD`` strings and every window is inclusive on both ends.
"""

from __future__ import annotations

import bisect
import math
import numbers
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

RETRIEVAL_TRAIN_WINDOW: tuple[str, str] = ("2019-08-12", "2020-08-11")
RANKER_WEEKS: dict[str, tuple[str, str]] = {
    "ranker_w1": ("2020-08-12", "2020-08-18"),
    "ranker_w2": ("2020-08-19", "2020-08-25"),
    "ranker_w3": ("2020-08-26", "2020-09-01"),
    "ranker_w4": ("2020-09-02", "2020-09-08"),
}
VAL_WINDOW: tuple[str, str] = ("2020-09-09", "2020-09-15")
TEST_WINDOW: tuple[str, str] = ("2020-09-16", "2020-09-22")
# Serving sees every interaction strictly before this date.
SERVING_AS_OF_DATE = "2020-09-23"
SERVING_SNAPSHOT = "serving"

ORDERED_WINDOWS: list[tuple[str, str, str]] = [
    ("retrieval_train", *RETRIEVAL_TRAIN_WINDOW),
    *((name, start, end) for name, (start, end) in RANKER_WEEKS.items()),
    ("val", *VAL_WINDOW),
    ("test", *TEST_WINDOW),
]

# Weeks whose purchases are prediction targets; a feature snapshot is built as of each start date.
TARGET_WEEKS: dict[str, tuple[str, str]] = {
    **RANKER_WEEKS,
    "val": VAL_WINDOW,
    "test": TEST_WINDOW,
}
SNAPSHOT_NAMES: tuple[str, ...] = (*TARGET_WEEKS, SERVING_SNAPSHOT)

HISTORY_LEN = 20
SHOPPING_DAYS_LOOKBACK = 10
POPULARITY_LOOKBACK_DAYS = 7
REPEAT_LOOKBACK_DAYS = 28
POPULAR_TOP_K = 200

# Item-item co-purchase graph of a snapshot: built from the last 28 days before its as-of date.
COPURCHASE_LOOKBACK_DAYS = 28
COPURCHASE_NEIGHBORS_PER_ITEM = 20
# Each customer contributes only their newest distinct items, so one huge basket cannot blow up
# the self-join that counts item pairs.
COPURCHASE_MAX_USER_ITEMS = 20
# Added to the cosine denominator so pairs of rarely bought items do not score highest.
COPURCHASE_DAMPING = 5.0
# Co-purchase candidates per customer, scored from the newest ``COPURCHASE_MAX_SEEDS`` distinct
# items of their history; the seed at position p (0 = newest) weighs ``COPURCHASE_SEED_DECAY**p``.
COPURCHASE_CANDIDATE_K = 40
COPURCHASE_SEED_DECAY = 0.85
COPURCHASE_MAX_SEEDS = 10

ITEM_CAT_COLS: tuple[str, ...] = (
    "product_type_name",
    "colour_group_name",
    "department_name",
    "index_group_name",
    "garment_group_name",
)
ITEM_CAT_IDX_COLS: tuple[str, ...] = (
    "product_type_idx",
    "colour_group_idx",
    "department_idx",
    "index_group_idx",
    "garment_group_idx",
)

# Bucket 0 = missing/invalid, 1 = <20, 2 = [20,25), ..., 6 = [50,60), 7 = >=60.
AGE_BUCKET_EDGES: tuple[int, ...] = (20, 25, 30, 40, 50, 60)
N_AGE_BUCKETS = len(AGE_BUCKET_EDGES) + 1
# A raw age string is valid only if, after trimming spaces, it is a plain non-negative decimal.
# The Spark pipeline applies the same pattern, so both sides agree on every input.
AGE_PATTERN = r"[0-9]+(?:\.[0-9]+)?"


def age_to_bucket(age: str | float | None) -> int:
    """Map a raw age to its bucket index, mirroring ``pipelines.prepare.age_bucket_expr``."""
    if age is None:
        return 0
    if isinstance(age, str):
        text = age.strip(" ")
        if re.fullmatch(AGE_PATTERN, text) is None:
            return 0
        value = float(text)
    elif isinstance(age, numbers.Real) and not isinstance(age, bool):
        value = float(age)
        if not math.isfinite(value) or value < 0:
            return 0
    else:
        raise TypeError(f"age must be str, a real number or None, got {type(age).__name__}")
    return bisect.bisect_right(AGE_BUCKET_EDGES, value) + 1


def validate_windows(windows: Sequence[tuple[str, str, str]] = ORDERED_WINDOWS) -> None:
    """Raise ``ValueError`` unless every window is well-formed and strictly precedes the next."""
    previous: tuple[str, date] | None = None
    for name, start_text, end_text in windows:
        start, end = date.fromisoformat(start_text), date.fromisoformat(end_text)
        if start > end:
            raise ValueError(f"window {name!r} starts after it ends: {start_text} > {end_text}")
        if previous is not None and not previous[1] < start:
            raise ValueError(
                f"window {name!r} starting {start_text} does not strictly follow "
                f"window {previous[0]!r} ending {previous[1].isoformat()}"
            )
        previous = (name, end)


def snapshot_as_of(snapshot_name: str) -> str:
    """Return the first date a snapshot must not see (its target week's start)."""
    if snapshot_name == SERVING_SNAPSHOT:
        return SERVING_AS_OF_DATE
    if snapshot_name in TARGET_WEEKS:
        return TARGET_WEEKS[snapshot_name][0]
    raise ValueError(f"unknown snapshot {snapshot_name!r}; expected one of {SNAPSHOT_NAMES}")


@dataclass(frozen=True)
class SnapshotPaths:
    """Parquet tables of one point-in-time feature snapshot."""

    root: Path

    @property
    def user_history(self) -> Path:
        return self.root / "user_history"

    @property
    def popular_7d(self) -> Path:
        return self.root / "popular_7d"

    @property
    def ground_truth(self) -> Path:
        return self.root / "ground_truth"

    @property
    def item_stats(self) -> Path:
        return self.root / "item_stats"

    @property
    def customer_stats(self) -> Path:
        return self.root / "customer_stats"

    @property
    def copurchase(self) -> Path:
        return self.root / "copurchase"


@dataclass(frozen=True)
class DataPaths:
    """Locations of raw CSVs and derived tables under one data directory."""

    data_dir: Path

    def __post_init__(self) -> None:
        object.__setattr__(self, "data_dir", Path(self.data_dir))

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def raw_articles(self) -> Path:
        return self.raw_dir / "articles.csv"

    @property
    def raw_customers(self) -> Path:
        return self.raw_dir / "customers.csv"

    @property
    def raw_transactions(self) -> Path:
        return self.raw_dir / "transactions_train.csv"

    @property
    def interactions(self) -> Path:
        return self.data_dir / "interactions"

    @property
    def items(self) -> Path:
        return self.data_dir / "items"

    @property
    def users(self) -> Path:
        return self.data_dir / "users"

    @property
    def retrieval_train(self) -> Path:
        return self.data_dir / "retrieval_train"

    @property
    def metadata(self) -> Path:
        return self.data_dir / "metadata.json"

    @property
    def snapshots_dir(self) -> Path:
        return self.data_dir / "snapshots"

    @property
    def candidates(self) -> Path:
        """Blended ranker candidates, one Parquet directory per target week."""
        return self.data_dir / "candidates"

    @property
    def ranker_features(self) -> Path:
        """Ranker base signals per candidate, one Parquet directory per target week."""
        return self.data_dir / "ranker_features"

    def snapshot(self, week_name: str) -> SnapshotPaths:
        if week_name not in SNAPSHOT_NAMES:
            raise ValueError(f"unknown snapshot {week_name!r}; expected one of {SNAPSHOT_NAMES}")
        return SnapshotPaths(self.snapshots_dir / week_name)


validate_windows()
if not date.fromisoformat(ORDERED_WINDOWS[-1][2]) < date.fromisoformat(SERVING_AS_OF_DATE):
    raise ValueError("SERVING_AS_OF_DATE must come after the last evaluation window")
