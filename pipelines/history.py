"""Purchase-history construction shared by retrieval examples and feature snapshots.

Both the two-tower training examples and the snapshot used at inference build a customer's
history with these helpers, so the user tower sees identically shaped input in both places.
"""

from __future__ import annotations

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F

from common.config import HISTORY_LEN


def daily_baskets(interactions: DataFrame) -> DataFrame:
    """One row per (customer_idx, t_dat) with the day's distinct items sorted ascending."""
    return interactions.groupBy("customer_idx", "t_dat").agg(
        F.array_sort(F.collect_set("item_idx")).alias("basket")
    )


def history_from_baskets(baskets_oldest_first: Column) -> Column:
    """Newest-first item history (at most ``HISTORY_LEN``) from baskets ordered oldest-first."""
    return F.slice(F.reverse(F.flatten(baskets_oldest_first)), 1, HISTORY_LEN)
