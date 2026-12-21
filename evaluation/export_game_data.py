"""Export held-out test-week shoppers as rounds of the "Next Week's Bag" guessing game.

A round shows one anonymized shopper who bought during the test week, every distinct purchase
they made before it, and four candidates from their blended candidate pool: one they bought
during the test week and three they did not, no two of which look like the same garment (the
same name, or the same style, in the same colour). Every candidate carries the frozen ranker's
real score, its rank among all of the shopper's candidates and among the four, its 7-day
popularity rank, the signals the ranker saw and the exact TreeSHAP contributions of the
features that moved its score most, so the site can reveal what the two-stage model and the
popularity baseline would have picked, and why.

The ranker's history signals (``ci_buy_cnt``, ``ci_same_product_code_cnt``, ...) count every
past purchase, while the history a round shows is the newest window of them, so only shoppers
whose whole past fits in that window are dealt: a card never claims an order the player cannot
see. ``extra_articles`` holds the pieces the site shows outside the rounds
(``EXTRA_ARTICLE_IDS``), and no Quick Demo piece is ever dealt as one of a round's four.

Rounds are stratified over real outcomes (``CURATION_SHARES``): the ranker puts the purchase
first and the shopper never bought it before, the ranker puts a repeat purchase first, or the
ranker ranks the purchase second to fourth. Shoppers are drawn in a seeded order; a shortfall
of one kind is filled with rounds of the others, so small datasets still export what they have.
The outcome a shopper is stratified on is taken before look-alike distractors are set aside, so
the deck's shoppers and round numbers stay put; a round's ``curation`` is the outcome among the
four cards it shows.

Usage: ``python -m evaluation.export_game_data --data-dir data
--feature-dir data/ranker_features_v2 --model-dir artifacts/ranking_v2_final
--output docs/game_data.json [--n-rounds 50] [--seed 42] [--results-summary PATH]``
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import xgboost as xgb

from common.config import AGE_BUCKET_EDGES, TEST_WINDOW, DataPaths, snapshot_as_of
from common.mapping import PADDING_ITEM_IDX
from evaluation.baselines import load_ground_truth, load_popular_items, load_user_histories
from ranking.features import RankerSplit, load_ranker_split
from ranking.ranker import (
    RANKER_FILE,
    booster_scores,
    load_booster,
    model_feature_indices,
    xgboost_threads,
)

TEST_SPLIT = "test"
N_CHOICES = 4
N_DISTRACTORS = N_CHOICES - 1
MIN_HISTORY_ITEMS = 4
HISTORY_SHOWN = 6
# A shopper's whole past must fit in the history a round shows.
MAX_HISTORY_ITEMS = HISTORY_SHOWN
FIRST_SHOPPER_NUMBER = 101
DEFAULT_N_ROUNDS = 50
DEFAULT_SEED = 42
# The Kaggle dataset divides every price by 590; multiplying back recovers the retail price
# points (0.0508305 * 590 = 29.99). The currency is not published.
PRICE_SCALE = 590
# The first seven digits of an article id are its zero-padded product code: one style, of
# which the last three digits pick a variant.
STYLE_CODE_DIGITS = 7
SHAP_FEATURES_SHOWN = 4
SHAP_DIGITS = 4
ARTICLE_FIELDS: tuple[str, ...] = (
    "prod_name",
    "product_type_name",
    "colour_group_name",
    "graphical_appearance_name",
    "department_name",
    "index_group_name",
    "detail_desc",
)
# Exported source name -> candidate flag column.
SOURCE_FLAGS: dict[str, str] = {
    "two_tower": "src_two_tower",
    "copurchase": "src_copurchase",
    "repeat": "src_repeat",
    "popular": "src_popular",
}
COUNT_SIGNALS: tuple[str, ...] = (
    "item_cnt_7d",
    "ci_buy_cnt",
    "ci_same_product_code_cnt",
    "ci_same_product_type_cnt",
    "ci_same_colour_group_cnt",
)
# The site's Quick Demo (``DEMO`` in docs/js/state.js): an invented shopper built from these
# pieces, so none of them is ever one of a real round's four and the demo gives nothing away.
DEMO_ARTICLE_IDS: tuple[str, ...] = (
    "0615307003",
    "0826776001",
    "0663851001",
    "0667411001",
    "0623275006",
    "0681264008",
)
# The model page's example piece of each candidate source (``SOURCES`` in docs/js/state.js).
SOURCE_EXAMPLE_IDS: tuple[str, ...] = ("0706016003", "0751471038", "0863646003", "0896169005")
EXTRA_ARTICLE_IDS: tuple[str, ...] = (*DEMO_ARTICLE_IDS, *SOURCE_EXAMPLE_IDS)
# Catalogue articles the H&M image archive has no photo of, as ``export_game_images`` reports
# them missing. None is dealt, and no shopper who bought one is, so every piece a round shows
# has a photo.
UNPHOTOGRAPHED_ARTICLE_IDS: frozenset[str] = frozenset({"0610776002"})
AI_DISCOVERY = "ai_discovery"
AI_REPEAT = "ai_repeat"
HARD = "hard"
# Target share of rounds per outcome: the ranker picks a purchase that is new to the shopper,
# picks a repeat purchase, or ranks the purchase below at least one distractor.
CURATION_SHARES: dict[str, float] = {AI_DISCOVERY: 0.40, AI_REPEAT: 0.25, HARD: 0.35}


def age_label(age_bucket: int) -> str:
    """Readable range of a ``common.config.age_to_bucket`` bucket ("25–29", "60+", ...)."""
    edges = AGE_BUCKET_EDGES
    if age_bucket == 1:
        return f"Under {edges[0]}"
    if 2 <= age_bucket <= len(edges):
        return f"{edges[age_bucket - 2]}–{edges[age_bucket - 1] - 1}"
    if age_bucket == len(edges) + 1:
        return f"{edges[-1]}+"
    return "Age unspecified"


def price_display(mean_price: float | None) -> str | None:
    if mean_price is None or not math.isfinite(mean_price):
        return None
    return f"${mean_price * PRICE_SCALE:.2f}"


def curation_targets(n_rounds: int) -> dict[str, int]:
    """Rounds wanted per outcome; the last outcome takes what rounding leaves."""
    targets = {name: round(n_rounds * share) for name, share in CURATION_SHARES.items()}
    last = list(CURATION_SHARES)[-1]
    targets[last] = n_rounds - sum(count for name, count in targets.items() if name != last)
    return targets


def twin_keys(article_id: str, article: Mapping[str, str]) -> frozenset[tuple[str, str, str]]:
    """Keys two articles share when a player could not tell their cards apart: the same name in
    the same colour, or the same style (``STYLE_CODE_DIGITS``) in the same colour, ignoring
    case. Empty when the article has no name or colour to compare."""
    name = article.get("prod_name", "").strip().lower()
    colour = article.get("colour_group_name", "").strip().lower()
    if not name or not colour:
        return frozenset()
    return frozenset({("name", name, colour), ("style", article_id[:STYLE_CODE_DIGITS], colour)})


def top_contributions(
    contributions: Sequence[float], feature_names: Sequence[str]
) -> list[dict[str, Any]]:
    """The ``SHAP_FEATURES_SHOWN`` features whose contribution, rounded to ``SHAP_DIGITS``, is
    largest in magnitude and not zero; ties go to the feature name."""
    rounded = [
        (name, round(float(value), SHAP_DIGITS))
        for name, value in zip(feature_names, contributions, strict=True)
    ]
    ordered = sorted(
        ((name, value) for name, value in rounded if value != 0),
        key=lambda item: (-abs(item[1]), item[0]),
    )
    return [{"feature": name, "value": value} for name, value in ordered[:SHAP_FEATURES_SHOWN]]


def load_articles(path: Path) -> dict[str, dict[str, str]]:
    """``article_id -> {field: value}`` of ``ARTICLE_FIELDS``, read as text so article ids
    keep their leading zeros."""
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return {
            row["article_id"]: {field: (row.get(field) or "").strip() for field in ARTICLE_FIELDS}
            for row in csv.DictReader(handle)
        }


def _rows_by_key(
    path: Path, key: str, keys: Iterable[int], columns: Sequence[str]
) -> dict[int, dict[str, Any]]:
    """``key value -> {column: value}`` of the rows of a Parquet table whose ``key`` is in
    ``keys``."""
    wanted = sorted(set(keys))
    if not wanted:
        return {}
    table = pq.read_table(path, columns=[key, *columns], filters=[(key, "in", wanted)])
    return {row.pop(key): row for row in table.to_pylist()}


@dataclass(frozen=True)
class ScoredPools:
    """Every candidate of the test week with its ranker score and 1-based rank in its
    shopper's pool (descending score, ties by ascending ``item_idx``, as ``rank_candidates``
    orders them)."""

    split: RankerSplit
    scores: np.ndarray
    ranks: np.ndarray
    bounds: dict[int, tuple[int, int]]
    booster: xgb.Booster
    model_columns: list[int]

    @classmethod
    def score(cls, split: RankerSplit, model_path: Path) -> ScoredPools:
        booster = load_booster(model_path)
        model_columns = model_feature_indices(booster, split.feature_names)
        X = split.X[:, model_columns]
        with xgboost_threads(None):
            scores = np.asarray(booster_scores(booster, X), dtype=np.float64)
        # ``load_ranker_split`` sorts rows by customer, so each pool is one contiguous slice,
        # and sorting by (customer, -score, item) keeps every pool at the same rows.
        n_rows = len(scores)
        starts = np.flatnonzero(np.r_[True, np.diff(split.customer_idx) != 0])
        sizes = np.diff(np.r_[starts, n_rows])
        order = np.lexsort((split.item_idx, -scores, split.customer_idx))
        ranks = np.empty(n_rows, dtype=np.int64)
        ranks[order] = np.arange(n_rows) - np.repeat(starts, sizes) + 1
        bounds = {
            int(split.customer_idx[start]): (int(start), int(start + size))
            for start, size in zip(starts, sizes, strict=True)
        }
        return cls(
            split=split,
            scores=scores,
            ranks=ranks,
            bounds=bounds,
            booster=booster,
            model_columns=model_columns,
        )

    @property
    def model_feature_names(self) -> list[str]:
        return [self.split.feature_names[column] for column in self.model_columns]

    def signal(self, name: str, row: int) -> float:
        return float(self.split.X[row, self.split.feature_names.index(name)])

    def contributions(self, rows: Sequence[int]) -> np.ndarray:
        """Exact TreeSHAP contributions of ``rows``: one column per ``model_feature_names``
        entry, then the bias, from the same trees as ``scores``, so each row sums to its
        score."""
        indices = np.asarray(rows, dtype=np.int64)
        X = self.split.X[indices][:, self.model_columns]
        try:
            iteration_range = (0, self.booster.best_iteration + 1)
        except AttributeError:
            iteration_range = (0, 0)
        with xgboost_threads(None) as n_jobs:
            matrix = xgb.DMatrix(
                np.ascontiguousarray(X, dtype=np.float32),
                missing=np.nan,
                feature_names=self.model_feature_names,
                nthread=n_jobs,
            )
            contributions = self.booster.predict(
                matrix, pred_contribs=True, iteration_range=iteration_range
            ).astype(np.float64)
        if not np.allclose(contributions.sum(axis=1), self.scores[indices], rtol=0, atol=1e-3):
            raise RuntimeError("TreeSHAP contributions do not add up to the ranker's scores")
        return contributions


@dataclass(frozen=True)
class RoundDraft:
    """One shopper's round. ``curation`` is the ranker's outcome among the four cards shown;
    ``stratum``, the outcome ``select_rounds`` stratifies on, is the same outcome against the
    best distractors before look-alikes are set aside, so which shoppers make the deck, and
    their round numbers, do not depend on how look-alikes are handled."""

    customer_idx: int
    purchased_row: int
    distractor_rows: tuple[int, ...]
    curation: str
    stratum: str


def _no_twin_keys(row: int) -> frozenset[Hashable]:
    return frozenset()


def choose_distractors(
    negative_rows: Sequence[int],
    has_source: Callable[[int, str], bool],
    keys_of: Callable[[int], AbstractSet[Hashable]] = _no_twin_keys,
    taken_keys: AbstractSet[Hashable] = frozenset(),
) -> list[int]:
    """Up to ``N_DISTRACTORS`` of ``negative_rows`` (best ranker rank first): the best
    two-tower or co-purchase candidate, the best popular candidate and the best remaining one,
    topped up by rank when a source has no candidate.

    A row sharing one of its ``keys_of`` keys (see ``twin_keys``) with ``taken_keys`` (the
    purchase's) or with a row already chosen is passed over, so no two cards of a round look
    alike; only a pool with too few such distinct rows is topped up with look-alikes."""
    preferences: tuple[Callable[[int], bool], ...] = (
        lambda row: has_source(row, "two_tower") or has_source(row, "copurchase"),
        lambda row: has_source(row, "popular"),
        lambda row: True,
    )
    chosen: list[int] = []
    seen_keys = set(taken_keys)

    def is_distinct(row: int) -> bool:
        return row not in chosen and seen_keys.isdisjoint(keys_of(row))

    def choose(row: int) -> None:
        chosen.append(row)
        seen_keys.update(keys_of(row))

    for wanted in preferences:
        pick = next((row for row in negative_rows if is_distinct(row) and wanted(row)), None)
        if pick is not None:
            choose(pick)
    for accept in (is_distinct, lambda row: row not in chosen):
        for row in negative_rows:
            if len(chosen) == N_DISTRACTORS:
                break
            if accept(row):
                choose(row)
    return chosen[:N_DISTRACTORS]


def select_rounds(drafts: Iterable[RoundDraft], n_rounds: int) -> list[RoundDraft]:
    """The first drafts whose ``stratum`` fills ``curation_targets(n_rounds)``, in draft
    order; a shortfall is filled with the earliest drafts that were passed over."""
    remaining = curation_targets(n_rounds)
    chosen: list[RoundDraft] = []
    passed_over: list[RoundDraft] = []
    for draft in drafts:
        if len(chosen) == n_rounds:
            break
        if remaining.get(draft.stratum, 0) > 0:
            remaining[draft.stratum] -= 1
            chosen.append(draft)
        else:
            passed_over.append(draft)
    return chosen + passed_over[: n_rounds - len(chosen)]


class GameExporter:
    """Builds game rounds from a data directory, a test-week feature table and a ranker."""

    def __init__(
        self, data_dir: Path, feature_dir: Path, model_dir: Path, seed: int = DEFAULT_SEED
    ) -> None:
        self.paths = DataPaths(data_dir)
        self.snapshot = self.paths.snapshot(TEST_SPLIT)
        self.seed = seed
        self.articles = load_articles(self.paths.raw_articles)
        items = pq.read_table(self.paths.items, columns=["item_idx", "article_id"])
        self.article_ids: dict[int, str] = dict(
            zip(
                items.column("item_idx").to_pylist(),
                items.column("article_id").to_pylist(),
                strict=True,
            )
        )
        self.ground_truth = load_ground_truth(self.snapshot)
        self.histories = load_user_histories(self.snapshot, "hist")
        self.pop_ranks = {
            item: rank for rank, item in enumerate(load_popular_items(self.snapshot), start=1)
        }
        self.pools = ScoredPools.score(
            load_ranker_split(feature_dir, [TEST_SPLIT]), Path(model_dir) / RANKER_FILE
        )

    def is_named(self, item_idx: int) -> bool:
        article = self.articles.get(self.article_ids.get(item_idx, ""))
        return article is not None and bool(article["prod_name"])

    def is_photographed(self, item_idx: int) -> bool:
        return self.article_ids.get(item_idx, "") not in UNPHOTOGRAPHED_ARTICLE_IDS

    def shown_history(self, customer_idx: int) -> list[int]:
        distinct = dict.fromkeys(
            int(item) for item in self.histories.get(customer_idx, ()) if item != PADDING_ITEM_IDX
        )
        return list(distinct)[:HISTORY_SHOWN]

    def past_items(self, customers: Iterable[int]) -> dict[int, set[int]]:
        """``customer_idx -> distinct items`` bought before the test week, from the same
        purchases the ranker's ``ci_`` history signals count."""
        wanted = sorted(set(customers))
        if not wanted:
            return {}
        table = pq.read_table(
            self.paths.interactions,
            columns=["customer_idx", "item_idx"],
            filters=[
                ("customer_idx", "in", wanted),
                ("t_dat", "<", date.fromisoformat(snapshot_as_of(TEST_SPLIT))),
            ],
        )
        past: dict[int, set[int]] = {}
        for customer, item in zip(
            table.column("customer_idx").to_pylist(),
            table.column("item_idx").to_pylist(),
            strict=True,
        ):
            past.setdefault(customer, set()).add(item)
        return past

    def eligible_customers(self) -> list[int]:
        """Test-week buyers with a scored pool and ``MIN_HISTORY_ITEMS``..``MAX_HISTORY_ITEMS``
        distinct past items, every one of them in the history shown and named.

        The shown history reaches back only ``common.config.SHOPPING_DAYS_LOOKBACK`` shopping
        days, so a shopper with an older purchase is passed over: one of their cards could
        claim an order or a style the player never sees."""
        shown: dict[int, list[int]] = {}
        for customer in sorted(self.ground_truth):
            if customer not in self.pools.bounds:
                continue
            history = self.shown_history(customer)
            if len(history) >= MIN_HISTORY_ITEMS and all(map(self.is_named, history)):
                shown[customer] = history
        past = self.past_items(shown)
        return [
            customer
            for customer, history in shown.items()
            if MIN_HISTORY_ITEMS <= len(past.get(customer, ())) <= MAX_HISTORY_ITEMS
            and past[customer] == set(history)
        ]

    def has_source(self, row: int, source: str) -> bool:
        return self.pools.signal(SOURCE_FLAGS[source], row) > 0

    def twin_keys(self, row: int) -> frozenset[tuple[str, str, str]]:
        article_id = self.article_ids[int(self.pools.split.item_idx[row])]
        return twin_keys(article_id, self.articles[article_id])

    def is_dealable(self, row: int) -> bool:
        """Whether the candidate at ``row`` may be one of a round's four: named, photographed
        and not one of the Quick Demo's pieces."""
        item_idx = int(self.pools.split.item_idx[row])
        return (
            self.is_named(item_idx)
            and self.is_photographed(item_idx)
            and self.article_ids[item_idx] not in DEMO_ARTICLE_IDS
        )

    def draft_round(self, customer_idx: int) -> RoundDraft | None:
        """The shopper's best-ranked dealable purchase and three dealable distractors that look
        unlike it and each other, or ``None`` when a piece of their history has no photo, or
        without a dealable purchase in the pool or three dealable non-purchased candidates.

        Photos are checked here rather than in ``eligible_customers``, so finding one more
        unphotographed article changes only the rounds that show it, not the seeded order of
        every shopper."""
        if not all(map(self.is_photographed, self.shown_history(customer_idx))):
            return None
        start, end = self.pools.bounds[customer_idx]
        rows = sorted(range(start, end), key=lambda row: self.pools.ranks[row])
        split = self.pools.split
        dealable = [row for row in rows if self.is_dealable(row)]
        purchased = [row for row in dealable if split.y[row] > 0]
        negatives = [row for row in dealable if split.y[row] == 0]
        if not purchased or len(negatives) < N_DISTRACTORS:
            return None
        purchased_row = purchased[0]
        distractors = choose_distractors(
            negatives, self.has_source, self.twin_keys, self.twin_keys(purchased_row)
        )
        return RoundDraft(
            customer_idx,
            purchased_row,
            tuple(distractors),
            curation=self.outcome(purchased_row, distractors),
            stratum=self.outcome(purchased_row, choose_distractors(negatives, self.has_source)),
        )

    def outcome(self, purchased_row: int, distractor_rows: Sequence[int]) -> str:
        """``HARD`` when the ranker ranks a distractor above the purchase, otherwise
        ``AI_REPEAT`` or ``AI_DISCOVERY`` as the shopper had bought the purchase before or
        not."""
        ranks = self.pools.ranks
        if any(ranks[row] < ranks[purchased_row] for row in distractor_rows):
            return HARD
        if self.pools.signal("ci_buy_cnt", purchased_row) > 0:
            return AI_REPEAT
        return AI_DISCOVERY

    def drafts(self) -> Iterator[RoundDraft]:
        """Drafts of the eligible shoppers in a seeded order."""
        eligible = np.asarray(self.eligible_customers(), dtype=np.int64)
        for customer in np.random.default_rng(self.seed).permutation(eligible):
            draft = self.draft_round(int(customer))
            if draft is not None:
                yield draft

    def export(self, n_rounds: int, benchmarks: Mapping[str, Any] | None) -> dict[str, Any]:
        if n_rounds < 1:
            raise ValueError(f"n_rounds must be positive, got {n_rounds}")
        drafts = select_rounds(self.drafts(), n_rounds)
        if not drafts:
            raise ValueError("no test-week shopper qualifies for a game round")
        random.Random(self.seed).shuffle(drafts)

        customers = [draft.customer_idx for draft in drafts]
        stats = _rows_by_key(
            self.snapshot.customer_stats,
            "customer_idx",
            customers,
            ["cust_cnt_28d", "cust_cnt_365d", "cust_days_since_last", "cust_online_share"],
        )
        ages = _rows_by_key(self.paths.users, "customer_idx", customers, ["age_bucket"])
        extra_items = self.extra_items()
        shown_items = {item for customer in customers for item in self.shown_history(customer)}
        shown_items |= set(extra_items)
        shown_items |= {
            int(self.pools.split.item_idx[row])
            for draft in drafts
            for row in (draft.purchased_row, *draft.distractor_rows)
        }
        prices = {
            item: row["item_mean_price"]
            for item, row in _rows_by_key(
                self.snapshot.item_stats, "item_idx", shown_items, ["item_mean_price"]
            ).items()
        }
        candidate_rows = sorted(
            {row for draft in drafts for row in (draft.purchased_row, *draft.distractor_rows)}
        )
        contributions = dict(
            zip(candidate_rows, self.pools.contributions(candidate_rows), strict=True)
        )

        rounds = [
            self._round_json(
                round_id, draft, stats.get(draft.customer_idx, {}), ages, prices, contributions
            )
            for round_id, draft in enumerate(drafts, start=1)
        ]
        purchased = [
            next(card for card in game_round["candidates"] if card["is_purchased"])
            for game_round in rounds
        ]
        split = self.pools.split
        metadata = json.loads(self.paths.metadata.read_text())
        return {
            "meta": {
                "test_window": {"start": TEST_WINDOW[0], "end": TEST_WINDOW[1]},
                "n_rounds": len(rounds),
                "ai_round_accuracy": _share(card["xgb_rank_in_round"] == 1 for card in purchased),
                "pop_round_accuracy": _share(card["pop_rank_in_round"] == 1 for card in purchased),
                "catalog_size": int(metadata["n_items"]),
                "test_shoppers": len(self.ground_truth),
                "mean_pool_size": round(len(split.y) / max(len(self.pools.bounds), 1), 1),
                "ranker_features": len(split.feature_names),
                "seed": self.seed,
                "curation": {
                    name: sum(draft.curation == name for draft in drafts)
                    for name in CURATION_SHARES
                },
            },
            "benchmarks": dict(benchmarks) if benchmarks is not None else None,
            "extra_articles": [self._article_json(item, prices) for item in extra_items],
            "rounds": rounds,
        }

    def extra_items(self) -> list[int]:
        """``item_idx`` of each ``EXTRA_ARTICLE_IDS`` article in the catalogue, in that
        order."""
        items = {article_id: item for item, article_id in self.article_ids.items()}
        return [
            items[article_id]
            for article_id in EXTRA_ARTICLE_IDS
            if article_id in items and article_id in self.articles
        ]

    def _article_json(self, item_idx: int, prices: Mapping[int, float | None]) -> dict[str, Any]:
        article_id = self.article_ids[item_idx]
        return {
            "article_id": article_id,
            **self.articles[article_id],
            "price_display": price_display(prices.get(item_idx)),
        }

    def _candidate_json(
        self,
        row: int,
        prices: Mapping[int, float | None],
        contributions: Mapping[int, np.ndarray],
        is_purchased: bool,
    ) -> dict[str, Any]:
        pools = self.pools
        item_idx = int(pools.split.item_idx[row])
        sources = [source for source in SOURCE_FLAGS if self.has_source(row, source)]
        signals: dict[str, Any] = {
            "tt_rank": int(pools.signal("tt_rank", row)) if "two_tower" in sources else None,
            "tt_score": _rounded(pools.signal("tt_score", row), 4),
            "co_rank": int(pools.signal("co_rank", row)) if "copurchase" in sources else None,
            "co_score": _rounded(pools.signal("co_score", row), 4),
            "item_trend_7d_28d": _rounded(pools.signal("item_trend_7d_28d", row), 2),
        }
        signals |= {name: int(pools.signal(name, row)) for name in COUNT_SIGNALS}
        *feature_contributions, bias = contributions[row]
        return {
            **self._article_json(item_idx, prices),
            "is_purchased": is_purchased,
            "xgb_score": round(float(pools.scores[row]), 4),
            "xgb_rank_overall": int(pools.ranks[row]),
            "pop_rank_overall": self.pop_ranks.get(item_idx),
            "sources": sources,
            "signals": {name: signals[name] for name in sorted(signals)},
            "shap_base": round(float(bias), SHAP_DIGITS),
            "shap": top_contributions(feature_contributions, pools.model_feature_names),
        }

    def _round_json(
        self,
        round_id: int,
        draft: RoundDraft,
        stats: Mapping[str, Any],
        ages: Mapping[int, Mapping[str, int]],
        prices: Mapping[int, float | None],
        contributions: Mapping[int, np.ndarray],
    ) -> dict[str, Any]:
        customer = draft.customer_idx
        cards = [self._candidate_json(draft.purchased_row, prices, contributions, True)] + [
            self._candidate_json(row, prices, contributions, False) for row in draft.distractor_rows
        ]
        by_ranker = sorted(cards, key=lambda card: card["xgb_rank_overall"])
        by_popularity = sorted(
            cards,
            key=lambda card: (
                -card["signals"]["item_cnt_7d"],
                card["pop_rank_overall"] or math.inf,
                card["article_id"],
            ),
        )
        for rank, card in enumerate(by_ranker, start=1):
            card["xgb_rank_in_round"] = rank
        for rank, card in enumerate(by_popularity, start=1):
            card["pop_rank_in_round"] = rank
        random.Random(f"{self.seed}:{round_id}").shuffle(cards)

        online_share = stats.get("cust_online_share")
        start, end = self.pools.bounds[customer]
        return {
            "round_id": round_id,
            "shopper": {
                "label": f"Shopper #{FIRST_SHOPPER_NUMBER + round_id - 1}",
                "age_label": age_label(ages.get(customer, {}).get("age_bucket", 0)),
                "purchases_365d": stats.get("cust_cnt_365d", 0),
                "purchases_28d": stats.get("cust_cnt_28d", 0),
                "days_since_last": stats.get("cust_days_since_last"),
                "online_share_pct": None if online_share is None else round(online_share * 100),
            },
            "history": [self._article_json(item, prices) for item in self.shown_history(customer)],
            "test_week_items": len(self.ground_truth[customer]),
            "pool_size": end - start,
            "purchases_in_pool": int(self.pools.split.y[start:end].sum()),
            "curation": draft.curation,
            "candidates": cards,
        }


def _rounded(value: float, digits: int) -> float | None:
    return round(value, digits) if math.isfinite(value) else None


def _share(flags: Iterable[bool]) -> float:
    flags = list(flags)
    return round(sum(flags) / len(flags), 4) if flags else 0.0


def export_game_data(
    data_dir: Path,
    feature_dir: Path,
    model_dir: Path,
    output: Path,
    n_rounds: int = DEFAULT_N_ROUNDS,
    seed: int = DEFAULT_SEED,
    results_summary: Path | None = None,
) -> dict[str, Any]:
    """Write the game rounds to ``output`` and return them.

    ``benchmarks`` holds the JSON at ``results_summary`` (default: ``results_summary.json``
    next to ``output``) when that file exists, so the site's benchmark view and the README
    charts read the same numbers.
    """
    output = Path(output)
    summary_path = (
        output.with_name("results_summary.json")
        if results_summary is None
        else Path(results_summary)
    )
    benchmarks = json.loads(summary_path.read_text()) if summary_path.exists() else None
    game = GameExporter(data_dir, feature_dir, model_dir, seed).export(n_rounds, benchmarks)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(game, indent=1, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    return game


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--feature-dir", type=Path, default=Path("data/ranker_features_v2"))
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts/ranking_v2_final"))
    parser.add_argument("--output", type=Path, default=Path("docs/game_data.json"))
    parser.add_argument("--n-rounds", type=int, default=DEFAULT_N_ROUNDS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--results-summary",
        type=Path,
        default=None,
        help="benchmark JSON to embed (default: results_summary.json next to --output)",
    )
    args = parser.parse_args(argv)
    game = export_game_data(
        args.data_dir,
        args.feature_dir,
        args.model_dir,
        args.output,
        n_rounds=args.n_rounds,
        seed=args.seed,
        results_summary=args.results_summary,
    )
    print(json.dumps(game["meta"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
