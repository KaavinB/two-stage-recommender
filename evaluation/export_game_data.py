"""Export held-out test-week shoppers as rounds of the "Next Week's Bag" guessing game.

A round shows one anonymized shopper who bought during the test week, their newest distinct
purchases before it, and four candidates from their blended candidate pool: one they bought
during the test week and three they did not. Every candidate carries the frozen ranker's real
score, its rank among all of the shopper's candidates and among the four, its 7-day popularity
rank and the signals the ranker saw, so the site can reveal what the two-stage model and the
popularity baseline would have picked.

Rounds are stratified over real outcomes (``CURATION_SHARES``): the ranker puts the purchase
first and the shopper never bought it before, the ranker puts a repeat purchase first, or the
ranker ranks the purchase second to fourth. Shoppers are drawn in a seeded order; a shortfall
of one kind is filled with rounds of the others, so small datasets still export what they have.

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
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from common.config import AGE_BUCKET_EDGES, TEST_WINDOW, DataPaths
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
MAX_HISTORY_ITEMS = 8
HISTORY_SHOWN = 6
FIRST_SHOPPER_NUMBER = 101
DEFAULT_N_ROUNDS = 50
DEFAULT_SEED = 42
# The Kaggle dataset divides every price by 590; multiplying back recovers the retail price
# points (0.0508305 * 590 = 29.99). The currency is not published.
PRICE_SCALE = 590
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

    @classmethod
    def score(cls, split: RankerSplit, model_path: Path) -> ScoredPools:
        booster = load_booster(model_path)
        X = split.X[:, model_feature_indices(booster, split.feature_names)]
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
        return cls(split=split, scores=scores, ranks=ranks, bounds=bounds)

    def signal(self, name: str, row: int) -> float:
        return float(self.split.X[row, self.split.feature_names.index(name)])


@dataclass(frozen=True)
class RoundDraft:
    customer_idx: int
    purchased_row: int
    distractor_rows: tuple[int, ...]
    curation: str


def choose_distractors(
    negative_rows: Sequence[int], has_source: Callable[[int, str], bool]
) -> list[int]:
    """Up to ``N_DISTRACTORS`` of ``negative_rows`` (best ranker rank first): the best
    two-tower or co-purchase candidate, the best popular candidate and the best remaining one,
    topped up by rank when a source has no candidate."""
    preferences: tuple[Callable[[int], bool], ...] = (
        lambda row: has_source(row, "two_tower") or has_source(row, "copurchase"),
        lambda row: has_source(row, "popular"),
        lambda row: True,
    )
    chosen: list[int] = []
    for wanted in preferences:
        pick = next((row for row in negative_rows if row not in chosen and wanted(row)), None)
        if pick is not None:
            chosen.append(pick)
    for row in negative_rows:
        if len(chosen) == N_DISTRACTORS:
            break
        if row not in chosen:
            chosen.append(row)
    return chosen[:N_DISTRACTORS]


def select_rounds(drafts: Iterable[RoundDraft], n_rounds: int) -> list[RoundDraft]:
    """The first drafts that fill ``curation_targets(n_rounds)``, in draft order; a shortfall
    is filled with the earliest drafts that were passed over."""
    remaining = curation_targets(n_rounds)
    chosen: list[RoundDraft] = []
    passed_over: list[RoundDraft] = []
    for draft in drafts:
        if len(chosen) == n_rounds:
            break
        if remaining.get(draft.curation, 0) > 0:
            remaining[draft.curation] -= 1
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

    def shown_history(self, customer_idx: int) -> list[int]:
        distinct = dict.fromkeys(
            int(item) for item in self.histories.get(customer_idx, ()) if item != PADDING_ITEM_IDX
        )
        return list(distinct)[:HISTORY_SHOWN]

    def eligible_customers(self) -> list[int]:
        """Test-week buyers with a scored pool, ``MIN_HISTORY_ITEMS``..``MAX_HISTORY_ITEMS``
        distinct past items and a name for every history item shown."""
        eligible = []
        for customer in sorted(self.ground_truth):
            if customer not in self.pools.bounds:
                continue
            history = self.histories.get(customer, ())
            n_distinct = len({item for item in history if item != PADDING_ITEM_IDX})
            if not MIN_HISTORY_ITEMS <= n_distinct <= MAX_HISTORY_ITEMS:
                continue
            if all(self.is_named(item) for item in self.shown_history(customer)):
                eligible.append(customer)
        return eligible

    def has_source(self, row: int, source: str) -> bool:
        return self.pools.signal(SOURCE_FLAGS[source], row) > 0

    def draft_round(self, customer_idx: int) -> RoundDraft | None:
        """The shopper's best-ranked named purchase and three named distractors, or ``None``
        without a named purchase in the pool or three named non-purchased candidates."""
        start, end = self.pools.bounds[customer_idx]
        rows = sorted(range(start, end), key=lambda row: self.pools.ranks[row])
        split = self.pools.split
        named = [row for row in rows if self.is_named(int(split.item_idx[row]))]
        purchased = [row for row in named if split.y[row] > 0]
        negatives = [row for row in named if split.y[row] == 0]
        if not purchased or len(negatives) < N_DISTRACTORS:
            return None
        distractors = choose_distractors(negatives, self.has_source)
        purchased_row = purchased[0]
        if any(self.pools.ranks[row] < self.pools.ranks[purchased_row] for row in distractors):
            curation = HARD
        elif self.pools.signal("ci_buy_cnt", purchased_row) > 0:
            curation = AI_REPEAT
        else:
            curation = AI_DISCOVERY
        return RoundDraft(customer_idx, purchased_row, tuple(distractors), curation)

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
        shown_items = {item for customer in customers for item in self.shown_history(customer)}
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

        rounds = [
            self._round_json(round_id, draft, stats.get(draft.customer_idx, {}), ages, prices)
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
            "rounds": rounds,
        }

    def _article_json(self, item_idx: int, prices: Mapping[int, float | None]) -> dict[str, Any]:
        article_id = self.article_ids[item_idx]
        return {
            "article_id": article_id,
            **self.articles[article_id],
            "price_display": price_display(prices.get(item_idx)),
        }

    def _candidate_json(
        self, row: int, prices: Mapping[int, float | None], is_purchased: bool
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
        return {
            **self._article_json(item_idx, prices),
            "is_purchased": is_purchased,
            "xgb_score": round(float(pools.scores[row]), 4),
            "xgb_rank_overall": int(pools.ranks[row]),
            "pop_rank_overall": self.pop_ranks.get(item_idx),
            "sources": sources,
            "signals": {name: signals[name] for name in sorted(signals)},
        }

    def _round_json(
        self,
        round_id: int,
        draft: RoundDraft,
        stats: Mapping[str, Any],
        ages: Mapping[int, Mapping[str, int]],
        prices: Mapping[int, float | None],
    ) -> dict[str, Any]:
        customer = draft.customer_idx
        cards = [self._candidate_json(draft.purchased_row, prices, True)] + [
            self._candidate_json(row, prices, False) for row in draft.distractor_rows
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
