import csv
import itertools
import json
import re
import shutil
import subprocess
from collections import Counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

# On macOS PyTorch's OpenMP runtime must load before XGBoost's (see retrieval/__init__.py).
import torch  # noqa: F401
import xgboost as xgb
from fastapi.testclient import TestClient

import evaluation.export_game_data as exporter
from common.config import TEST_WINDOW, DataPaths
from common.features import RANKER_FEATURE_NAMES
from evaluation.baselines import load_ground_truth, load_user_histories
from evaluation.export_game_data import (
    AI_DISCOVERY,
    AI_REPEAT,
    DEMO_ARTICLE_IDS,
    HARD,
    HISTORY_SHOWN,
    MAX_HISTORY_ITEMS,
    SOURCE_EXAMPLE_IDS,
    RoundDraft,
    ScoredPools,
    age_label,
    choose_distractors,
    export_game_data,
    price_display,
    select_rounds,
    top_contributions,
    twin_keys,
)
from evaluation.export_game_images import (
    HD_SUBDIR,
    MANIFEST_FILE,
    collect_article_ids,
    export_game_images,
)
from ranking.candidates import generate_candidates_for_week
from ranking.features import load_ranker_split, run_ranker_features
from ranking.ranker import RANKER_FILE, xgboost_threads
from retrieval.train import TrainConfig, train_retrieval
from serving.app import DEMO_PAGE, SITE_DIR, create_app

RETRIEVAL_CONFIG = TrainConfig(dim=8, batch_size=32, epochs=1, device="cpu")
N_ROUNDS = 8
SEED = 7
RESULTS_SUMMARY = {"test_ndcg_at_10": {"values": {"v2 Two-stage ranker": 0.0483}}}
ROUND_KEYS = {
    "round_id",
    "shopper",
    "history",
    "test_week_items",
    "pool_size",
    "purchases_in_pool",
    "curation",
    "candidates",
}
SHOPPER_KEYS = {
    "label",
    "age_label",
    "purchases_365d",
    "purchases_28d",
    "days_since_last",
    "online_share_pct",
}
ARTICLE_KEYS = {
    "article_id",
    "prod_name",
    "product_type_name",
    "colour_group_name",
    "graphical_appearance_name",
    "department_name",
    "index_group_name",
    "detail_desc",
    "price_display",
}
CANDIDATE_KEYS = ARTICLE_KEYS | {
    "is_purchased",
    "xgb_score",
    "xgb_rank_overall",
    "xgb_rank_in_round",
    "pop_rank_overall",
    "pop_rank_in_round",
    "sources",
    "signals",
    "shap_base",
    "shap",
}
SIGNAL_KEYS = {
    "tt_rank",
    "tt_score",
    "co_rank",
    "co_score",
    "item_cnt_7d",
    "item_trend_7d_28d",
    "ci_buy_cnt",
    "ci_same_product_code_cnt",
    "ci_same_product_type_cnt",
    "ci_same_colour_group_cnt",
}
META_KEYS = {
    "test_window",
    "n_rounds",
    "ai_round_accuracy",
    "pop_round_accuracy",
    "catalog_size",
    "test_shoppers",
    "mean_pool_size",
    "ranker_features",
    "seed",
    "curation",
}


@pytest.fixture(scope="module")
def game_inputs(spark, fixture_data, tmp_path_factory):
    """The fixture test week run through a tiny retrieval model, blended candidates, ranker
    features and a small ranker fitted on those features."""
    root = tmp_path_factory.mktemp("game")
    train_retrieval(fixture_data.data_dir, root / "retrieval", RETRIEVAL_CONFIG, tracking_uri=None)
    generate_candidates_for_week(
        fixture_data.data_dir,
        root / "retrieval",
        "test",
        output_dir=root / "candidates",
        two_tower_k=20,
    )
    run_ranker_features(
        spark, fixture_data.data_dir, ["test"], root / "candidates", root / "features"
    )
    split = load_ranker_split(root / "features", ["test"])
    with xgboost_threads(None) as n_jobs:
        ranker = xgb.XGBRanker(n_estimators=10, max_depth=3, random_state=0, n_jobs=n_jobs)
        ranker.fit(split.X, split.y, qid=split.qid)
    ranker.get_booster().feature_names = list(split.feature_names)
    (root / "ranking").mkdir()
    ranker.save_model(root / "ranking" / RANKER_FILE)
    summary = root / "results_summary.json"
    summary.write_text(json.dumps(RESULTS_SUMMARY))
    return {
        "data_dir": fixture_data.data_dir,
        "feature_dir": root / "features",
        "model_dir": root / "ranking",
        "summary": summary,
    }


def export(game_inputs, output):
    return export_game_data(
        game_inputs["data_dir"],
        game_inputs["feature_dir"],
        game_inputs["model_dir"],
        output,
        n_rounds=N_ROUNDS,
        seed=SEED,
        results_summary=game_inputs["summary"],
    )


@pytest.fixture(scope="module")
def game_file(game_inputs, tmp_path_factory):
    output = tmp_path_factory.mktemp("site") / "game_data.json"
    export(game_inputs, output)
    return output


@pytest.fixture(scope="module")
def game(game_file):
    return json.loads(game_file.read_text())


@pytest.fixture(scope="module")
def rounds(game):
    assert game["rounds"], "the fixture test week must yield at least one round"
    return game["rounds"]


def purchased(game_round):
    return next(card for card in game_round["candidates"] if card["is_purchased"])


def test_export_holds_exactly_the_documented_fields(game, rounds):
    cards = [card for game_round in rounds for card in game_round["candidates"]]
    articles = [item for game_round in rounds for item in game_round["history"]]
    articles += game["extra_articles"]

    assert set(game) == {"meta", "benchmarks", "extra_articles", "rounds"}
    assert set(game["meta"]) == META_KEYS
    assert {frozenset(game_round) for game_round in rounds} == {frozenset(ROUND_KEYS)}
    assert {frozenset(game_round["shopper"]) for game_round in rounds} == {frozenset(SHOPPER_KEYS)}
    assert {frozenset(item) for item in articles} == {frozenset(ARTICLE_KEYS)}
    assert {frozenset(card) for card in cards} == {frozenset(CANDIDATE_KEYS)}
    assert {frozenset(card["signals"]) for card in cards} == {frozenset(SIGNAL_KEYS)}
    assert {source for card in cards for source in card["sources"]} <= {
        "two_tower",
        "copurchase",
        "repeat",
        "popular",
    }
    assert all(card["sources"] for card in cards)


def test_every_round_offers_one_purchase_and_three_distinct_distractors(rounds):
    flags = [sorted(card["is_purchased"] for card in r["candidates"]) for r in rounds]
    distinct = [len({card["article_id"] for card in r["candidates"]}) for r in rounds]

    assert flags == [[False, False, False, True]] * len(rounds)
    assert distinct == [4] * len(rounds)


def look_alikes(cards):
    """Pairs of cards a player could not tell apart: the same name, or the same style (first
    seven digits of the article id), in the same colour."""

    def looks(card):
        colour = card["colour_group_name"].lower()
        return {
            ("name", card["prod_name"].lower(), colour),
            ("style", card["article_id"][:7], colour),
        }

    return [
        (a["article_id"], b["article_id"])
        for a, b in itertools.combinations(cards, 2)
        if looks(a) & looks(b)
    ]


def name_every_article_after_its_type_in_black(articles_csv):
    with articles_csv.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields, articles = reader.fieldnames, list(reader)
    with articles_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(
            {**article, "prod_name": article["product_type_name"], "colour_group_name": "Black"}
            for article in articles
        )


def test_no_round_shows_cards_that_look_alike_even_when_the_pools_are_full_of_them(
    game_inputs, tmp_path
):
    data_dir = shutil.copytree(game_inputs["data_dir"], tmp_path / "data")
    name_every_article_after_its_type_in_black(DataPaths(data_dir).raw_articles)

    game = export_game_data(
        data_dir,
        game_inputs["feature_dir"],
        game_inputs["model_dir"],
        tmp_path / "game_data.json",
        n_rounds=N_ROUNDS,
        seed=SEED,
        results_summary=game_inputs["summary"],
    )

    assert game["rounds"]
    assert [look_alikes(r["candidates"]) for r in game["rounds"]] == [[]] * len(game["rounds"])


def sorted_by_magnitude(entries):
    return sorted(entries, key=lambda entry: (-abs(entry["value"]), entry["feature"]))


def test_every_card_lists_its_strongest_nonzero_shap_contributions(rounds, game_inputs):
    booster = xgb.Booster(model_file=str(game_inputs["model_dir"] / RANKER_FILE))
    cards = [card for r in rounds for card in r["candidates"]]
    shap = [card["shap"] for card in cards]

    assert len({card["shap_base"] for card in cards}) == 1
    assert {len(entries) for entries in shap} <= {1, 2, 3, 4}
    assert {entry["feature"] for entries in shap for entry in entries} <= set(booster.feature_names)
    assert [entry["value"] for entries in shap for entry in entries if entry["value"] == 0] == []
    assert shap == [sorted_by_magnitude(entries) for entries in shap]


def test_shap_contributions_add_up_to_the_ranker_margin(game_inputs):
    pools = ScoredPools.score(
        load_ranker_split(game_inputs["feature_dir"], ["test"]),
        game_inputs["model_dir"] / RANKER_FILE,
    )
    rows = list(range(len(pools.scores)))
    with xgboost_threads(None) as n_jobs:
        matrix = xgb.DMatrix(
            pools.split.X[:, pools.model_columns],
            missing=np.nan,
            feature_names=pools.model_feature_names,
            nthread=n_jobs,
        )
        margin = pools.booster.predict(matrix, output_margin=True)

    contributions = pools.contributions(rows)

    assert contributions.shape == (len(rows), len(pools.model_feature_names) + 1)
    assert contributions.sum(axis=1) == pytest.approx(margin, abs=1e-5)
    assert pools.scores == pytest.approx(margin, abs=1e-5)


def week_purchases_by_shown_history(data_paths):
    """Test-week article ids bought by the shoppers whose newest six distinct past items are
    each key, which is all a round reveals about its shopper."""
    snapshot = data_paths.snapshot("test")
    items = pq.read_table(data_paths.items, columns=["item_idx", "article_id"]).to_pylist()
    article_id = {row["item_idx"]: row["article_id"] for row in items}
    histories = load_user_histories(snapshot, "hist")
    bought_by_history = {}
    for customer, bought in load_ground_truth(snapshot).items():
        newest = list(dict.fromkeys(histories.get(customer, [])))[:6]
        key = tuple(article_id[item] for item in newest)
        bought_by_history.setdefault(key, set()).update(article_id[item] for item in bought)
    return bought_by_history


def test_purchase_was_bought_that_week_and_distractors_were_not(rounds, fixture_data):
    bought_by_history = week_purchases_by_shown_history(fixture_data)

    outcomes = [
        (
            purchased(r)["article_id"] in bought,
            any(
                card["article_id"] in bought for card in r["candidates"] if not card["is_purchased"]
            ),
        )
        for r in rounds
        for bought in [bought_by_history[tuple(item["article_id"] for item in r["history"])]]
    ]

    assert outcomes == [(True, False)] * len(rounds)


def test_no_customer_id_leaves_the_pipeline(game_file, rounds, fixture_data):
    text = game_file.read_text()
    customer_ids = pq.read_table(fixture_data.users, columns=["customer_id"])

    leaked = [cid for cid in customer_ids.column("customer_id").to_pylist() if cid in text]

    assert leaked == []
    assert [r["shopper"]["label"] for r in rounds] == [
        f"Shopper #{101 + i}" for i in range(len(rounds))
    ]


def test_article_ids_keep_their_leading_zeros(rounds, fixture_data):
    with fixture_data.raw_articles.open(newline="") as handle:
        catalogue = {row["article_id"] for row in csv.DictReader(handle)}

    exported = {item["article_id"] for r in rounds for item in [*r["history"], *r["candidates"]]}

    assert exported <= catalogue
    assert any(article.startswith("0") for article in exported)


def test_history_shows_four_to_six_named_past_purchases(rounds):
    assert {len(r["history"]) for r in rounds} <= {4, 5, 6}
    assert all(item["prod_name"] for r in rounds for item in r["history"])


def claims_of_unseen_orders(rounds):
    """Cards whose history signals count a past order of the same piece, or of the same style,
    that the round's history does not show."""
    claims = []
    for game_round in rounds:
        shown = {item["article_id"] for item in game_round["history"]}
        styles = {article_id[:7] for article_id in shown}
        for card in game_round["candidates"]:
            article_id, signals = card["article_id"], card["signals"]
            if signals["ci_buy_cnt"] > 0 and article_id not in shown:
                claims.append((game_round["round_id"], article_id, "piece"))
            if signals["ci_same_product_code_cnt"] > 0 and article_id[:7] not in styles:
                claims.append((game_round["round_id"], article_id, "style"))
    return claims


def test_no_card_claims_a_past_order_the_history_does_not_show(rounds):
    assert claims_of_unseen_orders(rounds) == []


def whole_pasts_of_every_customer(raw_transactions):
    """The distinct article ids each customer bought before the test week, from the raw
    transactions."""
    pasts = {}
    with raw_transactions.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["t_dat"] < TEST_WINDOW[0]:
                pasts.setdefault(row["customer_id"], set()).add(row["article_id"])
    return {frozenset(articles) for articles in pasts.values()}


def drop_the_oldest_past_item_of_every_odd_shopper(user_history):
    """Rewrites the ``hist`` of the customers with an odd ``customer_idx`` without their oldest
    distinct item, as if it fell outside the history window."""
    table = pq.read_table(user_history)
    rows = table.to_pylist()
    for row in rows:
        if row["customer_idx"] % 2 and row["hist"]:
            oldest = list(dict.fromkeys(row["hist"]))[-1]
            row["hist"] = [item for item in row["hist"] if item != oldest]
    shutil.rmtree(user_history)
    user_history.mkdir()
    pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), user_history / "part-0.parquet")


def test_shoppers_with_a_past_order_outside_the_history_window_are_never_dealt(
    game_inputs, tmp_path
):
    data_dir = shutil.copytree(game_inputs["data_dir"], tmp_path / "data")
    paths = DataPaths(data_dir)
    drop_the_oldest_past_item_of_every_odd_shopper(paths.snapshot("test").user_history)

    game = export_game_data(
        data_dir,
        game_inputs["feature_dir"],
        game_inputs["model_dir"],
        tmp_path / "game_data.json",
        n_rounds=N_ROUNDS,
        seed=SEED,
        results_summary=game_inputs["summary"],
    )

    whole_pasts = whole_pasts_of_every_customer(paths.raw_dir / "transactions_train.csv")
    shown = [frozenset(item["article_id"] for item in r["history"]) for r in game["rounds"]]
    assert game["rounds"]
    assert [history for history in shown if history not in whole_pasts] == []


def test_demo_pieces_are_exported_as_extra_articles_and_never_dealt(
    game_inputs, rounds, tmp_path, monkeypatch
):
    demo = tuple(sorted({card["article_id"] for r in rounds for card in r["candidates"]})[:3])
    monkeypatch.setattr(exporter, "DEMO_ARTICLE_IDS", demo)
    monkeypatch.setattr(exporter, "EXTRA_ARTICLE_IDS", demo)

    game = export(game_inputs, tmp_path / "game_data.json")

    dealt = {card["article_id"] for r in game["rounds"] for card in r["candidates"]}
    assert game["rounds"]
    assert dealt.isdisjoint(demo)
    assert [article["article_id"] for article in game["extra_articles"]] == list(demo)


def articles_in(rounds, part):
    return {article["article_id"] for r in rounds for article in r[part]}


@pytest.mark.parametrize(
    ("part", "other"),
    [("history", "candidates"), ("candidates", "history")],
    ids=["only-in-a-history", "only-dealt"],
)
def test_articles_without_a_photo_are_never_shown_in_a_round(
    part, other, game_inputs, rounds, tmp_path, monkeypatch
):
    unphotographed = min(articles_in(rounds, part) - articles_in(rounds, other))
    monkeypatch.setattr(exporter, "UNPHOTOGRAPHED_ARTICLE_IDS", frozenset({unphotographed}))

    game = export(game_inputs, tmp_path / "game_data.json")

    shown = articles_in(game["rounds"], "history") | articles_in(game["rounds"], "candidates")
    assert game["rounds"]
    assert unphotographed not in shown


def test_in_round_ranks_follow_ranker_scores_and_weekly_sales(rounds):
    by_ranker = [sorted(r["candidates"], key=lambda card: card["xgb_rank_overall"]) for r in rounds]
    by_sales = [sorted(r["candidates"], key=lambda card: card["pop_rank_in_round"]) for r in rounds]
    scores = [[card["xgb_score"] for card in cards] for cards in by_ranker]
    sales = [[card["signals"]["item_cnt_7d"] for card in cards] for cards in by_sales]

    assert [[card["xgb_rank_in_round"] for card in cards] for cards in by_ranker] == [
        [1, 2, 3, 4]
    ] * len(rounds)
    assert [card["pop_rank_in_round"] for cards in by_sales for card in cards] == [
        1,
        2,
        3,
        4,
    ] * len(rounds)
    assert scores == [sorted(values, reverse=True) for values in scores]
    assert sales == [sorted(values, reverse=True) for values in sales]
    assert all(
        1 <= card["xgb_rank_overall"] <= r["pool_size"] for r in rounds for card in r["candidates"]
    )


def test_accuracies_are_the_share_of_rounds_each_baseline_gets_right(game, rounds):
    cards = [purchased(game_round) for game_round in rounds]
    ai_hits = sum(card["xgb_rank_in_round"] == 1 for card in cards)
    pop_hits = sum(card["pop_rank_in_round"] == 1 for card in cards)

    assert game["meta"]["n_rounds"] == len(rounds)
    assert game["meta"]["ai_round_accuracy"] == pytest.approx(ai_hits / len(rounds), abs=1e-4)
    assert game["meta"]["pop_round_accuracy"] == pytest.approx(pop_hits / len(rounds), abs=1e-4)
    assert 0 <= game["meta"]["ai_round_accuracy"] <= 1
    assert 0 <= game["meta"]["pop_round_accuracy"] <= 1


def test_curation_label_matches_how_the_ranker_did(rounds):
    outcomes = {
        (
            r["curation"],
            purchased(r)["xgb_rank_in_round"] == 1,
            purchased(r)["signals"]["ci_buy_cnt"] > 0,
        )
        for r in rounds
    }

    assert outcomes <= {
        (AI_DISCOVERY, True, False),
        (AI_REPEAT, True, True),
        (HARD, False, False),
        (HARD, False, True),
    }


def test_results_summary_is_embedded_as_benchmarks(game):
    assert game["benchmarks"] == RESULTS_SUMMARY


def test_same_seed_exports_the_same_file(game_inputs, game_file, tmp_path):
    again = tmp_path / "game_data.json"

    export(game_inputs, again)

    assert again.read_text() == game_file.read_text()


def draft(customer, curation):
    return RoundDraft(customer, customer, (), curation, curation)


def test_rounds_are_stratified_by_outcome_when_every_kind_is_plentiful():
    drafts = [
        draft(i, curation)
        for i, curation in enumerate([HARD] * 10 + [AI_REPEAT] * 10 + [AI_DISCOVERY] * 10)
    ]

    chosen = select_rounds(drafts, 20)

    assert Counter(d.curation for d in chosen) == {AI_DISCOVERY: 8, AI_REPEAT: 5, HARD: 7}


def test_a_scarce_outcome_is_filled_with_the_earliest_passed_over_rounds():
    drafts = [draft(0, AI_REPEAT)] + [draft(i, HARD) for i in range(1, 11)]

    chosen = select_rounds(drafts, 8)

    assert [d.customer_idx for d in chosen] == [0, 1, 2, 3, 4, 5, 6, 7]


def test_too_few_drafts_are_all_kept():
    drafts = [draft(0, HARD), draft(1, AI_DISCOVERY)]

    assert select_rounds(drafts, 8) == drafts


def test_rounds_are_stratified_on_the_outcome_before_look_alikes_are_set_aside():
    drafts = [
        draft(0, AI_DISCOVERY),
        draft(1, AI_DISCOVERY),
        draft(2, AI_DISCOVERY),
        RoundDraft(3, 3, (), curation=AI_DISCOVERY, stratum=HARD),
        draft(4, AI_REPEAT),
    ]

    chosen = select_rounds(drafts, 4)

    assert [d.customer_idx for d in chosen] == [0, 1, 3, 4]


@pytest.mark.parametrize(
    ("sources", "expected"),
    [
        ({10: {"popular"}, 11: {"repeat"}, 12: {"two_tower"}, 13: {"popular"}}, [12, 10, 11]),
        ({10: {"repeat"}, 11: {"repeat"}, 12: {"copurchase"}, 13: {"repeat"}}, [12, 10, 11]),
        ({10: {"popular"}, 11: {"popular"}, 12: {"popular"}}, [10, 11, 12]),
    ],
    ids=["one-per-source", "no-popular", "popular-only"],
)
def test_distractors_prefer_retrieval_then_popular_then_best_ranked(sources, expected):
    chosen = choose_distractors(sorted(sources), lambda row, source: source in sources[row])

    assert chosen == expected


@pytest.mark.parametrize(
    ("first", "second", "look_alike"),
    [
        (
            ("0751471038", "Pluto RW slacks (1)", "Black"),
            ("0751471043", "Pluto RW slacks (1)", "Black"),
            True,
        ),
        (("0111111001", "Basic tee", "White"), ("0222222001", "BASIC TEE", "white"), True),
        (
            ("0685816004", "RONNY R-NECK", "Black"),
            ("0685816002", "RONNY REG RN T-SHIRT", "Black"),
            True,
        ),
        (("0863646001", "Matey", "Black"), ("0863646003", "Matey", "Beige"), False),
        (("0111111001", "Basic tee", ""), ("0111111002", "Basic tee", ""), False),
    ],
    ids=["same-name-and-style", "same-name-any-case", "same-style", "other-colour", "no-colour"],
)
def test_look_alikes_share_a_name_or_a_style_in_the_same_colour(first, second, look_alike):
    def keys(article_id, name, colour):
        return twin_keys(article_id, {"prod_name": name, "colour_group_name": colour})

    assert bool(keys(*first) & keys(*second)) == look_alike


@pytest.mark.parametrize(
    ("keys", "expected"),
    [
        ({10: {"pluto"}, 11: {"pluto"}, 12: {"ronny"}, 13: {"matey"}}, [10, 12, 13]),
        ({10: {"bought"}, 11: {"ronny"}, 12: {"matey"}, 13: {"greta"}}, [11, 12, 13]),
        ({10: {"pluto"}, 11: {"pluto"}, 12: {"ronny"}}, [10, 12, 11]),
    ],
    ids=["twin-of-a-distractor", "twin-of-the-purchase", "short-pool-keeps-a-twin"],
)
def test_distractors_pass_over_look_alikes_unless_the_pool_runs_short(keys, expected):
    chosen = choose_distractors(
        sorted(keys), lambda row, source: False, keys.__getitem__, {"bought"}
    )

    assert chosen == expected


def test_top_contributions_keep_the_four_largest_nonzero_by_magnitude_then_name():
    names = ["a", "b", "c", "d", "e", "f", "g"]

    top = top_contributions([0.5, -0.5, 0.00004, 0.0, -2.0, 0.25, 0.1], names)

    assert top == [
        {"feature": "e", "value": -2.0},
        {"feature": "a", "value": 0.5},
        {"feature": "b", "value": -0.5},
        {"feature": "f", "value": 0.25},
    ]


@pytest.mark.parametrize(
    ("bucket", "label"),
    [(0, "Age unspecified"), (1, "Under 20"), (3, "25–29"), (6, "50–59"), (7, "60+")],
)
def test_age_buckets_read_as_ranges(bucket, label):
    assert age_label(bucket) == label


@pytest.mark.parametrize(
    ("mean_price", "shown"),
    [(0.050830508474576264, "$29.99"), (0.03049152542372881, "$17.99"), (None, None)],
)
def test_kaggle_prices_are_scaled_back_to_retail(mean_price, shown):
    assert price_display(mean_price) == shown


@pytest.fixture(scope="module")
def site_client():
    """The app without its lifespan, so no model bundle loads: site files need none."""
    return TestClient(create_app(site_dir=SITE_DIR))


def test_home_page_is_the_game(site_client):
    response = site_client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "NEXT WEEK'S BAG" in response.text


@pytest.mark.parametrize(
    ("path", "media_type"),
    [
        ("/styles.css", "text/css"),
        ("/garments.js", "text/javascript"),
        ("/js/app.js", "text/javascript"),
        ("/favicon.svg", "image/svg+xml"),
        ("/game_data.json", "application/json"),
        ("/fonts/archivo-latin.woff2", "font/woff2"),
    ],
)
def test_site_files_are_served_with_their_media_type(site_client, path, media_type):
    response = site_client.get(path)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith(media_type)


def test_home_page_falls_back_to_the_demo_without_a_site(tmp_path):
    client = TestClient(create_app(site_dir=tmp_path / "missing"))

    response = client.get("/")

    assert response.status_code == 200
    assert response.text == DEMO_PAGE.read_text(encoding="utf-8")


def test_only_site_file_types_are_served(tmp_path):
    for name, text in [("index.html", "<p>site</p>"), ("app.js", "1;"), ("secrets.py", "x=1")]:
        (tmp_path / name).write_text(text)
    client = TestClient(create_app(site_dir=tmp_path))

    statuses = {path: client.get(path).status_code for path in ["/app.js", "/secrets.py", "/x.js"]}

    assert statuses == {"/app.js": 200, "/secrets.py": 404, "/x.js": 404}


def test_stylesheet_loads_only_local_files():
    css = (SITE_DIR / "styles.css").read_text(encoding="utf-8")

    urls = re.findall(r'url\("?([^")]+)', css)

    assert urls
    assert [url for url in urls if "//" in url] == []


def test_every_font_file_is_used_by_the_page_or_the_stylesheet():
    page = (SITE_DIR / "index.html").read_text(encoding="utf-8")
    css = (SITE_DIR / "styles.css").read_text(encoding="utf-8")
    fonts = sorted(path.relative_to(SITE_DIR).as_posix() for path in SITE_DIR.glob("fonts/*.woff2"))

    assert fonts
    assert [font for font in fonts if font not in page + css] == []


def test_og_preview_image_matches_page_metadata_and_is_served(site_client):
    from PIL import Image

    page = (SITE_DIR / "index.html").read_text(encoding="utf-8")
    og_url = re.search(r'<meta property="og:image" content="([^"]+)"', page).group(1)
    width = int(re.search(r'<meta property="og:image:width" content="(\d+)"', page).group(1))
    height = int(re.search(r'<meta property="og:image:height" content="(\d+)"', page).group(1))
    filename = og_url.rsplit("/", 1)[-1]
    image_path = SITE_DIR / filename

    assert image_path.is_file()
    with Image.open(image_path) as image:
        assert image.size == (width, height)
    resp = site_client.get(f"/{filename}")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("image/png")


SITE_MODULES = sorted(path.relative_to(SITE_DIR).as_posix() for path in SITE_DIR.glob("js/*.js"))


def read_site_modules():
    return "\n".join((SITE_DIR / module).read_text(encoding="utf-8") for module in SITE_MODULES)


@pytest.fixture(scope="module")
def published_game():
    return json.loads((SITE_DIR / "game_data.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def published_rounds(published_game):
    return published_game["rounds"]


def photographed(*tier):
    """Article ids in the photo manifest of docs/images, or of its ``tier`` subfolder."""
    return set(json.loads(SITE_DIR.joinpath("images", *tier, MANIFEST_FILE).read_text("utf-8")))


def test_warm_up_pieces_are_photographed_and_never_a_choice_in_a_real_round(published_game):
    warm_up = set(re.findall(r'\{ id: "(\d{10})"', read_site_modules()))
    extra = {article["article_id"] for article in published_game["extra_articles"]}
    choices = {card["article_id"] for r in published_game["rounds"] for card in r["candidates"]}

    assert warm_up == set(DEMO_ARTICLE_IDS)
    assert len(warm_up) == 6
    assert warm_up <= extra
    assert warm_up <= photographed()
    assert warm_up <= photographed(HD_SUBDIR)
    assert warm_up.isdisjoint(choices)


def test_every_model_example_piece_is_exported_with_the_rounds(published_game):
    examples = set(re.findall(r'example: "(\d{10})"', read_site_modules()))
    extra = {article["article_id"] for article in published_game["extra_articles"]}

    assert examples == set(SOURCE_EXAMPLE_IDS)
    assert len(examples) == 4
    assert examples <= extra
    assert {frozenset(article) for article in published_game["extra_articles"]} == {
        frozenset(ARTICLE_KEYS)
    }


# Product types and departments a first-time player should not meet on the opening shopper.
INTIMATE = re.compile(r"underwear|lingerie|\bbra\b|bikini|swim|nightwear|pyjama", re.IGNORECASE)


def test_new_players_open_on_a_shopper_whose_history_gives_the_answer_away(published_rounds):
    script = read_site_modules()
    opening_id = int(re.search(r"OPENING_ROUND_ID = (\d+);", script).group(1))

    opener = next(r for r in published_rounds if r["round_id"] == opening_id)
    bought = purchased(opener)
    same_type = [
        item
        for item in opener["history"]
        if item["product_type_name"] == bought["product_type_name"]
    ]
    same_style = [
        item for item in opener["history"] if item["article_id"][:7] == bought["article_id"][:7]
    ]
    intimate = [
        article["article_id"]
        for article in [*opener["history"], *opener["candidates"]]
        if INTIMATE.search(f"{article['product_type_name']} {article['department_name']}")
    ]

    assert opening_id == 40
    assert opener["shopper"]["label"] == "Shopper #140"
    assert bought["xgb_rank_in_round"] == 1
    assert bought["signals"]["ci_buy_cnt"] == 0
    assert bought["signals"]["ci_same_product_code_cnt"] > 0
    assert len(same_type) >= 2
    assert same_style
    assert intimate == []


def test_every_published_history_has_room_for_the_shoppers_whole_past(published_rounds):
    assert MAX_HISTORY_ITEMS == HISTORY_SHOWN == 6
    assert {len(r["history"]) for r in published_rounds} <= {4, 5, 6}


def test_no_published_card_claims_a_past_order_the_history_does_not_show(published_rounds):
    assert claims_of_unseen_orders(published_rounds) == []


def test_no_published_round_shows_two_look_alike_cards(published_rounds):
    assert [look_alikes(r["candidates"]) for r in published_rounds] == [[]] * len(published_rounds)


def test_every_published_card_lists_its_strongest_nonzero_shap_contributions(published_rounds):
    cards = [card for r in published_rounds for card in r["candidates"]]
    shap = [card["shap"] for card in cards]

    assert len({card["shap_base"] for card in cards}) == 1
    assert {len(entries) for entries in shap} <= {1, 2, 3, 4}
    assert {entry["feature"] for entries in shap for entry in entries} <= set(RANKER_FEATURE_NAMES)
    assert [entry["value"] for entries in shap for entry in entries if entry["value"] == 0] == []
    assert shap == [sorted_by_magnitude(entries) for entries in shap]


def test_every_published_article_has_a_standard_and_an_hd_photo(published_game):
    exported = {article["article_id"] for article in published_game["extra_articles"]} | {
        item["article_id"]
        for r in published_game["rounds"]
        for item in [*r["history"], *r["candidates"]]
    }

    assert exported - photographed() == set()
    assert exported - photographed(HD_SUBDIR) == set()


@pytest.mark.parametrize("tier", [(), (HD_SUBDIR,)], ids=["standard", "hd"])
def test_photo_files_on_disk_are_exactly_the_ones_in_the_manifest(tier):
    photos = {path.stem for path in SITE_DIR.joinpath("images", *tier).glob("*.webp")}

    assert photos == photographed(*tier)


NODE = shutil.which("node")


# Read from stdin with the type spelled out, because `node --check` on a .js file guesses the
# type and lets syntax errors in an ES module through.
@pytest.mark.skipif(NODE is None, reason="node is not installed")
@pytest.mark.parametrize(
    ("script", "input_type"),
    [("garments.js", "commonjs"), *[(module, "module") for module in SITE_MODULES]],
)
def test_site_scripts_parse(script, input_type):
    source = (SITE_DIR / script).read_text(encoding="utf-8")

    subprocess.run(
        [NODE, f"--input-type={input_type}", "--check"], input=source, text=True, check=True
    )


LINK_MODULES = """
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const modules = new Map();
const load = (file) => {
  if (!modules.has(file)) {
    const source = fs.readFileSync(file, "utf8");
    modules.set(file, new vm.SourceTextModule(source, { identifier: file }));
  }
  return modules.get(file);
};
const resolve = (specifier, referrer) =>
  load(path.resolve(path.dirname(referrer.identifier), specifier));
load(process.argv[1]).link(resolve).then(() => console.log(JSON.stringify([...modules.keys()])));
"""


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_page_module_reaches_every_module_and_each_import_is_exported():
    page = (SITE_DIR / "index.html").read_text(encoding="utf-8")
    entry = re.search(r'<script type="module" src="([^"]+)"></script>', page).group(1)

    result = subprocess.run(
        [NODE, "--experimental-vm-modules", "-e", LINK_MODULES, str(SITE_DIR / entry)],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )

    assert sorted(json.loads(result.stdout)) == [str(SITE_DIR / module) for module in SITE_MODULES]


def test_every_element_the_script_looks_up_by_id_exists():
    page = (SITE_DIR / "index.html").read_text(encoding="utf-8")
    script = read_site_modules()

    looked_up = set(re.findall(r'byId\("([\w-]+)"\)', script))
    declared = set(re.findall(r'\bid="([\w-]+)"', page + script))

    assert "demo-dialog" in looked_up
    assert looked_up - declared == set()


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_two_drawings_never_share_an_svg_id():
    program = """
    require(process.argv[1]);
    const article = {
      product_type_name: "Trousers", colour_group_name: "Black", graphical_appearance_name: "Check"
    };
    const ids = [1, 2].map((uid) =>
      [...globalThis.NWBGarments.render(article, uid).matchAll(/ id="([^"]+)"/g)].map((m) => m[1])
    );
    console.log(JSON.stringify(ids));
    """
    result = subprocess.run(
        [NODE, "-e", program, str(SITE_DIR / "garments.js")],
        check=True,
        capture_output=True,
        text=True,
    )

    first, second = json.loads(result.stdout)

    assert first and second
    assert set(first).isdisjoint(second)


# Imported from a data URL, which Node always reads as an ES module, so this works whatever
# version of Node guesses about a bare .js file. Only for modules that import nothing.
def evaluate_site_module(module, expression):
    program = f"""
    const fs = await import("node:fs");
    const source = fs.readFileSync(process.argv[1], "utf8");
    const m = await import("data:text/javascript," + encodeURIComponent(source));
    console.log(JSON.stringify({expression}));
    """
    result = subprocess.run(
        [NODE, "--input-type=module", "-e", program, str(SITE_DIR / module)],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_daily_deal_hash_matches_the_published_fnv1a_vectors():
    hashes = evaluate_site_module("js/daily.js", '["", "a", "foobar"].map(m.fnv1a)')

    assert hashes == [0x811C9DC5, 0xE40C292C, 0xBF9CF968]


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_daily_deal_is_fixed_by_the_date_alone():
    ids = "Array.from({ length: 50 }, (_, i) => i + 1)"

    deal, again, from_reversed, next_day = evaluate_site_module(
        "js/daily.js",
        f"""[
          m.dailyIds({ids}, "2026-12-20", 8),
          m.dailyIds({ids}, "2026-12-20", 8),
          m.dailyIds({ids}.reverse(), "2026-12-20", 8),
          m.dailyIds({ids}, "2026-12-21", 8),
        ]""",
    )

    assert len(deal) == len(set(deal)) == 8
    assert set(deal) <= set(range(1, 51))
    assert deal == again == from_reversed
    assert next_day != deal


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_daily_date_is_the_local_calendar_day_padded():
    dates = evaluate_site_module(
        "js/daily.js",
        "[m.localDate(new Date(2026, 0, 5, 0, 1)), m.localDate(new Date(2026, 11, 20, 23, 59))]",
    )

    assert dates == ["2026-01-05", "2026-12-20"]


SHARE_URL = "https://kaavinb.github.io/two-stage-recommender/"
SHARE_RESULTS = """
[[1, 1, 0], [1, 0, 0], [0, 1, 0], [1, 1, 1], [1, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]].map(
  ([you, recommender, popular]) => ({ you: !!you, recommender: !!recommender, popular: !!popular })
)
"""


@pytest.mark.skipif(NODE is None, reason="node is not installed")
@pytest.mark.parametrize(
    ("date", "title", "link"),
    [
        ("2026-12-20", "Next Week's Bag (Daily 2026-12-20)", f"{SHARE_URL}#daily"),
        (None, "Next Week's Bag", SHARE_URL),
    ],
)
def test_copied_result_shows_each_pick_as_a_square_and_links_the_game(date, title, link):
    options = json.dumps({"date": date, "url": SHARE_URL})

    text = evaluate_site_module("js/share.js", f"m.resultText({SHARE_RESULTS}, {options})")

    assert text == "\n".join(
        [
            title,
            "You  ■■□■■□■■  6/8",
            "AI   ■□■■□■■□  5/8",
            "Best sellers   1/8",
            link,
        ]
    )


@pytest.mark.skipif(NODE is None, reason="node is not installed")
@pytest.mark.parametrize(
    ("date", "link"), [("2026-12-20", f"{SHARE_URL}#daily"), (None, SHARE_URL)]
)
def test_copied_result_link_replaces_any_hash_already_on_the_page_url(date, link):
    options = json.dumps({"date": date, "url": f"{SHARE_URL}#play"})

    text = evaluate_site_module("js/share.js", f"m.resultText({SHARE_RESULTS}, {options})")

    assert text.splitlines()[-1] == link


# Sentence case words, so no feature name such as "ci_buy_cnt" ever reaches the page.
PLAIN_LABEL = re.compile(r"[A-Z0-9][a-z0-9 -]*")


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_every_ranker_feature_has_its_own_plain_english_label():
    labels = evaluate_site_module("js/shap.js", "m.FEATURE_LABELS")
    not_plain = [label for label in labels.values() if not PLAIN_LABEL.fullmatch(label)]

    assert set(labels) == set(RANKER_FEATURE_NAMES)
    assert not_plain == []
    assert len(set(labels.values())) == len(labels)


def test_export_game_images_resizes_to_webp_and_writes_manifest(tmp_path):
    from PIL import Image

    game_json = tmp_path / "game_data.json"
    game_json.write_text(
        json.dumps(
            {
                "rounds": [
                    {
                        "history": [{"article_id": "0160442007"}],
                        "candidates": [
                            {"article_id": "0160442007"},
                            {"article_id": "0999999999"},
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    raw_dir = tmp_path / "raw_images"
    (raw_dir / "016").mkdir(parents=True)
    Image.new("RGB", (600, 900), color=(240, 239, 237)).save(
        raw_dir / "016" / "0160442007.jpg", format="JPEG"
    )
    out_dir = tmp_path / "out_images"

    assert collect_article_ids(game_json) == ["0160442007", "0999999999"]
    summary = export_game_images(game_json, out_dir, images_dir=raw_dir, max_height=300)

    assert summary == {"total": 2, "converted": 1, "skipped": 0, "missing": 1}
    webp_path = out_dir / "0160442007.webp"
    assert webp_path.is_file()
    with Image.open(webp_path) as converted:
        assert converted.size == (200, 300)
    assert json.loads((out_dir / MANIFEST_FILE).read_text(encoding="utf-8")) == ["0160442007"]

    rerun = export_game_images(game_json, out_dir, images_dir=raw_dir, max_height=300)
    assert rerun == {"total": 2, "converted": 0, "skipped": 1, "missing": 1}

    hd_run = export_game_images(
        game_json, out_dir, images_dir=raw_dir, max_height=300, hd_max_height=600
    )
    assert hd_run == {"total": 2, "converted": 1, "skipped": 0, "missing": 1}
    hd_path = out_dir / HD_SUBDIR / "0160442007.webp"
    assert hd_path.is_file()
    with Image.open(hd_path) as hd_img:
        assert hd_img.size == (400, 600)
    assert json.loads((out_dir / HD_SUBDIR / MANIFEST_FILE).read_text(encoding="utf-8")) == [
        "0160442007"
    ]


def test_photos_are_collected_for_the_extra_articles_as_well_as_the_rounds(tmp_path):
    game_json = tmp_path / "game_data.json"
    game_json.write_text(
        json.dumps(
            {
                "extra_articles": [{"article_id": "0615307003"}],
                "rounds": [
                    {
                        "history": [{"article_id": "0160442007"}],
                        "candidates": [{"article_id": "0999999999"}],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    assert collect_article_ids(game_json) == ["0160442007", "0615307003", "0999999999"]


def test_product_photo_manifest_and_webp_are_served_when_present(site_client):
    manifest = SITE_DIR / "images" / MANIFEST_FILE
    if not manifest.is_file():
        pytest.skip("docs/images/manifest.json not generated in this checkout")
    article_ids = json.loads(manifest.read_text(encoding="utf-8"))
    assert article_ids

    manifest_resp = site_client.get(f"/images/{MANIFEST_FILE}")
    assert manifest_resp.status_code == 200
    assert manifest_resp.headers["content-type"].startswith("application/json")

    photo_resp = site_client.get(f"/images/{article_ids[0]}.webp")
    assert photo_resp.status_code == 200
    assert photo_resp.headers["content-type"].startswith("image/webp")
    assert len(photo_resp.content) > 500

    hd_manifest = SITE_DIR / "images" / HD_SUBDIR / MANIFEST_FILE
    if hd_manifest.is_file():
        hd_ids = json.loads(hd_manifest.read_text(encoding="utf-8"))
        assert hd_ids
        hd_resp = site_client.get(f"/images/{HD_SUBDIR}/{hd_ids[0]}.webp")
        assert hd_resp.status_code == 200
        assert hd_resp.headers["content-type"].startswith("image/webp")
        assert len(hd_resp.content) > len(photo_resp.content)
