"""Regenerate the checked-in fixture CSVs: ``.venv/bin/python tests/fixtures/generate_fixtures.py``.

The output is a tiny, deterministic slice shaped like the H&M Kaggle files:

* article ids are 10-digit strings with leading zeros (``0108775015``, ``0012345678``, ...);
  one ``prod_name`` holds a comma and doubled quotes, one ``colour_group_name`` is blank;
* customers cover every age bucket plus blank ages, and every membership/news value plus blanks;
* transactions span 2019-08-12..2020-09-22 with same-day multi-item baskets, duplicate rows,
  repeat purchases, customers who never buy, and cold-start customers whose first purchase
  falls in the val week (2020-09-09..15) or the test week (2020-09-16..22).
"""

from __future__ import annotations

import csv
import hashlib
import random
from datetime import date, timedelta
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
SEED = 20200922

ARTICLE_HEADER = [
    "article_id",
    "product_code",
    "prod_name",
    "product_type_no",
    "product_type_name",
    "product_group_name",
    "graphical_appearance_no",
    "graphical_appearance_name",
    "colour_group_code",
    "colour_group_name",
    "perceived_colour_value_id",
    "perceived_colour_value_name",
    "perceived_colour_master_id",
    "perceived_colour_master_name",
    "department_no",
    "department_name",
    "index_code",
    "index_name",
    "index_group_no",
    "index_group_name",
    "section_no",
    "section_name",
    "garment_group_no",
    "garment_group_name",
    "detail_desc",
]
CUSTOMER_HEADER = [
    "customer_id",
    "FN",
    "Active",
    "club_member_status",
    "fashion_news_frequency",
    "age",
    "postal_code",
]
TRANSACTION_HEADER = ["t_dat", "customer_id", "article_id", "price", "sales_channel_id"]

PRODUCT_TYPES = [
    (272, "Trousers", "Garment Lower body"),
    (265, "Dress", "Garment Full body"),
    (252, "Sweater", "Garment Upper body"),
    (255, "T-shirt", "Garment Upper body"),
    (254, "Top", "Garment Upper body"),
    (274, "Shorts", "Garment Lower body"),
    (275, "Skirt", "Garment Lower body"),
    (302, "Socks", "Socks & Tights"),
    (286, "Underwear bottom", "Underwear"),
    (253, "Vest top", "Garment Upper body"),
]
APPEARANCES = [(1010016, "Solid"), (1010017, "Stripe"), (1010001, "All over pattern")]
COLOURS = [
    (9, "Black", 4, "Dark", 5, "Black"),
    (10, "White", 3, "Light", 9, "White"),
    (73, "Dark Blue", 4, "Dark", 2, "Blue"),
    (51, "Light Pink", 3, "Light", 4, "Pink"),
    (7, "Grey", 1, "Medium Dusty", 12, "Grey"),
    (8, "Beige", 3, "Light", 11, "Beige"),
]
DEPARTMENTS = [
    (1676, "Jersey Basic"),
    (1722, "Trousers"),
    (1310, "Dresses"),
    (1626, "Knitwear"),
    (3608, "Shorts"),
    (8310, "Swimwear"),
]
INDEXES = [
    ("A", "Ladieswear", 1, "Ladieswear"),
    ("F", "Menswear", 3, "Menswear"),
    ("H", "Children Sizes 92-140", 4, "Baby/Children"),
    ("D", "Divided", 2, "Divided"),
    ("S", "Sport", 26, "Sport"),
]
SECTIONS = [(16, "Womens Everyday Basics"), (21, "Contemporary Casual"), (53, "Divided Basics")]
GARMENT_GROUPS = [
    (1002, "Jersey Basic"),
    (1005, "Jersey Fancy"),
    (1009, "Trousers"),
    (1003, "Knitwear"),
    (1017, "Under-, Nightwear"),
    (1025, "Shorts"),
]

N_ARTICLES = 80
N_CUSTOMERS = 50
REGULAR_CUSTOMERS = range(0, 40)
NEVER_BUY_CUSTOMERS = range(40, 43)
VAL_COLD_START_CUSTOMERS = range(43, 46)
TEST_COLD_START_CUSTOMERS = range(46, 50)
AGES = ["", "17", "19", "20", "22", "24", "25", "28", "29", "30", "33.0", "35", "39", "40", "45"]
AGES += ["49", "50", "55", "59", "60", "67", "78", ""]

RETRIEVAL_START = date(2019, 8, 12)
RECENT_START = date(2020, 8, 5)
VAL_START = date(2020, 9, 9)
TEST_START = date(2020, 9, 16)
LAST_DAY = date(2020, 9, 22)


def _hex_id(kind: str, index: int) -> str:
    return hashlib.sha256(f"fixture-{kind}-{index}".encode()).hexdigest()


def build_articles(rng: random.Random) -> list[dict[str, str]]:
    product_codes = [108775, 12345]
    while len(product_codes) < 40:
        code = rng.randrange(110000, 960000)
        if code not in product_codes:
            product_codes.append(code)
    variants_by_code = {108775: [15, 44], 12345: [678]}
    for code in product_codes[2:]:
        variants_by_code[code] = sorted(rng.sample(range(1, 40), rng.randint(1, 3)))
    article_specs = [
        (code, variant) for code in product_codes for variant in variants_by_code[code]
    ]
    article_specs = article_specs[:N_ARTICLES]
    if len(article_specs) != N_ARTICLES:
        raise RuntimeError("not enough generated article variants")

    rows = []
    for index, (code, variant) in enumerate(article_specs):
        type_no, type_name, group_name = PRODUCT_TYPES[code % len(PRODUCT_TYPES)]
        appearance_no, appearance_name = APPEARANCES[variant % len(APPEARANCES)]
        colour = COLOURS[(code + variant) % len(COLOURS)]
        department_no, department_name = DEPARTMENTS[code % len(DEPARTMENTS)]
        index_code, index_name, index_group_no, index_group_name = INDEXES[code % len(INDEXES)]
        section_no, section_name = SECTIONS[code % len(SECTIONS)]
        garment_no, garment_name = GARMENT_GROUPS[code % len(GARMENT_GROUPS)]
        prod_name = f"{type_name} {colour[1]}"
        if index == 3:
            prod_name = 'Tee "Basic", 2-pack'
        rows.append(
            {
                "article_id": f"{code:07d}{variant:03d}",
                "product_code": str(code),
                "prod_name": prod_name,
                "product_type_no": str(type_no),
                "product_type_name": type_name,
                "product_group_name": group_name,
                "graphical_appearance_no": str(appearance_no),
                "graphical_appearance_name": appearance_name,
                "colour_group_code": str(colour[0]),
                "colour_group_name": "" if index == 5 else colour[1],
                "perceived_colour_value_id": str(colour[2]),
                "perceived_colour_value_name": colour[3],
                "perceived_colour_master_id": str(colour[4]),
                "perceived_colour_master_name": colour[5],
                "department_no": str(department_no),
                "department_name": department_name,
                "index_code": index_code,
                "index_name": index_name,
                "index_group_no": str(index_group_no),
                "index_group_name": index_group_name,
                "section_no": str(section_no),
                "section_name": section_name,
                "garment_group_no": str(garment_no),
                "garment_group_name": garment_name,
                "detail_desc": f"{type_name} in soft jersey, {appearance_name.lower()} finish.",
            }
        )
    return sorted(rows, key=lambda row: row["article_id"])


def build_customers() -> list[dict[str, str]]:
    statuses = ["ACTIVE", "ACTIVE", "PRE-CREATE", "LEFT CLUB", ""]
    news = ["NONE", "Regularly", "Monthly", "", "NONE", "None"]
    return [
        {
            "customer_id": _hex_id("customer", index),
            "FN": "1.0" if index % 3 == 0 else "",
            "Active": "1.0" if index % 4 == 0 else "",
            "club_member_status": statuses[index % len(statuses)],
            "fashion_news_frequency": news[index % len(news)],
            "age": AGES[index % len(AGES)],
            "postal_code": _hex_id("postal", index % 17),
        }
        for index in range(N_CUSTOMERS)
    ]


def _random_day(rng: random.Random, start: date, end: date) -> date:
    return start + timedelta(days=rng.randrange((end - start).days + 1))


def build_transactions(
    rng: random.Random, articles: list[dict[str, str]], customers: list[dict[str, str]]
) -> list[dict[str, str]]:
    article_ids = [row["article_id"] for row in articles]
    weights = [1.0 / (rank + 1) ** 0.8 for rank in range(len(article_ids))]
    rng.shuffle(weights)
    prices = {article_id: rng.uniform(0.005, 0.08) for article_id in article_ids}
    bought: dict[int, list[str]] = {}
    rows: list[dict[str, str]] = []

    def shop(customer: int, day: date) -> None:
        basket_size = rng.choice([1, 1, 2, 2, 3, 4])
        channel = "2" if rng.random() < 0.7 else "1"
        history = bought.setdefault(customer, [])
        earlier_purchases = list(history)
        for _ in range(basket_size):
            if earlier_purchases and rng.random() < 0.3:
                article_id = rng.choice(earlier_purchases)
            else:
                article_id = rng.choices(article_ids, weights=weights)[0]
            copies = 2 if rng.random() < 0.05 else 1
            for _ in range(copies):
                rows.append(
                    {
                        "t_dat": day.isoformat(),
                        "customer_id": customers[customer]["customer_id"],
                        "article_id": article_id,
                        "price": f"{prices[article_id]:.6f}",
                        "sales_channel_id": channel,
                    }
                )
            history.append(article_id)

    for customer in REGULAR_CUSTOMERS:
        for day in sorted(
            _random_day(rng, RETRIEVAL_START, RECENT_START - timedelta(days=1))
            for _ in range(rng.randint(2, 3))
        ):
            shop(customer, day)
    week_start = RECENT_START
    while week_start <= LAST_DAY:
        week_end = min(week_start + timedelta(days=6), LAST_DAY)
        for customer in sorted(rng.sample(list(REGULAR_CUSTOMERS), 13)):
            shop(customer, _random_day(rng, week_start, week_end))
        week_start += timedelta(days=7)
    for customer in VAL_COLD_START_CUSTOMERS:
        shop(customer, _random_day(rng, VAL_START, TEST_START - timedelta(days=1)))
    shop(VAL_COLD_START_CUSTOMERS[0], _random_day(rng, TEST_START, LAST_DAY))
    for customer in TEST_COLD_START_CUSTOMERS:
        shop(customer, _random_day(rng, TEST_START, LAST_DAY))
    return sorted(rows, key=lambda row: (row["t_dat"], row["customer_id"], row["article_id"]))


def write_csv(path: Path, header: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    rng = random.Random(SEED)
    articles = build_articles(rng)
    customers = build_customers()
    transactions = build_transactions(rng, articles, customers)
    write_csv(OUT_DIR / "articles.csv", ARTICLE_HEADER, articles)
    write_csv(OUT_DIR / "customers.csv", CUSTOMER_HEADER, customers)
    write_csv(OUT_DIR / "transactions_train.csv", TRANSACTION_HEADER, transactions)
    print(f"{len(articles)} articles, {len(customers)} customers, {len(transactions)} transactions")


if __name__ == "__main__":
    main()
