"""Locust load test of ``GET /recommend/{customer_id}``.

Customers come from ``LOCUST_CUSTOMER_IDS_FILE`` (one id per line; default
``artifacts/serving/test_customer_ids.txt``, then ``test_customer_ids.txt`` next to this file),
which ``python -m serving.artifacts`` writes into every bundle.

Usage: ``locust -f serving/locustfile.py --host http://localhost:8000 --headless -u 50 -r 10
-t 1m``
"""

import os
import random
from pathlib import Path

from locust import HttpUser, between, task

DEFAULT_IDS_FILES = (
    Path("artifacts/serving/test_customer_ids.txt"),
    Path(__file__).with_name("test_customer_ids.txt"),
)


def load_customer_ids() -> list[str]:
    configured = os.environ.get("LOCUST_CUSTOMER_IDS_FILE")
    candidates = (Path(configured),) if configured else DEFAULT_IDS_FILES
    for path in candidates:
        if path.exists():
            ids = path.read_text().split()
            if not ids:
                raise ValueError(f"{path} lists no customer ids")
            return ids
    raise FileNotFoundError(
        f"no customer ids file among {[str(path) for path in candidates]}; export a serving "
        "bundle with `python -m serving.artifacts` or set LOCUST_CUSTOMER_IDS_FILE"
    )


IDS = load_customer_ids()


class Shopper(HttpUser):
    wait_time = between(0.1, 0.5)

    @task
    def recommend(self) -> None:
        self.client.get(f"/recommend/{random.choice(IDS)}", name="/recommend")
