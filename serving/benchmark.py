"""Profile the latency of every step of a ranked recommendation request, in process.

Requests go straight to ``ArtifactStore.recommend`` (no HTTP) for customers with a purchase
history, the ones that run every step; warmup requests run first and are not recorded.

Usage: ``python -m serving.benchmark --bundle-dir artifacts/serving
[--customer-ids-file artifacts/serving/test_customer_ids.txt] [--n-requests 500] [--k 10]
[--n-warmup 20] [--seed 42] [--output artifacts/results/step_latency.json]``
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from serving.artifacts import REQUEST_STEPS, TOTAL_TIMING, ArtifactStore

DEFAULT_OUTPUT = Path("artifacts/results/step_latency.json")


def ranked_customer_ids(store: ArtifactStore, customer_ids: Sequence[str] | None) -> list[str]:
    """The customers of ``customer_ids`` (default: every known customer) that have a history."""
    if customer_ids is None:
        return store.features.customer_ids_of(store.features.known_customers(with_history=True))
    return [
        customer_id
        for customer_id in dict.fromkeys(customer_ids)
        if store.lookup_customer(customer_id) is not None
    ]


def run_benchmark(
    store: ArtifactStore,
    customer_ids: Sequence[str] | None = None,
    n_requests: int = 500,
    k: int = 10,
    n_warmup: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    """Mean, p50 and p95 latency in ms of every request step and of the whole request over
    ``n_requests`` ranked requests for customers drawn (with replacement) from
    ``customer_ids``."""
    if n_requests < 1 or n_warmup < 0:
        raise ValueError("n_requests must be positive and n_warmup non-negative")
    candidates = ranked_customer_ids(store, customer_ids)
    if not candidates:
        raise ValueError("no customer with a purchase history to benchmark")
    rng = np.random.default_rng(seed)
    for customer_id in rng.choice(candidates, n_warmup):
        store.recommend(str(customer_id), k)

    names = (*REQUEST_STEPS, TOTAL_TIMING)
    timings = {name: np.empty(n_requests) for name in names}
    for request, customer_id in enumerate(rng.choice(candidates, n_requests)):
        result = store.recommend(str(customer_id), k)
        for name in names:
            timings[name][request] = result.timings_ms[name]
    return {
        "n_requests": n_requests,
        "n_warmup": n_warmup,
        "n_customers": len(candidates),
        "k": k,
        "seed": seed,
        "steps": {
            name: {
                "mean_ms": float(values.mean()),
                "p50_ms": float(np.percentile(values, 50)),
                "p95_ms": float(np.percentile(values, 95)),
            }
            for name, values in timings.items()
        },
    }


def format_table(report: dict[str, Any]) -> str:
    """The report's step latencies as a Markdown table."""
    lines = ["| step | mean (ms) | p50 (ms) | p95 (ms) |", "| --- | ---: | ---: | ---: |"]
    for name, stats in report["steps"].items():
        lines.append(
            f"| {name} | {stats['mean_ms']:.3f} | {stats['p50_ms']:.3f} | {stats['p95_ms']:.3f} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bundle-dir", type=Path, default=Path("artifacts/serving"))
    parser.add_argument(
        "--customer-ids-file",
        type=Path,
        default=None,
        help="one customer_id per line (default: every customer with a history in the bundle)",
    )
    parser.add_argument("--n-requests", type=int, default=500)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--n-warmup", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    customer_ids = (
        None if args.customer_ids_file is None else args.customer_ids_file.read_text().split()
    )
    store = ArtifactStore.load(args.bundle_dir)
    report = run_benchmark(
        store, customer_ids, args.n_requests, args.k, args.n_warmup, args.seed
    ) | {"bundle_dir": str(args.bundle_dir)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(format_table(report))
    print(f"\n{report['n_requests']} requests; report written to {args.output}")


if __name__ == "__main__":
    main()
