"""Encode items and users, build FAISS indexes, evaluate retrieval and export serving artifacts.

Usage: ``python -m retrieval.export --checkpoint artifacts/retrieval/best_checkpoint.pt
--data-dir data --output-dir artifacts/retrieval [--split val] [--benchmark-hnsw]``
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import torch

from common.config import HISTORY_LEN, TARGET_WEEKS, DataPaths
from common.mapping import PADDING_ITEM_IDX, faiss_rows_to_item_idxs
from evaluation.baselines import load_ground_truth, load_popular_items, load_user_histories
from evaluation.metrics import evaluate_recommendations
from retrieval.dataset import load_item_catalog, load_user_ages, pad_histories
from retrieval.model import TwoTowerModel, UserTower, load_checkpoint, save_user_tower_artifact


def _pin_faiss_threads() -> None:
    if sys.platform == "darwin":
        # OpenMP's nthreads ICV is thread-local: every thread calling FAISS on macOS must pin
        # itself to one thread so FAISS never spawns OpenMP workers inside PyTorch's libomp.
        faiss.omp_set_num_threads(1)


_pin_faiss_threads()

NDCG_K = 10
MISSING_AGE_BUCKET = 0
ITEM_VECS_FILE = "item_vecs.npy"
FLAT_INDEX_FILE = "faiss_flat.index"
USER_TOWER_FILE = "user_tower.pt"
EXPORT_METRICS_FILE = "export_metrics.json"

Device = str | torch.device
RankedPairs = dict[int, list[tuple[int, float]]]


def _check_batch_size(batch_size: int) -> None:
    if batch_size < 1:
        raise ValueError(f"batch_size must be positive, got {batch_size}")


@torch.inference_mode()
def encode_all_items(
    model: TwoTowerModel,
    item_ids: np.ndarray,
    item_cats: np.ndarray,
    batch_size: int = 4096,
    device: Device = "cpu",
) -> np.ndarray:
    """``[n_items, dim]`` float32 item vectors; row ``r`` is ``item_idx = r + 1`` (FAISS row r).

    Moves ``model`` to ``device`` and puts it in eval mode.
    """
    _check_batch_size(batch_size)
    item_ids = np.asarray(item_ids, dtype=np.int64)
    item_cats = np.asarray(item_cats, dtype=np.int64)
    if len(item_ids) == 0 or not np.array_equal(item_ids, np.arange(1, len(item_ids) + 1)):
        raise ValueError("item_ids must be exactly 1..n_items so that FAISS row r is item r + 1")
    if item_cats.ndim != 2 or item_cats.shape[0] != len(item_ids):
        raise ValueError(f"item_cats must have shape [{len(item_ids)}, n_cats]")
    model.to(device).eval()
    item_vecs = np.empty((len(item_ids), model.config["dim"]), dtype=np.float32)
    for start in range(0, len(item_ids), batch_size):
        stop = start + batch_size
        ids = torch.tensor(item_ids[start:stop], device=device)
        cats = torch.tensor(item_cats[start:stop], device=device)
        item_vecs[start:stop] = model.encode_items(ids, cats).cpu().numpy()
    return item_vecs


@torch.inference_mode()
def encode_users_batched(
    user_tower: UserTower,
    hist_matrix: np.ndarray,
    age_array: np.ndarray,
    batch_size: int = 4096,
    device: Device = "cpu",
) -> np.ndarray:
    """``[n_users, dim]`` float32 user vectors from padded histories and age buckets.

    Moves ``user_tower`` to ``device`` and puts it in eval mode.
    """
    _check_batch_size(batch_size)
    hist_matrix = np.asarray(hist_matrix, dtype=np.int64)
    age_array = np.asarray(age_array, dtype=np.int64)
    if hist_matrix.ndim != 2 or age_array.shape != (hist_matrix.shape[0],):
        raise ValueError("expected hist_matrix of shape [N, hist_len] and age_array of shape [N]")
    user_tower.to(device).eval()
    user_vecs = np.empty((len(hist_matrix), user_tower.item_emb.embedding_dim), dtype=np.float32)
    for start in range(0, len(hist_matrix), batch_size):
        stop = start + batch_size
        hist = torch.tensor(hist_matrix[start:stop], device=device)
        age = torch.tensor(age_array[start:stop], device=device)
        user_vecs[start:stop] = user_tower(hist, age).cpu().numpy()
    return user_vecs


def _check_vectors(vecs: np.ndarray, name: str) -> np.ndarray:
    if not isinstance(vecs, np.ndarray) or vecs.dtype != np.float32:
        raise TypeError(f"{name} must be a float32 numpy array")
    if vecs.ndim != 2 or vecs.shape[0] == 0:
        raise ValueError(f"{name} must be a non-empty [n, dim] matrix, got shape {vecs.shape}")
    return np.ascontiguousarray(vecs)


def build_flat_index(item_vecs: np.ndarray) -> faiss.IndexFlatIP:
    """Exact inner-product index; FAISS row ``r`` is ``item_idx = r + 1``."""
    _pin_faiss_threads()
    vecs = _check_vectors(item_vecs, "item_vecs")
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    return index


def build_hnsw_index(
    item_vecs: np.ndarray, m: int = 32, ef_construction: int = 100, ef_search: int = 64
) -> faiss.IndexHNSWFlat:
    """Approximate inner-product HNSW graph index over the same rows as ``build_flat_index``."""
    _pin_faiss_threads()
    vecs = _check_vectors(item_vecs, "item_vecs")
    index = faiss.IndexHNSWFlat(vecs.shape[1], m, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = ef_construction
    index.add(vecs)
    index.hnsw.efSearch = ef_search
    return index


def load_faiss_index(path: Path) -> faiss.Index:
    """Read an index written by ``export_artifacts`` (e.g. ``faiss_flat.index``)."""
    return faiss.read_index(str(path))


def search_index(
    index: faiss.Index, user_vecs: np.ndarray, k: int = 100
) -> tuple[np.ndarray, np.ndarray]:
    """Top-``k`` ``(scores [N, k] float32, item_idxs [N, k] int64)``, best first.

    Slots FAISS cannot fill (``k`` above the index size) hold ``PADDING_ITEM_IDX``.
    """
    if k < 1:
        raise ValueError(f"k must be positive, got {k}")
    _pin_faiss_threads()
    scores, rows = index.search(np.ascontiguousarray(user_vecs, dtype=np.float32), k)
    return scores.astype(np.float32, copy=False), faiss_rows_to_item_idxs(rows)


@dataclass(frozen=True)
class EvalSplit:
    """One target week's ground truth plus what retrieval needs to score it.

    ``user_histories`` holds the newest-first ``hist`` of ground-truth customers that have one.
    """

    ground_truth: dict[int, set[int]]
    user_histories: dict[int, list[int]]
    popular_items: list[int]


def load_eval_split(data_dir: Path, split: str) -> EvalSplit:
    if split not in TARGET_WEEKS:
        raise ValueError(f"split must be one of {list(TARGET_WEEKS)}, got {split!r}")
    snapshot = DataPaths(data_dir).snapshot(split)
    ground_truth = load_ground_truth(snapshot)
    histories = load_user_histories(snapshot, column="hist")
    return EvalSplit(
        ground_truth=ground_truth,
        user_histories={
            customer: hist for customer, hist in histories.items() if customer in ground_truth
        },
        popular_items=load_popular_items(snapshot),
    )


def encode_customers(
    user_tower: UserTower,
    user_histories: Mapping[int, Sequence[int]],
    user_ages: Mapping[int, int],
    customer_idxs: Iterable[int],
    hist_len: int = HISTORY_LEN,
    batch_size: int = 4096,
    device: Device = "cpu",
) -> tuple[list[int], np.ndarray]:
    """Vectors for the customers in ``customer_idxs`` that have a non-empty history.

    Returns those customers (deduplicated, in first-seen order) and their ``[n, dim]`` vectors.
    Customers missing from ``user_ages`` get the missing age bucket.
    """
    warm = [
        customer
        for customer in dict.fromkeys(customer_idxs)
        if len(user_histories.get(customer, ())) > 0
    ]
    hist = pad_histories([user_histories[customer] for customer in warm], hist_len)
    ages = np.fromiter(
        (user_ages.get(customer, MISSING_AGE_BUCKET) for customer in warm), np.int64, len(warm)
    )
    return warm, encode_users_batched(user_tower, hist, ages, batch_size, device)


def _ranked_pairs(
    customer_idxs: Sequence[int], scores: np.ndarray, item_idxs: np.ndarray
) -> RankedPairs:
    return {
        customer: [
            (item, score)
            for item, score in zip(item_row, score_row, strict=True)
            if item != PADDING_ITEM_IDX
        ]
        for customer, item_row, score_row in zip(
            customer_idxs, item_idxs.tolist(), scores.tolist(), strict=True
        )
    }


def retrieve_two_tower_scores(
    user_tower: UserTower,
    index: faiss.Index,
    user_histories: Mapping[int, Sequence[int]],
    user_ages: Mapping[int, int],
    customer_idxs: Iterable[int],
    k: int = 100,
    hist_len: int = HISTORY_LEN,
    batch_size: int = 4096,
    device: Device = "cpu",
) -> RankedPairs:
    """Top-``k`` ``(item_idx, score)`` pairs, best first, for customers with a history.

    Customers without a history are left out, so callers can tell two-tower candidates from any
    fallback they add (a cold-start customer must never get ``src_two_tower = 1``).
    """
    warm, user_vecs = encode_customers(
        user_tower, user_histories, user_ages, customer_idxs, hist_len, batch_size, device
    )
    if not warm:
        return {}
    scores, item_idxs = search_index(index, user_vecs, k)
    return _ranked_pairs(warm, scores, item_idxs)


def _with_popular_fallback(
    customer_idxs: Iterable[int], two_tower: RankedPairs, popular_items: Sequence[int], k: int
) -> dict[int, tuple[list[int], list[float]]]:
    popular = list(popular_items[:k])
    recommendations: dict[int, tuple[list[int], list[float]]] = {}
    for customer in dict.fromkeys(customer_idxs):
        pairs = two_tower.get(customer)
        if pairs is None:
            recommendations[customer] = (list(popular), [math.nan] * len(popular))
        else:
            recommendations[customer] = ([item for item, _ in pairs], [s for _, s in pairs])
    return recommendations


def retrieve_for_customers(
    user_tower: UserTower,
    index: faiss.Index,
    user_histories: Mapping[int, Sequence[int]],
    user_ages: Mapping[int, int],
    customer_idxs: Iterable[int],
    popular_items: Sequence[int],
    k: int = 100,
    hist_len: int = HISTORY_LEN,
    batch_size: int = 4096,
    device: Device = "cpu",
) -> dict[int, tuple[list[int], list[float]]]:
    """``(item_idxs, scores)`` for every customer, best first.

    Customers with a history get the two-tower top ``k``; cold-start customers get
    ``popular_items[:k]`` with NaN scores, which marks that no two-tower score exists.
    """
    customers = list(dict.fromkeys(customer_idxs))
    two_tower = retrieve_two_tower_scores(
        user_tower, index, user_histories, user_ages, customers, k, hist_len, batch_size, device
    )
    return _with_popular_fallback(customers, two_tower, popular_items, k)


def _evaluate_with_fallback(split: EvalSplit, two_tower: RankedPairs, k: int) -> dict[str, float]:
    recommendations = _with_popular_fallback(split.ground_truth, two_tower, split.popular_items, k)
    metrics = evaluate_recommendations(
        split.ground_truth,
        lambda customer: recommendations[customer][0],
        recall_ks=(k,),
        ndcg_ks=(NDCG_K,),
    )
    n_cold_start = sum(1 for customer in split.ground_truth if customer not in two_tower)
    return metrics | {"n_cold_start": n_cold_start}


def evaluate_retrieval_model(
    user_tower: UserTower,
    index: faiss.Index,
    split: EvalSplit,
    user_ages: Mapping[int, int],
    k: int = 100,
    hist_len: int = HISTORY_LEN,
    batch_size: int = 4096,
    device: Device = "cpu",
) -> dict[str, float]:
    """``recall@k`` and ``ndcg@10`` over every ground-truth customer of ``split``.

    Cold-start customers are scored on the popularity fallback, exactly as
    ``retrieve_for_customers`` serves them; ``n_cold_start`` counts them.
    """
    two_tower = retrieve_two_tower_scores(
        user_tower,
        index,
        split.user_histories,
        user_ages,
        split.ground_truth,
        k,
        hist_len,
        batch_size,
        device,
    )
    return _evaluate_with_fallback(split, two_tower, k)


def _timed(build: Callable[[], faiss.Index]) -> tuple[faiss.Index, float]:
    start = time.perf_counter()
    index = build()
    return index, time.perf_counter() - start


def _single_query_latencies_ms(index: faiss.Index, queries: np.ndarray, k: int) -> np.ndarray:
    _pin_faiss_threads()
    latencies = np.empty(len(queries))
    for row in range(len(queries)):
        start = time.perf_counter()
        index.search(queries[row : row + 1], k)
        latencies[row] = (time.perf_counter() - start) * 1000.0
    return latencies


def _share_of_exact_found(exact: np.ndarray, approx: np.ndarray) -> float:
    shares = []
    for exact_row, approx_row in zip(exact.tolist(), approx.tolist(), strict=True):
        expected = {item for item in exact_row if item != PADDING_ITEM_IDX}
        shares.append(len(expected & set(approx_row)) / len(expected))
    return float(np.mean(shares))


def benchmark_flat_vs_hnsw(
    item_vecs: np.ndarray,
    user_vecs: np.ndarray,
    customer_idxs: Sequence[int],
    split: EvalSplit,
    k: int = 100,
    m: int = 32,
    ef_construction: int = 100,
    ef_search: int = 64,
    n_latency_queries: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Exact ``IndexFlatIP`` vs approximate ``IndexHNSWFlat`` on the same user vectors.

    ``user_vecs`` row ``i`` belongs to ``customer_idxs[i]``; other ground-truth customers get
    the popularity fallback under both indexes. Latency is per single query, timed on the same
    random sample of users for both. ``recall_vs_exact`` is the share of the exact top ``k``
    that HNSW also returns.
    """
    user_vecs = _check_vectors(user_vecs, "user_vecs")
    if len(customer_idxs) != len(user_vecs):
        raise ValueError("customer_idxs must have one entry per row of user_vecs")
    rng = np.random.default_rng(seed)
    sample = rng.choice(len(user_vecs), size=min(n_latency_queries, len(user_vecs)), replace=False)
    queries = np.ascontiguousarray(user_vecs[sample])

    results: dict[str, Any] = {}
    top_items: dict[str, np.ndarray] = {}
    builders: dict[str, Callable[[], faiss.Index]] = {
        "flat": lambda: build_flat_index(item_vecs),
        "hnsw": lambda: build_hnsw_index(item_vecs, m, ef_construction, ef_search),
    }
    for name, build in builders.items():
        index, build_seconds = _timed(build)
        scores, item_idxs = search_index(index, user_vecs, k)
        latencies = _single_query_latencies_ms(index, queries, k)
        top_items[name] = item_idxs
        results[name] = _evaluate_with_fallback(
            split, _ranked_pairs(customer_idxs, scores, item_idxs), k
        ) | {
            "build_seconds": build_seconds,
            "mean_latency_ms": float(latencies.mean()),
            "p95_latency_ms": float(np.percentile(latencies, 95)),
        }
    results["hnsw"]["recall_vs_exact"] = _share_of_exact_found(top_items["flat"], top_items["hnsw"])
    results["params"] = {
        "k": k,
        "m": m,
        "ef_construction": ef_construction,
        "ef_search": ef_search,
        "n_latency_queries": len(queries),
    }
    return results


def export_artifacts(
    checkpoint_path: Path,
    data_dir: Path,
    output_dir: Path,
    split: str = "val",
    device: Device = "cpu",
    benchmark_hnsw: bool = False,
    k: int = 100,
    batch_size: int = 4096,
) -> dict[str, Any]:
    """Write ``item_vecs.npy``, ``faiss_flat.index``, ``user_tower.pt`` and their metrics.

    The checkpoint must record the ``hist_len`` it was trained with. Returns the report also
    written to ``export_metrics.json``.
    """
    checkpoint_path, output_dir = Path(checkpoint_path), Path(output_dir)
    model, extra = load_checkpoint(checkpoint_path)
    if "hist_len" not in extra:
        raise ValueError(f"{checkpoint_path} does not record the hist_len it was trained with")
    hist_len = int(extra["hist_len"])
    item_ids, item_cats = load_item_catalog(data_dir)
    if len(item_ids) != model.config["n_items"]:
        raise ValueError(
            f"checkpoint has {model.config['n_items']} items but the catalogue has {len(item_ids)}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    item_vecs = encode_all_items(model, item_ids, item_cats, batch_size, device)
    index = build_flat_index(item_vecs)
    np.save(output_dir / ITEM_VECS_FILE, item_vecs)
    faiss.write_index(index, str(output_dir / FLAT_INDEX_FILE))
    save_user_tower_artifact(output_dir / USER_TOWER_FILE, model, hist_len)

    eval_split = load_eval_split(data_dir, split)
    user_ages = load_user_ages(data_dir)
    report: dict[str, Any] = {
        "checkpoint": str(checkpoint_path),
        "split": split,
        "k": k,
        "hist_len": hist_len,
        "n_items": len(item_ids),
        "dim": model.config["dim"],
        "recency_decay": model.config["recency_decay"],
        "metrics": evaluate_retrieval_model(
            model.user_tower, index, eval_split, user_ages, k, hist_len, batch_size, device
        ),
    }
    if benchmark_hnsw:
        customers, user_vecs = encode_customers(
            model.user_tower,
            eval_split.user_histories,
            user_ages,
            eval_split.ground_truth,
            hist_len,
            batch_size,
            device,
        )
        report["hnsw_benchmark"] = benchmark_flat_vs_hnsw(
            item_vecs, user_vecs, customers, eval_split, k
        )
    (output_dir / EXPORT_METRICS_FILE).write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/retrieval"))
    parser.add_argument("--split", choices=list(TARGET_WEEKS), default="val")
    parser.add_argument("--device", default="cpu", help="torch device, e.g. cpu, mps or cuda")
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument(
        "--benchmark-hnsw", action="store_true", help="also compare against an HNSW index"
    )
    args = parser.parse_args(argv)

    report = export_artifacts(
        args.checkpoint,
        args.data_dir,
        args.output_dir,
        split=args.split,
        device=args.device,
        benchmark_hnsw=args.benchmark_hnsw,
        k=args.k,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
