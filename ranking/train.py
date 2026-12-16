"""Train the XGBoost ranker on blended candidates, measure the two-tower features' lift with an
ablation, track both in MLflow and evaluate the frozen model once on the test week.

The ranker learns from the four ``ranker_w*`` weeks and early-stops on ``val``; ``val`` metrics
and the test evaluation score every ground-truth customer, cold-start ones included.

Usage:
``python -m ranking.train --data-dir data --feature-dir data/ranker_features
--output-dir artifacts/ranking [--no-ablation] [--tracking-uri sqlite:///mlflow.db | --no-mlflow]
[--register-model xgboost-ranker]``

``python -m ranking.train --eval-test --data-dir data --feature-dir data/ranker_features
--output-dir artifacts/ranking [--tracking-uri sqlite:///mlflow.db | --no-mlflow]``
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from mlflow.models import infer_signature

from common.config import RANKER_WEEKS, DataPaths
from common.features import ABLATION_EXCLUDE_FEATURES, RANKER_FEATURE_NAMES
from common.tracking import git_commit, mlflow_run
from evaluation.baselines import load_ground_truth, load_popular_items, top_up
from evaluation.metrics import evaluate_recommendations
from ranking.features import RankerSplit, load_ranker_split

TRAIN_SPLITS: tuple[str, ...] = tuple(RANKER_WEEKS)
VAL_SPLIT = "val"
TEST_SPLIT = "test"
RECALL_K = 100
NDCG_K = 10
MAX_K = max(RECALL_K, NDCG_K)
RECALL_METRIC = f"recall@{RECALL_K}"
NDCG_METRIC = f"ndcg@{NDCG_K}"

RANKER_FILE = "ranker.json"
ABLATION_RANKER_FILE = "ranker_ablation.json"
METADATA_FILE = "ranker_metadata.json"
FEATURE_IMPORTANCES_FILE = "feature_importances.json"
TEST_RESULTS_FILE = "test_results.json"
IMPORTANCE_TYPE = "total_gain"

DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"
DEFAULT_EXPERIMENT = "ranking"
MLFLOW_ARTIFACT_DIR = "ranking"
REGISTERED_MODEL_ARTIFACT = "xgboost_ranker"
N_INPUT_EXAMPLE_ROWS = 5

ABLATION_FEATURE_NAMES: tuple[str, ...] = tuple(
    name for name in RANKER_FEATURE_NAMES if name not in ABLATION_EXCLUDE_FEATURES
)
ABLATION_FEATURE_INDICES: tuple[int, ...] = tuple(
    RANKER_FEATURE_NAMES.index(name) for name in ABLATION_FEATURE_NAMES
)


@dataclass(frozen=True)
class RankerConfig:
    n_estimators: int = 500
    learning_rate: float = 0.05
    max_depth: int = 8
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    early_stopping_rounds: int = 30
    min_child_weight: float = 1.0
    reg_lambda: float = 1.0
    tree_method: str = "hist"
    seed: int = 42
    n_jobs: int = -1

    def __post_init__(self) -> None:
        problems = [
            f"{name} must be {rule}, got {getattr(self, name)}"
            for name, ok, rule in (
                ("n_estimators", self.n_estimators >= 1, "positive"),
                ("learning_rate", self.learning_rate > 0, "positive"),
                ("max_depth", self.max_depth >= 1, "positive"),
                ("subsample", 0 < self.subsample <= 1, "in (0, 1]"),
                ("colsample_bytree", 0 < self.colsample_bytree <= 1, "in (0, 1]"),
                ("early_stopping_rounds", self.early_stopping_rounds >= 1, "positive"),
                ("min_child_weight", self.min_child_weight >= 0, "non-negative"),
                ("reg_lambda", self.reg_lambda >= 0, "non-negative"),
                ("n_jobs", self.n_jobs == -1 or self.n_jobs >= 1, "-1 (all cores) or positive"),
            )
            if not ok
        ]
        if problems:
            raise ValueError("; ".join(problems))


class Scorer(Protocol):
    def predict(self, X: np.ndarray) -> np.ndarray: ...


@contextmanager
def xgboost_threads(requested: int | None) -> Iterator[int | None]:
    """Yield the ``n_jobs`` XGBoost may use here: ``requested``, or 1 on macOS once PyTorch is
    loaded, in which case every XGBoost thread pool in the block is pinned to one thread.

    PyTorch bundles its own OpenMP runtime and XGBoost links Homebrew's; with PyTorch's loaded
    first, any XGBoost OpenMP worker thread runs into PyTorch's runtime and the process crashes
    (see ``retrieval/__init__.py``). The training CLI never loads PyTorch, so it keeps every
    thread; only mixed processes such as the test suite or serving fall back to one.
    """
    if sys.platform != "darwin" or "torch" not in sys.modules:
        yield requested
        return
    with xgb.config_context(nthread=1):
        yield 1


def model_feature_indices(ranker: xgb.XGBRanker, feature_names: Sequence[str]) -> list[int]:
    """Columns of a matrix with ``feature_names`` columns that ``ranker`` was trained on."""
    model_names = ranker.get_booster().feature_names
    if model_names is None:
        raise ValueError("the ranker does not record its feature names")
    missing = [name for name in model_names if name not in feature_names]
    if missing:
        raise ValueError(f"the ranker expects features the split lacks: {missing}")
    return [list(feature_names).index(name) for name in model_names]


def load_ranker(path: Path) -> xgb.XGBRanker:
    """A ranker saved by ``train_ranker`` (native XGBoost JSON)."""
    with xgboost_threads(None) as n_jobs:
        ranker = xgb.XGBRanker(n_jobs=n_jobs)
        ranker.load_model(Path(path))
    return ranker


def _columns(X: np.ndarray, feature_indices: Sequence[int] | None) -> np.ndarray:
    return X if feature_indices is None else X[:, list(feature_indices)]


def rank_candidates(split: RankerSplit, scores: np.ndarray) -> dict[int, list[int]]:
    """Each customer's candidates by descending score, ties broken by ascending ``item_idx``.

    ``split`` must hold one query per customer (a single week).
    """
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape != split.y.shape:
        raise ValueError(f"expected {len(split.y)} scores, got shape {scores.shape}")
    if len(scores) == 0:
        return {}
    order = np.lexsort((split.item_idx, -scores, split.qid))
    qid, items = split.qid[order], split.item_idx[order]
    starts = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1]])
    customers = split.customer_idx[order][starts].tolist()
    if len(set(customers)) != len(customers):
        raise ValueError("a customer appears in several queries; rank one week at a time")
    return {
        customer: group.tolist()
        for customer, group in zip(customers, np.split(items, starts[1:]), strict=True)
    }


def score_and_evaluate(
    ranker: Scorer,
    split: RankerSplit,
    ground_truth: Mapping[int, set[int]],
    popular_items: Sequence[int],
    feature_indices: Sequence[int] | None = None,
) -> dict[str, float]:
    """``recall@100`` and ``ndcg@10`` of the ranked candidates over every ground-truth customer.

    Every row of ``split`` is scored (on ``split.X[:, feature_indices]`` when given). Each
    customer's recommendations are their candidates in ranked order, followed by
    ``popular_items`` only to fill a list shorter than 100; a customer without candidates gets
    ``popular_items``. ``n_without_candidates`` counts the latter.
    """
    X = _columns(split.X, feature_indices)
    with xgboost_threads(None):
        scores = ranker.predict(X) if len(X) else np.empty(0)
    ranked = rank_candidates(split, scores)
    metrics = evaluate_recommendations(
        ground_truth,
        lambda customer: top_up(ranked.get(customer, ()), popular_items, MAX_K),
        recall_ks=(RECALL_K,),
        ndcg_ks=(NDCG_K,),
    )
    n_without = sum(1 for customer in ground_truth if customer not in ranked)
    return metrics | {"n_without_candidates": n_without}


def _require_queries(split: RankerSplit, description: str) -> None:
    if len(split.y) == 0:
        raise ValueError(f"{description} have no customer with a purchased candidate to learn from")


@dataclass(frozen=True)
class _FittedRanker:
    ranker: xgb.XGBRanker
    feature_names: tuple[str, ...]
    val_metrics: dict[str, float]

    @property
    def best_iteration(self) -> int:
        return int(self.ranker.best_iteration)

    @property
    def best_score(self) -> float:
        return float(self.ranker.best_score)

    def importances(self) -> dict[str, float]:
        """Total gain per feature (0 for unused ones), most important first."""
        gains = self.ranker.get_booster().get_score(importance_type=IMPORTANCE_TYPE)
        values = {name: float(gains.get(name, 0.0)) for name in self.feature_names}
        return dict(sorted(values.items(), key=lambda item: (-item[1], item[0])))


def _fit_ranker(
    config: RankerConfig,
    train: RankerSplit,
    val_fit: RankerSplit,
    val_eval: RankerSplit,
    val_truth: Mapping[int, set[int]],
    val_popular: Sequence[int],
    feature_indices: Sequence[int] | None,
) -> _FittedRanker:
    names = (
        train.feature_names
        if feature_indices is None
        else tuple(train.feature_names[index] for index in feature_indices)
    )
    with xgboost_threads(config.n_jobs) as n_jobs:
        ranker = xgb.XGBRanker(
            objective="rank:ndcg",
            eval_metric=f"ndcg@{NDCG_K}",
            tree_method=config.tree_method,
            n_estimators=config.n_estimators,
            learning_rate=config.learning_rate,
            max_depth=config.max_depth,
            subsample=config.subsample,
            colsample_bytree=config.colsample_bytree,
            min_child_weight=config.min_child_weight,
            reg_lambda=config.reg_lambda,
            early_stopping_rounds=config.early_stopping_rounds,
            random_state=config.seed,
            n_jobs=n_jobs,
        )
        ranker.fit(
            _columns(train.X, feature_indices),
            train.y,
            qid=train.qid,
            eval_set=[(_columns(val_fit.X, feature_indices), val_fit.y)],
            eval_qid=[val_fit.qid],
            verbose=False,
        )
    ranker.get_booster().feature_names = list(names)
    val_metrics = score_and_evaluate(ranker, val_eval, val_truth, val_popular, feature_indices)
    return _FittedRanker(ranker, names, val_metrics)


def _pip_requirements() -> list[str]:
    return [
        f"xgboost=={xgb.__version__}",
        f"mlflow=={mlflow.__version__}",
        f"numpy=={np.__version__}",
        f"pandas=={pd.__version__}",
        f"scikit-learn=={sklearn.__version__}",
    ]


def register_ranker_model(ranker: xgb.XGBRanker, example_X: np.ndarray, name: str) -> str:
    """Log ``ranker`` as an MLflow XGBoost model in the active run, register it as ``name`` and
    return the new version. Its pyfunc takes a DataFrame with one column per feature name."""
    example = pd.DataFrame(
        example_X[:N_INPUT_EXAMPLE_ROWS], columns=ranker.get_booster().feature_names
    )
    with xgboost_threads(None):
        signature = infer_signature(example, ranker.predict(example.to_numpy()))
        info = mlflow.xgboost.log_model(
            xgb_model=ranker,
            name=REGISTERED_MODEL_ARTIFACT,
            signature=signature,
            input_example=example,
            model_format="json",
            pip_requirements=_pip_requirements(),
            registered_model_name=name,
        )
    return str(info.registered_model_version)


def _prefixed_metrics(prefix: str, metrics: Mapping[str, float]) -> dict[str, float]:
    return {
        f"{prefix}_recall_at_{RECALL_K}": metrics[RECALL_METRIC],
        f"{prefix}_ndcg_at_{NDCG_K}": metrics[NDCG_METRIC],
    }


def _ndcg_lift(full: Mapping[str, float], ablation: Mapping[str, float]) -> dict[str, Any]:
    lift = full[NDCG_METRIC] - ablation[NDCG_METRIC]
    relative = 100.0 * lift / ablation[NDCG_METRIC] if ablation[NDCG_METRIC] > 0 else None
    return {"two_tower_ndcg_lift": lift, "two_tower_ndcg_lift_pct": relative}


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n")


def train_ranker(
    data_dir: Path,
    feature_dir: Path,
    output_dir: Path,
    config: RankerConfig,
    tracking_uri: str | None = DEFAULT_TRACKING_URI,
    experiment_name: str = DEFAULT_EXPERIMENT,
    register_model_name: str | None = None,
    run_ablation: bool = True,
    run_name: str | None = None,
) -> dict[str, Any]:
    """Fit the ranker (and the ablation without two-tower features), save them and return the
    metadata also written to ``ranker_metadata.json``.

    Training uses the ``ranker_w*`` queries that contain a purchased candidate and early-stops
    on the same kind of ``val`` queries; the reported ``val`` metrics cover every ``val``
    customer. ``output_dir`` receives ``ranker.json``, ``ranker_ablation.json`` (with
    ``run_ablation``), ``ranker_metadata.json`` and ``feature_importances.json``. With a
    ``tracking_uri`` the run is logged to MLflow (the ablation as a nested child run), and with a
    ``register_model_name`` the ranker is also registered in the Model Registry.
    """
    if register_model_name is not None and tracking_uri is None:
        raise ValueError("registering a model needs MLflow tracking (a tracking_uri)")
    data_dir, feature_dir, output_dir = Path(data_dir), Path(feature_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train = load_ranker_split(feature_dir, TRAIN_SPLITS, require_positive=True)
    val_fit = load_ranker_split(feature_dir, (VAL_SPLIT,), require_positive=True)
    val_eval = load_ranker_split(feature_dir, (VAL_SPLIT,), require_positive=False)
    _require_queries(train, "the training weeks")
    _require_queries(val_fit, "the val week")
    val_snapshot = DataPaths(data_dir).snapshot(VAL_SPLIT)
    val_truth = load_ground_truth(val_snapshot)
    val_popular = load_popular_items(val_snapshot)
    fit_inputs = (config, train, val_fit, val_eval, val_truth, val_popular)

    with mlflow_run(tracking_uri, experiment_name, run_name) as run:
        if run is not None:
            mlflow.set_tag("ranker_variant", "full")
            mlflow.log_params(
                asdict(config)
                | {
                    "git_commit": git_commit(),
                    "train_splits": ",".join(TRAIN_SPLITS),
                    "n_train_rows": len(train.y),
                    "n_train_queries": train.n_queries,
                    "n_features": len(RANKER_FEATURE_NAMES),
                }
            )
        full = _fit_ranker(*fit_inputs, feature_indices=None)
        full.ranker.save_model(output_dir / RANKER_FILE)
        metadata: dict[str, Any] = {
            "feature_names": list(full.feature_names),
            "config": asdict(config),
            "train_splits": list(TRAIN_SPLITS),
            "n_train_rows": len(train.y),
            "n_train_queries": train.n_queries,
            "n_val_rows": len(val_eval.y),
            "n_val_queries": val_eval.n_queries,
            "best_iteration": full.best_iteration,
            "best_val_fit_ndcg_at_10": full.best_score,
            "val_metrics": full.val_metrics,
            "feature_importances": full.importances(),
            "ablation": None,
            "artifacts": {"ranker": str(output_dir / RANKER_FILE)},
            "git_commit": git_commit(),
            "mlflow_run_id": None if run is None else run.info.run_id,
            "registered_model_version": None,
        }
        run_metrics = _prefixed_metrics("val", full.val_metrics) | {
            "best_iteration": full.best_iteration
        }

        if run_ablation:
            with mlflow_run(tracking_uri, experiment_name, "ablation-no-two-tower") as child:
                ablation = _fit_ranker(*fit_inputs, feature_indices=ABLATION_FEATURE_INDICES)
                ablation.ranker.save_model(output_dir / ABLATION_RANKER_FILE)
                if child is not None:
                    mlflow.set_tag("ranker_variant", "ablation")
                    mlflow.log_params(
                        asdict(config)
                        | {
                            "excluded_features": ",".join(ABLATION_EXCLUDE_FEATURES),
                            "n_features": len(ABLATION_FEATURE_NAMES),
                        }
                    )
                    mlflow.log_metrics(
                        _prefixed_metrics("val", ablation.val_metrics)
                        | {"best_iteration": ablation.best_iteration}
                    )
                    mlflow.log_artifact(
                        str(output_dir / ABLATION_RANKER_FILE), artifact_path=MLFLOW_ARTIFACT_DIR
                    )
            lift = _ndcg_lift(full.val_metrics, ablation.val_metrics)
            metadata["ablation"] = {
                "feature_names": list(ablation.feature_names),
                "excluded_features": list(ABLATION_EXCLUDE_FEATURES),
                "best_iteration": ablation.best_iteration,
                "best_val_fit_ndcg_at_10": ablation.best_score,
                "val_metrics": ablation.val_metrics,
                "feature_importances": ablation.importances(),
                "mlflow_run_id": None if child is None else child.info.run_id,
            }
            metadata |= {f"val_{name}": value for name, value in lift.items()}
            metadata["artifacts"]["ablation_ranker"] = str(output_dir / ABLATION_RANKER_FILE)
            run_metrics |= _prefixed_metrics("ablation_val", ablation.val_metrics) | {
                "ablation_best_iteration": ablation.best_iteration,
                "val_two_tower_ndcg_lift": lift["two_tower_ndcg_lift"],
            }
            if lift["two_tower_ndcg_lift_pct"] is not None:
                run_metrics["val_two_tower_ndcg_lift_pct"] = lift["two_tower_ndcg_lift_pct"]

        if run is not None:
            mlflow.log_metrics(run_metrics)
            if register_model_name is not None:
                metadata["registered_model_version"] = register_ranker_model(
                    full.ranker, val_eval.X, register_model_name
                )
        importances = {
            "importance_type": IMPORTANCE_TYPE,
            "ranker": metadata["feature_importances"],
            "ablation": None
            if metadata["ablation"] is None
            else metadata["ablation"]["feature_importances"],
        }
        _write_json(output_dir / FEATURE_IMPORTANCES_FILE, importances)
        _write_json(output_dir / METADATA_FILE, metadata)
        if run is not None:
            for name in (RANKER_FILE, METADATA_FILE, FEATURE_IMPORTANCES_FILE):
                mlflow.log_artifact(str(output_dir / name), artifact_path=MLFLOW_ARTIFACT_DIR)
    return metadata


def evaluate_test_split(
    data_dir: Path,
    feature_dir: Path,
    model_dir: Path,
    tracking_uri: str | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT,
    run_name: str = "final-test-eval",
) -> dict[str, Any]:
    """Score the frozen ``ranker.json`` (and ``ranker_ablation.json``, if present) once on
    every test-week customer, write ``test_results.json`` to ``model_dir`` and return it.

    Run this only after model selection on ``val`` is final.
    """
    data_dir, feature_dir, model_dir = Path(data_dir), Path(feature_dir), Path(model_dir)
    test = load_ranker_split(feature_dir, (TEST_SPLIT,), require_positive=False)
    snapshot = DataPaths(data_dir).snapshot(TEST_SPLIT)
    truth, popular = load_ground_truth(snapshot), load_popular_items(snapshot)

    def evaluate(path: Path) -> dict[str, float]:
        ranker = load_ranker(path)
        indices = model_feature_indices(ranker, test.feature_names)
        return score_and_evaluate(ranker, test, truth, popular, indices)

    results: dict[str, Any] = {
        "split": TEST_SPLIT,
        "model_dir": str(model_dir),
        "n_test_rows": len(test.y),
        "ranker": evaluate(model_dir / RANKER_FILE),
        "ablation": None,
        "mlflow_run_id": None,
    }
    run_metrics = _prefixed_metrics("test", results["ranker"])
    if (model_dir / ABLATION_RANKER_FILE).exists():
        results["ablation"] = evaluate(model_dir / ABLATION_RANKER_FILE)
        lift = _ndcg_lift(results["ranker"], results["ablation"])
        results |= {f"test_{name}": value for name, value in lift.items()}
        run_metrics |= _prefixed_metrics("ablation_test", results["ablation"]) | {
            "test_two_tower_ndcg_lift": lift["two_tower_ndcg_lift"]
        }

    results_path = model_dir / TEST_RESULTS_FILE
    with mlflow_run(tracking_uri, experiment_name, run_name) as run:
        if run is not None:
            results["mlflow_run_id"] = run.info.run_id
            mlflow.set_tag("ranker_variant", "test-evaluation")
            mlflow.log_params({"model_dir": str(model_dir), "git_commit": git_commit()})
            mlflow.log_metrics(run_metrics)
        _write_json(results_path, results)
        if run is not None:
            mlflow.log_artifact(str(results_path), artifact_path=MLFLOW_ARTIFACT_DIR)
    return results


def main(argv: list[str] | None = None) -> None:
    defaults = RankerConfig()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--eval-test",
        action="store_true",
        help="evaluate the frozen model in --output-dir once on the test week instead of training",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--feature-dir", type=Path, default=None, help="default: <data-dir>/ranker_features"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/ranking"))
    parser.add_argument("--n-estimators", type=int, default=defaults.n_estimators)
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--max-depth", type=int, default=defaults.max_depth)
    parser.add_argument("--subsample", type=float, default=defaults.subsample)
    parser.add_argument("--colsample-bytree", type=float, default=defaults.colsample_bytree)
    parser.add_argument("--early-stopping-rounds", type=int, default=defaults.early_stopping_rounds)
    parser.add_argument("--min-child-weight", type=float, default=defaults.min_child_weight)
    parser.add_argument("--reg-lambda", type=float, default=defaults.reg_lambda)
    parser.add_argument("--tree-method", default=defaults.tree_method)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--n-jobs", type=int, default=defaults.n_jobs)
    parser.add_argument("--no-ablation", action="store_true", help="skip the ablation ranker")
    parser.add_argument("--tracking-uri", default=DEFAULT_TRACKING_URI)
    parser.add_argument("--experiment-name", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--no-mlflow", action="store_true", help="do not log to MLflow")
    parser.add_argument("--register-model", default=None, metavar="NAME")
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args(argv)
    if args.no_mlflow and args.register_model is not None:
        parser.error("--register-model needs MLflow tracking; drop --no-mlflow")
    if args.eval_test and args.register_model is not None:
        parser.error("--register-model applies to training, not --eval-test")

    feature_dir = (
        DataPaths(args.data_dir).ranker_features if args.feature_dir is None else args.feature_dir
    )
    tracking_uri = None if args.no_mlflow else args.tracking_uri
    if args.eval_test:
        result = evaluate_test_split(
            args.data_dir,
            feature_dir,
            args.output_dir,
            tracking_uri=tracking_uri,
            experiment_name=args.experiment_name,
            run_name=args.run_name or "final-test-eval",
        )
    else:
        config = RankerConfig(
            n_estimators=args.n_estimators,
            learning_rate=args.learning_rate,
            max_depth=args.max_depth,
            subsample=args.subsample,
            colsample_bytree=args.colsample_bytree,
            early_stopping_rounds=args.early_stopping_rounds,
            min_child_weight=args.min_child_weight,
            reg_lambda=args.reg_lambda,
            tree_method=args.tree_method,
            seed=args.seed,
            n_jobs=args.n_jobs,
        )
        result = train_ranker(
            args.data_dir,
            feature_dir,
            args.output_dir,
            config,
            tracking_uri=tracking_uri,
            experiment_name=args.experiment_name,
            register_model_name=args.register_model,
            run_ablation=not args.no_ablation,
            run_name=args.run_name,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
