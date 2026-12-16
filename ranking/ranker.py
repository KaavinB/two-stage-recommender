"""Load and score the XGBoost ranker with nothing but XGBoost.

``ranking.train`` needs pandas, scikit-learn, MLflow and (through ``ranking.features``) Spark;
serving imports this module instead. A raw ``xgb.Booster`` scores exactly like the
scikit-learn ``XGBRanker`` it was saved from: both use the trees up to the early-stopping
``best_iteration`` when training recorded one.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import xgboost as xgb

# Native XGBoost JSON of the trained ranker, in the ranking output dir and serving bundles.
RANKER_FILE = "ranker.json"


@contextmanager
def xgboost_threads(requested: int | None) -> Iterator[int | None]:
    """Yield the ``n_jobs`` XGBoost may use here: ``requested``, or 1 on macOS once PyTorch is
    loaded, in which case every XGBoost thread pool in the block is pinned to one thread.

    PyTorch bundles its own OpenMP runtime and XGBoost links Homebrew's; with PyTorch's loaded
    first, any XGBoost OpenMP worker thread runs into PyTorch's runtime and the process crashes
    (see ``retrieval/__init__.py``). The training CLI never loads PyTorch, so it keeps every
    thread; only mixed processes such as the test suite or serving fall back to one. The pin is
    an XGBoost config context, which is thread-local: every thread that predicts needs its own
    ``with xgboost_threads(None):`` block.
    """
    if sys.platform != "darwin" or "torch" not in sys.modules:
        yield requested
        return
    with xgb.config_context(nthread=1):
        yield 1


def model_feature_indices(
    ranker: xgb.XGBRanker | xgb.Booster, feature_names: Sequence[str]
) -> list[int]:
    """Columns of a matrix with ``feature_names`` columns that ``ranker`` was trained on."""
    booster = ranker if isinstance(ranker, xgb.Booster) else ranker.get_booster()
    model_names = booster.feature_names
    if model_names is None:
        raise ValueError("the ranker does not record its feature names")
    missing = [name for name in model_names if name not in feature_names]
    if missing:
        raise ValueError(f"the ranker expects features the split lacks: {missing}")
    return [list(feature_names).index(name) for name in model_names]


def load_booster(path: Path) -> xgb.Booster:
    """The raw booster of a ranker saved by ``ranking.train`` or logged to MLflow (XGBoost
    JSON or UBJSON)."""
    with xgboost_threads(None) as n_jobs:
        booster = xgb.Booster(model_file=str(path))
        if n_jobs is not None:
            booster.set_param({"nthread": n_jobs})
    return booster


def booster_scores(booster: xgb.Booster, X: np.ndarray) -> np.ndarray:
    """``XGBRanker.predict(X)`` computed on the raw booster: the trees up to ``best_iteration``
    when early stopping recorded one, every tree otherwise.

    Call it inside ``with xgboost_threads(None):`` like any other XGBoost prediction.
    """
    try:
        iteration_range = (0, booster.best_iteration + 1)
    except AttributeError:
        iteration_range = (0, 0)
    return booster.inplace_predict(
        np.ascontiguousarray(X, dtype=np.float32),
        iteration_range=iteration_range,
        predict_type="value",
        missing=np.nan,
    )
