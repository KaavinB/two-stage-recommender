"""Experiment-tracking helpers shared by the retrieval and ranking trainers.

This module must stay free of PyTorch, FAISS and XGBoost imports: on macOS their bundled
OpenMP runtimes constrain which of them may share a process (see ``retrieval/__init__.py``).
"""

from __future__ import annotations

import subprocess
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path

import mlflow


def git_commit() -> str:
    """Short hash of the checked-out commit, or ``unknown`` outside a git checkout."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            cwd=Path(__file__).resolve().parent,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    commit = result.stdout.strip()
    return commit if result.returncode == 0 and commit else "unknown"


def mlflow_run(
    tracking_uri: str | None, experiment_name: str, run_name: str | None
) -> AbstractContextManager[mlflow.ActiveRun | None]:
    """An MLflow run in ``experiment_name`` (nested under any active run), or a no-op context
    yielding None when ``tracking_uri`` is None."""
    if tracking_uri is None:
        return nullcontext()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    return mlflow.start_run(run_name=run_name, nested=mlflow.active_run() is not None)
