"""Train the two-tower retrieval model with in-batch negatives and track it in MLflow.

Usage: ``python -m retrieval.train --data-dir data --output-dir artifacts/retrieval
[--epochs 5 --batch-size 4096 --dim 64 --temperature 0.05 --hist-len 20 --no-logq]
[--recency-decay 0.85 --recency-half-life-days 90]
[--tracking-uri sqlite:///mlflow.db | --no-mlflow] [--register-model NAME] [--sweep]``

``--recency-decay`` weights the user tower's pooled history towards newer purchases and
``--recency-half-life-days`` weights each training example's loss by how recent it is.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import faiss
import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
import torch
from mlflow.models import ModelSignature
from mlflow.types.schema import Array, ColSpec, DataType, Schema

from common.config import HISTORY_LEN
from common.tracking import git_commit, mlflow_run
from retrieval.dataset import (
    RetrievalExamples,
    compute_log_q,
    load_item_catalog,
    load_metadata,
    load_user_ages,
)
from retrieval.export import (
    EXPORT_METRICS_FILE,
    FLAT_INDEX_FILE,
    ITEM_VECS_FILE,
    NDCG_K,
    USER_TOWER_FILE,
    EvalSplit,
    build_flat_index,
    encode_all_items,
    evaluate_retrieval_model,
    export_artifacts,
    load_eval_split,
)
from retrieval.model import TwoTowerModel, in_batch_loss, save_checkpoint, select_device

BEST_CHECKPOINT_FILE = "best_checkpoint.pt"
TRAIN_SUMMARY_FILE = "train_summary.json"
SWEEP_SUMMARY_FILE = "sweep_summary.json"
MODEL_FILES: tuple[str, ...] = (
    BEST_CHECKPOINT_FILE,
    USER_TOWER_FILE,
    ITEM_VECS_FILE,
    FLAT_INDEX_FILE,
    EXPORT_METRICS_FILE,
)
MLFLOW_ARTIFACT_DIR = "retrieval"
REGISTERED_MODEL_ARTIFACT = "two_tower_retriever"
PYFUNC_MODEL_CODE = str(Path(__file__).with_name("retriever_pyfunc.py"))
PYFUNC_SIGNATURE = ModelSignature(
    inputs=Schema([ColSpec(Array(DataType.long), "hist"), ColSpec(DataType.long, "age_bucket")]),
    outputs=Schema(
        [ColSpec(Array(DataType.long), "item_idxs"), ColSpec(Array(DataType.double), "scores")]
    ),
)
DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"
DEFAULT_EXPERIMENT = "retrieval"

# One-factor-at-a-time variations around the base config.
SWEEP_GRID: dict[str, tuple[Any, ...]] = {
    "temperature": (0.02, 0.1),
    "dim": (32, 128),
    "hist_len": (5, 10),
    "use_logq": (False,),
}


@dataclass(frozen=True)
class TrainConfig:
    """Training hyperparameters.

    ``recency_decay`` (in (0, 1]) weights the user tower's history pooling towards newer
    purchases; 1 is a plain mean. ``recency_half_life_days`` weights each example's loss by
    ``0.5 ** (days before the end of the training window / half-life)``; None weighs every
    example equally.
    """

    dim: int = 64
    temperature: float = 0.05
    hist_len: int = HISTORY_LEN
    use_logq: bool = True
    batch_size: int = 4096
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 5
    seed: int = 42
    eval_k: int = 100
    device: str = "auto"
    recency_decay: float = 1.0
    recency_half_life_days: float | None = None

    def __post_init__(self) -> None:
        problems = [
            f"{name} must be {rule}, got {getattr(self, name)}"
            for name, ok, rule in (
                ("dim", self.dim >= 1, "positive"),
                ("temperature", self.temperature > 0, "positive"),
                ("hist_len", 1 <= self.hist_len <= HISTORY_LEN, f"in [1, {HISTORY_LEN}]"),
                ("batch_size", self.batch_size >= 2, "at least 2 (in-batch negatives)"),
                ("lr", self.lr > 0, "positive"),
                ("weight_decay", self.weight_decay >= 0, "non-negative"),
                ("epochs", self.epochs >= 1, "positive"),
                ("eval_k", self.eval_k >= 1, "positive"),
                ("recency_decay", 0 < self.recency_decay <= 1, "in (0, 1]"),
                (
                    "recency_half_life_days",
                    self.recency_half_life_days is None or self.recency_half_life_days > 0,
                    "positive or None",
                ),
            )
            if not ok
        ]
        if problems:
            raise ValueError("; ".join(problems))


def recall_metric(k: int) -> str:
    return f"val_recall_at_{k}"


NDCG_METRIC = f"val_ndcg_at_{NDCG_K}"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _pip_requirements() -> list[str]:
    return [
        f"torch=={torch.__version__}",
        f"faiss-cpu=={faiss.__version__}",
        f"mlflow=={mlflow.__version__}",
        f"numpy=={np.__version__}",
        f"pandas=={pd.__version__}",
    ]


def register_retrieval_model(artifact_dir: Path, name: str, k: int) -> str:
    """Log ``artifact_dir``'s user tower and FAISS index as a pyfunc model in the active run,
    register it as ``name`` and return the new model version.

    The model is defined by ``retriever_pyfunc.py`` (MLflow models-from-code), so loading a
    registered version needs this project importable but unpickles no Python objects.
    """
    info = mlflow.pyfunc.log_model(
        name=REGISTERED_MODEL_ARTIFACT,
        python_model=PYFUNC_MODEL_CODE,
        model_config={"k": k},
        signature=PYFUNC_SIGNATURE,
        input_example=pd.DataFrame({"hist": [[1]], "age_bucket": [0]}),
        artifacts={
            "user_tower": str(Path(artifact_dir) / USER_TOWER_FILE),
            "faiss_index": str(Path(artifact_dir) / FLAT_INDEX_FILE),
        },
        pip_requirements=_pip_requirements(),
        registered_model_name=name,
    )
    return str(info.registered_model_version)


def _train_epoch(
    model: TwoTowerModel,
    optimizer: torch.optim.Optimizer,
    examples: RetrievalExamples,
    item_cats: torch.Tensor,
    log_q: torch.Tensor | None,
    sample_weights: np.ndarray | None,
    config: TrainConfig,
    epoch: int,
    device: torch.device,
) -> float:
    """Mean per-example training loss over one shuffled pass, weighted by ``sample_weights``
    (one per example) when given."""
    model.train()
    total_loss = torch.zeros((), device=device)
    total_weight = (
        len(examples) if sample_weights is None else float(sample_weights.sum(dtype=np.float64))
    )
    batches = examples.iter_batches(
        config.batch_size, seed=config.seed + epoch, sample_weights=sample_weights
    )
    for hist, age, target, *weights in batches:
        hist, age, target = hist.to(device), age.to(device), target.to(device)
        batch_weights = weights[0].to(device) if weights else None
        # item_cats row r describes item_idx r + 1.
        u, v = model(hist, age, target, item_cats[target - 1])
        loss = in_batch_loss(u, v, target, log_q, config.temperature, batch_weights)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        batch_weight = len(target) if batch_weights is None else batch_weights.sum()
        total_loss += loss.detach() * batch_weight
    return total_loss.item() / total_weight


def _validate(
    model: TwoTowerModel,
    item_ids: np.ndarray,
    item_cats: np.ndarray,
    val: EvalSplit,
    user_ages: Mapping[int, int],
    config: TrainConfig,
    device: torch.device,
) -> dict[str, float]:
    index = build_flat_index(encode_all_items(model, item_ids, item_cats, device=device))
    metrics = evaluate_retrieval_model(
        model.user_tower, index, val, user_ages, config.eval_k, config.hist_len, device=device
    )
    return {
        recall_metric(config.eval_k): metrics[f"recall@{config.eval_k}"],
        NDCG_METRIC: metrics[f"ndcg@{NDCG_K}"],
    }


def _rank(
    metrics: Mapping[str, Any], recall_name: str, ndcg_name: str = NDCG_METRIC
) -> tuple[float, float]:
    return metrics[recall_name], metrics[ndcg_name]


def train_retrieval(
    data_dir: Path,
    output_dir: Path,
    config: TrainConfig,
    tracking_uri: str | None = DEFAULT_TRACKING_URI,
    experiment_name: str = DEFAULT_EXPERIMENT,
    register_model_name: str | None = None,
    run_name: str | None = None,
) -> dict[str, Any]:
    """Train, keep the epoch with the best val recall, export it and return a run summary.

    Epochs are ranked by val ``recall@eval_k``, with ties broken by ``ndcg@10``.

    ``output_dir`` receives ``best_checkpoint.pt``, ``item_vecs.npy``, ``faiss_flat.index``,
    ``user_tower.pt``, ``export_metrics.json`` and ``train_summary.json``. With a
    ``tracking_uri`` the run is logged to MLflow (nested under any active run), and with a
    ``register_model_name`` the exported model is also registered in the Model Registry.
    """
    if register_model_name is not None and tracking_uri is None:
        raise ValueError("registering a model needs MLflow tracking (a tracking_uri)")
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(config.seed)
    device = select_device(config.device)

    metadata = load_metadata(data_dir)
    n_items = int(metadata["n_items"])
    examples = RetrievalExamples(data_dir, config.hist_len)
    item_ids, item_cats = load_item_catalog(data_dir)
    user_ages = load_user_ages(data_dir)
    val = load_eval_split(data_dir, "val")
    log_q = compute_log_q(examples.target, n_items).to(device) if config.use_logq else None
    sample_weights = examples.recency_weights(config.recency_half_life_days)
    model = TwoTowerModel(
        n_items,
        metadata["cat_sizes"],
        metadata["n_age_buckets"],
        config.dim,
        recency_decay=config.recency_decay,
    )
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    item_cats_device = torch.from_numpy(item_cats).to(device)
    recall_name = recall_metric(config.eval_k)
    checkpoint_path = output_dir / BEST_CHECKPOINT_FILE

    with mlflow_run(tracking_uri, experiment_name, run_name) as run:
        if run is not None:
            mlflow.log_params(
                asdict(config) | {"git_commit": git_commit(), "n_train_examples": len(examples)}
            )
        history: list[dict[str, float]] = []
        best: dict[str, float] | None = None
        for epoch in range(1, config.epochs + 1):
            train_loss = _train_epoch(
                model,
                optimizer,
                examples,
                item_cats_device,
                log_q,
                sample_weights,
                config,
                epoch,
                device,
            )
            val_metrics = _validate(model, item_ids, item_cats, val, user_ages, config, device)
            record = {"epoch": epoch, "train_loss": train_loss} | val_metrics
            history.append(record)
            print(json.dumps(record))
            if run is not None:
                mlflow.log_metrics({"train_loss": train_loss} | val_metrics, step=epoch)
            if best is None or _rank(record, recall_name) > _rank(best, recall_name):
                best = record
                save_checkpoint(
                    checkpoint_path,
                    model,
                    extra_config={
                        "hist_len": config.hist_len,
                        "recency_decay": config.recency_decay,
                        "recency_half_life_days": config.recency_half_life_days,
                        "epoch": epoch,
                        "train_config": asdict(config),
                        "val_metrics": val_metrics,
                    },
                )

        export_report = export_artifacts(
            checkpoint_path, data_dir, output_dir, split="val", device=device, k=config.eval_k
        )
        summary: dict[str, Any] = {
            "config": asdict(config),
            "device": str(device),
            "n_train_examples": len(examples),
            "history": history,
            "best_epoch": best["epoch"],
            f"best_{recall_name}": best[recall_name],
            f"best_{NDCG_METRIC}": best[NDCG_METRIC],
            "export_metrics": export_report["metrics"],
            "artifacts": {name: str(output_dir / name) for name in MODEL_FILES},
            "mlflow_run_id": None if run is None else run.info.run_id,
            "registered_model_version": None,
        }
        if run is not None:
            mlflow.log_metrics(
                {
                    f"best_{recall_name}": best[recall_name],
                    f"best_{NDCG_METRIC}": best[NDCG_METRIC],
                    "best_epoch": best["epoch"],
                }
            )
            for name in MODEL_FILES:
                mlflow.log_artifact(str(output_dir / name), artifact_path=MLFLOW_ARTIFACT_DIR)
            if register_model_name is not None:
                summary["registered_model_version"] = register_retrieval_model(
                    output_dir, register_model_name, config.eval_k
                )
        summary_path = output_dir / TRAIN_SUMMARY_FILE
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
        if run is not None:
            mlflow.log_artifact(str(summary_path), artifact_path=MLFLOW_ARTIFACT_DIR)
    return summary


def sweep_configs(
    base: TrainConfig, grid: Mapping[str, tuple[Any, ...]] = SWEEP_GRID
) -> list[tuple[str, TrainConfig]]:
    """The base config plus each single-field variation in ``grid`` that differs from it."""
    configs = [("base", base)]
    for field, values in grid.items():
        for value in values:
            if getattr(base, field) != value:
                configs.append((f"{field}-{value}", replace(base, **{field: value})))
    return configs


def run_sweep(
    data_dir: Path,
    output_dir: Path,
    base_config: TrainConfig,
    grid: Mapping[str, tuple[Any, ...]] = SWEEP_GRID,
    tracking_uri: str | None = DEFAULT_TRACKING_URI,
    experiment_name: str = DEFAULT_EXPERIMENT,
    register_model_name: str | None = None,
    run_name: str | None = "sweep",
) -> dict[str, Any]:
    """Train every ``sweep_configs`` variant under ``output_dir/runs/<name>``, then copy the
    best run's model files to ``output_dir`` (and register it, if asked).

    Runs are ranked like epochs: best val recall first, ties broken by ndcg@10.

    With MLflow, each variant is a child run of one parent sweep run.
    """
    if register_model_name is not None and tracking_uri is None:
        raise ValueError("registering a model needs MLflow tracking (a tracking_uri)")
    output_dir = Path(output_dir)
    recall_name = f"best_{recall_metric(base_config.eval_k)}"
    with mlflow_run(tracking_uri, experiment_name, run_name) as parent:
        runs = []
        for name, config in sweep_configs(base_config, grid):
            summary = train_retrieval(
                data_dir,
                output_dir / "runs" / name,
                config,
                tracking_uri,
                experiment_name,
                run_name=name,
            )
            runs.append({"name": name, "output_dir": str(output_dir / "runs" / name)} | summary)
        best = max(runs, key=lambda run: _rank(run, recall_name, f"best_{NDCG_METRIC}"))
        for file_name in MODEL_FILES:
            shutil.copy2(Path(best["output_dir"]) / file_name, output_dir / file_name)

        result: dict[str, Any] = {
            "best_run": best["name"],
            "best_mlflow_run_id": best["mlflow_run_id"],
            recall_name: best[recall_name],
            f"best_{NDCG_METRIC}": best[f"best_{NDCG_METRIC}"],
            "registered_model_version": None,
            "runs": [
                {
                    key: run[key]
                    for key in (
                        "name",
                        "config",
                        "mlflow_run_id",
                        "best_epoch",
                        recall_name,
                        f"best_{NDCG_METRIC}",
                    )
                }
                for run in runs
            ],
        }
        if parent is not None:
            mlflow.set_tag("best_run", best["name"])
            mlflow.log_metrics(
                {recall_name: best[recall_name], f"best_{NDCG_METRIC}": best[f"best_{NDCG_METRIC}"]}
            )
            if register_model_name is not None:
                with mlflow.start_run(run_id=best["mlflow_run_id"], nested=True):
                    result["registered_model_version"] = register_retrieval_model(
                        output_dir, register_model_name, base_config.eval_k
                    )
        summary_path = output_dir / SWEEP_SUMMARY_FILE
        summary_path.write_text(json.dumps(result, indent=2) + "\n")
        if parent is not None:
            mlflow.log_artifact(str(summary_path), artifact_path=MLFLOW_ARTIFACT_DIR)
    return result


def main(argv: list[str] | None = None) -> None:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/retrieval"))
    parser.add_argument("--dim", type=int, default=defaults.dim)
    parser.add_argument("--temperature", type=float, default=defaults.temperature)
    parser.add_argument("--hist-len", type=int, default=defaults.hist_len)
    parser.add_argument("--no-logq", action="store_true", help="disable the logQ correction")
    parser.add_argument(
        "--recency-decay",
        type=float,
        default=defaults.recency_decay,
        help="history pooling weight decay per position, in (0, 1]; 1 is a plain mean",
    )
    parser.add_argument(
        "--recency-half-life-days",
        type=float,
        default=defaults.recency_half_life_days,
        help="halve an example's loss weight every this many days before the window end",
    )
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--weight-decay", type=float, default=defaults.weight_decay)
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--device", default=defaults.device, help="auto, cpu, mps or cuda")
    parser.add_argument("--tracking-uri", default=DEFAULT_TRACKING_URI)
    parser.add_argument("--experiment-name", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--no-mlflow", action="store_true", help="do not log to MLflow")
    parser.add_argument("--register-model", default=None, metavar="NAME")
    parser.add_argument("--run-name", default=None)
    parser.add_argument(
        "--sweep", action="store_true", help="sweep temperature, dim, hist_len and logQ"
    )
    args = parser.parse_args(argv)
    if args.no_mlflow and args.register_model is not None:
        parser.error("--register-model needs MLflow tracking; drop --no-mlflow")

    config = TrainConfig(
        dim=args.dim,
        temperature=args.temperature,
        hist_len=args.hist_len,
        use_logq=not args.no_logq,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        seed=args.seed,
        device=args.device,
        recency_decay=args.recency_decay,
        recency_half_life_days=args.recency_half_life_days,
    )
    tracking_uri = None if args.no_mlflow else args.tracking_uri
    if args.sweep:
        result = run_sweep(
            args.data_dir,
            args.output_dir,
            config,
            tracking_uri=tracking_uri,
            experiment_name=args.experiment_name,
            register_model_name=args.register_model,
            run_name=args.run_name or "sweep",
        )
    else:
        result = train_retrieval(
            args.data_dir,
            args.output_dir,
            config,
            tracking_uri=tracking_uri,
            experiment_name=args.experiment_name,
            register_model_name=args.register_model,
            run_name=args.run_name,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
