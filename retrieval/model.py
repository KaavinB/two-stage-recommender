"""Two-tower retrieval model, in-batch softmax loss, checkpoint I/O and torch device selection.

The user tower mean-pools the *same* item-id embedding table the item tower uses, so customers
are represented in the space their purchases live in. Checkpoints hold only plain containers
and tensors, so they load with ``torch.load(..., weights_only=True)``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from common.mapping import PADDING_ITEM_IDX

CAT_EMB_DIM = 16
AGE_EMB_DIM = 8
HIDDEN_DIM = 128


def select_device(requested: str = "auto") -> torch.device:
    """``auto`` picks CUDA, then Apple MPS, then CPU; an explicit device must be available."""
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is not available")
    return device


class ItemTower(nn.Module):
    """``(item_idx, category codes) -> unit vector``."""

    def __init__(self, n_items: int, cat_sizes: Sequence[int], dim: int = 64) -> None:
        super().__init__()
        self.id_emb = nn.Embedding(n_items + 1, dim, padding_idx=PADDING_ITEM_IDX)
        self.cat_embs = nn.ModuleList([nn.Embedding(n + 1, CAT_EMB_DIM) for n in cat_sizes])
        self.mlp = nn.Sequential(
            nn.Linear(dim + CAT_EMB_DIM * len(cat_sizes), HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(HIDDEN_DIM, dim),
        )

    def forward(self, item_ids: torch.Tensor, cats: torch.Tensor) -> torch.Tensor:
        features = [self.id_emb(item_ids)]
        features += [emb(cats[:, col]) for col, emb in enumerate(self.cat_embs)]
        return F.normalize(self.mlp(torch.cat(features, dim=-1)), dim=-1)


class UserTower(nn.Module):
    """``(right-padded history, age bucket) -> unit vector``; padding never affects the output."""

    def __init__(self, item_id_emb: nn.Embedding, n_age_buckets: int, dim: int = 64) -> None:
        super().__init__()
        if item_id_emb.embedding_dim != dim:
            raise ValueError(f"item embedding has dim {item_id_emb.embedding_dim}, expected {dim}")
        self.item_emb = item_id_emb
        self.age_emb = nn.Embedding(n_age_buckets + 1, AGE_EMB_DIM)
        self.mlp = nn.Sequential(
            nn.Linear(dim + AGE_EMB_DIM, HIDDEN_DIM), nn.ReLU(), nn.Linear(HIDDEN_DIM, dim)
        )

    def forward(self, hist: torch.Tensor, age: torch.Tensor) -> torch.Tensor:
        mask = (hist != PADDING_ITEM_IDX).unsqueeze(-1).float()
        pooled = (self.item_emb(hist) * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return F.normalize(self.mlp(torch.cat([pooled, self.age_emb(age)], dim=-1)), dim=-1)


class TwoTowerModel(nn.Module):
    """Item and user towers sharing one item-id embedding table."""

    def __init__(
        self, n_items: int, cat_sizes: Sequence[int], n_age_buckets: int, dim: int = 64
    ) -> None:
        super().__init__()
        self.config: dict[str, Any] = {
            "n_items": int(n_items),
            "cat_sizes": [int(size) for size in cat_sizes],
            "n_age_buckets": int(n_age_buckets),
            "dim": int(dim),
        }
        self.item_tower = ItemTower(n_items, cat_sizes, dim)
        self.user_tower = UserTower(self.item_tower.id_emb, n_age_buckets, dim)

    def encode_items(self, item_ids: torch.Tensor, cats: torch.Tensor) -> torch.Tensor:
        return self.item_tower(item_ids, cats)

    def encode_users(self, hist: torch.Tensor, age: torch.Tensor) -> torch.Tensor:
        return self.user_tower(hist, age)

    def forward(
        self,
        hist: torch.Tensor,
        age: torch.Tensor,
        target_ids: torch.Tensor,
        target_cats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encode_users(hist, age), self.encode_items(target_ids, target_cats)


def in_batch_loss(
    u: torch.Tensor,
    v: torch.Tensor,
    target_ids: torch.Tensor,
    log_q: torch.Tensor | None = None,
    temperature: float = 0.05,
) -> torch.Tensor:
    """Softmax cross-entropy where each user's positive competes with the batch's other targets.

    ``log_q`` (indexed by ``item_idx``) applies the logQ correction: subtracting each candidate's
    log sampling probability removes the popularity bias of in-batch negatives. Other rows whose
    target is the same item are masked, so a duplicate positive is never scored as a negative.
    """
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    if u.shape != v.shape or target_ids.shape != (u.shape[0],):
        raise ValueError(
            f"expected u and v of shape [B, d] and target_ids of shape [B], got "
            f"{tuple(u.shape)}, {tuple(v.shape)} and {tuple(target_ids.shape)}"
        )
    logits = (u @ v.T) / temperature
    if log_q is not None:
        logits = logits - log_q[target_ids].unsqueeze(0)
    same = target_ids.unsqueeze(0) == target_ids.unsqueeze(1)
    same.fill_diagonal_(False)
    logits = logits.masked_fill(same, float("-inf"))
    labels = torch.arange(u.size(0), device=u.device)
    return F.cross_entropy(logits, labels)


def _cpu_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().cpu() for name, tensor in module.state_dict().items()}


def _load_payload(path: Path, map_location: str | torch.device) -> dict[str, Any]:
    return torch.load(Path(path), map_location=map_location, weights_only=True)


def save_checkpoint(
    path: Path, model: TwoTowerModel, extra_config: Mapping[str, Any] | None = None
) -> None:
    """Save the full model; ``extra_config`` must hold only plain containers and scalars."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": dict(model.config),
        "state_dict": _cpu_state_dict(model),
        "extra": dict(extra_config or {}),
    }
    torch.save(payload, path)


def load_checkpoint(
    path: Path, map_location: str | torch.device = "cpu"
) -> tuple[TwoTowerModel, dict[str, Any]]:
    """The saved model (in eval mode) and the ``extra_config`` it was saved with."""
    payload = _load_payload(path, map_location)
    model = TwoTowerModel(**payload["config"])
    model.load_state_dict(payload["state_dict"])
    model.to(map_location).eval()
    return model, payload["extra"]


def save_user_tower_artifact(path: Path, model: TwoTowerModel, hist_len: int) -> None:
    """Save only what serving needs to embed a customer: the user tower and its ``hist_len``."""
    if hist_len < 1:
        raise ValueError(f"hist_len must be positive, got {hist_len}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    config = {
        "n_items": model.config["n_items"],
        "n_age_buckets": model.config["n_age_buckets"],
        "dim": model.config["dim"],
        "hist_len": int(hist_len),
    }
    torch.save({"config": config, "state_dict": _cpu_state_dict(model.user_tower)}, path)


def load_user_tower_artifact(
    path: Path, map_location: str | torch.device = "cpu"
) -> tuple[UserTower, dict[str, Any]]:
    """A standalone user tower (in eval mode) that owns its item-id embedding, and its config."""
    payload = _load_payload(path, map_location)
    config = payload["config"]
    item_emb = nn.Embedding(config["n_items"] + 1, config["dim"], padding_idx=PADDING_ITEM_IDX)
    user_tower = UserTower(item_emb, config["n_age_buckets"], config["dim"])
    user_tower.load_state_dict(payload["state_dict"])
    user_tower.to(map_location).eval()
    return user_tower, dict(config)
