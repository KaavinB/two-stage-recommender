import json
import math
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import date, timedelta

import mlflow
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from common.config import (
    HISTORY_LEN,
    ITEM_CAT_IDX_COLS,
    N_AGE_BUCKETS,
    RETRIEVAL_TRAIN_WINDOW,
    DataPaths,
)
from retrieval.dataset import (
    RetrievalExamples,
    compute_log_q,
    load_item_catalog,
    load_user_ages,
    pad_histories,
)
from retrieval.export import (
    build_flat_index,
    build_hnsw_index,
    load_eval_split,
    load_faiss_index,
    retrieve_for_customers,
    retrieve_two_tower_scores,
    search_index,
)
from retrieval.export import main as export_main
from retrieval.model import (
    ItemTower,
    TwoTowerModel,
    UserTower,
    in_batch_loss,
    load_checkpoint,
    load_user_tower_artifact,
    save_checkpoint,
    save_user_tower_artifact,
)
from retrieval.train import TrainConfig, run_sweep, train_retrieval
from retrieval.train import main as train_main

N_ITEMS = 12
CAT_SIZES = (3, 4)
DIM = 8
ITEM_IDS = torch.tensor([1, 5, 12])
ITEM_CATS = torch.tensor([[1, 0], [3, 4], [0, 2]])
HIST = torch.tensor([[3, 7, 0, 0], [12, 0, 0, 0]])
AGES = torch.tensor([2, 0])
REGISTERED_NAME = "two_tower_retrieval"
FIXTURE_CONFIG = TrainConfig(dim=16, batch_size=32, epochs=2, device="cpu")


def make_model(dim=DIM, recency_decay=1.0):
    torch.manual_seed(0)
    return TwoTowerModel(N_ITEMS, CAT_SIZES, N_AGE_BUCKETS, dim, recency_decay)


def unit_rows(rng, n_rows, dim):
    vecs = rng.standard_normal((n_rows, dim)).astype(np.float32)
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


@contextmanager
def mlflow_sandbox(root):
    """Point MLflow at a throwaway SQLite DB under ``root`` and reset its global URI after."""
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(root)  # runs store artifacts under ./mlruns
        tracking_uri = f"sqlite:///{root / 'mlflow.db'}"
        patch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
        try:
            yield tracking_uri
        finally:
            mlflow.set_tracking_uri(None)


def test_item_tower_outputs_unit_vectors():
    tower = ItemTower(N_ITEMS, CAT_SIZES, DIM)

    vecs = tower(ITEM_IDS, ITEM_CATS)

    assert vecs.shape == (3, DIM)
    assert torch.allclose(vecs.norm(dim=1), torch.ones(3))


def test_user_tower_outputs_unit_vectors():
    tower = UserTower(torch.nn.Embedding(N_ITEMS + 1, DIM, padding_idx=0), N_AGE_BUCKETS, DIM)

    vecs = tower(HIST, AGES)

    assert vecs.shape == (2, DIM)
    assert torch.allclose(vecs.norm(dim=1), torch.ones(2))


def test_two_tower_forward_returns_user_then_item_vectors():
    model = make_model()

    u, v = model(HIST, AGES, ITEM_IDS[:2], ITEM_CATS[:2])

    assert torch.equal(u, model.encode_users(HIST, AGES))
    assert torch.equal(v, model.encode_items(ITEM_IDS[:2], ITEM_CATS[:2]))
    assert torch.allclose(torch.cat([u, v]).norm(dim=1), torch.ones(4))


def test_user_tower_reuses_item_tower_id_embedding():
    model = make_model()

    assert model.user_tower.item_emb is model.item_tower.id_emb


def test_shared_item_embedding_gets_gradients_from_both_towers():
    model = make_model()

    model.encode_users(HIST, AGES).sum().backward()
    user_grad = model.item_tower.id_emb.weight.grad.clone()
    model.zero_grad()
    model.encode_items(ITEM_IDS, ITEM_CATS).sum().backward()
    item_grad = model.item_tower.id_emb.weight.grad

    assert (user_grad[[3, 7, 12]].abs().sum(dim=1) > 0).all()
    assert (item_grad[[1, 5, 12]].abs().sum(dim=1) > 0).all()
    assert (user_grad[0] == 0).all()


@pytest.mark.parametrize("recency_decay", [1.0, 0.85])
def test_right_padding_does_not_change_user_vector(recency_decay):
    tower = make_model(recency_decay=recency_decay).user_tower
    with torch.no_grad():
        tower.item_emb.weight[0] = 1.0  # masking must not rely on the padding row being zero

    short = tower(torch.tensor([[4, 9]]), torch.tensor([3]))
    padded = tower(torch.tensor([[4, 9, 0, 0, 0, 0]]), torch.tensor([3]))

    assert torch.allclose(short, padded)


@pytest.mark.parametrize("recency_decay", [1.0, 0.85])
def test_empty_history_gives_finite_unit_vector(recency_decay):
    tower = make_model(recency_decay=recency_decay).user_tower

    vec = tower(torch.zeros((1, HISTORY_LEN), dtype=torch.long), torch.tensor([0]))

    assert torch.isfinite(vec).all()
    assert torch.allclose(vec.norm(dim=1), torch.ones(1))


@pytest.mark.parametrize(
    ("recency_decay", "expected"),
    [(1.0, [0.5, 0.5]), (0.5, [2 / 3, 1 / 3])],
    ids=["uniform-mean", "newest-weighs-most"],
)
def test_user_tower_pools_item_at_position_j_with_weight_decay_to_the_j(recency_decay, expected):
    item_emb = torch.nn.Embedding(3, 2, padding_idx=0)
    with torch.no_grad():
        item_emb.weight[:] = torch.tensor([[9.0, 9.0], [1.0, 0.0], [0.0, 1.0]])
    tower = UserTower(item_emb, N_AGE_BUCKETS, dim=2, recency_decay=recency_decay)

    # Newest-first history: item 1 (position 0), then item 2 (position 1), then padding.
    pooled = tower.pool(torch.tensor([[1, 2, 0]]))

    assert pooled.tolist() == [pytest.approx(expected)]


@pytest.mark.parametrize("recency_decay", [0.0, -0.5, 1.5])
def test_user_tower_rejects_recency_decay_outside_zero_to_one(recency_decay):
    with pytest.raises(ValueError, match="recency_decay"):
        make_model(recency_decay=recency_decay)


def test_user_tower_artifact_keeps_its_recency_decay(tmp_path):
    model = make_model(recency_decay=0.85).eval()
    save_user_tower_artifact(tmp_path / "user_tower.pt", model, hist_len=4)

    user_tower, config = load_user_tower_artifact(tmp_path / "user_tower.pt")

    assert user_tower.recency_decay == config["recency_decay"] == 0.85
    assert torch.equal(user_tower(HIST, AGES), model.encode_users(HIST, AGES))


def drop_recency_decay(path):
    """Rewrite a saved checkpoint or user tower the way they were saved before recency pooling."""
    payload = torch.load(path, weights_only=True)
    del payload["config"]["recency_decay"]
    torch.save(payload, path)


def test_checkpoint_saved_without_recency_decay_loads_with_uniform_pooling(tmp_path):
    model = make_model().eval()
    save_checkpoint(tmp_path / "checkpoint.pt", model, extra_config={"hist_len": 4})
    drop_recency_decay(tmp_path / "checkpoint.pt")

    loaded, _ = load_checkpoint(tmp_path / "checkpoint.pt")

    assert loaded.config["recency_decay"] == loaded.user_tower.recency_decay == 1.0
    assert torch.equal(loaded.encode_users(HIST, AGES), model.encode_users(HIST, AGES))


def test_user_tower_artifact_saved_without_recency_decay_loads_with_uniform_pooling(tmp_path):
    model = make_model().eval()
    save_user_tower_artifact(tmp_path / "user_tower.pt", model, hist_len=4)
    drop_recency_decay(tmp_path / "user_tower.pt")

    user_tower, config = load_user_tower_artifact(tmp_path / "user_tower.pt")

    assert config["recency_decay"] == user_tower.recency_decay == 1.0
    assert torch.equal(user_tower(HIST, AGES), model.encode_users(HIST, AGES))


def test_in_batch_loss_does_not_treat_duplicate_positive_as_negative():
    logits = torch.tensor([[2.0, 2.0, 0.0], [2.0, 2.0, 0.0], [0.0, 0.0, 2.0]])
    target_ids = torch.tensor([7, 7, 9])

    loss = in_batch_loss(torch.eye(3), logits.T, target_ids, temperature=1.0)

    # Rows 0 and 1 compete only with item 9: log(1 + e^-2). Row 2 sees all: log(1 + 2e^-2).
    expected = (2 * math.log(1 + math.exp(-2)) + math.log(1 + 2 * math.exp(-2))) / 3
    assert loss.item() == pytest.approx(expected)


# Per-example losses of the duplicate-positive batch above: rows 0 and 1, then row 2.
DUPLICATE_ROW_LOSS = math.log(1 + math.exp(-2))
OPEN_ROW_LOSS = math.log(1 + 2 * math.exp(-2))


@pytest.mark.parametrize(
    ("sample_weights", "expected"),
    [
        ([1.0, 1.0, 1.0], (2 * DUPLICATE_ROW_LOSS + OPEN_ROW_LOSS) / 3),
        ([1.0, 0.0, 3.0], (DUPLICATE_ROW_LOSS + 3 * OPEN_ROW_LOSS) / 4),
    ],
    ids=["equal-weights", "unequal-weights"],
)
def test_in_batch_loss_is_the_sample_weighted_mean_of_example_losses(sample_weights, expected):
    logits = torch.tensor([[2.0, 2.0, 0.0], [2.0, 2.0, 0.0], [0.0, 0.0, 2.0]])
    target_ids = torch.tensor([7, 7, 9])

    loss = in_batch_loss(
        torch.eye(3),
        logits.T,
        target_ids,
        temperature=1.0,
        sample_weights=torch.tensor(sample_weights),
    )

    assert loss.item() == pytest.approx(expected)


def test_in_batch_loss_rejects_sample_weights_of_another_batch_size():
    with pytest.raises(ValueError, match="sample_weights"):
        in_batch_loss(
            torch.eye(3), torch.eye(3), torch.tensor([1, 2, 3]), sample_weights=torch.ones(2)
        )


LOG_Q = torch.tensor([0.0, 0.0, 0.0, math.log(0.6), math.log(0.2), math.log(0.2)])


@pytest.mark.parametrize(
    ("log_q", "expected"),
    [
        (None, math.log(3)),
        # Every row's logits become -log q = [log 5/3, log 5, log 5], whose exps sum to 35/3:
        # row 0 loses log 7, rows 1 and 2 lose log 7/3.
        (LOG_Q, (math.log(7) + 2 * math.log(7 / 3)) / 3),
    ],
    ids=["no-correction", "logq-correction"],
)
def test_in_batch_loss_log_q_correction(log_q, expected):
    target_ids = torch.tensor([3, 4, 5])

    loss = in_batch_loss(torch.eye(3), torch.zeros(3, 3), target_ids, log_q, temperature=1.0)

    assert loss.item() == pytest.approx(expected)


def test_training_on_one_batch_reduces_loss():
    model = make_model(dim=16)
    hist = torch.randint(1, N_ITEMS + 1, (N_ITEMS, 5))
    ages = torch.randint(0, N_AGE_BUCKETS + 1, (N_ITEMS,))
    targets = torch.arange(1, N_ITEMS + 1)
    cats = torch.stack([targets % 4, targets % 5], dim=1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    losses = []

    for _ in range(60):
        loss = in_batch_loss(*model(hist, ages, targets, cats), targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    assert losses[-1] < 0.5 * losses[0]


def test_compute_log_q_is_log_target_frequency():
    log_q = compute_log_q(np.array([1, 1, 2, 4]), n_items=4)

    # Item 3 never appears and is floored at one occurrence.
    expected = [0.0, math.log(2 / 4), math.log(1 / 4), math.log(1 / 4), math.log(1 / 4)]
    assert log_q.dtype == torch.float32
    assert log_q.tolist() == pytest.approx(expected)


@pytest.mark.parametrize(
    "targets",
    [np.array([], dtype=np.int64), np.array([0, 1]), np.array([1, 5])],
    ids=["empty", "padding-target", "beyond-catalogue"],
)
def test_compute_log_q_rejects_invalid_targets(targets):
    with pytest.raises(ValueError):
        compute_log_q(targets, n_items=4)


def test_pad_histories_keeps_newest_items_and_right_pads():
    padded = pad_histories([[5, 4, 3], [7], []], hist_len=2)

    assert padded.dtype == np.int64
    assert padded.tolist() == [[5, 4], [7, 0], [0, 0]]


def test_flat_index_returns_exact_top_k_as_item_idxs():
    rng = np.random.default_rng(0)
    items, users = unit_rows(rng, 50, 8), unit_rows(rng, 5, 8)
    exact_scores = users @ items.T
    exact_rows = np.argsort(-exact_scores, axis=1)[:, :10]

    scores, item_idxs = search_index(build_flat_index(items), users, k=10)

    assert item_idxs.dtype == np.int64
    np.testing.assert_array_equal(item_idxs, exact_rows + 1)
    np.testing.assert_allclose(
        scores, np.take_along_axis(exact_scores, exact_rows, axis=1), rtol=1e-5
    )


def test_hnsw_index_returns_valid_item_idxs():
    rng = np.random.default_rng(0)
    items, users = unit_rows(rng, 50, 8), unit_rows(rng, 5, 8)

    _, item_idxs = search_index(build_hnsw_index(items), users, k=10)

    assert item_idxs.shape == (5, 10)
    assert ((item_idxs >= 1) & (item_idxs <= 50)).all()
    assert all(len(set(row)) == 10 for row in item_idxs.tolist())


def test_search_beyond_index_size_fills_missing_slots_with_padding():
    items = unit_rows(np.random.default_rng(0), 3, 4)

    _, item_idxs = search_index(build_flat_index(items), items[:1], k=5)

    assert sorted(item_idxs[0, :3].tolist()) == [1, 2, 3]
    assert item_idxs[0, 3:].tolist() == [0, 0]


def test_build_flat_index_rejects_non_float32_vectors():
    with pytest.raises(TypeError):
        build_flat_index(np.ones((3, 4)))


def test_user_tower_artifact_reproduces_full_model_user_vectors(tmp_path):
    model = make_model().eval()
    save_user_tower_artifact(tmp_path / "user_tower.pt", model, hist_len=4)

    user_tower, config = load_user_tower_artifact(tmp_path / "user_tower.pt")

    assert torch.equal(user_tower(HIST, AGES), model.encode_users(HIST, AGES))
    assert config["hist_len"] == 4
    assert {name.split(".")[0] for name in user_tower.state_dict()} == {
        "item_emb",
        "age_emb",
        "mlp",
    }


def test_checkpoint_round_trip_restores_weights_and_weight_sharing(tmp_path):
    model = make_model().eval()
    save_checkpoint(tmp_path / "checkpoint.pt", model, extra_config={"hist_len": 4})

    loaded, extra = load_checkpoint(tmp_path / "checkpoint.pt")

    assert extra == {"hist_len": 4}
    assert loaded.user_tower.item_emb is loaded.item_tower.id_emb
    assert torch.equal(
        loaded.encode_items(ITEM_IDS, ITEM_CATS), model.encode_items(ITEM_IDS, ITEM_CATS)
    )
    assert torch.equal(loaded.encode_users(HIST, AGES), model.encode_users(HIST, AGES))


@pytest.mark.parametrize(
    "overrides",
    [
        {"hist_len": 0},
        {"hist_len": HISTORY_LEN + 1},
        {"batch_size": 1},
        {"temperature": 0.0},
        {"recency_decay": 0.0},
        {"recency_decay": 1.2},
        {"recency_half_life_days": 0.0},
    ],
    ids=[
        "hist-len-zero",
        "hist-len-too-long",
        "single-example-batch",
        "zero-temperature",
        "zero-recency-decay",
        "recency-decay-above-one",
        "zero-half-life",
    ],
)
def test_train_config_rejects_invalid_values(overrides):
    with pytest.raises(ValueError):
        TrainConfig(**overrides)


def test_retrieval_examples_hold_parquet_rows_as_padded_arrays(fixture_data):
    rows = pq.read_table(fixture_data.retrieval_train).to_pylist()

    examples = RetrievalExamples(fixture_data.data_dir, hist_len=3)

    loaded = sorted(
        zip(examples.hist.tolist(), examples.age.tolist(), examples.target.tolist(), strict=True)
    )
    expected = sorted(
        ((row["hist"] + [0, 0, 0])[:3], row["age_bucket"], row["target"]) for row in rows
    )
    assert any(len(row["hist"]) > 3 for row in rows)
    assert (examples.hist.dtype, examples.age.dtype, examples.target.dtype) == (
        np.int32,
        np.int16,
        np.int32,
    )
    assert loaded == expected


def test_iter_batches_yields_every_example_once_per_epoch(fixture_data):
    examples = RetrievalExamples(fixture_data.data_dir)

    batches = list(examples.iter_batches(batch_size=50, shuffle=True, seed=1))

    hist, age, target = (torch.cat(parts) for parts in zip(*batches, strict=True))
    batched_rows = sorted(zip(hist.tolist(), age.tolist(), target.tolist(), strict=True))
    stored_rows = sorted(
        zip(examples.hist.tolist(), examples.age.tolist(), examples.target.tolist(), strict=True)
    )
    sizes = [len(batch_target) for *_, batch_target in batches]
    assert {tensor.dtype for tensor in (hist, age, target)} == {torch.int64}
    assert sizes[:-1] == [50] * (len(sizes) - 1)
    assert 0 < sizes[-1] <= 50
    assert batched_rows == stored_rows
    assert target.tolist() != examples.target.tolist()


def test_iter_batches_yields_each_examples_weight_alongside_it(fixture_data):
    examples = RetrievalExamples(fixture_data.data_dir)
    # A weight derived from the target, so a misaligned weight would show.
    weights = examples.target.astype(np.float32) / 100

    batches = list(examples.iter_batches(batch_size=50, seed=1, sample_weights=weights))

    assert {len(batch) for batch in batches} == {4}
    assert sum(len(batch_weights) for *_, batch_weights in batches) == len(examples)
    for _, _, target, batch_weights in batches:
        assert batch_weights.dtype == torch.float32
        assert batch_weights.tolist() == pytest.approx((target.float() / 100).tolist())


def test_iter_batches_rejects_weights_of_another_length(fixture_data):
    examples = RetrievalExamples(fixture_data.data_dir)

    with pytest.raises(ValueError, match="sample_weights"):
        next(examples.iter_batches(batch_size=50, sample_weights=np.ones(3, dtype=np.float32)))


def write_retrieval_train(data_dir, purchase_days):
    """A minimal data dir whose ``retrieval_train`` has one example per purchase day."""
    paths = DataPaths(data_dir)
    paths.retrieval_train.mkdir(parents=True)
    n_rows = len(purchase_days)
    table = pa.table(
        {
            "customer_idx": [1] * n_rows,
            "hist": [[1]] * n_rows,
            "age_bucket": [0] * n_rows,
            "target": [2] * n_rows,
            "t_dat": purchase_days,
        }
    )
    pq.write_table(table, paths.retrieval_train / "part-00000.parquet")
    paths.metadata.write_text(json.dumps({"n_items": 2, "n_age_buckets": N_AGE_BUCKETS}))
    return paths.data_dir


def test_recency_weights_halve_every_half_life_before_the_window_end(tmp_path):
    end = date.fromisoformat(RETRIEVAL_TRAIN_WINDOW[1])
    days_before = [0, 30, 60, -3]
    examples = RetrievalExamples(
        write_retrieval_train(tmp_path, [end - timedelta(days=days) for days in days_before])
    )

    weights = examples.recency_weights(half_life_days=30.0)

    # A purchase after the window end is clamped to the end.
    assert examples.days_before_end.tolist() == [0, 30, 60, 0]
    assert weights.dtype == np.float32
    assert weights.tolist() == pytest.approx([1.0, 0.5, 0.25, 1.0])
    assert examples.recency_weights(half_life_days=None) is None


@pytest.mark.parametrize("half_life_days", [0.0, -7.0])
def test_recency_weights_reject_non_positive_half_life(tmp_path, half_life_days):
    end = date.fromisoformat(RETRIEVAL_TRAIN_WINDOW[1])
    examples = RetrievalExamples(write_retrieval_train(tmp_path, [end]))

    with pytest.raises(ValueError, match="half_life_days"):
        examples.recency_weights(half_life_days)


def test_iter_batches_drop_last_skips_the_partial_batch(fixture_data):
    examples = RetrievalExamples(fixture_data.data_dir)

    sizes = [len(target) for *_, target in examples.iter_batches(batch_size=50, drop_last=True)]

    assert len(examples) % 50 != 0
    assert sizes == [50] * (len(examples) // 50)


def test_item_catalog_is_dense_and_matches_items_table(fixture_data):
    rows = pq.read_table(fixture_data.items).to_pylist()
    cats_by_item = {row["item_idx"]: [row[col] for col in ITEM_CAT_IDX_COLS] for row in rows}

    item_ids, item_cats = load_item_catalog(fixture_data.data_dir)

    assert item_ids.tolist() == list(range(1, len(rows) + 1))
    assert item_cats.tolist() == [cats_by_item[item] for item in item_ids.tolist()]


@pytest.fixture(scope="module")
def trained(fixture_data, tmp_path_factory):
    """Two CPU epochs on the fixture data, tracked in a throwaway MLflow SQLite DB."""
    root = tmp_path_factory.mktemp("retrieval_training")
    with mlflow_sandbox(root) as tracking_uri:
        summary = train_retrieval(
            fixture_data.data_dir,
            root / "model",
            FIXTURE_CONFIG,
            tracking_uri=tracking_uri,
            register_model_name=REGISTERED_NAME,
        )
        yield {"summary": summary, "output_dir": root / "model", "tracking_uri": tracking_uri}


def test_training_reports_val_metrics_for_each_epoch_and_the_best(trained):
    summary = trained["summary"]
    history = summary["history"]
    best = history[summary["best_epoch"] - 1]
    ranked = [(record["val_recall_at_100"], record["val_ndcg_at_10"]) for record in history]

    assert [record["epoch"] for record in history] == [1, 2]
    assert all(math.isfinite(record["train_loss"]) for record in history)
    assert all(
        0.0 <= record[name] <= 1.0
        for record in history
        for name in ("val_recall_at_100", "val_ndcg_at_10")
    )
    assert (best["val_recall_at_100"], best["val_ndcg_at_10"]) == max(ranked)
    assert summary["best_val_recall_at_100"] == best["val_recall_at_100"]
    assert summary["best_val_ndcg_at_10"] == best["val_ndcg_at_10"]


def test_training_exports_serving_artifacts_from_best_checkpoint(trained, fixture_data):
    output_dir = trained["output_dir"]
    n_items = json.loads(fixture_data.metadata.read_text())["n_items"]

    item_vecs = np.load(output_dir / "item_vecs.npy")
    index = load_faiss_index(output_dir / "faiss_flat.index")
    _, user_tower_config = load_user_tower_artifact(output_dir / "user_tower.pt")
    export_metrics = json.loads((output_dir / "export_metrics.json").read_text())["metrics"]

    assert item_vecs.shape == (n_items, FIXTURE_CONFIG.dim)
    assert item_vecs.dtype == np.float32
    assert np.allclose(np.linalg.norm(item_vecs, axis=1), 1.0, atol=1e-5)
    assert index.ntotal == n_items
    assert user_tower_config["hist_len"] == FIXTURE_CONFIG.hist_len
    assert export_metrics["recall@100"] == pytest.approx(
        trained["summary"]["best_val_recall_at_100"]
    )
    assert export_metrics["ndcg@10"] == pytest.approx(trained["summary"]["best_val_ndcg_at_10"])


def test_training_logs_params_metrics_and_artifacts_to_mlflow(trained):
    client = mlflow.MlflowClient(tracking_uri=trained["tracking_uri"])
    run_id = trained["summary"]["mlflow_run_id"]

    run = client.get_run(run_id)
    loss_steps = [metric.step for metric in client.get_metric_history(run_id, "train_loss")]
    artifacts = {artifact.path for artifact in client.list_artifacts(run_id, "retrieval")}

    assert run.info.status == "FINISHED"
    assert run.data.params["temperature"] == str(FIXTURE_CONFIG.temperature)
    assert run.data.params["use_logq"] == "True"
    assert run.data.params["n_train_examples"] == str(trained["summary"]["n_train_examples"])
    assert run.data.params["git_commit"]
    assert sorted(loss_steps) == [1, 2]
    assert run.data.metrics["best_val_recall_at_100"] == pytest.approx(
        trained["summary"]["best_val_recall_at_100"]
    )
    assert run.data.metrics["best_epoch"] == trained["summary"]["best_epoch"]
    assert {
        "retrieval/best_checkpoint.pt",
        "retrieval/user_tower.pt",
        "retrieval/item_vecs.npy",
        "retrieval/faiss_flat.index",
    } <= artifacts


def test_training_registers_a_loadable_retriever(trained):
    client = mlflow.MlflowClient(tracking_uri=trained["tracking_uri"])
    version = trained["summary"]["registered_model_version"]
    mlflow.set_tracking_uri(trained["tracking_uri"])

    model_version = client.get_model_version(REGISTERED_NAME, version)
    retriever = mlflow.pyfunc.load_model(f"models:/{REGISTERED_NAME}/{version}")
    predictions = retriever.predict(pd.DataFrame({"hist": [[3, 5, 7]], "age_bucket": [2]}))

    assert model_version.run_id == trained["summary"]["mlflow_run_id"]
    assert model_version.status == "READY"
    assert len(predictions) == 1
    assert len(predictions["item_idxs"][0]) == len(set(predictions["item_idxs"][0])) > 0
    assert 0 not in predictions["item_idxs"][0]


def test_cold_start_customers_get_popular_items_instead_of_two_tower(trained, fixture_data):
    snapshot = fixture_data.snapshot("val")
    with_history = {
        row["customer_idx"]
        for row in pq.read_table(snapshot.user_history).to_pylist()
        if row["hist"]
    }
    split = load_eval_split(fixture_data.data_dir, "val")
    cold_start = set(split.ground_truth) - with_history
    user_tower, config = load_user_tower_artifact(trained["output_dir"] / "user_tower.pt")
    index = load_faiss_index(trained["output_dir"] / "faiss_flat.index")
    user_ages = load_user_ages(fixture_data.data_dir)

    two_tower = retrieve_two_tower_scores(
        user_tower,
        index,
        split.user_histories,
        user_ages,
        split.ground_truth,
        k=100,
        hist_len=config["hist_len"],
    )
    served = retrieve_for_customers(
        user_tower,
        index,
        split.user_histories,
        user_ages,
        split.ground_truth,
        split.popular_items,
        k=100,
        hist_len=config["hist_len"],
    )

    assert cold_start
    assert set(two_tower) == set(split.ground_truth) - cold_start
    assert set(served) == set(split.ground_truth)
    for customer in cold_start:
        items, scores = served[customer]
        assert items == split.popular_items[:100]
        assert all(math.isnan(score) for score in scores)
    for customer, pairs in two_tower.items():
        items, scores = served[customer]
        assert items == [item for item, _ in pairs]
        assert len(set(items)) == index.ntotal and 0 not in items
        assert scores == sorted(scores, reverse=True)


def test_export_cli_reproduces_val_metrics_and_benchmarks_hnsw(trained, fixture_data, tmp_path):
    export_main(
        [
            "--checkpoint",
            str(trained["output_dir"] / "best_checkpoint.pt"),
            "--data-dir",
            str(fixture_data.data_dir),
            "--output-dir",
            str(tmp_path),
            "--benchmark-hnsw",
        ]
    )

    report = json.loads((tmp_path / "export_metrics.json").read_text())
    benchmark = report["hnsw_benchmark"]
    assert report["metrics"]["recall@100"] == pytest.approx(
        trained["summary"]["best_val_recall_at_100"]
    )
    assert benchmark["flat"]["recall@100"] == pytest.approx(report["metrics"]["recall@100"])
    assert 0.0 <= benchmark["hnsw"]["recall@100"] <= 1.0
    assert 0.0 <= benchmark["hnsw"]["recall_vs_exact"] <= 1.0
    assert all(
        0.0 < benchmark[name]["mean_latency_ms"] <= benchmark[name]["p95_latency_ms"]
        for name in ("flat", "hnsw")
    )
    assert {path.name for path in tmp_path.iterdir()} >= {
        "item_vecs.npy",
        "faiss_flat.index",
        "user_tower.pt",
    }


def test_training_cli_with_recency_pooling_and_loss_weights_exports_a_recency_model(
    fixture_data, tmp_path
):
    output_dir = tmp_path / "model"

    with mlflow_sandbox(tmp_path) as tracking_uri:
        train_main(
            [
                *("--data-dir", str(fixture_data.data_dir), "--output-dir", str(output_dir)),
                *("--dim", "8", "--batch-size", "32", "--epochs", "1", "--device", "cpu"),
                *("--recency-decay", "0.85", "--recency-half-life-days", "90"),
                *("--tracking-uri", tracking_uri),
            ]
        )
        summary = json.loads((output_dir / "train_summary.json").read_text())
        params = mlflow.MlflowClient(tracking_uri).get_run(summary["mlflow_run_id"]).data.params

    _, extra = load_checkpoint(output_dir / "best_checkpoint.pt")
    user_tower, tower_config = load_user_tower_artifact(output_dir / "user_tower.pt")
    assert math.isfinite(summary["history"][0]["train_loss"])
    assert (params["recency_decay"], params["recency_half_life_days"]) == ("0.85", "90.0")
    assert (extra["recency_decay"], extra["recency_half_life_days"]) == (0.85, 90.0)
    assert user_tower.recency_decay == tower_config["recency_decay"] == 0.85
    assert 0.0 <= summary["export_metrics"]["recall@100"] <= 1.0


def test_sweep_logs_each_variant_and_exports_the_best(fixture_data, tmp_path):
    base = TrainConfig(dim=8, batch_size=32, epochs=1, device="cpu")
    output_dir = tmp_path / "sweep"

    with mlflow_sandbox(tmp_path) as tracking_uri:
        result = run_sweep(
            fixture_data.data_dir,
            output_dir,
            base,
            grid={"temperature": (base.temperature, 0.1)},
            tracking_uri=tracking_uri,
        )
        runs = mlflow.MlflowClient(tracking_uri).search_runs(
            [mlflow.get_experiment_by_name("retrieval").experiment_id]
        )

    parent = next(run for run in runs if run.info.run_name == "sweep")
    children = {
        run.info.run_name
        for run in runs
        if run.data.tags.get("mlflow.parentRunId") == parent.info.run_id
    }
    best_recall = max(run["best_val_recall_at_100"] for run in result["runs"])
    assert [run["name"] for run in result["runs"]] == ["base", "temperature-0.1"]
    assert children == {"base", "temperature-0.1"}
    assert result["best_val_recall_at_100"] == best_recall
    assert (output_dir / "best_checkpoint.pt").read_bytes() == (
        output_dir / "runs" / result["best_run"] / "best_checkpoint.pt"
    ).read_bytes()


def test_search_index_is_safe_from_worker_threads_on_large_catalog():
    rng = np.random.default_rng(7)
    item_vecs = unit_rows(rng, 20_000, 32)
    query = unit_rows(rng, 1, 32)
    index = build_flat_index(item_vecs)
    expected_scores, expected_items = search_index(index, query, k=10)

    def run_query(_: int) -> tuple[np.ndarray, np.ndarray]:
        return search_index(index, query, k=10)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run_query, range(8)))

    for scores, items in results:
        np.testing.assert_array_equal(items, expected_items)
        np.testing.assert_allclose(scores, expected_scores)
