"""MLflow models-from-code definition of the registered two-tower retriever.

``retrieval.train.register_retrieval_model`` logs this file; MLflow executes it to rebuild the
model whenever a registered version is loaded, so other modules must not import it.
"""

import mlflow
import numpy as np
import pandas as pd

from common.mapping import PADDING_ITEM_IDX
from retrieval.dataset import pad_histories
from retrieval.export import encode_users_batched, load_faiss_index, search_index
from retrieval.model import load_user_tower_artifact


class TwoTowerRetriever(mlflow.pyfunc.PythonModel):
    """Retrieval stage as a pyfunc: newest-first purchase histories -> top-``k`` ``item_idx``.

    Input rows need ``hist`` (newest-first ``item_idx`` list) and ``age_bucket``; output rows
    hold ``item_idxs`` and ``scores``, best first. ``k`` comes from the logged model config.
    Cold-start fallback is left to the caller.
    """

    def load_context(self, context: mlflow.pyfunc.PythonModelContext) -> None:
        self.k = int(context.model_config["k"])
        self.user_tower, config = load_user_tower_artifact(context.artifacts["user_tower"])
        self.hist_len = int(config["hist_len"])
        self.index = load_faiss_index(context.artifacts["faiss_index"])

    def predict(
        self,
        context: mlflow.pyfunc.PythonModelContext,
        model_input: pd.DataFrame,
        params: dict | None = None,
    ) -> pd.DataFrame:
        hist = pad_histories(model_input["hist"].tolist(), self.hist_len)
        ages = model_input["age_bucket"].to_numpy(dtype=np.int64)
        user_vecs = encode_users_batched(self.user_tower, hist, ages)
        scores, item_idxs = search_index(self.index, user_vecs, self.k)
        rows = zip(item_idxs, scores, item_idxs != PADDING_ITEM_IDX, strict=True)
        return pd.DataFrame(
            [(items[keep].tolist(), row_scores[keep].tolist()) for items, row_scores, keep in rows],
            columns=["item_idxs", "scores"],
        )


mlflow.models.set_model(TwoTowerRetriever())
