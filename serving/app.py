"""FastAPI app serving two-stage recommendations.

Run: ``uvicorn serving.app:app --host 0.0.0.0 --port 8000``. At startup the app loads the bundle
in ``SERVING_BUNDLE_DIR`` (default ``artifacts/serving``). When ``MLFLOW_TRACKING_URI``,
``MLFLOW_RETRIEVAL_MODEL`` and ``MLFLOW_RANKER_MODEL`` are all set, it serves the bundle's
feature store with both models from the MLflow Model Registry instead, at the latest versions
unless ``MLFLOW_RETRIEVAL_VERSION`` or ``MLFLOW_RANKER_VERSION`` pin one.
"""

import os
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Query, Request
from pydantic import BaseModel

from serving.artifacts import ArtifactStore

DEFAULT_BUNDLE_DIR = "artifacts/serving"
MAX_K = 100


class RecommendationResponse(BaseModel):
    customer_id: str
    items: list[str]
    source: Literal["ranked", "popular"]


def load_store_from_env(environ: Mapping[str, str] | None = None) -> ArtifactStore:
    """The ``ArtifactStore`` the environment variables in the module docstring describe."""
    env = os.environ if environ is None else environ

    def setting(name: str) -> str | None:
        return env.get(name) or None

    bundle_dir = Path(setting("SERVING_BUNDLE_DIR") or DEFAULT_BUNDLE_DIR)
    retrieval_model = setting("MLFLOW_RETRIEVAL_MODEL")
    ranker_model = setting("MLFLOW_RANKER_MODEL")
    if retrieval_model is None and ranker_model is None:
        return ArtifactStore.load(bundle_dir)
    tracking_uri = setting("MLFLOW_TRACKING_URI")
    if retrieval_model is None or ranker_model is None or tracking_uri is None:
        raise ValueError(
            "serving registered models needs MLFLOW_TRACKING_URI, MLFLOW_RETRIEVAL_MODEL and "
            "MLFLOW_RANKER_MODEL; unset both model names to serve the bundle's own models"
        )
    return ArtifactStore.from_mlflow(
        bundle_dir,
        tracking_uri,
        retrieval_model,
        ranker_model,
        retrieval_version=setting("MLFLOW_RETRIEVAL_VERSION"),
        ranker_version=setting("MLFLOW_RANKER_VERSION"),
    )


def create_app(store: ArtifactStore | None = None) -> FastAPI:
    """The serving app; without a ``store`` it loads one from the environment at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.store = store if store is not None else load_store_from_env()
        yield

    app = FastAPI(title="Two-stage recommender", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    # A plain ``def`` endpoint runs in FastAPI's thread pool, so CPU-bound scoring never blocks
    # the event loop; the store is read-only and safe to share between those threads.
    @app.get("/recommend/{customer_id}", response_model=RecommendationResponse)
    def recommend(
        customer_id: str, request: Request, k: int = Query(default=10, ge=1, le=MAX_K)
    ) -> RecommendationResponse:
        result = request.app.state.store.recommend(customer_id, k)
        return RecommendationResponse(
            customer_id=customer_id, items=result.items, source=result.source
        )

    return app


app = create_app()
