"""FastAPI app serving two-stage recommendations.

Run: ``uvicorn serving.app:app --host 0.0.0.0 --port 8000``. At startup the app loads the bundle
in ``SERVING_BUNDLE_DIR`` (default ``artifacts/serving``). When ``MLFLOW_TRACKING_URI``,
``MLFLOW_RETRIEVAL_MODEL`` and ``MLFLOW_RANKER_MODEL`` are all set, it serves the bundle's
feature store with both models from the MLflow Model Registry instead, at the latest versions
unless ``MLFLOW_RETRIEVAL_VERSION`` or ``MLFLOW_RANKER_VERSION`` pin one.

Endpoints: ``GET /recommend/{customer_id}?k=10[&include_timings=true][&include_metadata=true]``,
``GET /customers/sample?limit=12`` and ``GET /health``. ``GET /`` serves the "Next Week's Bag"
site in ``docs/`` (the same files GitHub Pages hosts), with each of its static files at its
path below ``docs/``; without ``docs/index.html`` it serves the self-contained demo page.
"""

import os
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Query, Request
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from serving.artifacts import MAX_SAMPLE_CUSTOMERS, ArtifactStore

DEFAULT_BUNDLE_DIR = "artifacts/serving"
MAX_K = 100
DEFAULT_SAMPLE_LIMIT = 12
DEMO_PAGE = Path(__file__).with_name("demo.html")
SITE_DIR = Path(__file__).resolve().parents[1] / "docs"
SITE_INDEX = "index.html"
# Media type of every site file type that is served; anything else in ``docs/`` stays private.
# Spelled out because ``mimetypes`` differs by platform (python:3.11-slim lacks woff2).
SITE_MEDIA_TYPES: dict[str, str] = {
    ".css": "text/css",
    ".js": "text/javascript",
    ".json": "application/json",
    ".png": "image/png",
    ".svg": "image/svg+xml",
    ".txt": "text/plain",
    ".webp": "image/webp",
    ".woff2": "font/woff2",
}


class ItemDetail(BaseModel):
    """Display fields of one article; ``price_display`` is its mean price in the snapshot as a
    retail price such as ``$29.99``. Fields the bundle does not know are left out."""

    article_id: str
    prod_name: str | None = None
    product_type_name: str | None = None
    colour_group_name: str | None = None
    graphical_appearance_name: str | None = None
    department_name: str | None = None
    index_group_name: str | None = None
    detail_desc: str | None = None
    price_display: str | None = None


class RecommendationResponse(BaseModel):
    """``timings_ms`` holds the latency of every request step that ran plus ``total``;
    ``item_details`` holds one entry per article of ``items``, in the same order. Both are left
    out of the response unless requested."""

    customer_id: str
    items: list[str]
    source: Literal["ranked", "popular"]
    timings_ms: dict[str, float] | None = None
    item_details: list[ItemDetail] | None = None


class CustomerSample(BaseModel):
    warm: list[str]
    cold_start: list[str]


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


def site_assets(site_dir: Path) -> dict[str, Path]:
    """URL path -> file of every static site file under ``site_dir`` with a served suffix."""
    if not site_dir.is_dir():
        return {}
    return {
        path.relative_to(site_dir).as_posix(): path
        for path in sorted(site_dir.rglob("*"))
        if path.is_file() and path.suffix in SITE_MEDIA_TYPES
    }


def _file_endpoint(path: Path) -> Callable[[], FileResponse]:
    media_type = SITE_MEDIA_TYPES[path.suffix]

    def serve_file() -> FileResponse:
        return FileResponse(path, media_type=media_type)

    return serve_file


def create_app(store: ArtifactStore | None = None, site_dir: Path = SITE_DIR) -> FastAPI:
    """The serving app; without a ``store`` it loads one from the environment at startup.

    ``GET /`` serves ``site_dir/index.html`` (or the demo page when it is missing) and each
    site file found at creation gets its own exact route, so unknown paths still 404 as before.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.store = store if store is not None else load_store_from_env()
        yield

    app = FastAPI(title="Two-stage recommender", lifespan=lifespan)
    site_index = Path(site_dir) / SITE_INDEX
    home_page = (site_index if site_index.is_file() else DEMO_PAGE).read_text(encoding="utf-8")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def home() -> HTMLResponse:
        return HTMLResponse(home_page)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/customers/sample", response_model=CustomerSample)
    def sample_customers(
        request: Request,
        limit: int = Query(default=DEFAULT_SAMPLE_LIMIT, ge=1, le=MAX_SAMPLE_CUSTOMERS),
    ) -> CustomerSample:
        return CustomerSample(**request.app.state.store.sample_customer_ids(limit))

    # A plain ``def`` endpoint runs in FastAPI's thread pool, so CPU-bound scoring never blocks
    # the event loop; the store is read-only and safe to share between those threads.
    @app.get(
        "/recommend/{customer_id}",
        response_model=RecommendationResponse,
        response_model_exclude_none=True,
    )
    def recommend(
        customer_id: str,
        request: Request,
        k: int = Query(default=10, ge=1, le=MAX_K),
        include_timings: bool = Query(default=False),
        include_metadata: bool = Query(default=False),
    ) -> RecommendationResponse:
        store = request.app.state.store
        result = store.recommend(customer_id, k)
        item_details = (
            [ItemDetail(**details) for details in store.item_details(result.items)]
            if include_metadata
            else None
        )
        return RecommendationResponse(
            customer_id=customer_id,
            items=result.items,
            source=result.source,
            timings_ms=result.timings_ms if include_timings else None,
            item_details=item_details,
        )

    # Registered after the API so an API route always wins a path both would match.
    for url_path, path in site_assets(Path(site_dir)).items():
        app.add_api_route(
            f"/{url_path}",
            _file_endpoint(path),
            methods=["GET"],
            include_in_schema=False,
            name=f"site:{url_path}",
        )

    return app


app = create_app()
