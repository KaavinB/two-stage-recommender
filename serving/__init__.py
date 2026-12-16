"""Online serving: the in-memory artifact store, the FastAPI app, latency profiling and load tests.

``retrieval`` is imported first so that, on macOS, PyTorch's OpenMP runtime loads before the ones
FAISS and XGBoost bring (see ``retrieval/__init__.py``) for every caller of ``serving``.
"""

import retrieval  # noqa: F401
