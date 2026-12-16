"""Two-tower retrieval: training data, model, FAISS export and the training CLI."""

import os
import sys

# The macOS PyTorch, faiss-cpu and XGBoost wheels each bring their own libomp, and macOS merges
# the runtimes' weak C++ symbols, so whichever loads first serves calls from the others. Several
# OpenMP runtimes in one process only work when PyTorch's is loaded first, duplicates are
# allowed (otherwise the second runtime aborts with OMP Error #15) and FAISS and XGBoost stay
# single-threaded, which ``retrieval.export`` and ``ranking.train`` enforce. Any other
# combination segfaults or deadlocks.
if sys.platform == "darwin":
    _loaded = list(sys.modules)
    _loaded_before_torch = [
        name
        for name in ("faiss", "xgboost")
        if name in _loaded
        and ("torch" not in _loaded or _loaded.index(name) < _loaded.index("torch"))
    ]
    if _loaded_before_torch:
        raise ImportError(
            f"{' and '.join(_loaded_before_torch)} imported before torch; on macOS import torch "
            "(or retrieval) first, otherwise their bundled OpenMP runtimes crash the process"
        )
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    import torch  # noqa: F401
