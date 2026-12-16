"""Two-tower retrieval: training data, model, FAISS export and the training CLI."""

import os
import sys

# The macOS PyTorch and faiss-cpu wheels each bundle their own libomp. Two OpenMP runtimes in
# one process only work when PyTorch's is loaded first, duplicates are allowed (otherwise the
# second runtime aborts with OMP Error #15) and FAISS stays single-threaded, which
# ``retrieval.export`` enforces. Any other combination segfaults.
if sys.platform == "darwin":
    _loaded = list(sys.modules)
    _faiss_loaded_first = "faiss" in _loaded and (
        "torch" not in _loaded or _loaded.index("faiss") < _loaded.index("torch")
    )
    if _faiss_loaded_first:
        raise ImportError(
            "faiss was imported before torch; on macOS import torch (or retrieval) first, "
            "otherwise their bundled OpenMP runtimes crash the process"
        )
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    import torch  # noqa: F401
