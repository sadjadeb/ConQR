"""ContrastiveQR pipeline: reformulate, retrieve, and evaluate queries.

The entry point is ``main.py`` at the repository root, which calls
:func:`contrastive_pipeline.cli.main`.
"""

from . import contrastive_qr as _cqr  # noqa: F401  — registers @register_method("contrastive_qr")
from .pipeline import run_pipeline

__all__ = ["run_pipeline"]
