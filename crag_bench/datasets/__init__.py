"""Retrieval datasets for the confidential-RAG benchmark (Sec. 6.1).

This package exposes the :class:`RetrievalDataset` container, the dataset
:data:`DATASET_REGISTRY` (id -> loader), the synthetic-dataset factory
:func:`make_synthetic`, and the :func:`load_dataset` resolver used by the runner.

Importing this package registers every available loader. The synthetic loader is always
present; the real-corpus loaders (BEIR / MS MARCO / NQ) register themselves when their
sibling modules import cleanly and otherwise leave a synthetic fallback in place. The
imports are guarded so that ``import crag_bench`` never fails because an optional data
dependency (``ir_datasets`` / HF ``datasets``) is missing.
"""

from __future__ import annotations

from typing import Any

from .base import DATASET_REGISTRY, RetrievalDataset, register
from .embeddings import default_dim, embed_texts
from .synthetic import make_synthetic

# Register the optional real-corpus loaders if their modules import cleanly. These
# modules are themselves expected to fall back to synthetic data at *load* time when an
# optional dependency is missing, but we still guard the import here so a missing sibling
# module never breaks ``import crag_bench``.
for _mod in ("beir", "msmarco", "nq"):
    try:  # pragma: no cover - presence depends on which sibling modules exist
        __import__(f"{__name__}.{_mod}")
    except Exception:
        pass


def load_dataset(name: str, **kw: Any) -> RetrievalDataset:
    """Resolve a dataset by ``name`` via :data:`DATASET_REGISTRY` and call its loader.

    Extra keyword arguments are forwarded to the loader (e.g. ``D``, ``d``, ``seed`` for
    the synthetic dataset, or ``subsample`` sizes for real corpora). Unknown ids raise a
    :class:`KeyError` listing the registered ids.
    """
    if name not in DATASET_REGISTRY:
        known = ", ".join(sorted(DATASET_REGISTRY)) or "<none>"
        raise KeyError(f"Unknown dataset id {name!r}; registered ids: {known}")
    return DATASET_REGISTRY[name](**kw)


__all__ = [
    "RetrievalDataset",
    "DATASET_REGISTRY",
    "load_dataset",
    "make_synthetic",
    "embed_texts",
    "default_dim",
    "register",
]
