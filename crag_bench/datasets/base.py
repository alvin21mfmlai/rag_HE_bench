"""Retrieval dataset container and registry (Sec. 6.1 / 6.2 -- benchmark ladder).

A :class:`RetrievalDataset` is the small, backend-agnostic carrier the RAG pipeline
(Level 3) and the utility metrics (recall@k, nDCG, MRR -- Sec. 6.3, Group 3) consume.
It holds a document corpus, a set of queries, the relevance judgements (``qrels``), and
optional pre-computed dense embeddings for the documents and queries.

Datasets are obtained through a small registry: each dataset id maps to a *loader*
callable so the runner can resolve ``"synthetic"``, ``"scifact"``, ``"msmarco"`` ... by
name. Real-corpus loaders (BEIR / MS MARCO / NQ) live in sibling modules and register
themselves on import; every one degrades gracefully to a similarly-sized synthetic
dataset when its optional dependency (``ir_datasets`` / HF ``datasets``) is missing, so
``import crag_bench`` never fails for want of an optional package.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set, Tuple

import numpy as np

from ..utils.seed import rng


# --------------------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------------------
DATASET_REGISTRY: Dict[str, Callable[..., "RetrievalDataset"]] = {}


def register(name: str) -> Callable[[Callable[..., "RetrievalDataset"]],
                                     Callable[..., "RetrievalDataset"]]:
    """Decorator registering a dataset *loader* under ``name`` in :data:`DATASET_REGISTRY`.

    The wrapped callable must accept keyword arguments and return a
    :class:`RetrievalDataset`. Re-registration overwrites the previous loader so a real
    loader can transparently replace a synthetic placeholder if its dependency appears.
    """

    def _decorator(loader: Callable[..., "RetrievalDataset"]) -> Callable[..., "RetrievalDataset"]:
        DATASET_REGISTRY[name] = loader
        return loader

    return _decorator


# --------------------------------------------------------------------------------------
# Dataset container
# --------------------------------------------------------------------------------------
@dataclass
class RetrievalDataset:
    """A dense-retrieval dataset: corpus, queries, relevance judgements, embeddings.

    Attributes:
        name        -- dataset id (e.g. ``"synthetic"``, ``"scifact"``).
        corpus      -- list of ``(doc_id, text)`` tuples (document order is canonical;
                       row ``i`` of :attr:`doc_emb` corresponds to ``corpus[i]``).
        queries     -- list of ``(query_id, text)`` tuples (row ``i`` of :attr:`query_emb`
                       corresponds to ``queries[i]``).
        qrels       -- mapping ``query_id -> set(relevant doc_id)``.
        doc_emb     -- ``(num_docs, d)`` float array of (unit) document embeddings, or None.
        query_emb   -- ``(num_queries, d)`` float array of (unit) query embeddings, or None.
    """

    name: str
    corpus: List[Tuple[str, str]] = field(default_factory=list)
    queries: List[Tuple[str, str]] = field(default_factory=list)
    qrels: Dict[str, Set[str]] = field(default_factory=dict)
    doc_emb: Optional[np.ndarray] = None
    query_emb: Optional[np.ndarray] = None

    # -- shape views ------------------------------------------------------------------
    @property
    def num_docs(self) -> int:
        return len(self.corpus)

    @property
    def num_queries(self) -> int:
        return len(self.queries)

    @property
    def dim(self) -> Optional[int]:
        """Embedding dimension if embeddings are present, else None."""
        if self.doc_emb is not None and self.doc_emb.ndim == 2:
            return int(self.doc_emb.shape[1])
        if self.query_emb is not None and self.query_emb.ndim == 2:
            return int(self.query_emb.shape[1])
        return None

    # -- subsampling ------------------------------------------------------------------
    def subsample(self, n_docs: Optional[int] = None, n_queries: Optional[int] = None,
                  seed: int = 0) -> "RetrievalDataset":
        """Return a deterministic random subset with ``n_docs`` docs / ``n_queries`` queries.

        Relevant documents for any kept query are always retained (and counted toward the
        doc budget) so that recall@k stays well-defined on the subsample; the remaining
        doc budget is filled with random non-relevant documents. Embeddings, when present,
        are sliced consistently with the kept rows. ``None`` keeps the full dimension.
        """
        gen = rng(seed)

        # -- choose queries ----------------------------------------------------------
        q_indices = list(range(self.num_queries))
        if n_queries is not None and n_queries < len(q_indices):
            sel = gen.choice(len(q_indices), size=n_queries, replace=False)
            q_indices = sorted(int(i) for i in sel)
        kept_queries = [self.queries[i] for i in q_indices]
        kept_qids = {qid for qid, _ in kept_queries}

        # -- choose documents (force-keep relevant ones) -----------------------------
        doc_id_to_idx = {doc_id: i for i, (doc_id, _) in enumerate(self.corpus)}
        relevant_ids: Set[str] = set()
        for qid in kept_qids:
            relevant_ids.update(self.qrels.get(qid, set()))
        relevant_idx = sorted(doc_id_to_idx[d] for d in relevant_ids if d in doc_id_to_idx)

        all_doc_idx = list(range(self.num_docs))
        if n_docs is None or n_docs >= self.num_docs:
            d_indices = all_doc_idx
        else:
            relevant_set = set(relevant_idx)
            others = [i for i in all_doc_idx if i not in relevant_set]
            budget = max(0, n_docs - len(relevant_idx))
            if budget < len(others):
                pick = gen.choice(len(others), size=budget, replace=False)
                chosen_others = [others[int(i)] for i in pick]
            else:
                chosen_others = others
            d_indices = sorted(set(relevant_idx) | set(chosen_others))
            # If relevant docs alone exceed the budget the subsample simply keeps them all.

        kept_corpus = [self.corpus[i] for i in d_indices]
        kept_doc_ids = {doc_id for doc_id, _ in kept_corpus}

        # -- restrict qrels to surviving doc ids -------------------------------------
        new_qrels: Dict[str, Set[str]] = {}
        for qid, _ in kept_queries:
            rel = {d for d in self.qrels.get(qid, set()) if d in kept_doc_ids}
            new_qrels[qid] = rel

        new_doc_emb = self.doc_emb[d_indices] if self.doc_emb is not None else None
        new_query_emb = self.query_emb[q_indices] if self.query_emb is not None else None

        return RetrievalDataset(
            name=f"{self.name}[{len(kept_corpus)}d/{len(kept_queries)}q]",
            corpus=kept_corpus,
            queries=kept_queries,
            qrels=new_qrels,
            doc_emb=new_doc_emb,
            query_emb=new_query_emb,
        )

    # -- embeddings -------------------------------------------------------------------
    def ensure_embeddings(self, model: Optional[str] = None,
                          dim: Optional[int] = None) -> "RetrievalDataset":
        """Populate :attr:`doc_emb` / :attr:`query_emb` in place if missing; return self.

        When the corpus carries real text we embed it via
        :func:`crag_bench.datasets.embeddings.embed_texts` (which itself falls back to a
        deterministic hashing embedding when ``sentence_transformers`` / ``torch`` are
        unavailable). When the texts are synthetic placeholders (empty strings) we simply
        synthesize random unit vectors of dimension ``dim`` -- the geometry, not the
        tokens, is what drives the utility metrics. Existing embeddings are kept.
        """
        from .embeddings import DEFAULT_MODEL, default_dim, embed_corpus_queries

        def _is_placeholder(items: List[Tuple[str, str]]) -> bool:
            return not any(text.strip() for _, text in items)

        target_dim = dim or (self.dim if self.dim is not None else None)
        if target_dim is None:
            target_dim = default_dim(model) if model else default_dim(None)

        corpus_is_real = self.num_docs and not _is_placeholder(self.corpus)
        queries_is_real = self.num_queries and not _is_placeholder(self.queries)

        # Real text on either side: embed the corpus and the queries with a *shared* model
        # (essential for the corpus-aware LSA path so documents and queries are comparable).
        if (self.doc_emb is None or self.query_emb is None) and (corpus_is_real or queries_is_real):
            d_emb, q_emb = embed_corpus_queries(
                [t for _, t in self.corpus], [t for _, t in self.queries],
                model_name=model or DEFAULT_MODEL, dim=int(target_dim),
            )
            if self.doc_emb is None:
                self.doc_emb = d_emb
            if self.query_emb is None:
                self.query_emb = q_emb

        # Synthetic placeholders (empty texts): geometry-only random unit vectors.
        if self.doc_emb is None:
            self.doc_emb = _random_unit_vectors(self.num_docs, target_dim, seed=0)
        if self.query_emb is None:
            self.query_emb = _random_unit_vectors(self.num_queries, target_dim, seed=1)

        return self


def _random_unit_vectors(n: int, dim: int, seed: int = 0) -> np.ndarray:
    """Return ``(n, dim)`` L2-normalized Gaussian vectors (deterministic given ``seed``)."""
    if n <= 0:
        return np.zeros((0, dim), dtype=np.float64)
    gen = rng(seed)
    x = gen.standard_normal((n, dim))
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return (x / norms).astype(np.float64)
