"""Synthetic retrieval dataset with planted relevant documents (Sec. 6.1).

For the lower rungs of the benchmark ladder -- and as the universal fallback when a real
corpus loader's optional dependency is missing -- we need a dataset on which retrieval
*utility* (recall@k, nDCG, MRR -- Sec. 6.3, Group 3) is meaningful without any external
data or network access. :func:`make_synthetic` builds one by planting structure directly
in the embedding space:

  * documents are drawn around ``n_clusters`` cluster centres on the unit sphere;
  * each query is anchored to one cluster and its ``k_relevant`` relevant documents are
    placed *near the query vector* (same cluster, tight scatter) so an honest dense
    retriever recovers them at small k;
  * the relevance judgements (``qrels``) record exactly those planted documents.

Everything is unit-normalized so cosine similarity equals the inner product, matching the
CKKS similarity kernel (Sec. 5.2). All randomness flows through
:func:`crag_bench.utils.seed.rng`, so the dataset is fully deterministic given ``seed``.
"""

from __future__ import annotations

import numpy as np

from ..utils.seed import rng
from .base import RetrievalDataset, register


def _normalize(x: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization (rows of all-zeros are left untouched)."""
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return x / norms


def make_synthetic(
    D: int,
    d: int,
    n_queries: int = 20,
    k_relevant: int = 5,
    n_clusters: int = 10,
    seed: int = 0,
) -> RetrievalDataset:
    """Build a synthetic dense-retrieval dataset with planted relevant documents.

    Args:
        D           -- number of documents in the corpus (``|D|``).
        d           -- embedding dimension.
        n_queries   -- number of queries to generate.
        k_relevant  -- planted relevant documents per query (clamped to fit the corpus).
        n_clusters  -- number of latent topic clusters (>= 1).
        seed        -- RNG seed; identical seeds give byte-identical datasets.

    Returns:
        A :class:`RetrievalDataset` with ``doc_emb`` / ``query_emb`` filled (unit-norm) and
        ``qrels`` mapping each query id to the set of its planted relevant doc ids. The
        corpus/query texts are empty placeholders -- the geometry carries the signal.
    """
    gen = rng(seed)
    D = max(0, int(D))
    d = max(1, int(d))
    n_clusters = max(1, min(int(n_clusters), D if D else 1))
    n_queries = max(0, int(n_queries))
    k_relevant = max(0, int(k_relevant))

    # -- cluster centres on the unit sphere ------------------------------------------
    centers = _normalize(gen.standard_normal((n_clusters, d)))

    # Scatter controls: documents sit tightly around their centre; relevant docs sit even
    # closer to their query so they win the top-k under cosine similarity.
    doc_scatter = 0.35
    rel_scatter = 0.12
    query_scatter = 0.15

    # -- documents: assign each to a cluster, jitter around the centre ---------------
    if D > 0:
        doc_cluster = gen.integers(0, n_clusters, size=D)
        doc_vecs = centers[doc_cluster] + doc_scatter * gen.standard_normal((D, d))
        doc_vecs = _normalize(doc_vecs)
    else:
        doc_cluster = np.zeros((0,), dtype=int)
        doc_vecs = np.zeros((0, d), dtype=np.float64)

    # Bucket document indices by cluster so we can prefer same-cluster relevant docs.
    cluster_docs = {c: np.where(doc_cluster == c)[0] for c in range(n_clusters)}

    corpus = [(f"d{i}", "") for i in range(D)]
    queries = []
    qrels = {}

    query_vecs = np.zeros((n_queries, d), dtype=np.float64)
    k_eff = min(k_relevant, D)

    # Reserve a *disjoint* block of documents as each query's relevant set. Planting is then
    # stable: moving one query's relevant docs near that query never disturbs another query's
    # relevance (the earlier shared-pool approach overwrote docs across queries, depressing
    # recall for the first queries). If n_queries*k_eff exceeds D, later queries simply get
    # fewer relevant docs. The remaining documents act as distractors.
    if D > 0:
        reserved = gen.permutation(D)[: min(D, n_queries * k_eff)]
    else:
        reserved = np.array([], dtype=int)
    ptr = 0

    for qi in range(n_queries):
        qid = f"q{qi}"
        cluster = int(gen.integers(0, n_clusters))
        # Query vector: cluster centre plus a small jitter (the "intent").
        qvec = centers[cluster] + query_scatter * gen.standard_normal(d)
        qvec = _normalize(qvec[None, :])[0]
        query_vecs[qi] = qvec

        relevant_ids = set()
        take = int(min(k_eff, reserved.size - ptr)) if k_eff > 0 else 0
        block = reserved[ptr: ptr + take]
        ptr += take
        for idx in block:
            # Move each reserved doc to sit very close to the query (cosine ~0.99) so it
            # outranks the distractors and recall@k_relevant is ~1.0.
            planted = qvec + rel_scatter * gen.standard_normal(d)
            doc_vecs[int(idx)] = _normalize(planted[None, :])[0]
            relevant_ids.add(f"d{int(idx)}")
        queries.append((qid, ""))
        qrels[qid] = relevant_ids

    return RetrievalDataset(
        name="synthetic",
        corpus=corpus,
        queries=queries,
        qrels=qrels,
        doc_emb=doc_vecs,
        query_emb=query_vecs,
    )


@register("synthetic")
def _load_synthetic(
    D: int = 1000,
    d: int = 384,
    n_queries: int = 20,
    k_relevant: int = 5,
    n_clusters: int = 10,
    seed: int = 0,
    **_: object,
) -> RetrievalDataset:
    """Registry loader for the ``synthetic`` dataset id (see :func:`make_synthetic`)."""
    return make_synthetic(
        D=D, d=d, n_queries=n_queries, k_relevant=k_relevant,
        n_clusters=n_clusters, seed=seed,
    )
