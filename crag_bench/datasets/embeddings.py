"""Dense text embeddings with a graceful, dependency-free fallback (Sec. 6.1).

The benchmark needs document/query embeddings to drive the retrieval-utility metrics
(recall@k, nDCG, MRR -- Sec. 6.3, Group 3). Where a real sentence encoder is installed we
use it; everywhere else -- and the paper's reproducibility constraints demand the suite
runs on a bare Python/numpy install -- we fall back to a *deterministic hashing
embedding*. The fallback is not semantically meaningful but it is reproducible and
keeps the pipeline exercisable end-to-end without any network access or heavyweight
optional dependency, honouring the invariant that ``import crag_bench`` never fails.

On-disk caching keys each request by a hash of ``(model_name, texts)`` so repeated runs
(and repeated trials within a run) re-use the same ``.npy`` rather than re-encoding.
"""

from __future__ import annotations

import hashlib
import logging
import os
from typing import List, Optional, Sequence

import numpy as np

logger = logging.getLogger("crag_bench.datasets.embeddings")


# --------------------------------------------------------------------------------------
# Model-dimension table
# --------------------------------------------------------------------------------------
# Embedding dimensions for the encoders the paper's pipeline is exercised with. Anything
# unknown defaults to 768 (the BERT-base family dimension).
_MODEL_DIMS = {
    "sentence-transformers/all-minilm-l6-v2": 384,
    "sentence-transformers/all-minilm-l12-v2": 384,
    "sentence-transformers/all-mpnet-base-v2": 768,
    "sentence-transformers/multi-qa-minilm-l6-cos-v1": 384,
    "sentence-transformers/msmarco-distilbert-base-v3": 768,
    "intfloat/e5-base-v2": 768,
    "intfloat/e5-small-v2": 384,
    "bert-base-uncased": 768,
}

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_DIM = 768


def default_dim(model_name: Optional[str] = None) -> int:
    """Return the embedding dimension for ``model_name`` (384 for MiniLM, 768 default)."""
    if not model_name:
        return _MODEL_DIMS.get(DEFAULT_MODEL.lower(), DEFAULT_DIM)
    key = model_name.lower()
    if key in _MODEL_DIMS:
        return _MODEL_DIMS[key]
    # Heuristic for unseen ids: MiniLM-family encoders are 384-dim.
    if "minilm" in key or "-small" in key or "e5-small" in key:
        return 384
    return DEFAULT_DIM


# --------------------------------------------------------------------------------------
# Caching
# --------------------------------------------------------------------------------------
def _cache_key(model_name: str, texts: Sequence[str]) -> str:
    """Stable content hash of ``(model_name, texts)`` used as the cache filename stem."""
    h = hashlib.sha256()
    h.update(model_name.encode("utf-8"))
    h.update(b"\x00")
    h.update(str(len(texts)).encode("utf-8"))
    for t in texts:
        h.update(b"\x00")
        h.update(t.encode("utf-8", errors="replace"))
    return h.hexdigest()[:24]


# --------------------------------------------------------------------------------------
# Deterministic hashing-embedding fallback
# --------------------------------------------------------------------------------------
def _hashing_embedding(texts: Sequence[str], dim: int) -> np.ndarray:
    """Deterministic bag-of-hashed-tokens embedding, L2-normalized.

    Each whitespace token is hashed (SHA-256) into a bucket in ``[0, dim)`` with a signed
    contribution, giving a stable, collision-tolerant feature-hashing vector. The result
    is purely a function of the text and ``dim`` -- no randomness, no global state -- so it
    is fully reproducible and requires no optional dependency.
    """
    out = np.zeros((len(texts), dim), dtype=np.float64)
    for i, text in enumerate(texts):
        tokens = text.lower().split()
        if not tokens:
            # Hash the whole (possibly empty) string so distinct empties stay distinct.
            tokens = [text.lower()]
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8", errors="replace")).digest()
            bucket = int.from_bytes(digest[:8], "little") % dim
            sign = 1.0 if (digest[8] & 1) else -1.0
            out[i, bucket] += sign
        norm = np.linalg.norm(out[i])
        if norm > 0.0:
            out[i] /= norm
    return out


# --------------------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------------------
def embed_texts(
    texts: Sequence[str],
    model_name: str = DEFAULT_MODEL,
    batch_size: int = 64,
    cache_dir: str = "results/emb_cache",
) -> np.ndarray:
    """Embed ``texts`` into an ``(N, dim)`` float array, caching to disk.

    Tries ``sentence_transformers`` (which pulls in ``torch``); on any failure -- the
    package is missing, the model cannot be downloaded, or inference errors -- it logs a
    warning and falls back to the deterministic hashing embedding of dimension
    ``default_dim(model_name)``. Results are cached as ``.npy`` keyed by a hash of
    ``(model_name, texts)``; the cache is consulted before any encoder is loaded so the
    fallback path is also cached and reproducible.
    """
    texts = list(texts)
    dim = default_dim(model_name)
    if not texts:
        return np.zeros((0, dim), dtype=np.float64)

    # -- cache lookup ----------------------------------------------------------------
    cache_path = None
    if cache_dir:
        try:
            os.makedirs(cache_dir, exist_ok=True)
            cache_path = os.path.join(cache_dir, f"{_cache_key(model_name, texts)}.npy")
            if os.path.exists(cache_path):
                return np.load(cache_path)
        except Exception as exc:  # pragma: no cover - cache is best-effort
            logger.warning("Embedding cache unavailable (%s); recomputing.", exc)
            cache_path = None

    emb = _encode_with_sentence_transformers(texts, model_name, batch_size)
    if emb is None:
        logger.warning(
            "sentence_transformers/torch unavailable or model load failed for '%s'; "
            "falling back to deterministic hashing embedding (dim=%d).",
            model_name, dim,
        )
        emb = _hashing_embedding(texts, dim)

    emb = np.asarray(emb, dtype=np.float64)

    # -- cache store -----------------------------------------------------------------
    if cache_path is not None:
        try:
            np.save(cache_path, emb)
        except Exception as exc:  # pragma: no cover - cache is best-effort
            logger.warning("Could not write embedding cache %s (%s).", cache_path, exc)

    return emb


def embed_corpus_queries(
    corpus_texts: Sequence[str],
    query_texts: Sequence[str],
    model_name: str = DEFAULT_MODEL,
    dim: int = 384,
    cache_dir: str = "results/emb_cache",
) -> "tuple[np.ndarray, np.ndarray]":
    """Embed a corpus and its queries with a *shared* model; return ``(doc_emb, query_emb)``.

    Retrieval quality requires the documents and queries to live in the *same* embedding
    space. We pick the best available real encoder, in order:

    1. **sentence-transformers** (dense neural, needs a working ``torch``) -- corpus and
       queries are encoded independently by the same pretrained model.
    2. **scikit-learn LSA** (TF-IDF + Truncated SVD) -- a torch-free, offline, deterministic
       dense retriever: the TF-IDF vocabulary and SVD basis are *fit on the corpus* and the
       queries are projected with the same fitted model (classical latent-semantic indexing).
    3. **deterministic hashing** -- last-resort lexical fallback (no semantics).

    The result is L2-normalized to ``dim`` columns and cached on disk keyed by the corpus +
    query content and ``dim``. This is the path :meth:`RetrievalDataset.ensure_embeddings`
    uses for real corpora so recall@k / nDCG / MRR are meaningful (Sec. 6.3, Group 3).
    """
    corpus_texts = list(corpus_texts)
    query_texts = list(query_texts)

    # -- cache lookup (keyed by both corpora + dim) ----------------------------------
    cache_doc = cache_qry = None
    if cache_dir:
        try:
            os.makedirs(cache_dir, exist_ok=True)
            key = hashlib.sha256(
                (_cache_key(model_name, corpus_texts) + "|" +
                 _cache_key(model_name, query_texts) + f"|d{dim}").encode()
            ).hexdigest()[:24]
            cache_doc = os.path.join(cache_dir, f"cq_{key}_doc.npy")
            cache_qry = os.path.join(cache_dir, f"cq_{key}_qry.npy")
            if os.path.exists(cache_doc) and os.path.exists(cache_qry):
                return np.load(cache_doc), np.load(cache_qry)
        except Exception:  # pragma: no cover - cache best-effort
            cache_doc = cache_qry = None

    # 1) sentence-transformers (shared pretrained model)
    d_emb = _encode_with_sentence_transformers(corpus_texts, model_name, 64)
    if d_emb is not None:
        q_emb = _encode_with_sentence_transformers(query_texts, model_name, 64)
    else:
        # 2) sklearn LSA, or 3) hashing
        pair = _lsa_embed(corpus_texts, query_texts, dim)
        if pair is None:
            logger.warning("No real encoder available; using deterministic hashing embedding.")
            d_emb = _hashing_embedding(corpus_texts, dim)
            q_emb = _hashing_embedding(query_texts, dim)
        else:
            d_emb, q_emb = pair

    d_emb = np.asarray(d_emb, dtype=np.float64)
    q_emb = np.asarray(q_emb, dtype=np.float64)
    if cache_doc:
        try:
            np.save(cache_doc, d_emb)
            np.save(cache_qry, q_emb)
        except Exception:  # pragma: no cover
            pass
    return d_emb, q_emb


def _lsa_embed(
    corpus_texts: List[str], query_texts: List[str], dim: int
) -> "Optional[tuple[np.ndarray, np.ndarray]]":
    """TF-IDF + Truncated SVD (LSA): fit on the corpus, project queries with the same model.

    Returns ``(doc_emb, query_emb)`` L2-normalized to ``dim`` columns, or ``None`` if
    scikit-learn is unavailable. The SVD rank is capped to the feasible range and the result
    is zero-padded to ``dim`` so the embedding dimension matches the workload's ``d``.
    """
    try:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import normalize
    except Exception:
        return None
    if not corpus_texts:
        return (np.zeros((0, dim)), _hashing_embedding(query_texts, dim))
    try:
        vec = TfidfVectorizer(stop_words="english", max_features=50000, sublinear_tf=True)
        X = vec.fit_transform(corpus_texts)                 # (D, V) sparse
        Q = vec.transform(query_texts) if query_texts else None
        k = int(max(2, min(dim, X.shape[1] - 1, X.shape[0] - 1)))
        svd = TruncatedSVD(n_components=k, random_state=0)
        Xs = svd.fit_transform(X)                            # (D, k)
        Qs = svd.transform(Q) if Q is not None else np.zeros((0, k))
        if k < dim:                                          # pad to the requested dimension
            Xs = np.pad(Xs, ((0, 0), (0, dim - k)))
            Qs = np.pad(Qs, ((0, 0), (0, dim - k)))
        logger.info("LSA (TF-IDF+SVD) embeddings: D=%d, queries=%d, rank=%d, dim=%d.",
                    X.shape[0], len(query_texts), k, dim)
        return normalize(Xs).astype(np.float64), normalize(Qs).astype(np.float64)
    except Exception as exc:  # pragma: no cover
        logger.warning("LSA embedding failed (%s); falling back to hashing.", exc)
        return None


def _encode_with_sentence_transformers(
    texts: List[str], model_name: str, batch_size: int
) -> Optional[np.ndarray]:
    """Try to encode with sentence-transformers; return None on any failure."""
    try:
        import torch  # noqa: F401  (sentence_transformers needs torch; surface its absence)
        from sentence_transformers import SentenceTransformer
    except Exception:
        return None
    try:
        model = SentenceTransformer(model_name)
        vecs = model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float64)
    except Exception as exc:  # pragma: no cover - network/model errors
        logger.warning("SentenceTransformer encode failed for '%s' (%s).", model_name, exc)
        return None
