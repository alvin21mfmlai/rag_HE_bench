"""Utility / quality metric helpers (paper Sec. 6.3, metric group 3).

These pure functions quantify how faithfully a confidential pipeline reproduces the
plaintext reference, along the two axes the paper reports:

  * **Retrieval quality** -- ``recall_at_k``, ``ndcg_at_k``, ``mrr`` over (retrieved,
    relevant) id sequences/sets, and ``topk_set_agreement`` / ``kendall_tau`` /
    ``spearman`` measuring how much an *approximate* (encrypted) top-k / ranking agrees
    with the true plaintext one. Top-k agreement and rank correlation are the headline
    utility numbers for the similarity (S2) and top-k (S3) stages.
  * **Numerical fidelity** -- ``ckks_numerical_error`` summarizes the CKKS approximation
    error (MAE / RMSE / max-abs / cosine) of an approximate score vector versus the exact
    one, and ``token_agreement`` reports decode-time output-token agreement (S6).

All helpers are pure ``numpy`` (with optional ``scipy.stats`` acceleration for the rank
correlations) and degrade gracefully on empty / degenerate inputs, returning ``0.0`` or
``None`` rather than raising, so callers can populate :class:`UtilityMetrics` directly.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, Optional, Sequence

import numpy as np

# Optional acceleration: SciPy provides tie-corrected rank correlations. Guarded so that
# ``import crag_bench`` never fails when SciPy is absent -- we fall back to manual numpy.
try:  # pragma: no cover - exercised only when scipy is present
    from scipy import stats as _scipy_stats  # type: ignore

    _HAVE_SCIPY = True
except Exception:  # pragma: no cover - scipy optional
    _scipy_stats = None  # type: ignore
    _HAVE_SCIPY = False


__all__ = [
    "recall_at_k",
    "ndcg_at_k",
    "mrr",
    "topk_set_agreement",
    "kendall_tau",
    "spearman",
    "ckks_numerical_error",
    "token_agreement",
]


# --------------------------------------------------------------------------------------
# Small internal helpers
# --------------------------------------------------------------------------------------
def _as_id_list(seq: Optional[Iterable[Any]]) -> list:
    """Coerce a retrieved-id sequence to a list, preserving rank order."""
    if seq is None:
        return []
    if isinstance(seq, (set, frozenset)):
        # Sets carry no rank; order is undefined but stable-sorted for determinism.
        try:
            return sorted(seq)
        except TypeError:
            return list(seq)
    return list(seq)


def _as_id_set(seq: Optional[Iterable[Any]]) -> set:
    """Coerce a relevant-id collection to a set."""
    if seq is None:
        return set()
    if isinstance(seq, (set, frozenset)):
        return set(seq)
    return set(seq)


# --------------------------------------------------------------------------------------
# Retrieval-quality metrics (ranked retrieved vs. relevant set)
# --------------------------------------------------------------------------------------
def recall_at_k(retrieved: Iterable[Any], relevant: Iterable[Any], k: int) -> float:
    """Fraction of relevant ids found in the top-``k`` retrieved ids (Sec. 6.3).

    ``recall@k = |top_k(retrieved) ∩ relevant| / |relevant|``. Returns ``0.0`` when there
    are no relevant items or ``k <= 0`` (degenerate inputs never raise).
    """
    rel = _as_id_set(relevant)
    if not rel or k <= 0:
        return 0.0
    topk = _as_id_list(retrieved)[:k]
    hits = sum(1 for d in topk if d in rel)
    return float(hits) / float(len(rel))


def ndcg_at_k(retrieved: Iterable[Any], relevant: Iterable[Any], k: int) -> float:
    """Binary normalized discounted cumulative gain at ``k`` (Sec. 6.3).

    Gains are 1 for relevant ids and 0 otherwise; DCG uses the standard
    ``1/log2(rank+1)`` discount and is normalized by the ideal DCG (all relevant items
    ranked first). Returns ``0.0`` for empty relevant set / non-positive ``k``.
    """
    rel = _as_id_set(relevant)
    if not rel or k <= 0:
        return 0.0
    topk = _as_id_list(retrieved)[:k]
    dcg = 0.0
    for rank, doc in enumerate(topk):  # rank is 0-based -> position rank+1
        if doc in rel:
            dcg += 1.0 / math.log2(rank + 2)
    # Ideal DCG: min(k, |rel|) relevant items packed at the top positions.
    ideal_hits = min(k, len(rel))
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    if idcg <= 0.0:
        return 0.0
    return float(dcg / idcg)


def mrr(retrieved: Iterable[Any], relevant: Iterable[Any]) -> float:
    """Mean reciprocal rank of the first relevant id in ``retrieved`` (Sec. 6.3).

    For a single query this is the reciprocal rank ``1/rank`` of the earliest relevant
    hit (rank counted from 1), or ``0.0`` if no relevant id appears / inputs are empty.
    """
    rel = _as_id_set(relevant)
    if not rel:
        return 0.0
    for rank, doc in enumerate(_as_id_list(retrieved), start=1):
        if doc in rel:
            return 1.0 / float(rank)
    return 0.0


def topk_set_agreement(approx_idx: Iterable[Any], true_idx: Iterable[Any]) -> float:
    """Set-overlap agreement between an approximate and the true top-k (Sec. 6.3, S3).

    Computes ``|approx ∩ true| / |true|`` -- the fraction of the true top-k that the
    encrypted/approximate selection also recovers. Returns ``0.0`` when the true set is
    empty (or both empty), and tolerates duplicates by treating inputs as sets.
    """
    approx = _as_id_set(approx_idx)
    true = _as_id_set(true_idx)
    if not true:
        # If both are empty they trivially agree; otherwise nothing to recover.
        return 1.0 if not approx else 0.0
    overlap = len(approx & true)
    return float(overlap) / float(len(true))


# --------------------------------------------------------------------------------------
# Rank-correlation metrics (ranking-agreement between two score/rank vectors)
# --------------------------------------------------------------------------------------
def kendall_tau(a: Sequence[float], b: Sequence[float]) -> Optional[float]:
    """Kendall's tau-b rank correlation between paired sequences ``a`` and ``b``.

    Measures ranking agreement (e.g. approximate vs. exact similarity scores) in
    ``[-1, 1]``. Uses :func:`scipy.stats.kendalltau` when available (tie-corrected
    tau-b), otherwise a manual O(n^2) tau-b. Returns ``None`` for degenerate inputs
    (length mismatch, fewer than 2 points, or a constant sequence with no orderable
    pairs).
    """
    xa = np.asarray(a, dtype=float).ravel()
    xb = np.asarray(b, dtype=float).ravel()
    n = xa.size
    if n != xb.size or n < 2:
        return None
    if _HAVE_SCIPY:
        tau, _ = _scipy_stats.kendalltau(xa, xb)
        return None if (tau is None or np.isnan(tau)) else float(tau)
    # Manual tau-b: (n_concordant - n_discordant) / sqrt((n0 - nt_a)(n0 - nt_b)).
    concordant = 0
    discordant = 0
    ties_a = 0
    ties_b = 0
    for i in range(n):
        for j in range(i + 1, n):
            da = float(xa[i] - xa[j])
            db = float(xb[i] - xb[j])
            sa = (da > 0) - (da < 0)
            sb = (db > 0) - (db < 0)
            if sa == 0 and sb == 0:
                ties_a += 1
                ties_b += 1
            elif sa == 0:
                ties_a += 1
            elif sb == 0:
                ties_b += 1
            else:
                prod = sa * sb
                if prod > 0:
                    concordant += 1
                else:
                    discordant += 1
    n0 = n * (n - 1) / 2.0
    denom = math.sqrt((n0 - ties_a) * (n0 - ties_b))
    if denom <= 0.0:
        return None
    return float((concordant - discordant) / denom)


def spearman(a: Sequence[float], b: Sequence[float]) -> Optional[float]:
    """Spearman rank-correlation coefficient between paired sequences ``a`` and ``b``.

    Pearson correlation of the (tie-averaged) ranks, in ``[-1, 1]``. Uses
    :func:`scipy.stats.spearmanr` when available, otherwise a manual numpy
    implementation with average ranks for ties. Returns ``None`` for length mismatch,
    fewer than 2 points, or a constant input (undefined correlation).
    """
    xa = np.asarray(a, dtype=float).ravel()
    xb = np.asarray(b, dtype=float).ravel()
    n = xa.size
    if n != xb.size or n < 2:
        return None
    if _HAVE_SCIPY:
        rho, _ = _scipy_stats.spearmanr(xa, xb)
        return None if (rho is None or np.isnan(rho)) else float(rho)
    ra = _average_ranks(xa)
    rb = _average_ranks(xb)
    sa = ra.std()
    sb = rb.std()
    if sa == 0.0 or sb == 0.0:
        return None
    cov = float(np.mean((ra - ra.mean()) * (rb - rb.mean())))
    rho = cov / (sa * sb)
    return float(max(-1.0, min(1.0, rho)))


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """Return fractional ranks of ``x`` with ties assigned their average rank."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(x.size, dtype=float)
    ranks[order] = np.arange(1, x.size + 1, dtype=float)
    # Average ties: group equal values and assign the mean of their raw ranks.
    sx = x[order]
    i = 0
    n = x.size
    while i < n:
        j = i
        while j + 1 < n and sx[j + 1] == sx[i]:
            j += 1
        if j > i:
            avg = (i + j + 2) / 2.0  # mean of ranks (i+1)..(j+1)
            ranks[order[i:j + 1]] = avg
        i = j + 1
    return ranks


# --------------------------------------------------------------------------------------
# CKKS numerical fidelity + token agreement
# --------------------------------------------------------------------------------------
def ckks_numerical_error(approx: np.ndarray, exact: np.ndarray) -> Dict[str, Optional[float]]:
    """Summarize CKKS approximation error of ``approx`` vs. the exact reference.

    Returns a dict with ``mae`` (mean absolute error), ``rmse`` (root-mean-squared
    error), ``max_abs_err`` (worst-case absolute error), and ``cosine`` (cosine
    similarity of the flattened vectors, in ``[-1, 1]``). These feed
    ``UtilityMetrics.score_{mae,rmse,max_abs_err,cosine}`` (Sec. 6.3). Empty or
    shape-mismatched inputs yield ``None`` values rather than raising.
    """
    null: Dict[str, Optional[float]] = {
        "mae": None, "rmse": None, "max_abs_err": None, "cosine": None,
    }
    a = np.asarray(approx, dtype=float).ravel()
    e = np.asarray(exact, dtype=float).ravel()
    if a.size == 0 or e.size == 0 or a.size != e.size:
        return null
    diff = a - e
    abs_diff = np.abs(diff)
    mae = float(np.mean(abs_diff))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    max_abs_err = float(np.max(abs_diff))
    na = float(np.linalg.norm(a))
    ne = float(np.linalg.norm(e))
    if na == 0.0 or ne == 0.0:
        cosine: Optional[float] = None
    else:
        cos = float(np.dot(a, e) / (na * ne))
        cosine = float(max(-1.0, min(1.0, cos)))
    return {"mae": mae, "rmse": rmse, "max_abs_err": max_abs_err, "cosine": cosine}


def token_agreement(approx_tokens: Sequence[Any], exact_tokens: Sequence[Any]) -> float:
    """Fraction of decoded positions where ``approx`` matches the plaintext token (S6).

    Position-wise agreement over the overlapping prefix of the two token sequences
    (Sec. 6.3, token-control utility). Returns ``1.0`` when both are empty (trivial
    agreement) and ``0.0`` when exactly one is empty.
    """
    a = list(approx_tokens) if approx_tokens is not None else []
    e = list(exact_tokens) if exact_tokens is not None else []
    if not a and not e:
        return 1.0
    n = min(len(a), len(e))
    if n == 0:
        return 0.0
    matches = sum(1 for i in range(n) if a[i] == e[i])
    return float(matches) / float(n)
