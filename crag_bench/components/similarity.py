"""Level-2 similarity component (Sec. 6.1, "component" rung; Sec. 5, stage s2_similarity).

Encrypted scoring of *one* query embedding against ``D`` document embeddings of dimension
``d`` under CKKS -- the arithmetic-heavy retrieval-scoring stage of the operator map
(Table 1). Unlike the Level-1 ``ckks_dot`` kernel, which isolates a single dot product,
this component measures the whole stage: encrypt the query once, then score it against
every document row with the backend's packed ``dot`` (elementwise multiply + rotate-and-add
reduction). The document embeddings are public plaintext rows (the corpus is the cloud's,
the query is the client's secret), so each score is a ciphertext-plaintext dot product.

For large corpora the number of rows actually encrypted/scored is capped to a measured
sample (``min(D, _SCORE_SAMPLE_CAP)``); the realized sample size is recorded in
``extra["scored"]`` so the Level-4 analytical composition can linearly scale the cost to
the full ``D`` (similarity is ~O(D * d), Sec. 5 / composition.py).

Utility is the CKKS numerical error of the encrypted scores versus the exact plaintext
scores (MAE / RMSE / max-abs / cosine, Sec. 6.3 metric group 3), surfaced both on
``outcome.utility`` and as ``outcome.error`` / ``outcome.correct``.

All randomness flows through :func:`crag_bench.utils.seed.rng`; the component is
deterministic given a seed and ``modeled`` / ``is_real_fhe`` follow the backend's
capabilities exactly as the kernels do.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from ..backends.base import CT, BackendBundle, estimate_bytes
from ..config.schema import Workload
from ..metrics import OpOutcome, memory_probe, time_repeat
from ..metrics.utility_metrics import ckks_numerical_error
from ..utils.seed import rng

STAGE = "s2_similarity"

# Cap on the number of document rows actually encrypted+scored so the component stays a
# bounded measurement even for large |D|. The realized count is recorded in
# ``extra["scored"]`` so cost can be scaled to the full corpus downstream.
_SCORE_SAMPLE_CAP = 256

# TFHE-similarity modeling constants (used only when a design forces s1/s2 into TFHE,
# i.e. the tfhe_only stress baseline). A TFHE integer ciphertext-ciphertext multiply has
# no native primitive; the square-LUT construction (a*b = ((a+b)^2 - (a-b)^2)/4) costs
# ~2 programmable bootstraps per multiply-accumulate — the same per-MAC accounting as the
# TFHE generation path (see generation_block._TFHE_PBS_PER_MAC).
_TFHE_MAC_TILE = 6


def _as_score_array(values, idx: int = 0) -> Optional[float]:
    """Extract the reduced score (slot ``idx``) from a decrypted CKKS payload."""
    if values is None:
        return None
    try:
        arr = np.asarray(values, dtype=float).ravel()
    except (TypeError, ValueError):
        return None
    return float(arr[idx]) if arr.size > idx else None


def _normalize_rows(mat: np.ndarray) -> np.ndarray:
    """L2-normalize each row (for cosine); zero rows are left untouched."""
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return mat / norms


def _similarity_tfhe(bundle: BackendBundle, workload: Workload, *,
                     repeats: int, warmup: int) -> OpOutcome:
    """Similarity scoring forced into TFHE integer arithmetic (tfhe_only baseline).

    Mirrors the TFHE generation path: a small tile of PBS-based integer multiply-
    accumulates is executed on ``bundle.tfhe`` and the op-count diff is scaled to the
    ``scored x d`` MACs of the bounded similarity sample (the same ``min(D, 256)`` row
    sample the CKKS path scores), so Level-3 fidelity matches the CKKS path and Level-4
    composition scales both identically via ``extra['scored']``/``extra['scale_factor']``.
    Quantized integer scoring is exact (no CKKS-style approximation error), so no
    ``score_*`` error metrics are emitted; the cost is the point of this path (Sec. 5).
    """
    tfhe = bundle.tfhe
    caps = tfhe.capabilities
    D = max(1, int(workload.D))
    d = max(1, int(workload.d))
    scored = min(D, _SCORE_SAMPLE_CAP)
    full_macs = scored * d
    tile = _TFHE_MAC_TILE
    tile_macs = tile * tile

    g = rng(9200 + D + 7 * d)
    vmax = max(1, (1 << int(getattr(tfhe.params, "plaintext_bits", 4))) - 1)
    a_cts = [tfhe.encrypt_int(int(v)) for v in g.integers(0, vmax + 1, size=tile)]
    b_cts = [tfhe.encrypt_int(int(v)) for v in g.integers(0, vmax + 1, size=tile)]

    bundle.reset_counters()
    baseline = tfhe.counter.snapshot()

    def fn() -> None:
        # One tile of integer MACs: multiply via two square-LUT PBS, then accumulate.
        acc = tfhe.encrypt_int(0)
        for i in range(tile):
            for j in range(tile):
                s = tfhe.add(a_cts[i], b_cts[j])
                p1 = tfhe.pbs(s, lambda v: (v * v) // 4)
                p2 = tfhe.pbs(a_cts[i], lambda v: (v * v) // 4)
                acc = tfhe.add(acc, tfhe.add(p1, p2))

    with memory_probe() as mem:
        timing = time_repeat(fn, repeats=repeats, warmup=warmup)
    factor = float(full_macs) / float(max(1, tile_macs))
    counter = tfhe.counter.diff(baseline).scaled(1.0 / (repeats + warmup)).scaled(factor)

    out = OpOutcome(name="similarity", scheme="tfhe", stage=STAGE,
                    timing=timing, counter=counter,
                    modeled=not caps.is_real, is_real_fhe=caps.is_real,
                    memory=mem, ciphertext_count=1 + scored)
    out.extra.update({
        "D": D, "d": d, "scored": scored, "metric": "quantized_dot",
        "scale_factor": float(D) / float(scored) if scored else 1.0,
        "full_macs": full_macs, "tile_macs": tile_macs, "mac_scale": factor,
        "note": "similarity forced into TFHE integer MACs (tfhe_only stress baseline)",
    })
    return out


def run_similarity(bundle: BackendBundle, workload: Workload, *,
                   doc_emb: Optional[np.ndarray] = None,
                   query_emb: Optional[np.ndarray] = None,
                   metric: str = "cosine", scheme: str = "ckks",
                   repeats: int = 3, warmup: int = 1) -> OpOutcome:
    """Encrypted similarity scoring of one query vs ``D`` docs of dim ``d`` (s2_similarity).

    The query is encrypted once under CKKS; each (public) document row is scored with the
    backend's packed ``dot`` (``MUL_CC``/``MUL_CP`` + ``INNER_SUM`` rotate-and-add). For
    ``metric="cosine"`` the embeddings are L2-normalized first, so the dot product equals
    the cosine similarity; ``metric="dot"`` / ``"ip"`` uses the raw inner product.

    Parameters
    ----------
    doc_emb, query_emb
        Optional ``(D, d)`` document matrix and length-``d`` query vector. When omitted,
        deterministic random embeddings are synthesized from the workload via ``rng``.
    metric
        ``"cosine"`` (default) or ``"dot"``/``"ip"`` (raw inner product).

    Returns an :class:`OpOutcome` with ``stage="s2_similarity"``, ``scheme="ckks"``, the
    op-count diff for the scoring work, CKKS numerical-error utility, and ``extra`` noting
    the realized sample size and dimensions for downstream cost scaling.

    When ``scheme="tfhe"`` (the ``tfhe_only`` stress baseline) the stage is instead costed
    as TFHE integer multiply-accumulates via :func:`_similarity_tfhe`, so an all-TFHE
    design genuinely pays PBS for its similarity arithmetic rather than inheriting the
    CKKS cost (Sec. 5).
    """
    if scheme == "tfhe":
        return _similarity_tfhe(bundle, workload, repeats=repeats, warmup=warmup)
    ckks = bundle.ckks
    caps = ckks.capabilities
    D = max(1, int(workload.D))
    d = max(1, int(workload.d))

    # -- deterministic inputs ----------------------------------------------------------
    g = rng(9100 + D + 7 * d)
    if doc_emb is None:
        docs = g.standard_normal((D, d)).astype(float)
    else:
        docs = np.asarray(doc_emb, dtype=float).reshape(-1, d)
        D = docs.shape[0]
    if query_emb is None:
        query = g.standard_normal(d).astype(float)
    else:
        query = np.asarray(query_emb, dtype=float).ravel()[:d]
        if query.size < d:
            query = np.pad(query, (0, d - query.size))

    cosine = metric not in ("dot", "ip", "inner_product")
    if cosine:
        docs = _normalize_rows(docs)
        qn = np.linalg.norm(query)
        query = query / qn if qn else query

    # Cap the number of rows actually scored to keep the component bounded; record the
    # realized sample so cost can be linearly scaled to the full corpus (Sec. 5).
    scored = min(D, _SCORE_SAMPLE_CAP)
    doc_sample = docs[:scored]
    exact = doc_sample @ query  # exact plaintext scores for the scored sample

    # -- encrypt query once; document rows are public plaintext ------------------------
    bundle.reset_counters()
    q_ct = ckks.encrypt(query.tolist())
    baseline = ckks.counter.snapshot()

    result_box: Dict[str, List[CT]] = {}

    def fn() -> None:
        # Score the encrypted query against each public document row. mul_plain keeps the
        # public corpus in the clear (ciphertext-plaintext multiply) then inner-sum reduces.
        out: List[CT] = []
        for i in range(scored):
            prod = ckks.mul_plain(q_ct, doc_sample[i].tolist())
            out.append(ckks.inner_sum(prod, span=d))
        result_box["cts"] = out

    with memory_probe() as mem:
        timing = time_repeat(fn, repeats=repeats, warmup=warmup)
    counter = ckks.counter.diff(baseline).scaled(1.0 / (repeats + warmup))

    out = OpOutcome(name="similarity", scheme="ckks", stage=STAGE,
                    timing=timing, counter=counter,
                    modeled=not caps.is_real, is_real_fhe=caps.is_real,
                    memory=mem, ciphertext_count=1 + scored)
    out.comm_bytes = estimate_bytes(q_ct.payload) if q_ct.payload is not None else 0

    # -- utility: CKKS numerical error of encrypted vs exact plaintext scores ----------
    if caps.computes_values and result_box.get("cts"):
        approx = np.array(
            [_as_score_array(ckks.decrypt(ct)) or 0.0 for ct in result_box["cts"]],
            dtype=float,
        )
        err = ckks_numerical_error(approx, exact)
        out.utility.update({
            "score_mae": err["mae"], "score_rmse": err["rmse"],
            "score_max_abs_err": err["max_abs_err"], "score_cosine": err["cosine"],
        })
        out.error = err["max_abs_err"]
        if err["max_abs_err"] is not None:
            tol = 1e-2 * (float(np.max(np.abs(exact))) + 1.0)
            out.correct = bool(err["max_abs_err"] <= tol)

    out.extra.update({
        "D": D, "d": d, "scored": scored, "metric": ("cosine" if cosine else "dot"),
        "scale_factor": float(D) / float(scored) if scored else 1.0,
    })
    return out
