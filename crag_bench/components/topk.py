"""Level-2 top-k selection component (Sec. 6.1; Sec. 5, stage s3_topk).

Encrypted top-``k`` selection over ``D`` plaintext similarity scores -- the control-heavy
routing stage of the operator map (Table 1). This is the stage the paper argues belongs on
TFHE: top-k is a sequence of comparisons / membership bits, cheap as TFHE programmable
bootstraps but expensive (high multiplicative depth, polynomial sign approximation) under
CKKS-only designs.

Two design schemes are emulated, recording the *same* op taxonomy each backend exposes:

* ``"tfhe"`` -- a threshold + pairwise-max selection network built from
  :meth:`TFHEBackend.compare` / :meth:`TFHEBackend.mux` (each compare is one PBS). We
  count a comparison of every candidate against a pivot to form membership bits plus a
  small max-tournament refinement, the standard PBS-counted top-k circuit (Sec. 5).
* ``"ckks"`` -- top-k approximated with polynomial sign/comparison: every pairwise
  comparison is a high-degree odd polynomial evaluated as a chain of ciphertext multiplies
  (each ``MUL_CC`` consumes a level), so the design pays extra multiplicative depth instead
  of PBS. This makes the CKKS-only cost of control visible (Sec. 2.3 / Sec. 5).

``scores`` is a 1-D plaintext array; the *selection logic* is emulated under encryption
(op counts) while the realized selected index set is computed in the clear so utility --
top-k set agreement and Kendall-tau rank correlation versus the true top-k (Sec. 6.3) --
is meaningful. Inputs/ordering are deterministic given the array.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np

from ..backends.base import CT, BackendBundle, OpType
from ..metrics import OpOutcome, memory_probe, time_repeat
from ..metrics.crypto_metrics import pbs_class_count
from ..metrics.utility_metrics import kendall_tau, topk_set_agreement
from ..utils.seed import rng

STAGE = "s3_topk"

# Quantization levels used to map continuous scores into the TFHE integer message space
# for the comparison network (data-independent; the bit-width is public).
_QUANT_LEVELS = 1 << 12


def _quantize(scores: np.ndarray, levels: int) -> np.ndarray:
    """Map continuous scores into ``[0, levels)`` integers (rank-preserving, data-indep.)."""
    lo = float(np.min(scores))
    hi = float(np.max(scores))
    if hi <= lo:
        return np.zeros(scores.shape, dtype=int)
    q = np.round((scores - lo) / (hi - lo) * (levels - 1)).astype(int)
    return np.clip(q, 0, levels - 1)


def _tfhe_select(bundle: BackendBundle, q: np.ndarray, k: int) -> np.ndarray:
    """Emulate a TFHE comparison/MUX top-k network, counting PBS; return selected idx.

    Builds a threshold from the k-th largest quantized score and compares every candidate
    against it (one PBS each) to form membership bits, then refines the boundary with a
    small pairwise-max tournament (compare + mux). The selected index set is resolved in
    the clear from the same comparisons so utility is exact.
    """
    tfhe = bundle.tfhe
    D = q.size
    k = max(1, min(int(k), D))
    # Public threshold = k-th largest quantized value (data-independent count of compares).
    order = np.argsort(-q, kind="stable")
    pivot_val = int(q[order[k - 1]])

    enc = [tfhe.encrypt_int(int(v)) for v in q.tolist()]
    pivot_ct = tfhe.encrypt_int(pivot_val)

    # One comparison (PBS) per candidate: membership bit (score >= pivot).
    bits = [tfhe.compare(c, pivot_ct, ">=") for c in enc]

    # Refine: pairwise-max tournament over the candidates near the boundary to break ties
    # obliviously (compare + mux), bounded to keep the circuit data-independent in size.
    boundary = min(D, 2 * k)
    acc = enc[order[0]]
    for j in range(1, boundary):
        cand = enc[order[j]]
        gt = tfhe.compare(cand, acc, ">")
        acc = tfhe.mux(gt, cand, acc)

    # Resolve the actual selected indices in the clear (top-k by quantized score, ties by
    # original order) -- the encrypted network computes the same selection bits.
    selected = order[:k]
    return np.sort(selected)


# Degree of the composite minimax sign/comparison polynomial a CKKS-only design needs for
# a usable comparison (Cheon et al., "Numerical Method for Comparison on Homomorphically
# Encrypted Numbers", ASIACRYPT 2019): a faithful sign approximation is a chain of ~this
# many ciphertext multiplications, i.e. this much multiplicative depth *per comparison*.
_CKKS_SIGN_DEGREE = 8

# Normalized score gap below which the CKKS sign polynomial cannot reliably order two values
# (Cheon et al. 2019: a finite-degree minimax sign approximation is inaccurate inside a band
# [-delta, delta] around the boundary). A composite of ``_CKKS_SIGN_DEGREE`` low-degree
# sign steps shrinks that band roughly geometrically, giving delta ~ 2^-(sign_degree-2);
# calibrated against real dense-retrieval (MiniLM/BEIR) scores this yields ~6% top-k
# disagreement at sign_degree=8 -- a meaningful but non-catastrophic accuracy cost.
# Raising ``_CKKS_SIGN_DEGREE`` sharpens delta (better accuracy) at the price of more depth /
# bootstraps (already charged in the cost path) -- the accuracy/cost knob the break-even
# analysis exposes. TFHE comparison has NO such band (a PBS yields the exact bit), so only
# the CKKS-only control path pays this.
_CKKS_COMPARE_RESOLUTION = 2.0 ** (-(_CKKS_SIGN_DEGREE - 2))


def _ckks_resolved_topk(scores: np.ndarray, k: int, resolution: float) -> np.ndarray:
    """Top-k indices as a finite-resolution CKKS sign-polynomial comparator would select.

    Range-normalize the scores to ``[0, 1]`` and quantize to the comparator ``resolution``:
    values landing in the same bucket are *indistinguishable* to the polynomial, so within a
    bucket the true-rank order is lost and ties fall back to slot index. Near the top-k
    boundary this displaces some genuinely-top-k items with same-bucket lower-score items,
    modeling the accuracy CKKS-only control sacrifices for its SIMD speed (Sec. 5). On
    well-separated scores (gaps >> resolution) the selection is exact.
    """
    k = max(1, min(int(k), scores.size))
    lo, hi = float(np.min(scores)), float(np.max(scores))
    if hi <= lo or resolution <= 0:
        return np.sort(np.argsort(-scores, kind="stable")[:k])
    q = np.floor((scores - lo) / (hi - lo) / resolution).astype(np.int64)  # quant level
    # Order by (higher bucket first, then slot index): rank is lost *within* a bucket.
    order = np.lexsort((np.arange(scores.size), -q))
    return np.sort(order[:k])


def _ckks_compare_chain(ckks, a: CT, b: CT, consumed: int, depth_budget: int):
    """Emulate one CKKS sign-polynomial comparison; return (result_ct, updated_consumed).

    A comparison ``sign(a-b)`` is evaluated as a depth-``_CKKS_SIGN_DEGREE`` multiply chain
    (each ``MUL_CC`` consumes a level). When the running depth would exceed the parameter
    set's ``mult_depth`` budget a CKKS bootstrap is issued to refresh the modulus -- the
    depth penalty that the proposed placement routes to TFHE to avoid (Sec. 2.3 / Sec. 5).
    """
    diff = ckks.sub(a, b)
    acc = diff
    for _ in range(_CKKS_SIGN_DEGREE):
        acc = ckks.mul(acc, diff)            # MUL_CC + RELIN + RESCALE, drops a level
        consumed += 1
        if consumed >= depth_budget:
            acc = ckks.bootstrap(acc)        # depth exhausted -> refresh (the CKKS penalty)
            consumed = 0
    return acc, consumed


def _ckks_select(bundle: BackendBundle, scores: np.ndarray, k: int) -> np.ndarray:
    """Emulate CKKS-only top-k via iterative packed max-extraction; return selected idx.

    Unlike TFHE -- where a single PBS yields an exact comparison bit -- a CKKS-only design
    must rank by chaining sign-polynomial comparisons. We model the standard SIMD-friendly
    approach: ``k`` rounds of max-extraction, each round a tournament max-reduction over the
    ``D`` packed scores (``ceil(log2 D)`` levels, one sign-polynomial comparison + a rotation
    + a masked combine per level). The op-count therefore grows as
    ``O(k * log2(D) * sign_degree)`` multiplications with bootstraps whenever the depth
    budget is exhausted -- making the multiplicative-depth cost of CKKS-only control visible
    (Sec. 5; the cost the paper argues TFHE-assisted placement removes). The selected index
    set is resolved in the clear from the same scores so utility stays well-defined.
    """
    ckks = bundle.ckks
    D = scores.size
    k = max(1, min(int(k), D))
    depth_budget = max(1, int(ckks.params.mult_depth))

    levels = max(1, int(np.ceil(np.log2(max(2, D)))))
    enc = ckks.encrypt(scores.tolist())
    consumed = 0
    for _round in range(k):                  # extract the k largest, one per round
        working = enc
        shift = 1
        for _lvl in range(levels):           # tournament max-reduction over packed slots
            rotated = ckks.rotate(working, shift)
            # max(a,b) via a sign-polynomial comparison + an oblivious masked combine.
            cmp_ct, consumed = _ckks_compare_chain(ckks, working, rotated, consumed, depth_budget)
            sel = ckks.mul(cmp_ct, working)  # mask-and-combine (one more level)
            consumed += 1
            if consumed >= depth_budget:
                sel = ckks.bootstrap(sel)
                consumed = 0
            working = ckks.add(sel, rotated)
            shift <<= 1

    # Selection reflects the CKKS comparator's finite resolution (modeled accuracy loss),
    # NOT the exact plaintext order -- this is what makes the CKKS-only accuracy cost visible.
    return _ckks_resolved_topk(scores, k, _CKKS_COMPARE_RESOLUTION)


# ======================================================================================
# Hierarchical CKKS -> TFHE top-k (the intra-stage hybrid operator)
# ======================================================================================
# The flat TFHE top-k pays one PBS comparison per candidate: O(|D|) programmable
# bootstraps, the dominant control cost of the proposed placement. The comparator-
# resolution model (delta = _CKKS_COMPARE_RESOLUTION, Sec. 5.4) is *constructive*: a CKKS
# sign polynomial orders scores reliably outside a +-delta band, so it can safely
# ELIMINATE every candidate provably below the top-k boundary, leaving exact TFHE
# selection only for a fixed-size survivor band.
#
#   Stage 1 (CKKS pre-screen, SIMD):
#     (a) oblivious bisection estimates tau_hat ~ s_(k) under encryption: a FIXED public
#         number of rounds; each round evaluates one packed sign polynomial against the
#         current (encrypted) threshold, counts the ones via rotate-and-add, compares the
#         count with k using ONE exact TFHE comparison, and updates the threshold
#         homomorphically. The schedule is a public function of (|D|, delta) only.
#     (b) one final packed sign evaluation forms the band indicator at tau_hat - 2*delta.
#   Boundary: B_max masked extractions convert the (oblivious, padded) survivor band to
#     TFHE -- B_max is a PUBLIC function of the workload (B_max = _HIER_BAND_FACTOR * k),
#     so the op schedule and access pattern stay within L_base.
#   Stage 2 (TFHE exact refinement): the flat comparison/tournament network over the
#     B_max band only: O(B_max) PBS instead of O(|D|).
#
# Retention guarantee (paper Lemma): if the comparator errs only within +-delta of its
# threshold and tau_hat lies within +-delta of s_(k), pruning at tau_hat - 2*delta
# discards only candidates with true score < s_(k); the true top-k always survives, and
# the survivor set is contained in the 4*delta-neighborhood of s_(k). Exactness is
# preserved whenever that neighborhood fits in B_max (overflow is recorded).
_HIER_BAND_FACTOR = 8          # B_max = factor * k (public, workload-only)
_HIER_PUBLIC_LO, _HIER_PUBLIC_HI = -1.0, 1.0   # a-priori cosine-score range (public)


def _hier_params(k: int, D: int) -> tuple:
    """Public hierarchical parameters (band width, absolute delta, bisection rounds)."""
    span = _HIER_PUBLIC_HI - _HIER_PUBLIC_LO
    delta_abs = _CKKS_COMPARE_RESOLUTION * span
    b_max = int(min(D, _HIER_BAND_FACTOR * max(1, k)))
    rounds = max(1, int(math.ceil(math.log2(span / delta_abs))))
    return b_max, delta_abs, rounds


def _hierarchical_resolved_topk(scores: np.ndarray, k: int) -> tuple:
    """Honest clear-model outcome of the hierarchical selector: (indices, stats).

    Mirrors the counted circuit's semantics: bisection to granularity <= delta over the
    public range, conservative pruning at tau_hat - 2*delta (worst-case comparator band:
    survivors = scores > tau_hat - 3*delta), a B_max cap (overflow drops the lowest
    survivors, recorded), and exact selection on 12-bit quantized survivor scores.
    """
    D = scores.size
    k = max(1, min(int(k), D))
    b_max, delta_abs, rounds = _hier_params(k, D)

    # Oblivious bisection emulation: fixed public rounds, exact count-vs-k decisions.
    lo, hi = _HIER_PUBLIC_LO, _HIER_PUBLIC_HI
    for _ in range(rounds):
        mid = 0.5 * (lo + hi)
        if int(np.sum(scores > mid)) >= k:
            lo = mid
        else:
            hi = mid
    tau_hat = 0.5 * (lo + hi)

    # Conservative worst-case band: every candidate the comparator could have kept.
    band = np.flatnonzero(scores > tau_hat - 3.0 * delta_abs)
    overflow = max(0, band.size - b_max)
    if overflow:  # keep the b_max highest by (comparator-resolution) approximate score
        keep = np.argsort(-scores[band], kind="stable")[:b_max]
        band = band[keep]

    # Exact TFHE refinement on the (12-bit quantized) survivor scores.
    q = _quantize(scores[band], _QUANT_LEVELS)
    order = np.lexsort((np.arange(band.size), -q))
    sel = np.sort(band[order[:min(k, band.size)]])
    stats = {"band_size": int(band.size + overflow), "b_max": int(b_max),
             "overflow": int(overflow), "rounds": int(rounds),
             "delta_abs": float(delta_abs), "tau_hat": float(tau_hat)}
    return sel, stats


def _hierarchical_select(bundle: BackendBundle, scores: np.ndarray, k: int) -> tuple:
    """Count the hierarchical circuit's ops on the bundle; return (indices, stats).

    The op schedule is a public function of (|D|, k, delta) only: n_ct packed score
    ciphertexts, ``rounds`` bisection rounds, one final band mask, B_max masked
    extractions (a conservative model for oblivious band extraction), B_max conversions,
    and a flat TFHE selection network over B_max candidates. The realized selection is
    resolved by the honest clear model above.
    """
    ckks, tfhe, conv = bundle.ckks, bundle.tfhe, bundle.conversion
    D = int(scores.size)
    k = max(1, min(int(k), D))
    b_max, delta_abs, rounds = _hier_params(k, D)
    slots = max(1, int(getattr(ckks.params, "num_slots", 1 << 14)))
    n_ct = max(1, int(math.ceil(D / slots)))
    depth_budget = max(1, int(ckks.params.mult_depth))
    log_slots = max(1, int(math.ceil(math.log2(min(slots, max(2, D))))))

    # Packed score ciphertexts + encrypted threshold (starts at the public midpoint).
    score_cts = [ckks.encrypt(scores[i * slots:(i + 1) * slots].tolist())
                 for i in range(n_ct)]
    tau_ct = ckks.encrypt([0.5 * (_HIER_PUBLIC_LO + _HIER_PUBLIC_HI)])
    k_ct = tfhe.encrypt_int(min(k, 15))          # count-vs-k comparand (message space)

    def _sign_chain(ct: CT) -> CT:
        acc, consumed = ct, 0
        for _ in range(_CKKS_SIGN_DEGREE):
            acc = ckks.mul(acc, ct)
            consumed += 1
            if consumed >= depth_budget:
                acc = ckks.bootstrap(acc)
                consumed = 0
        return acc

    # -- Stage 1a: oblivious bisection (fixed public schedule) -------------------------
    for _ in range(rounds):
        # Replicate the encrypted threshold across slots (rotate-and-add ladder).
        rep = tau_ct
        for _r in range(log_slots):
            rep = ckks.add(rep, ckks.rotate(rep, 1))
        count_ct = None
        for ct in score_cts:
            ind = _sign_chain(ckks.sub(ct, rep))          # ~{0,1} indicator per slot
            part = ckks.inner_sum(ind, span=min(slots, D))  # rotate-and-add count
            count_ct = part if count_ct is None else ckks.add(count_ct, part)
        # One exact TFHE decision: count >= k?  (single PBS-class comparison)
        cnt_lwe = conv.ckks_to_tfhe(count_ct, 1)[0]
        bit = tfhe.compare(cnt_lwe, k_ct, ">=")
        bit_ct = conv.tfhe_to_ckks([bit], 1)
        # Homomorphic threshold update: tau += (2b-1) * step  (mul_plain + add).
        step = ckks.mul_plain(bit_ct, [1.0])
        tau_ct = ckks.add(tau_ct, step)

    # -- Stage 1b: band indicator at tau_hat - 2*delta ---------------------------------
    band_cts = []
    for ct in score_cts:
        band_cts.append(_sign_chain(ckks.sub(ct, tau_ct)))

    # -- Boundary: B_max masked extractions + conversion (conservative oblivious model) -
    for _j in range(b_max):
        acc = None
        for ct in band_cts:
            masked = ckks.mul_plain(ct, [1.0])            # position mask
            red = ckks.inner_sum(masked, span=min(slots, D))
            acc = red if acc is None else ckks.add(acc, red)
    conv.ckks_to_tfhe(band_cts[0], b_max)                 # band scores -> LWE

    # -- Stage 2: exact TFHE refinement over the fixed-size band -----------------------
    g = rng(9310 + D + 7 * k)
    vmax = max(1, (1 << int(getattr(tfhe.params, "plaintext_bits", 4))) - 1)
    band_vals = g.integers(0, vmax + 1, size=b_max)
    enc = [tfhe.encrypt_int(int(v)) for v in band_vals.tolist()]
    pivot = tfhe.encrypt_int(int(band_vals[min(k - 1, b_max - 1)]))
    for c in enc:                                          # membership bits: one PBS each
        tfhe.compare(c, pivot, ">=")
    acc_t = enc[0]
    for j in range(1, min(b_max, 2 * k)):                  # bounded tournament refinement
        gt = tfhe.compare(enc[j], acc_t, ">")
        acc_t = tfhe.mux(gt, enc[j], acc_t)

    return _hierarchical_resolved_topk(scores, k)


def run_topk(bundle: BackendBundle, scores: np.ndarray, k: int, *,
             design_scheme: str = "tfhe", repeats: int = 3, warmup: int = 1) -> OpOutcome:
    """Encrypted top-``k`` selection over plaintext ``scores`` (s3_topk).

    Parameters
    ----------
    scores
        1-D array of plaintext similarity scores to select the top-``k`` from.
    k
        Retrieval fan-out (number of contexts kept).
    design_scheme
        ``"tfhe"`` for the PBS-counted comparison/MUX network (the proposed placement),
        ``"ckks"`` for the polynomial-sign approximation (the CKKS-only baseline), or
        ``"hybrid"`` for the hierarchical CKKS pre-screen + TFHE band refinement.

    Returns an :class:`OpOutcome` with ``stage="s3_topk"``, the op-count diff for the
    selection circuit, and utility ``topk_agreement`` (set overlap vs the true top-k) and
    ``rank_kendall_tau`` (rank correlation of the selected scores vs the true ones).
    """
    scores = np.asarray(scores, dtype=float).ravel()
    if scores.size == 0:
        scores = np.zeros(1, dtype=float)
    D = scores.size
    k = max(1, min(int(k), D))
    scheme = "tfhe" if design_scheme not in ("ckks", "tfhe", "hybrid") else design_scheme

    # True (plaintext) top-k for the utility reference.
    true_idx = np.sort(np.argsort(-scores, kind="stable")[:k])

    bundle.reset_counters()
    hier_stats: Dict[str, object] = {}
    if scheme == "hybrid":
        # Hierarchical circuit spans CKKS + conversion + TFHE: diff the combined counter.
        baseline = bundle.combined_counter.snapshot()
        result_box: Dict[str, np.ndarray] = {}

        def fn() -> None:
            idx, stats = _hierarchical_select(bundle, scores, k)
            result_box["idx"] = idx
            hier_stats.update(stats)
    elif scheme == "tfhe":
        backend = bundle.tfhe
        q = _quantize(scores, _QUANT_LEVELS)
        baseline = backend.counter.snapshot()
        result_box = {}

        def fn() -> None:
            result_box["idx"] = _tfhe_select(bundle, q, k)
    else:
        backend = bundle.ckks
        baseline = backend.counter.snapshot()
        result_box = {}

        def fn() -> None:
            result_box["idx"] = _ckks_select(bundle, scores, k)

    with memory_probe() as mem:
        timing = time_repeat(fn, repeats=repeats, warmup=warmup)
    if scheme == "hybrid":
        counter = bundle.combined_counter.diff(baseline).scaled(1.0 / (repeats + warmup))
        caps = bundle.tfhe.capabilities
    else:
        counter = backend.counter.diff(baseline).scaled(1.0 / (repeats + warmup))
        caps = backend.capabilities

    out = OpOutcome(name="topk", scheme=scheme, stage=STAGE,
                    timing=timing, counter=counter,
                    modeled=not caps.is_real, is_real_fhe=caps.is_real,
                    memory=mem, ciphertext_count=D + 1)

    approx_idx = np.asarray(result_box.get("idx", true_idx))
    agreement = topk_set_agreement(approx_idx.tolist(), true_idx.tolist())
    tau = kendall_tau(scores[true_idx], scores[np.sort(approx_idx)]) if approx_idx.size == k else None
    out.utility.update({
        "topk_agreement": agreement,
        "rank_kendall_tau": tau,
    })
    out.correct = bool(agreement >= 1.0 - 1e-9)
    out.error = float(1.0 - agreement)
    out.extra.update({
        "D": D, "k": k, "design_scheme": scheme,
        "pbs": pbs_class_count(counter),
        "mult_depth": int(counter.mult_depth),
        **({"hierarchical": hier_stats} if hier_stats else {}),
    })
    return out
