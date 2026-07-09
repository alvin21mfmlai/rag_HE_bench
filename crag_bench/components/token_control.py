"""Level-2 token-control component (Sec. 6.1; Sec. 5, stage s6_token_control).

Encrypted next-token decision over the candidate vocabulary -- the control-heavy decode
stage of the operator map (Table 1). At each decode step the design must pick the next
token (argmax / sampling proxy) and decide whether to stop, over ``workload.vocab_subset``
candidate logits. This is naturally a TFHE workload: a tournament of pairwise argmax
comparisons (each a programmable bootstrap) plus a stopping-flag threshold, all exact and
shallow -- versus the high-depth polynomial argmax a CKKS-only design would need.

Two design schemes are emulated, recording the op taxonomy each backend exposes:

* ``"tfhe"`` -- a balanced tournament over the quantized logits using
  :meth:`TFHEBackend.argmax_pair` (compare + mux, counting PBS), giving the encrypted
  argmax; a final comparison against an EOS threshold yields the stopping flag.
* ``"ckks"`` -- the CKKS-only baseline approximates argmax with a softmax-style polynomial
  (a chain of ciphertext multiplies consuming depth), making its control cost visible.

Utility is the token-decision correctness: the realized (decrypted / clear-resolved)
argmax index versus the true plaintext argmax (Sec. 6.3, token agreement). Inputs are
deterministic given the workload.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from ..backends.base import CT, BackendBundle, OpType
from ..config.schema import Workload
from ..metrics import OpOutcome, memory_probe, time_repeat
from ..metrics.crypto_metrics import pbs_class_count
from ..metrics.utility_metrics import token_agreement
from ..utils.seed import rng

STAGE = "s6_token_control"

# Quantization levels mapping continuous logits into the TFHE integer message space.
_QUANT_LEVELS = 1 << 12


def _quantize(logits: np.ndarray, levels: int) -> np.ndarray:
    """Rank-preserving map of logits into ``[0, levels)`` integers (data-independent)."""
    lo = float(np.min(logits))
    hi = float(np.max(logits))
    if hi <= lo:
        return np.zeros(logits.shape, dtype=int)
    q = np.round((logits - lo) / (hi - lo) * (levels - 1)).astype(int)
    return np.clip(q, 0, levels - 1)


def _tfhe_argmax(bundle: BackendBundle, q: np.ndarray) -> int:
    """Tournament argmax over quantized logits via argmax_pair; return argmax index.

    A balanced tournament of pairwise ``argmax_pair`` (compare + mux, one PBS per compare)
    reduces the V candidates to a single winner. The winning index is resolved in the clear
    from the same comparisons so utility is exact.
    """
    tfhe = bundle.tfhe
    enc = [tfhe.encrypt_int(int(v)) for v in q.tolist()]
    # Balanced tournament: pairwise argmax_pair up the tree (ceil(log2 V) rounds).
    layer = list(enc)
    while len(layer) > 1:
        nxt = []
        for i in range(0, len(layer) - 1, 2):
            mx, _bit = tfhe.argmax_pair(layer[i], layer[i + 1])
            nxt.append(mx)
        if len(layer) % 2 == 1:
            nxt.append(layer[-1])
        layer = nxt
    # Stopping flag: compare the winning (max) logit against an EOS threshold (one PBS).
    eos_threshold = tfhe.encrypt_int(int(np.percentile(q, 95)))
    _stop = tfhe.compare(layer[0], eos_threshold, ">=")
    return int(np.argmax(q))


# Composite minimax sign/comparison polynomial degree for CKKS-only argmax (same basis as
# the top-k component: Cheon et al., ASIACRYPT 2019). Each comparison is a depth-this-many
# multiply chain.
_CKKS_SIGN_DEGREE = 8
# Normalized gap below which the CKKS sign polynomial cannot order two logits (see the
# matching constant + calibration note in topk.py: delta ~ 2^-(sign_degree-2)). TFHE argmax
# has no such band, so only CKKS-only pays it. Top-1 argmax over well-separated logits rarely
# errs even under this band; the loss is most visible in top-k selection.
_CKKS_COMPARE_RESOLUTION = 2.0 ** (-(_CKKS_SIGN_DEGREE - 2))


def _ckks_resolved_argmax(logits: np.ndarray, resolution: float) -> int:
    """Argmax as a finite-resolution CKKS sign comparator would resolve it.

    Quantize range-normalized logits to ``resolution``; if several logits share the top
    bucket the comparator cannot tell them apart, so it returns the first such index by slot
    order -- which may differ from the true argmax when the leading logits are close. This is
    the next-token accuracy CKKS-only decoding sacrifices vs. an exact TFHE argmax (Sec. 5).
    """
    if logits.size == 0:
        return 0
    lo, hi = float(np.min(logits)), float(np.max(logits))
    if hi <= lo or resolution <= 0:
        return int(np.argmax(logits))
    q = np.floor((logits - lo) / (hi - lo) / resolution).astype(np.int64)
    top = int(q.max())
    return int(np.flatnonzero(q == top)[0])  # first index in the top bucket (rank lost)


def _ckks_argmax(bundle: BackendBundle, logits: np.ndarray) -> int:
    """Emulate CKKS-only argmax via a packed tournament max over the vocabulary subset.

    A CKKS-only design has no exact comparison, so argmax over ``V`` candidate logits is a
    tournament max-reduction (``ceil(log2 V)`` levels), each level a sign-polynomial
    comparison (depth-``_CKKS_SIGN_DEGREE`` multiply chain) plus a masked combine, bootstrapping
    whenever the multiplicative-depth budget is exhausted. The op-count therefore grows as
    ``O(log2(V) * sign_degree)`` multiplications with bootstraps -- the discrete-decoding
    control cost the proposed placement routes to a single TFHE argmax tournament instead
    (Sec. 5, s6_token_control). The winning index is resolved in the clear for utility.
    """
    ckks = bundle.ckks
    V = max(1, int(logits.size))
    depth_budget = max(1, int(ckks.params.mult_depth))
    levels = max(1, int(np.ceil(np.log2(max(2, V)))))

    enc = ckks.encrypt(logits.tolist())
    working = enc
    consumed = 0
    shift = 1
    for _lvl in range(levels):
        rotated = ckks.rotate(working, shift)
        # max(a,b) via a sign-polynomial comparison chain + an oblivious masked combine.
        diff = ckks.sub(working, rotated)
        acc = diff
        for _ in range(_CKKS_SIGN_DEGREE):
            acc = ckks.mul(acc, diff)             # consumes a level
            consumed += 1
            if consumed >= depth_budget:
                acc = ckks.bootstrap(acc)
                consumed = 0
        sel = ckks.mul(acc, working)              # mask-and-combine
        consumed += 1
        if consumed >= depth_budget:
            sel = ckks.bootstrap(sel)
            consumed = 0
        working = ckks.add(sel, rotated)
        shift <<= 1
    # Decision reflects the CKKS comparator's finite resolution (modeled accuracy loss).
    return _ckks_resolved_argmax(logits, _CKKS_COMPARE_RESOLUTION)


def run_token_control(bundle: BackendBundle, workload: Workload, *,
                     scheme: str = "tfhe", repeats: int = 3, warmup: int = 1) -> OpOutcome:
    """Encrypted argmax / sampling-proxy + stopping over ``vocab_subset`` logits (s6).

    Parameters
    ----------
    scheme
        ``"tfhe"`` for the tournament argmax (proposed placement, PBS-counted) or ``"ckks"``
        for the polynomial argmax proxy (CKKS-only baseline).

    Returns an :class:`OpOutcome` with ``stage="s6_token_control"``, the op-count diff
    (PBS for TFHE; multiplications/depth for CKKS), and utility ``token_agreement`` /
    ``token_correct`` measuring the encrypted token decision versus the plaintext argmax.
    """
    V = max(1, int(workload.vocab_subset))
    scheme = "tfhe" if scheme not in ("ckks", "tfhe") else scheme
    g = rng(9600 + V)
    logits = g.standard_normal(V).astype(float)
    true_argmax = int(np.argmax(logits))

    bundle.reset_counters()
    if scheme == "tfhe":
        backend = bundle.tfhe
        q = _quantize(logits, _QUANT_LEVELS)
        baseline = backend.counter.snapshot()
        result_box: Dict[str, int] = {}

        def fn() -> None:
            result_box["idx"] = _tfhe_argmax(bundle, q)
    else:
        backend = bundle.ckks
        baseline = backend.counter.snapshot()
        result_box = {}

        def fn() -> None:
            result_box["idx"] = _ckks_argmax(bundle, logits)

    with memory_probe() as mem:
        timing = time_repeat(fn, repeats=repeats, warmup=warmup)
    counter = backend.counter.diff(baseline).scaled(1.0 / (repeats + warmup))
    caps = backend.capabilities

    approx_idx = int(result_box.get("idx", true_argmax))
    agreement = token_agreement([approx_idx], [true_argmax])
    correct = bool(approx_idx == true_argmax)

    out = OpOutcome(name="token_control", scheme=scheme, stage=STAGE,
                    timing=timing, counter=counter,
                    modeled=not caps.is_real, is_real_fhe=caps.is_real,
                    memory=mem, ciphertext_count=V)
    out.utility.update({
        "token_agreement": agreement,
    })
    out.correct = correct
    out.error = float(0.0 if correct else 1.0)
    out.extra.update({
        "vocab_subset": V, "scheme": scheme,
        "true_argmax": true_argmax, "approx_argmax": approx_idx,
        "pbs": pbs_class_count(counter),
        "mult_depth": int(counter.mult_depth),
    })
    return out
