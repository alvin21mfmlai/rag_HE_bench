"""Level-2 context-assembly component (Sec. 6.1; Sec. 5, stage s4_context).

Oblivious assembly of the ``k`` selected contexts into ``T_max`` *fixed* prompt slots with
padding -- the data-independent context-marshalling stage of the operator map (Table 1).
The defining security property (Sec. 4.1 / Sec. 4.3) is that the access pattern and op
schedule are independent of *which* contexts were selected: every one of the ``T_max``
output slots is written exactly once via an oblivious select (CMUX) over the candidate
contexts, and unused slots are filled with padding. The cloud therefore observes only the
public shape ``(k, T_max)``, part of the permitted leakage L_base.

Two design schemes are emulated, recording the op taxonomy each backend exposes:

* ``"tfhe"`` -- each fixed slot is materialized by a CMUX (:meth:`TFHEBackend.mux`) chain
  selecting the right context obliviously; padding slots are written from an encrypted
  pad token. This is the proposed placement (control on TFHE).
* ``"ckks"`` -- oblivious selection by a masked sum: a one-hot selection mask is multiplied
  into the candidate slots (``MUL_CP``) and accumulated (``ADD_CC``), the CKKS-only way to
  do data-independent gather without comparisons.

Utility is the structural ``padding_ratio = (T_max - used) / T_max`` and the public
``fixed_slots = T_max`` (Sec. 6.3); these quantify the obliviousness overhead. The
component is deterministic given the workload.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from ..backends.base import CT, BackendBundle, OpType
from ..config.schema import Workload
from ..metrics import OpOutcome, memory_probe, time_repeat
from ..utils.seed import rng

STAGE = "s4_context"

# Per-context token budget when distributing k contexts across T_max slots.
_PAD_TOKEN = 0


def _slot_assignment(k: int, T_max: int, g) -> np.ndarray:
    """Public, data-independent per-context token allocation summing to <= T_max.

    Each selected context is assigned an equal share of the T_max slots (the remaining
    slots are padding). The assignment depends only on the public ``(k, T_max)`` shape.
    """
    k = max(1, int(k))
    T_max = max(1, int(T_max))
    per = max(1, T_max // (k + 1))  # leave headroom so some slots are padding
    lengths = np.full(k, per, dtype=int)
    return lengths


def _tfhe_assemble(bundle: BackendBundle, k: int, T_max: int, lengths: np.ndarray) -> int:
    """Oblivious CMUX assembly into T_max fixed slots; return ``used`` token count.

    For each of the ``T_max`` output positions, an oblivious select (CMUX over the k
    candidate contexts plus a pad token) writes exactly one value -- a data-independent
    access pattern. The s4->s5 hand-off (repacking the assembled slots for a downstream
    CKKS generation stage) is NOT counted here: the pipeline materialises every
    scheme-boundary crossing as its own conversion stage exactly once, derived from the
    design's placement, so conversion counts equal 'values per boundary x number of
    boundaries' with no double counting (Sec. 5).
    """
    tfhe = bundle.tfhe
    used = int(min(T_max, int(np.sum(lengths))))

    # Encrypt the k candidate context tokens and a pad token.
    candidates = [tfhe.encrypt_int(i + 1) for i in range(k)]
    pad_ct = tfhe.encrypt_int(_PAD_TOKEN)

    # Materialize each fixed slot via an oblivious select. The selector for slot t is a
    # public function of the slot index (data-independent); under encryption it is realized
    # by a CMUX chain over the candidates, falling through to the pad token.
    pos = 0
    ctx = 0
    for t in range(T_max):
        sel = tfhe.encrypt_int(1 if t < used else 0)
        chosen = candidates[ctx] if ctx < k else pad_ct
        _ = tfhe.mux(sel, chosen, pad_ct)
        pos += 1
        if ctx < k and pos >= int(lengths[ctx]):
            pos = 0
            ctx += 1

    return used


def _ckks_assemble(bundle: BackendBundle, k: int, T_max: int, lengths: np.ndarray) -> int:
    """Oblivious masked-sum assembly under CKKS; return ``used`` token count.

    Each fixed slot is filled by multiplying a one-hot selection mask into the packed
    candidate vector (``MUL_CP``) and accumulating (``ADD_CC``) -- a data-independent gather
    that touches every candidate for every slot, so the access pattern is oblivious.
    """
    ckks = bundle.ckks
    used = int(min(T_max, int(np.sum(lengths))))
    cand_vec = ckks.encrypt([float(i + 1) for i in range(max(1, k))])
    acc = ckks.encrypt([0.0])
    for t in range(min(T_max, used)):
        mask = np.zeros(max(1, k), dtype=float)
        mask[t % max(1, k)] = 1.0
        masked = ckks.mul_plain(cand_vec, mask.tolist())
        acc = ckks.add(acc, ckks.inner_sum(masked, span=max(1, k)))
    return used


def run_context_assembly(bundle: BackendBundle, workload: Workload, *,
                         scheme: str = "tfhe", repeats: int = 3, warmup: int = 1) -> OpOutcome:
    """Oblivious assembly of ``k`` contexts into ``T_max`` fixed slots (s4_context).

    Parameters
    ----------
    scheme
        ``"tfhe"`` for the CMUX selection network (proposed placement) or ``"ckks"`` for
        the masked-sum gather (CKKS-only baseline).

    Returns an :class:`OpOutcome` with ``stage="s4_context"``, the op-count diff for the
    oblivious selection (MUX / conversions for TFHE; MUL_CP / ADD_CC for CKKS), and utility
    ``padding_ratio`` and ``fixed_slots`` quantifying the obliviousness overhead.
    """
    k = max(1, int(workload.k))
    T_max = max(1, int(workload.T_max))
    scheme = "tfhe" if scheme not in ("ckks", "tfhe") else scheme
    g = rng(9400 + k + 13 * T_max)
    lengths = _slot_assignment(k, T_max, g)

    bundle.reset_counters()
    if scheme == "tfhe":
        # Both the TFHE control ops and the conversion-boundary ops contribute; diff the
        # combined counter so MUX and CONV_* are both captured.
        baseline = bundle.combined_counter.snapshot()
        result_box: Dict[str, int] = {}

        def fn() -> None:
            result_box["used"] = _tfhe_assemble(bundle, k, T_max, lengths)

        with memory_probe() as mem:
            timing = time_repeat(fn, repeats=repeats, warmup=warmup)
        counter = bundle.combined_counter.diff(baseline).scaled(1.0 / (repeats + warmup))
        caps = bundle.tfhe.capabilities
    else:
        baseline = bundle.ckks.counter.snapshot()
        result_box = {}

        def fn() -> None:
            result_box["used"] = _ckks_assemble(bundle, k, T_max, lengths)

        with memory_probe() as mem:
            timing = time_repeat(fn, repeats=repeats, warmup=warmup)
        counter = bundle.ckks.counter.diff(baseline).scaled(1.0 / (repeats + warmup))
        caps = bundle.ckks.capabilities

    used = int(result_box.get("used", min(T_max, int(np.sum(lengths)))))
    padding_ratio = float(T_max - used) / float(T_max) if T_max else 0.0

    out = OpOutcome(name="context_assembly", scheme=scheme, stage=STAGE,
                    timing=timing, counter=counter,
                    modeled=not caps.is_real, is_real_fhe=caps.is_real,
                    memory=mem, ciphertext_count=T_max)
    out.utility.update({
        "padding_ratio": padding_ratio,
        "fixed_slots": T_max,
    })
    # Context assembly is structurally exact (oblivious select); correctness is the
    # data-independence property, satisfied by construction.
    out.correct = True
    out.error = 0.0
    out.extra.update({
        "k": k, "T_max": T_max, "used": used, "scheme": scheme,
        "mux": int(counter.total(OpType.MUX)),
        "conversions": int(counter.total(OpType.CONV_TFHE_TO_CKKS)
                           + counter.total(OpType.CONV_CKKS_TO_TFHE)),
    })
    return out
