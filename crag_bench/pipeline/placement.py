"""Stage-aware scheme placement engine (Sec. 5.3).

The paper's central design contribution is a *stage-aware* placement function

    Pi : S_j  ->  {CKKS, TFHE, Hybrid, Boundary}

that assigns each of the six canonical RAG stages to the homomorphic scheme whose
cost/leakage profile best matches the stage's dominant operator class (Sec. 5, Table 1).
The placement rule is deliberately *conservative*: a stage stays in CKKS (cheap packed
SIMD arithmetic) unless its measured operator mix is dominated by control flow
(comparisons / selection / argmax), in which case TFHE is preferred; conversion-dominated
stages are flagged as a *Boundary*; stages that mix significant arithmetic *and* control
are flagged *Hybrid* (the per-operator split the proposed co-design exploits).

This module is pure-policy: it consumes :class:`~crag_bench.backends.base.OpCounter`
op-count evidence (produced by the kernels / components layers) and a
:class:`~crag_bench.config.schema.DesignSpec`, and emits the placement recommendation and
break-even analysis the reporting layer turns into the paper's design-comparison tables.
It performs no homomorphic computation and pulls in no optional dependencies.
"""

from __future__ import annotations

from typing import Dict, Mapping, Union

from ..backends.base import (
    ARITHMETIC_OPS,
    CONTROL_OPS,
    CONVERSION_OPS,
    OpCounter,
    OpType,
)
from ..config.schema import DesignSpec


# --------------------------------------------------------------------------------------
# Canonical stage -> component mapping
# --------------------------------------------------------------------------------------
# Each of the six canonical RAG stages (Sec. 5 / Table 1) is realised by exactly one
# Level-2 component (see :mod:`crag_bench.components`). The query-embedding stage has no
# dedicated component in the suite -- the embedding linear algebra is exercised by the
# similarity component's packed dot products -- so it reuses ``"similarity"``.
STAGE_TO_COMPONENT: Dict[str, str] = {
    "s1_query_embed": "similarity",     # reuse: packed linear algebra of similarity scoring
    "s2_similarity": "similarity",
    "s3_topk": "topk",
    "s4_context": "context_assembly",
    "s5_generation": "generation_block",
    "s6_token_control": "token_control",
}


# --------------------------------------------------------------------------------------
# Placement labels and category names
# --------------------------------------------------------------------------------------
# Placement targets Pi(S_j) emitted by :meth:`PlacementEngine.recommend`.
PLACEMENT_CKKS = "CKKS"
PLACEMENT_TFHE = "TFHE"
PLACEMENT_HYBRID = "Hybrid"
PLACEMENT_BOUNDARY = "Boundary"

# Operator-class names produced by :meth:`PlacementEngine.classify`.
CATEGORY_ARITHMETIC = "arithmetic"
CATEGORY_CONTROL = "control"
CATEGORY_CONVERSION = "conversion"

# Fraction of total ops a class must reach to be considered "significant" for the
# Hybrid test (both arithmetic and control significant => Hybrid). Conservative default.
_SIGNIFICANCE = 0.25


# Reverse lookup: op-value string ("ckks.mul_cc") -> OpType, so dicts that have been
# serialised through ``OpCounter.as_dict`` (string keys) can still be classified.
_OPVALUE_TO_OPTYPE: Dict[str, OpType] = {op.value: op for op in OpType}


def _category_of(op: object) -> str:
    """Map an op key (``OpType``, its ``.value`` string, or a category name) to a class.

    Returns one of ``arithmetic`` / ``control`` / ``conversion``, or ``""`` if the key is
    not a recognised operator (e.g. already an aggregate category name).
    """
    if isinstance(op, OpType):
        opt = op
    elif isinstance(op, str):
        if op in (CATEGORY_ARITHMETIC, CATEGORY_CONTROL, CATEGORY_CONVERSION):
            return op
        opt = _OPVALUE_TO_OPTYPE.get(op)
        if opt is None:
            return ""
    else:
        return ""
    if opt in ARITHMETIC_OPS:
        return CATEGORY_ARITHMETIC
    if opt in CONTROL_OPS:
        return CATEGORY_CONTROL
    if opt in CONVERSION_OPS:
        return CATEGORY_CONVERSION
    return ""


def _category_totals(op_counts: Union[OpCounter, Mapping]) -> Dict[str, int]:
    """Aggregate raw op counts into {arithmetic, control, conversion} totals.

    Accepts either an :class:`OpCounter` (uses its ``counts`` mapping of ``OpType`` keys)
    or a plain mapping whose keys are ``OpType`` members, op-value strings, or the three
    category names themselves (already-aggregated input is passed through).
    """
    agg = {CATEGORY_ARITHMETIC: 0, CATEGORY_CONTROL: 0, CATEGORY_CONVERSION: 0}
    if isinstance(op_counts, OpCounter):
        items = op_counts.counts.items()
    elif isinstance(op_counts, Mapping):
        items = op_counts.items()
    else:  # pragma: no cover - defensive
        raise TypeError(
            "classify() expects an OpCounter or a mapping of op->count, "
            f"got {type(op_counts).__name__}"
        )
    for op, count in items:
        cat = _category_of(op)
        if cat:
            agg[cat] += int(count)
    return agg


class PlacementEngine:
    """Compute and reason about the per-stage scheme placement Pi (Sec. 5.3).

    Constructed from a :class:`~crag_bench.config.schema.DesignSpec` (the placement under
    test). The engine exposes:

    * :meth:`scheme_for` / :meth:`conversion_boundaries` -- thin delegations to the design,
      so callers can treat the engine as the single placement authority.
    * :meth:`classify` -- reduce an op-count diff to its dominant operator class.
    * :meth:`recommend` -- apply the conservative placement rule to per-stage dominance
      evidence, returning Pi(S_j) in {CKKS, TFHE, Hybrid, Boundary}.
    * :meth:`break_even` -- compare a CKKS vs. TFHE cost for a stage and report which
      scheme is cheaper and by what ratio (feeds the paper's break-even figures).
    """

    def __init__(self, design: DesignSpec) -> None:
        self.design = design

    # -- delegations to the design -----------------------------------------------------
    def scheme_for(self, stage: str) -> str:
        """Scheme assigned to ``stage`` by the underlying design (``ckks``/``tfhe``/``hybrid``)."""
        return self.design.scheme_for(stage)

    def conversion_boundaries(self) -> list:
        """Adjacent-stage CKKS<->TFHE transitions requiring a conversion (delegated)."""
        return self.design.conversion_boundaries()

    # -- operator-class classification -------------------------------------------------
    def classify(self, op_counts: Union[OpCounter, Mapping]) -> str:
        """Return the dominant operator class of an op-count diff.

        ``op_counts`` is an :class:`OpCounter` or a mapping of op-key -> count. Keys may be
        ``OpType`` members, their ``.value`` strings, or already-aggregated category names.
        Classification uses the spine's ``ARITHMETIC_OPS`` / ``CONTROL_OPS`` /
        ``CONVERSION_OPS`` sets so it is identical across backends. Ties and empty input
        resolve conservatively to ``arithmetic`` (CKKS-favouring), matching the placement
        rule's default-to-CKKS stance.
        """
        agg = _category_totals(op_counts)
        if not any(agg.values()):
            return CATEGORY_ARITHMETIC
        # Conservative tie-break order: arithmetic > control > conversion.
        order = (CATEGORY_ARITHMETIC, CATEGORY_CONTROL, CATEGORY_CONVERSION)
        best_cat = order[0]
        best_val = agg[best_cat]
        for cat in order[1:]:
            if agg[cat] > best_val:
                best_cat, best_val = cat, agg[cat]
        return best_cat

    # -- placement recommendation ------------------------------------------------------
    def recommend(self, stage_dominance: Dict[str, str]) -> Dict[str, str]:
        """Apply the conservative stage-aware placement rule Pi (Sec. 5.3).

        ``stage_dominance`` maps each stage name to evidence about its operator mix. A
        value may be:

        * a category string -- ``"arithmetic"`` / ``"control"`` / ``"conversion"``, or
        * the placement label ``"hybrid"`` for a stage with both classes significant, or
        * an :class:`OpCounter` / op-count mapping, which is classified on the fly (and
          additionally inspected for joint arithmetic+control significance => Hybrid).

        The rule (conservative, CKKS-favouring):

        * conversion-dominant            -> ``Boundary``
        * both arithmetic & control significant (or explicit ``hybrid``) -> ``Hybrid``
        * control-dominant               -> ``TFHE``
        * otherwise (arithmetic / unknown / empty) -> ``CKKS``

        Returns ``{stage -> Pi(S_j)}`` with Pi(S_j) in {CKKS, TFHE, Hybrid, Boundary}.
        """
        out: Dict[str, str] = {}
        for stage, evidence in stage_dominance.items():
            out[stage] = self._place_one(evidence)
        return out

    def _place_one(self, evidence: Union[str, OpCounter, Mapping]) -> str:
        """Resolve a single stage's placement label from its dominance evidence."""
        # Explicit category / hybrid label.
        if isinstance(evidence, str):
            label = evidence.strip().lower()
            if label == PLACEMENT_HYBRID.lower():
                return PLACEMENT_HYBRID
            if label == CATEGORY_CONVERSION:
                return PLACEMENT_BOUNDARY
            if label == CATEGORY_CONTROL:
                return PLACEMENT_TFHE
            # arithmetic, unknown, or empty -> stay CKKS (conservative default).
            return PLACEMENT_CKKS

        # Op-count evidence: check joint significance before falling back to dominance.
        agg = _category_totals(evidence)
        total = sum(agg.values())
        dominant = self.classify(evidence)
        if dominant == CATEGORY_CONVERSION:
            return PLACEMENT_BOUNDARY
        if total > 0:
            arith_sig = agg[CATEGORY_ARITHMETIC] / total >= _SIGNIFICANCE
            ctrl_sig = agg[CATEGORY_CONTROL] / total >= _SIGNIFICANCE
            if arith_sig and ctrl_sig:
                return PLACEMENT_HYBRID
        if dominant == CATEGORY_CONTROL:
            return PLACEMENT_TFHE
        return PLACEMENT_CKKS

    # -- break-even analysis -----------------------------------------------------------
    def break_even(self, ckks_cost: float, tfhe_cost: float) -> Dict[str, object]:
        """Compare CKKS vs. TFHE cost for a stage and report the crossover (Sec. 5.3).

        ``ckks_cost`` / ``tfhe_cost`` are non-negative scalar costs (e.g. seconds or
        modeled latency) for evaluating the same stage under each scheme. Returns a dict:

        * ``ckks_cost`` / ``tfhe_cost``     -- the inputs (floats),
        * ``cheaper``                       -- ``"ckks"`` / ``"tfhe"`` / ``"tie"``,
        * ``recommended``                   -- placement label of the cheaper scheme,
        * ``ratio``                         -- tfhe_cost / ckks_cost (the break-even ratio;
                                               >1 means CKKS is cheaper), ``inf`` if CKKS
                                               is free while TFHE is not,
        * ``speedup``                       -- max/min of the two costs (>=1),
        * ``margin``                        -- absolute |tfhe_cost - ckks_cost|.

        A ``ratio`` of 1 is the break-even point where the two schemes cost the same.
        """
        ck = float(ckks_cost)
        tf = float(tfhe_cost)
        margin = abs(tf - ck)
        if ck <= 0.0 and tf <= 0.0:
            cheaper, recommended = "tie", PLACEMENT_CKKS
            ratio, speedup = 1.0, 1.0
        elif ck <= 0.0:
            cheaper, recommended = "ckks", PLACEMENT_CKKS
            ratio, speedup = float("inf"), float("inf")
        elif tf <= 0.0:
            cheaper, recommended = "tfhe", PLACEMENT_TFHE
            ratio, speedup = 0.0, float("inf")
        else:
            ratio = tf / ck
            hi, lo = (tf, ck) if tf >= ck else (ck, tf)
            speedup = hi / lo
            if ratio > 1.0:
                cheaper, recommended = "ckks", PLACEMENT_CKKS
            elif ratio < 1.0:
                cheaper, recommended = "tfhe", PLACEMENT_TFHE
            else:
                cheaper, recommended = "tie", PLACEMENT_CKKS
        return {
            "ckks_cost": ck,
            "tfhe_cost": tf,
            "cheaper": cheaper,
            "recommended": recommended,
            "ratio": ratio,
            "speedup": speedup,
            "margin": margin,
        }
