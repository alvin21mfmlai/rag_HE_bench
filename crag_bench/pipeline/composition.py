"""Level-4 analytical composition: scale measured component costs to a large workload.

The top rung of the benchmark ladder (Sec. 6.1) reports costs at workload sizes that are
infeasible to execute end-to-end under real FHE (``|D|`` up to millions, full hidden size,
long generations). Rather than fabricate those numbers, the paper's methodology *measures*
each component at a tractable *sampled* size and then **scales** the measurement to the
target workload using the component's documented asymptotic cost law (Sec. 5). This module
performs exactly that, keeping the measured basis and the scaling factors explicit so the
report can always separate *measured* from *extrapolated* (a requirement of Sec. 6.3).

Documented per-stage complexity laws (Sec. 5, operator map / Table 1):

  * ``s1_query_embed`` / ``s2_similarity`` -- ~``O(D * d)``: one ciphertext-plaintext dot
    per document, each over a ``d``-dimensional packed vector. Scale by
    ``(D / sampled_D) * (d / sampled_d)``.
  * ``s3_topk`` -- ~``O(D)`` programmable bootstraps (a comparison per candidate; the
    selection network is linear in ``D`` up to the ``log k`` tournament refinement). Scale
    by ``(D / sampled_D) * log2(k)/log2(sampled_k)`` (the ``D log k`` form).
  * ``s4_context`` -- ~``O(k * T_max)``: an oblivious select per fixed prompt slot over the
    ``k`` candidates. Scale by ``(k * T_max)/(sampled_k * sampled_T_max)``.
  * ``s5_generation`` -- ~``O(layers * (T_max + L_max) * hidden^2)``: the dominant
    transformer arithmetic, measured on a single tiled block and scaled by the full layer
    count, sequence length and the quadratic hidden-size blow-up.
  * ``s6_token_control`` -- ~``O(L_max * vocab_subset)``: an argmax tournament per generated
    token over the candidate vocabulary. Scale by
    ``(L_max * vocab_subset)/(sampled_L_max * sampled_vocab_subset)``.

Conversion boundaries are linear in the number of boundary values (Sec. 5); their measured
cost is carried through and (conservatively) left at its measured scale -- the boundary
width does not grow with ``|D|``.

The result is a :class:`MeasurementRecord` with ``is_extrapolated=True``; the measured
per-component outcomes and the scaling factors are stored verbatim in
``extra["measured_basis"]`` and ``extra["scaling"]`` so the two are never conflated.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from ..backends.base import BackendBundle, OpCounter, OpType
from ..config.schema import DesignSpec, Workload
from ..metrics import MeasurementRecord, OpOutcome, StageResult, UtilityMetrics
from ..metrics.crypto_metrics import aggregate_crypto, stage_result_from_outcome
from ..metrics.leakage_metrics import build_leakage_profile
from ..utils.env import capture_env


# Canonical stage order, mirroring DesignSpec.STAGES.
_STAGES = DesignSpec.STAGES

# Which component outcome (by name) supplies the measured basis for each stage. s1 reuses
# the similarity measurement (same packed linear algebra), as in the live pipeline.
_STAGE_BASIS: Dict[str, str] = {
    "s1_query_embed": "similarity",
    "s2_similarity": "similarity",
    "s3_topk": "topk",
    "s4_context": "context_assembly",
    "s5_generation": "generation_block",
    "s6_token_control": "token_control",
}

_PIPELINE_SEED = 1234


def _f(x: Optional[float], default: float = 1.0) -> float:
    """Coerce to a positive float, falling back to ``default`` for missing / non-positive."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return v if v > 0 else default


def _safe_ratio(target: float, basis: float) -> float:
    """``target / basis`` guarded so a zero / missing basis never divides by zero."""
    t = _f(target, 0.0)
    b = _f(basis, 0.0)
    if b <= 0.0:
        return 1.0 if t <= 0.0 else t
    return t / b


def _stage_scaling(stage: str, outcome: OpOutcome, workload: Workload) -> Tuple[float, dict]:
    """Return the multiplicative latency-scaling factor and its breakdown for a stage.

    The factor scales the *measured* sampled-size latency of ``outcome`` up to the full
    ``workload`` size using the stage's documented complexity law (module docstring). The
    measured sampled sizes are read from the component's ``extra`` (which the Level-2
    components record precisely for this purpose); workload fields supply the target sizes.
    """
    extra = outcome.extra or {}
    breakdown: dict = {}

    if stage in ("s1_query_embed", "s2_similarity"):
        # similarity ~ O(D * d). The component scored ``scored`` rows of dim ``sampled_d``.
        sampled_D = _f(extra.get("scored"), _f(extra.get("D"), 1.0))
        sampled_d = _f(extra.get("d"), _f(workload.d, 1.0))
        d_factor = _safe_ratio(workload.D, sampled_D)
        dim_factor = _safe_ratio(workload.d, sampled_d)
        factor = d_factor * dim_factor
        breakdown = {"law": "O(D*d)", "D_factor": d_factor, "d_factor": dim_factor,
                     "sampled_D": sampled_D, "sampled_d": sampled_d}

    elif stage == "s3_topk":
        # top-k ~ O(D) PBS with an O(log k) tournament refinement -> O(D log k).
        sampled_D = _f(extra.get("D"), 1.0)
        sampled_k = _f(extra.get("k"), 1.0)
        d_factor = _safe_ratio(workload.D, sampled_D)
        # log2(k)/log2(sampled_k), guarded; log2(1)=0 so use max(.,1) inside the log argument.
        logk = math.log2(max(2.0, _f(workload.k, 2.0)))
        logk0 = math.log2(max(2.0, sampled_k))
        k_factor = logk / logk0 if logk0 > 0 else 1.0
        factor = d_factor * k_factor
        breakdown = {"law": "O(D log k)", "D_factor": d_factor, "logk_factor": k_factor,
                     "sampled_D": sampled_D, "sampled_k": sampled_k}

    elif stage == "s4_context":
        # context assembly ~ O(k * T_max): one oblivious select per fixed slot.
        sampled_k = _f(extra.get("k"), 1.0)
        sampled_T = _f(extra.get("T_max"), 1.0)
        target = _f(workload.k, 1.0) * _f(workload.T_max, 1.0)
        basis = sampled_k * sampled_T
        factor = _safe_ratio(target, basis)
        breakdown = {"law": "O(k*T_max)", "factor": factor,
                     "sampled_k": sampled_k, "sampled_T_max": sampled_T}

    elif stage == "s5_generation":
        # generation ~ O(layers * (T_max + L_max) * hidden^2). The block was measured on one
        # tiled layer at one token; scale by layers, sequence length, and the quadratic
        # hidden-size blow-up relative to the measured tile.
        sampled_hidden = _f(extra.get("tile"), _f(extra.get("hidden"), 1.0))
        sampled_tokens = _f(extra.get("n_tokens"), 1.0)
        hidden_factor = _safe_ratio(workload.hidden, sampled_hidden) ** 2
        layer_factor = _f(workload.layers, 1.0)
        seq_factor = _safe_ratio(_f(workload.T_max, 0.0) + _f(workload.L_max, 0.0),
                                 sampled_tokens)
        factor = hidden_factor * layer_factor * seq_factor
        breakdown = {"law": "O(layers*(T_max+L_max)*hidden^2)",
                     "hidden2_factor": hidden_factor, "layer_factor": layer_factor,
                     "seq_factor": seq_factor, "sampled_hidden": sampled_hidden,
                     "sampled_tokens": sampled_tokens}

    elif stage == "s6_token_control":
        # token control ~ O(L_max * vocab_subset): an argmax tournament per generated token.
        sampled_V = _f(extra.get("vocab_subset"), 1.0)
        target = _f(workload.L_max, 1.0) * _f(workload.vocab_subset, 1.0)
        basis = sampled_V  # the component measured one decode step over the full vocab_subset
        factor = _safe_ratio(target, basis)
        breakdown = {"law": "O(L_max*vocab_subset)", "factor": factor,
                     "sampled_vocab_subset": sampled_V}

    else:  # pragma: no cover - defensive
        factor = 1.0
        breakdown = {"law": "identity"}

    breakdown["factor_total"] = float(factor)
    return float(factor), breakdown


def _scaled_stage_result(stage: str, scheme: str, outcome: OpOutcome,
                         factor: float) -> StageResult:
    """Build an extrapolated StageResult by scaling the measured outcome by ``factor``.

    Op counts and the measured latency are multiplied by the complexity factor; the
    multiplicative depth is *not* scaled (it is a per-element property of the circuit, not a
    function of the workload width). The result is marked as carrying the basis stage's
    scheme and notes the scaling so the report can flag it as extrapolated.
    """
    # Scale the op-count diff so the headline counters reflect the full workload.
    scaled = OpCounter()
    for op, c in outcome.counter.counts.items():
        scaled.counts[op] = int(round(c * factor))
    for op, s in outcome.counter.modeled_seconds.items():
        scaled.modeled_seconds[op] = float(s * factor)
    scaled.mult_depth = outcome.counter.mult_depth

    # Build a scaled OpOutcome carrying the scaled latency and counter, then convert.
    scaled_outcome = OpOutcome(
        name=outcome.name,
        scheme=scheme,
        stage=stage,
        counter=scaled,
        modeled=outcome.modeled,
        is_real_fhe=outcome.is_real_fhe,
        ciphertext_count=int(round(outcome.ciphertext_count * factor)),
        comm_bytes=int(round(outcome.comm_bytes * factor)),
    )
    # Latency: scale the measured median (or modeled latency) linearly by the factor.
    scaled_outcome.timing.add(float(outcome.latency_s) * factor)

    result = stage_result_from_outcome(scaled_outcome, scheme=scheme)
    result.notes = f"extrapolated x{factor:.4g} from measured {outcome.name}"
    return result


def _conversion_result(boundary: Tuple[str, str], outcomes: Dict[str, OpOutcome]
                       ) -> Optional[StageResult]:
    """Carry the measured conversion cost for one boundary through unscaled (Sec. 5).

    Conversion is linear in the (workload-independent) boundary width, so the measured
    ``ckks_to_tfhe`` / ``tfhe_to_ckks`` outcome is reused at its measured scale. Returns
    ``None`` if no conversion measurement was supplied.
    """
    src_stage, dst_stage = boundary
    # Direction follows the source stage's scheme in the design (resolved by the caller).
    conv = outcomes.get("ckks_to_tfhe") or outcomes.get("tfhe_to_ckks") \
        or outcomes.get("conversion")
    if conv is None:
        return None
    result = stage_result_from_outcome(conv, scheme="hybrid")
    result.stage = f"conv_{src_stage}->{dst_stage}"
    result.notes = f"measured conversion boundary {src_stage}->{dst_stage} (unscaled)"
    return result


def analytical_compose(component_outcomes: Dict[str, OpOutcome], workload: Workload,
                       design: DesignSpec, bundle: BackendBundle) -> MeasurementRecord:
    """Compose measured component costs into a large-workload record (Level 4; Sec. 6.1).

    Parameters
    ----------
    component_outcomes
        Measured :class:`OpOutcome` per component at *sampled* sizes, keyed by component
        name (``"similarity"``, ``"topk"``, ``"context_assembly"``, ``"generation_block"``,
        ``"token_control"``) and optionally the conversion measurements
        (``"ckks_to_tfhe"`` / ``"tfhe_to_ckks"``).
    workload
        The (large) target workload to scale the measurements up to.
    design
        The placement under test (decides per-stage scheme + conversion boundaries).
    bundle
        The backend bundle the measurements were taken on (supplies the eval-key size and
        the real-FHE flag).

    Returns a :class:`MeasurementRecord` with ``is_extrapolated=True``. The scaled per-stage
    costs are aggregated into the crypto/systems metrics; the measured basis (each
    component's measured latency / op counts) and the per-stage scaling factors are kept
    separate in ``extra["measured_basis"]`` and ``extra["scaling"]`` so measured and
    extrapolated numbers are never conflated (Sec. 6.3).
    """
    stage_results: List[StageResult] = []
    scaling: Dict[str, dict] = {}
    measured_basis: Dict[str, dict] = {}

    # -- scale each of the six stages from its measured basis ----------------------
    for stage in _STAGES:
        basis_name = _STAGE_BASIS[stage]
        outcome = component_outcomes.get(basis_name)
        scheme = design.scheme_for(stage)
        if outcome is None:
            # No measurement for this component: contribute an empty (zero-cost) stage so
            # the aggregate stays well-defined and the gap is visible in the record.
            stage_results.append(StageResult(stage=stage, scheme=scheme, modeled=True,
                                             notes="no measured basis"))
            scaling[stage] = {"law": "missing", "factor_total": 0.0}
            continue

        factor, breakdown = _stage_scaling(stage, outcome, workload)
        stage_results.append(_scaled_stage_result(stage, scheme, outcome, factor))
        scaling[stage] = breakdown
        # Record the measured basis once per distinct component.
        if basis_name not in measured_basis:
            measured_basis[basis_name] = {
                "name": outcome.name,
                "measured_latency_s": float(outcome.latency_s),
                "measured_modeled": bool(outcome.modeled),
                "measured_is_real_fhe": bool(outcome.is_real_fhe),
                "sampled_extra": dict(outcome.extra),
                "op_counts": {op.value: int(c) for op, c in outcome.counter.counts.items()},
            }

    # -- carry measured conversion boundaries through unscaled ----------------------
    boundaries = design.conversion_boundaries()
    for boundary in boundaries:
        conv_result = _conversion_result(boundary, component_outcomes)
        if conv_result is not None:
            stage_results.append(conv_result)

    # -- Group 2: crypto / systems (now over the scaled stage costs) ----------------
    crypto = aggregate_crypto(
        stage_results,
        eval_key_bytes=bundle.total_key_bytes(),
        batch=max(1, int(workload.b)),
    )

    # -- Group 3: utility carried from the measured components (quality is size-stable) --
    utility = _compose_utility(component_outcomes, workload)

    # -- Group 1: leakage (same structural accounting as the live pipeline) ---------
    leakage = _compose_leakage(design, workload, len(boundaries))

    is_real_fhe = _bundle_is_real(bundle)
    record = MeasurementRecord(
        level="level4_large",
        design=design.kind.value,
        backend_label=bundle.label,
        workload=workload.to_dict(),
        dataset="synthetic",
        component="",
        crypto=crypto,
        utility=utility,
        leakage=leakage,
        is_real_fhe=is_real_fhe,
        is_extrapolated=True,
        seed=_PIPELINE_SEED,
        env=capture_env(),
    )
    record.extra.update({
        "measured_basis": measured_basis,
        "scaling": scaling,
        "conversion_boundaries": [list(b) for b in boundaries],
        "placement": {s: design.scheme_for(s) for s in _STAGES},
    })
    return record


# --------------------------------------------------------------------------------------
# Utility / leakage composition (mirrors the live pipeline's accounting)
# --------------------------------------------------------------------------------------
_SECRET_BRANCH_STAGES = ("s3_topk", "s4_context", "s6_token_control")


def _compose_utility(component_outcomes: Dict[str, OpOutcome],
                     workload: Workload) -> UtilityMetrics:
    """Carry the measured components' quality numbers into the extrapolated record.

    Retrieval / ranking / numerical-fidelity quality is a property of the *operators*, not
    the workload width, so the measured component utility is reported directly (the paper
    extrapolates *cost*, not *quality*).
    """
    util = UtilityMetrics()
    sim = component_outcomes.get("similarity")
    if sim is not None:
        for key in ("score_mae", "score_rmse", "score_max_abs_err", "score_cosine"):
            if key in sim.utility:
                setattr(util, key, sim.utility[key])
    topk = component_outcomes.get("topk")
    if topk is not None:
        util.topk_agreement = topk.utility.get("topk_agreement")
        util.rank_kendall_tau = topk.utility.get("rank_kendall_tau")
    tok = component_outcomes.get("token_control")
    if tok is not None:
        util.token_agreement = tok.utility.get("token_agreement")
    return util


def _compose_leakage(design: DesignSpec, workload: Workload, n_boundaries: int):
    """Leakage accounting identical to the live pipeline (Sec. 4.3): width-independent."""
    secret_branches = len(_SECRET_BRANCH_STAGES)
    neutralized = sum(
        1 for stage in _SECRET_BRANCH_STAGES
        if design.scheme_for(stage) in ("tfhe", "hybrid")
    )
    return build_leakage_profile(
        design, workload,
        conversions=int(n_boundaries),
        secret_branches=int(secret_branches),
        branches_neutralized=int(neutralized),
        data_independent=True,
    )


def _bundle_is_real(bundle: BackendBundle) -> bool:
    try:
        return bool(bundle.ckks.capabilities.is_real or bundle.tfhe.capabilities.is_real)
    except Exception:
        return False
