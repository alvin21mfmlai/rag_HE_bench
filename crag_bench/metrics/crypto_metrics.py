"""Cryptographic & systems metrics (paper metric group 2, Sec. 6.3).

These helpers translate the op-count *diff* carried by an :class:`OpOutcome` into the
per-stage :class:`StageResult` the paper reports, and aggregate a list of stage results
into the end-to-end :class:`CryptoSystemsMetrics`.

The mapping from the fine-grained :class:`OpType` taxonomy (Sec. 2.3) onto the
paper's headline counters (Table 2 / Sec. 6.3) is fixed here so every backend --
cost-model, numpy emulation, or real FHE -- is summarized identically:

    rotations       = ROTATE
    multiplications = MUL_CC + MUL_CP
    rescales        = RESCALE
    bootstraps      = BOOTSTRAP                              (CKKS level refresh)
    pbs             = PBS + COMPARE + SIGN + MUX + GATE      (TFHE bootstrap-class ops)
    conversions     = CONV_CKKS_TO_TFHE + CONV_TFHE_TO_CKKS

Latency comes from the measured wall-clock (``outcome.latency_s`` / ``timing.iqr_s``)
for real or numpy runs, or from the cost model's accumulated ``modeled_seconds`` when
``outcome.modeled`` is set. The conversion sub-latency is attributed from the
``modeled_seconds`` recorded against the conversion op types.
"""

from __future__ import annotations

from typing import List

from ..backends.base import OpCounter, OpType
from .outcome import OpOutcome
from .results import CryptoSystemsMetrics, StageResult


# Op types whose accumulated modeled latency is attributed to the conversion boundary.
_CONVERSION_OP_TYPES = (
    OpType.CONV_CKKS_TO_TFHE,
    OpType.CONV_TFHE_TO_CKKS,
    OpType.KEYSWITCH,
    OpType.EXTRACT,
    OpType.REPACK,
)


# TFHE bootstrap-class ops: each is realized by (at least) one programmable bootstrap, so
# the paper's headline "PBS count" aggregates all of them (a comparison, sign, CMUX select
# and boolean gate each cost ~one PBS). This is recorded identically by every backend.
_PBS_CLASS_OP_TYPES = (
    OpType.PBS, OpType.COMPARE, OpType.SIGN, OpType.MUX, OpType.GATE,
)


def pbs_class_count(counter: OpCounter) -> int:
    """Total bootstrap-class (PBS-equivalent) TFHE operations in ``counter``."""
    return int(sum(counter.total(op) for op in _PBS_CLASS_OP_TYPES))


def _headline_counts(counter: OpCounter) -> dict:
    """Collapse the fine-grained op taxonomy into the paper's headline counters."""
    t = counter.total
    return {
        "rotations": t(OpType.ROTATE),
        "multiplications": t(OpType.MUL_CC) + t(OpType.MUL_CP),
        "rescales": t(OpType.RESCALE),
        "bootstraps": t(OpType.BOOTSTRAP),
        "pbs": pbs_class_count(counter),
        "conversions": t(OpType.CONV_CKKS_TO_TFHE) + t(OpType.CONV_TFHE_TO_CKKS),
    }


def _conversion_time_s(counter: OpCounter) -> float:
    """Modeled latency attributed to the CKKS<->TFHE conversion boundary."""
    return float(sum(counter.modeled_seconds.get(op, 0.0) for op in _CONVERSION_OP_TYPES))


def stage_result_from_outcome(outcome: OpOutcome, scheme: str) -> StageResult:
    """Build the per-stage cost record for one RAG stage from its measurement.

    The op-count diff lives on ``outcome.counter``; ``scheme`` is the placement scheme
    for the stage ("ckks" | "tfhe" | "hybrid"). Latency is the measured median for
    real/numpy runs and the modeled latency for cost-model runs (both surfaced uniformly
    by :attr:`OpOutcome.latency_s`); the IQR is taken from the timing samples when
    available. See Sec. 6.3 for the reported per-stage metrics.
    """
    counter = outcome.counter
    headline = _headline_counts(counter)

    # Serialization-friendly op-count dict keyed by OpType *values* (matches OpCounter.as_dict).
    op_counts = {op.value: int(c) for op, c in counter.counts.items()}

    return StageResult(
        stage=outcome.stage,
        scheme=scheme,
        latency_s=float(outcome.latency_s),
        latency_iqr_s=float(outcome.timing.iqr_s),
        modeled=bool(outcome.modeled),
        op_counts=op_counts,
        dominant_category=counter.dominant_category(),
        ciphertext_count=int(outcome.ciphertext_count),
        memory_bytes=int(outcome.memory.peak_bytes),
        rotations=headline["rotations"],
        multiplications=headline["multiplications"],
        rescales=headline["rescales"],
        bootstraps=headline["bootstraps"],
        pbs=headline["pbs"],
        conversions=headline["conversions"],
        conversion_time_s=_conversion_time_s(counter),
        comm_bytes=int(outcome.comm_bytes),
    )


def aggregate_crypto(
    stage_results: List[StageResult],
    *,
    eval_key_bytes: int = 0,
    batch: int = 1,
) -> CryptoSystemsMetrics:
    """Aggregate per-stage costs into end-to-end cryptographic/systems metrics.

    The end-to-end latency is the sum of the (sequential) per-stage latencies; throughput
    is ``batch / e2e`` queries per second (guarded against division by zero). Headline
    op counters and communication/conversion time sum across stages; peak memory is the
    max over stages (stages execute one at a time). The aggregate is flagged ``modeled``
    if *any* contributing stage came from the cost model. See Sec. 6.3.
    """
    stages = list(stage_results)

    e2e_latency_s = float(sum(s.latency_s for s in stages))
    # IQRs of independent stage timings add in the worst case; sum is the reported spread.
    e2e_latency_iqr_s = float(sum(s.latency_iqr_s for s in stages))
    throughput_qps = (float(batch) / e2e_latency_s) if e2e_latency_s > 0 else 0.0

    return CryptoSystemsMetrics(
        e2e_latency_s=e2e_latency_s,
        e2e_latency_iqr_s=e2e_latency_iqr_s,
        throughput_qps=throughput_qps,
        total_ciphertexts=int(sum(s.ciphertext_count for s in stages)),
        peak_memory_bytes=int(max((s.memory_bytes for s in stages), default=0)),
        eval_key_bytes=int(eval_key_bytes),
        total_rotations=int(sum(s.rotations for s in stages)),
        total_multiplications=int(sum(s.multiplications for s in stages)),
        total_rescales=int(sum(s.rescales for s in stages)),
        total_bootstraps=int(sum(s.bootstraps for s in stages)),
        total_pbs=int(sum(s.pbs for s in stages)),
        total_conversions=int(sum(s.conversions for s in stages)),
        conversion_time_s=float(sum(s.conversion_time_s for s in stages)),
        comm_bytes=int(sum(s.comm_bytes for s in stages)),
        modeled=any(s.modeled for s in stages),
        stages=stages,
    )
