"""Canonical result records.

Every benchmark data point serializes to a :class:`MeasurementRecord` carrying the three
metric groups the paper prescribes (Sec. 6.3):

  1. Security & leakage  -- protected assets, L_base, secret-dependent branches removed,
                            number of CKKS<->TFHE conversions, data-independence flag.
  2. Cryptographic & systems -- latency (e2e + per-stage), throughput, ciphertext count,
                            memory, eval-key size, rotations, rescaling, CKKS bootstraps,
                            TFHE PBS, conversion time, communication size.
  3. Utility            -- recall@k, ranking/top-k agreement, EM/task score, token
                            agreement, CKKS numerical error.

Records are append-only JSONL friendly and round-trip through ``to_dict``/``from_dict``.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


# --------------------------------------------------------------------------------------
# Group 1: security & leakage
# --------------------------------------------------------------------------------------
@dataclass
class LeakageProfile:
    """Accounting of the permitted leakage L_base and what the design protects.

    ``measured_against_base`` is True iff the only observable metadata equals L_base
    (lambda, |D|, d, k, T_max, L_max, b, ct sizes, op schedule, padded access, coarse
    time). ``data_independent`` is True iff retrieval/decoding control flow does not
    branch on plaintext-dependent values from the cloud's view.
    """

    protected_assets: List[str] = field(default_factory=list)
    base_leakage: Dict[str, Any] = field(default_factory=dict)   # the L_base tuple values
    secret_dependent_branches: int = 0          # total secret-dependent decisions
    branches_padded_or_removed: int = 0          # how many were made data-independent
    ckks_tfhe_conversions: int = 0
    data_independent: bool = True
    extra_leakage: List[str] = field(default_factory=list)       # any leakage beyond L_base

    @property
    def leakage_consistent(self) -> bool:
        """True iff no leakage beyond L_base and all secret branches are neutralized."""
        return (not self.extra_leakage
                and self.data_independent
                and self.branches_padded_or_removed >= self.secret_dependent_branches)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["leakage_consistent"] = self.leakage_consistent
        return d


# --------------------------------------------------------------------------------------
# Group 2: cryptographic & systems (per-stage and aggregate)
# --------------------------------------------------------------------------------------
@dataclass
class StageResult:
    """Cost of a single RAG stage S_j."""

    stage: str
    scheme: str                      # "ckks" | "tfhe" | "hybrid"
    latency_s: float = 0.0
    latency_iqr_s: float = 0.0
    modeled: bool = False            # True if latency came from the analytical model
    op_counts: Dict[str, int] = field(default_factory=dict)
    dominant_category: str = "none"  # arithmetic | control | conversion
    ciphertext_count: int = 0
    memory_bytes: int = 0
    # convenience extracts of the most-reported op counts
    rotations: int = 0
    multiplications: int = 0
    rescales: int = 0
    bootstraps: int = 0
    pbs: int = 0
    conversions: int = 0
    conversion_time_s: float = 0.0
    comm_bytes: int = 0
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class CryptoSystemsMetrics:
    """Aggregate cryptographic / systems metrics for one measurement."""

    e2e_latency_s: float = 0.0
    e2e_latency_iqr_s: float = 0.0
    throughput_qps: float = 0.0
    total_ciphertexts: int = 0
    peak_memory_bytes: int = 0
    eval_key_bytes: int = 0
    total_rotations: int = 0
    total_multiplications: int = 0
    total_rescales: int = 0
    total_bootstraps: int = 0
    total_pbs: int = 0
    total_conversions: int = 0
    conversion_time_s: float = 0.0
    comm_bytes: int = 0
    modeled: bool = False
    stages: List[StageResult] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["stages"] = [s.to_dict() if isinstance(s, StageResult) else s for s in self.stages]
        return d


# --------------------------------------------------------------------------------------
# Group 3: utility
# --------------------------------------------------------------------------------------
@dataclass
class UtilityMetrics:
    """Retrieval + generation quality and CKKS numerical fidelity."""

    recall_at_k: Optional[float] = None
    ndcg_at_k: Optional[float] = None
    mrr: Optional[float] = None
    topk_agreement: Optional[float] = None       # vs plaintext top-k (set overlap)
    rank_kendall_tau: Optional[float] = None
    rank_spearman: Optional[float] = None
    exact_match: Optional[float] = None           # answer EM / task score
    token_agreement: Optional[float] = None       # output-token agreement vs plaintext
    # CKKS numerical error vs plaintext reference
    score_mae: Optional[float] = None
    score_rmse: Optional[float] = None
    score_max_abs_err: Optional[float] = None
    score_cosine: Optional[float] = None

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v is not None}


# --------------------------------------------------------------------------------------
# Top-level measurement record
# --------------------------------------------------------------------------------------
@dataclass
class MeasurementRecord:
    """One fully-described benchmark data point."""

    level: str
    design: str
    backend_label: str
    workload: Dict[str, Any]
    dataset: str = "synthetic"
    component: str = ""               # "" for e2e; kernel/component name otherwise
    crypto: CryptoSystemsMetrics = field(default_factory=CryptoSystemsMetrics)
    utility: UtilityMetrics = field(default_factory=UtilityMetrics)
    leakage: LeakageProfile = field(default_factory=LeakageProfile)
    is_real_fhe: bool = False
    is_extrapolated: bool = False     # Level-4 analytical composition
    seed: int = 0
    timestamp: float = field(default_factory=lambda: time.time())
    env: Dict[str, Any] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "level": self.level,
            "design": self.design,
            "backend_label": self.backend_label,
            "workload": self.workload,
            "dataset": self.dataset,
            "component": self.component,
            "crypto": self.crypto.to_dict(),
            "utility": self.utility.to_dict(),
            "leakage": self.leakage.to_dict(),
            "is_real_fhe": self.is_real_fhe,
            "is_extrapolated": self.is_extrapolated,
            "seed": self.seed,
            "timestamp": self.timestamp,
            "env": self.env,
            "extra": self.extra,
        }

    def flatten(self) -> dict:
        """Flat row for CSV/DataFrame export (one level of nesting collapsed)."""
        row = {
            "level": self.level, "design": self.design, "backend": self.backend_label,
            "dataset": self.dataset, "component": self.component,
            "is_real_fhe": self.is_real_fhe, "is_extrapolated": self.is_extrapolated,
            "seed": self.seed,
        }
        for k, v in self.workload.items():
            row[f"wl_{k}"] = v
        c = self.crypto
        row.update({
            "e2e_latency_s": c.e2e_latency_s, "throughput_qps": c.throughput_qps,
            "total_ciphertexts": c.total_ciphertexts, "peak_memory_bytes": c.peak_memory_bytes,
            "eval_key_bytes": c.eval_key_bytes, "rotations": c.total_rotations,
            "multiplications": c.total_multiplications, "rescales": c.total_rescales,
            "bootstraps": c.total_bootstraps, "pbs": c.total_pbs,
            "conversions": c.total_conversions, "conversion_time_s": c.conversion_time_s,
            "comm_bytes": c.comm_bytes, "modeled": c.modeled,
        })
        for k, v in self.utility.to_dict().items():
            row[f"util_{k}"] = v
        lk = self.leakage
        row.update({
            "leak_conversions": lk.ckks_tfhe_conversions,
            "leak_secret_branches": lk.secret_dependent_branches,
            "leak_branches_neutralized": lk.branches_padded_or_removed,
            "leak_data_independent": lk.data_independent,
            "leak_consistent": lk.leakage_consistent,
        })
        return row
