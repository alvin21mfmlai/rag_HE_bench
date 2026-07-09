"""Configuration schema for the confidential-RAG benchmark.

Central to the paper is the *workload tuple*

    B = (|D|, d, k, T_max, L_max, b, lambda)            (Sec. 6.2)

and the comparison of three *designs* -- CKKS-only, the proposed TFHE-assisted
stage-aware hybrid, and an alternative hybrid -- under the *same* workload and the
*same* leakage profile L_base (Sec. 4.3). These dataclasses are the single typed
representation of both, shared by every level of the ladder.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Optional


# --------------------------------------------------------------------------------------
# Workload tuple
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Workload:
    """The workload tuple B = (|D|, d, k, T_max, L_max, b, lambda).

    Attributes mirror the paper exactly:
        D       -- |D|, number of candidate chunks in the retrieval set.
        d       -- embedding dimension.
        k       -- retrieval fan-out (number of selected contexts).
        T_max   -- maximum prompt / context length (tokens).
        L_max   -- maximum generation length (tokens).
        b       -- batch size (number of concurrent queries).
        lam     -- target security level lambda (bits).
    Optional model-shape fields are part of the *permitted* leakage L_base (model shape
    is public) and feed the generation-cost model.
    """

    D: int = 1000
    d: int = 384
    k: int = 5
    T_max: int = 256
    L_max: int = 64
    b: int = 1
    lam: int = 128

    # Public model shape (used by the generation-arithmetic cost model).
    hidden: int = 768       # transformer hidden size
    layers: int = 12        # number of transformer layers
    heads: int = 12
    vocab: int = 32000      # full vocabulary; token control may use a subset
    vocab_subset: int = 256  # candidate vocabulary considered per decoding step

    name: str = ""

    def as_tuple(self) -> tuple:
        return (self.D, self.d, self.k, self.T_max, self.L_max, self.b, self.lam)

    def label(self) -> str:
        return self.name or (
            f"D{self.D}_d{self.d}_k{self.k}_T{self.T_max}_L{self.L_max}_b{self.b}_l{self.lam}"
        )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Workload":
        fields = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in fields})


# --------------------------------------------------------------------------------------
# Designs (placement strategies under comparison)
# --------------------------------------------------------------------------------------
class DesignKind(str, Enum):
    CKKS_ONLY = "ckks_only"             # everything approximated in CKKS (baseline)
    TFHE_ASSISTED = "tfhe_assisted"     # proposed stage-aware hybrid (CKKS arith + TFHE control)
    ALT_HYBRID = "alt_hybrid"           # alternative coarse layer-wise hybrid
    TFHE_ONLY = "tfhe_only"             # everything in TFHE (stress baseline)


@dataclass
class DesignSpec:
    """A placement strategy: which scheme each of the 6 RAG stages uses.

    Stage keys follow the threat-model figure / operator map (Table 1):
        s1_query_embed, s2_similarity, s3_topk, s4_context, s5_generation, s6_token_control
    Each maps to one of {"ckks","tfhe","hybrid"}. The conversion boundaries are derived
    automatically wherever adjacent stages use different schemes.
    """

    kind: DesignKind
    placement: dict = field(default_factory=dict)
    description: str = ""

    STAGES = (
        "s1_query_embed", "s2_similarity", "s3_topk",
        "s4_context", "s5_generation", "s6_token_control",
    )

    def scheme_for(self, stage: str) -> str:
        return self.placement.get(stage, "ckks")

    def conversion_boundaries(self) -> list:
        """Adjacent-stage scheme transitions that require a CKKS<->TFHE conversion."""
        seq = [self.scheme_for(s) for s in self.STAGES]
        boundaries = []
        for i in range(len(seq) - 1):
            a, b = seq[i], seq[i + 1]
            ab = {a, b}
            if "ckks" in ab and "tfhe" in ab:
                boundaries.append((self.STAGES[i], self.STAGES[i + 1]))
            elif "hybrid" in ab and a != b:
                boundaries.append((self.STAGES[i], self.STAGES[i + 1]))
        return boundaries

    def to_dict(self) -> dict:
        return {"kind": self.kind.value, "placement": dict(self.placement),
                "description": self.description}


# --------------------------------------------------------------------------------------
# Backend selection
# --------------------------------------------------------------------------------------
class BackendKind(str, Enum):
    COST_MODEL = "cost_model"      # analytical, always available
    NUMPY = "numpy"                # plaintext-emulation (utility/correctness)
    TENSEAL = "tenseal"            # real CKKS (Windows-friendly)
    OPENFHE = "openfhe"            # real CKKS + binFHE/TFHE (Linux/HPC)
    CONCRETE = "concrete"          # real TFHE (Linux/WSL)
    AUTO = "auto"                  # pick the best available real backend, else cost_model


@dataclass
class BackendSelection:
    """Which concrete backend implements each scheme + conversion.

    Real runs typically use ckks=tenseal/openfhe, tfhe=openfhe/concrete. Cost-model and
    numpy runs use the same kind for all three. ``auto`` resolves at runtime.
    """

    ckks: BackendKind = BackendKind.AUTO
    tfhe: BackendKind = BackendKind.AUTO
    conversion: BackendKind = BackendKind.AUTO

    def to_dict(self) -> dict:
        return {"ckks": self.ckks.value, "tfhe": self.tfhe.value,
                "conversion": self.conversion.value}


# --------------------------------------------------------------------------------------
# Top-level experiment configuration
# --------------------------------------------------------------------------------------
class Level(str, Enum):
    KERNEL = "level1_kernel"
    COMPONENT = "level2_component"
    SMALL_E2E = "level3_small_e2e"
    LARGE = "level4_large"


@dataclass
class RunControl:
    """Repetition / timing controls for statistically meaningful measurements."""
    repeats: int = 5             # measured trials per data point
    warmup: int = 1              # discarded warmup trials
    seed: int = 1234
    timeout_s: float = 0.0       # 0 == no timeout
    measure_memory: bool = True
    record_per_op: bool = True


@dataclass
class ExperimentConfig:
    """A complete, self-describing benchmark experiment."""

    name: str
    level: Level
    backends: BackendSelection = field(default_factory=BackendSelection)
    designs: list = field(default_factory=list)            # list[DesignSpec]
    workloads: list = field(default_factory=list)          # list[Workload]
    datasets: list = field(default_factory=list)           # list[str] dataset ids
    control: RunControl = field(default_factory=RunControl)
    output_dir: str = "results"
    extra: dict = field(default_factory=dict)

    def fingerprint(self) -> str:
        """Stable hash of the config for caching / provenance."""
        blob = json.dumps(self.to_dict(), sort_keys=True).encode()
        return hashlib.sha1(blob).hexdigest()[:12]

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "level": self.level.value,
            "backends": self.backends.to_dict(),
            "designs": [d.to_dict() for d in self.designs],
            "workloads": [w.to_dict() for w in self.workloads],
            "datasets": list(self.datasets),
            "control": asdict(self.control),
            "output_dir": self.output_dir,
            "extra": self.extra,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ExperimentConfig":
        from .presets import design_from_dict  # local import to avoid cycle
        return cls(
            name=d["name"],
            level=Level(d["level"]),
            backends=BackendSelection(
                ckks=BackendKind(d.get("backends", {}).get("ckks", "auto")),
                tfhe=BackendKind(d.get("backends", {}).get("tfhe", "auto")),
                conversion=BackendKind(d.get("backends", {}).get("conversion", "auto")),
            ),
            designs=[design_from_dict(x) for x in d.get("designs", [])],
            workloads=[Workload.from_dict(x) for x in d.get("workloads", [])],
            datasets=list(d.get("datasets", [])),
            control=RunControl(**d.get("control", {})),
            output_dir=d.get("output_dir", "results"),
            extra=d.get("extra", {}),
        )
