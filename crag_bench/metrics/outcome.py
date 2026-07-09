"""Uniform measurement outcome returned by kernels and components.

Kernels (Level 1) and components (Level 2) are deliberately decoupled from the heavy
:class:`MeasurementRecord`: each returns a light :class:`OpOutcome` carrying timing, the
op-count *diff* for the work it performed, an optional correctness flag / numerical
error, and a free-form ``utility``/``extra`` dict. The metrics + runner layers assemble
these into per-stage :class:`StageResult` and aggregate records. This keeps the
lower layers easy to test in isolation and easy to compose.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from .timing import MemoryStats, TimingStats
from ..backends.base import OpCounter


@dataclass
class OpOutcome:
    """Result of measuring one kernel or component."""

    name: str
    scheme: str = "ckks"                       # ckks | tfhe | hybrid
    stage: str = ""                            # RAG stage this maps to, if any
    timing: TimingStats = field(default_factory=TimingStats)
    counter: OpCounter = field(default_factory=OpCounter)   # op-count diff for this work
    modeled: bool = False                      # True if timing came from the cost model
    is_real_fhe: bool = False
    correct: Optional[bool] = None
    error: Optional[float] = None              # representative numerical error
    memory: MemoryStats = field(default_factory=MemoryStats)
    ciphertext_count: int = 0
    comm_bytes: int = 0
    utility: Dict[str, Any] = field(default_factory=dict)   # recall/agreement/etc.
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def latency_s(self) -> float:
        """Representative latency for this work.

        For an *analytical* (cost-model) outcome the meaningful latency is the modeled FHE
        cost accumulated in the counter -- NOT the trivial wall-clock of incrementing
        counters. For real-FHE and plaintext-emulation outcomes the measured median
        wall-clock is used. So: prefer modeled latency when this outcome is modeled and the
        counter carries a modeled cost; otherwise use the measured median.
        """
        modeled_s = self.counter.total_modeled_seconds()
        if self.modeled and modeled_s > 0:
            return modeled_s
        if self.timing.n:
            return self.timing.median_s
        return modeled_s

    def to_dict(self) -> dict:
        return {
            "name": self.name, "scheme": self.scheme, "stage": self.stage,
            "timing": self.timing.to_dict(), "counter": self.counter.as_dict(),
            "modeled": self.modeled, "is_real_fhe": self.is_real_fhe,
            "correct": self.correct, "error": self.error,
            "memory": self.memory.to_dict(), "ciphertext_count": self.ciphertext_count,
            "comm_bytes": self.comm_bytes, "utility": self.utility, "extra": self.extra,
            "latency_s": self.latency_s,
        }
