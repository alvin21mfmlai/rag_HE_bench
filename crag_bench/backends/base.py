"""Backend abstraction for confidential-RAG benchmarking.

The whole benchmark suite is written against the abstract interfaces in this module.
A *backend* is any object that can evaluate the homomorphic operators the RAG pipeline
needs, while recording the cost metrics the paper requires (ciphertext count, rotations,
multiplications, rescaling, CKKS bootstraps, TFHE PBS, conversions, key sizes, memory).

There are three families of backend, all sharing this contract:

* **Analytical** (:mod:`crag_bench.backends.cost_model`): increments op counters and
  accumulates a *modeled* latency from literature-calibrated per-op costs. Computes no
  real ciphertext. Always available; powers Level-4 extrapolation.
* **Plaintext-emulation** (:mod:`crag_bench.backends.numpy_backend`): runs the real
  numerics in the clear (optionally injecting CKKS-style approximation noise) so that
  *utility* (recall, ranking agreement, numerical error) and *functional correctness*
  can be measured cheaply. Still increments op counters.
* **Real FHE** (:mod:`crag_bench.backends.openfhe_ckks`, ``openfhe_tfhe``,
  ``tenseal_ckks``, ``concrete_tfhe``): performs genuine homomorphic evaluation and
  records measured wall-clock per kernel via the timing layer.

The key invariant: *op counts are recorded identically by every backend*, so a
cost-model run and a real run are directly comparable on the cryptographic-metric axis.
Only the latency source differs (modeled vs. measured).
"""

from __future__ import annotations

import abc
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Iterable, Optional, Sequence


# --------------------------------------------------------------------------------------
# Operation taxonomy
# --------------------------------------------------------------------------------------
class OpType(str, Enum):
    """Homomorphic operation taxonomy, aligned with the paper's stage metrics.

    Arithmetic (CKKS-side) ops, control (TFHE-side) ops, and conversion-boundary ops are
    distinguished so that per-stage reports can be classified as arithmetic-dominant,
    control-dominant, or conversion-dominant (Sec. 2.3 / Sec. 5).
    """

    # ---- CKKS arithmetic ----
    ENCODE = "ckks.encode"
    ENCRYPT = "ckks.encrypt"
    DECRYPT = "ckks.decrypt"
    ADD_CC = "ckks.add_cc"          # ciphertext + ciphertext
    ADD_CP = "ckks.add_cp"          # ciphertext + plaintext
    SUB_CC = "ckks.sub_cc"
    MUL_CC = "ckks.mul_cc"          # ciphertext * ciphertext (consumes a level)
    MUL_CP = "ckks.mul_cp"          # ciphertext * plaintext
    NEGATE = "ckks.negate"
    ROTATE = "ckks.rotate"          # slot rotation (needs rotation key)
    RESCALE = "ckks.rescale"        # modulus rescaling after a multiplication
    RELIN = "ckks.relin"            # relinearization after ct*ct
    BOOTSTRAP = "ckks.bootstrap"    # CKKS bootstrapping (level refresh)
    INNER_SUM = "ckks.inner_sum"    # rotate-and-add reduction (composite; also counts ROTATE/ADD)

    # ---- TFHE / binFHE control ----
    TFHE_ENCRYPT = "tfhe.encrypt"
    TFHE_DECRYPT = "tfhe.decrypt"
    TFHE_ADD = "tfhe.add"           # LWE addition (cheap, no bootstrap)
    TFHE_SCALAR_MUL = "tfhe.scalar_mul"
    PBS = "tfhe.pbs"                # programmable bootstrapping (LUT eval) -- the dominant cost
    COMPARE = "tfhe.compare"        # >=,>,<,== threshold test (one or more PBS)
    SIGN = "tfhe.sign"              # sign / step function (one PBS)
    MUX = "tfhe.mux"                # controlled select (CMUX)
    GATE = "tfhe.gate"             # boolean gate (AND/OR/XOR via bootstrap)

    # ---- Cross-scheme conversion boundary ----
    CONV_CKKS_TO_TFHE = "conv.ckks_to_tfhe"   # extract + keyswitch + (sample-extract/repack)
    CONV_TFHE_TO_CKKS = "conv.tfhe_to_ckks"   # repack LWE -> RLWE/CKKS slots
    KEYSWITCH = "conv.keyswitch"
    EXTRACT = "conv.extract"
    REPACK = "conv.repack"


# Op classification used by per-stage dominance reporting.
ARITHMETIC_OPS = {
    OpType.ENCODE, OpType.ENCRYPT, OpType.DECRYPT, OpType.ADD_CC, OpType.ADD_CP,
    OpType.SUB_CC, OpType.MUL_CC, OpType.MUL_CP, OpType.NEGATE, OpType.ROTATE,
    OpType.RESCALE, OpType.RELIN, OpType.BOOTSTRAP, OpType.INNER_SUM,
}
CONTROL_OPS = {
    OpType.TFHE_ENCRYPT, OpType.TFHE_DECRYPT, OpType.TFHE_ADD, OpType.TFHE_SCALAR_MUL,
    OpType.PBS, OpType.COMPARE, OpType.SIGN, OpType.MUX, OpType.GATE,
}
CONVERSION_OPS = {
    OpType.CONV_CKKS_TO_TFHE, OpType.CONV_TFHE_TO_CKKS, OpType.KEYSWITCH,
    OpType.EXTRACT, OpType.REPACK,
}


# --------------------------------------------------------------------------------------
# Operation counter
# --------------------------------------------------------------------------------------
@dataclass
class OpCounter:
    """Accumulates per-op-type counts, modeled latency, and multiplicative-depth.

    ``counts``         : number of times each op was invoked.
    ``modeled_seconds``: analytical latency attributed to each op (cost model only;
                         real backends leave this at 0 and report measured wall-clock).
    ``mult_depth``     : running maximum consumed multiplicative depth (CKKS).
    """

    counts: dict = field(default_factory=lambda: defaultdict(int))
    modeled_seconds: dict = field(default_factory=lambda: defaultdict(float))
    mult_depth: int = 0

    def record(self, op: OpType, n: int = 1, modeled_seconds: float = 0.0) -> None:
        self.counts[op] += n
        if modeled_seconds:
            self.modeled_seconds[op] += modeled_seconds

    def note_depth(self, depth: int) -> None:
        self.mult_depth = max(self.mult_depth, depth)

    # -- aggregate views --------------------------------------------------------------
    def total(self, op: OpType) -> int:
        return int(self.counts.get(op, 0))

    def total_modeled_seconds(self) -> float:
        return float(sum(self.modeled_seconds.values()))

    def category_counts(self) -> dict:
        """Return total op counts grouped into arithmetic / control / conversion."""
        agg = {"arithmetic": 0, "control": 0, "conversion": 0}
        for op, c in self.counts.items():
            if op in ARITHMETIC_OPS:
                agg["arithmetic"] += c
            elif op in CONTROL_OPS:
                agg["control"] += c
            elif op in CONVERSION_OPS:
                agg["conversion"] += c
        return agg

    def dominant_category(self) -> str:
        agg = self.category_counts()
        return max(agg, key=agg.get) if any(agg.values()) else "none"

    def as_dict(self) -> dict:
        return {
            "counts": {op.value: int(c) for op, c in self.counts.items()},
            "modeled_seconds": {op.value: float(s) for op, s in self.modeled_seconds.items()},
            "mult_depth": self.mult_depth,
            "category_counts": self.category_counts(),
            "dominant_category": self.dominant_category(),
            "total_modeled_seconds": self.total_modeled_seconds(),
        }

    def merge(self, other: "OpCounter") -> None:
        for op, c in other.counts.items():
            self.counts[op] += c
        for op, s in other.modeled_seconds.items():
            self.modeled_seconds[op] += s
        self.mult_depth = max(self.mult_depth, other.mult_depth)

    def reset(self) -> None:
        self.counts.clear()
        self.modeled_seconds.clear()
        self.mult_depth = 0

    def snapshot(self) -> "OpCounter":
        new = OpCounter()
        new.counts = defaultdict(int, self.counts)
        new.modeled_seconds = defaultdict(float, self.modeled_seconds)
        new.mult_depth = self.mult_depth
        return new

    def scaled(self, factor: float, round_counts: bool = True) -> "OpCounter":
        """Return a copy with counts and modeled latency multiplied by ``factor``.

        Used to recover *per-invocation* counts after a measurement loop runs an operator
        ``N`` times for timing stability: ``counter.diff(baseline).scaled(1/N)``. Because
        every invocation issues identical integer op counts, scaling by ``1/N`` and
        rounding recovers the exact per-call integers. ``mult_depth`` is a per-call maximum
        and is therefore left unscaled.
        """
        out = OpCounter()
        for op, c in self.counts.items():
            v = c * factor
            out.counts[op] = int(round(v)) if round_counts else v
        for op, s in self.modeled_seconds.items():
            out.modeled_seconds[op] = s * factor
        out.mult_depth = self.mult_depth
        return out

    def diff(self, baseline: "OpCounter") -> "OpCounter":
        """Counts accumulated since the ``baseline`` snapshot was taken."""
        d = OpCounter()
        for op, c in self.counts.items():
            delta = c - baseline.counts.get(op, 0)
            if delta:
                d.counts[op] = delta
        for op, s in self.modeled_seconds.items():
            delta = s - baseline.modeled_seconds.get(op, 0.0)
            if delta:
                d.modeled_seconds[op] = delta
        d.mult_depth = self.mult_depth
        return d


# --------------------------------------------------------------------------------------
# Ciphertext handle
# --------------------------------------------------------------------------------------
@dataclass
class CT:
    """Opaque ciphertext handle passed between backend operations.

    ``payload`` is backend-specific: a real OpenFHE/TenSEAL ciphertext, a numpy array
    (plaintext-emulation), or ``None`` (pure analytical cost model). The remaining fields
    track the metadata the cost model and depth accounting need.
    """

    payload: Any = None
    slots: int = 0
    level: int = 0          # remaining modulus levels (CKKS) -- decremented by rescale
    scale_bits: float = 0.0  # log2 of current CKKS scale
    kind: str = "ckks"      # "ckks" | "tfhe" | "lwe"
    meta: dict = field(default_factory=dict)

    def copy_meta(self, **overrides: Any) -> "CT":
        d = dict(slots=self.slots, level=self.level, scale_bits=self.scale_bits,
                 kind=self.kind, meta=dict(self.meta))
        d.update(overrides)
        return CT(payload=None, **d)


def estimate_bytes(obj: Any) -> int:
    """Best-effort in-memory size of a ciphertext payload (for memory metrics)."""
    try:
        import numpy as np
        if isinstance(obj, np.ndarray):
            return int(obj.nbytes)
    except Exception:
        pass
    for attr in ("GetSize", "size", "__len__"):
        try:
            v = getattr(obj, attr)
            n = v() if callable(v) else v
            if isinstance(n, int):
                return n
        except Exception:
            continue
    try:
        return sys.getsizeof(obj)
    except Exception:
        return 0


# --------------------------------------------------------------------------------------
# Capabilities + parameters
# --------------------------------------------------------------------------------------
@dataclass
class BackendCapabilities:
    name: str
    is_real: bool                  # performs genuine homomorphic computation
    computes_values: bool          # returns meaningful plaintext on decrypt (real or emulated)
    supports_ckks: bool = False
    supports_tfhe: bool = False
    supports_bootstrap: bool = False
    supports_pbs: bool = False
    supports_conversion: bool = False
    max_slots: int = 0
    notes: str = ""


@dataclass
class CKKSParams:
    """CKKS scheme parameters (subset used by the suite)."""
    ring_dim: int = 1 << 16        # polynomial modulus degree N
    num_slots: int = 1 << 15       # N/2 by default
    scale_bits: int = 40           # log2 of scaling factor
    first_mod_bits: int = 60
    mult_depth: int = 10           # number of ct*ct multiplications before bootstrap
    security_level: int = 128      # lambda (bits)
    enable_bootstrap: bool = False

    def __post_init__(self) -> None:
        if not self.num_slots:
            self.num_slots = self.ring_dim // 2


@dataclass
class TFHEParams:
    """TFHE / binFHE parameters (subset used by the suite)."""
    lwe_dim: int = 630             # n
    plaintext_bits: int = 4        # message precision per ciphertext
    security_level: int = 128      # lambda (bits)
    pbs_base_log: int = 7
    pbs_level: int = 3
    method: str = "GINX"           # GINX (CGGI/TFHE) or AP (DM/FHEW)


# --------------------------------------------------------------------------------------
# Abstract backends
# --------------------------------------------------------------------------------------
class CKKSBackend(abc.ABC):
    """Abstract CKKS (arithmetic-heavy) backend.

    Concrete subclasses implement the homomorphic primitives; the *default composite
    methods* (``inner_sum``, ``matvec``, ``dot``) are provided here in terms of the
    primitives so every backend gets a consistent, op-counted implementation.
    """

    def __init__(self, params: Optional[CKKSParams] = None) -> None:
        self.params = params or CKKSParams()
        self.counter = OpCounter()
        self._key_bytes: int = 0
        self.setup(self.params)

    # -- lifecycle --------------------------------------------------------------------
    @property
    @abc.abstractmethod
    def capabilities(self) -> BackendCapabilities: ...

    @abc.abstractmethod
    def setup(self, params: CKKSParams) -> None:
        """Generate context/keys for the given parameters."""

    def key_bytes(self) -> int:
        """Total evaluation-key material size in bytes (rotation/relin/bootstrap keys)."""
        return self._key_bytes

    # -- encoding / (de)encryption ----------------------------------------------------
    @abc.abstractmethod
    def encrypt(self, values: Sequence[float], slots: Optional[int] = None) -> CT: ...

    @abc.abstractmethod
    def decrypt(self, ct: CT) -> Any:
        """Return the (approximate) plaintext vector. Cost-model backends may return None."""

    # -- arithmetic primitives --------------------------------------------------------
    @abc.abstractmethod
    def add(self, a: CT, b: CT) -> CT: ...

    @abc.abstractmethod
    def add_plain(self, a: CT, values: Sequence[float]) -> CT: ...

    @abc.abstractmethod
    def sub(self, a: CT, b: CT) -> CT: ...

    @abc.abstractmethod
    def mul(self, a: CT, b: CT) -> CT:
        """Ciphertext-ciphertext multiply (records MUL_CC + RELIN + RESCALE, drops a level)."""

    @abc.abstractmethod
    def mul_plain(self, a: CT, values: Sequence[float]) -> CT: ...

    @abc.abstractmethod
    def rotate(self, a: CT, k: int) -> CT: ...

    @abc.abstractmethod
    def rescale(self, a: CT) -> CT: ...

    @abc.abstractmethod
    def bootstrap(self, a: CT) -> CT: ...

    # -- composite reductions (provided; expressed via primitives) --------------------
    def inner_sum(self, a: CT, span: Optional[int] = None) -> CT:
        """Sum the first ``span`` slots into slot 0 via a rotate-and-add tree.

        Records ``INNER_SUM`` once plus the underlying ``ROTATE``/``ADD_CC`` ops, giving
        ``ceil(log2(span))`` rotations -- the standard packed-reduction cost.
        """
        span = span or a.slots or self.params.num_slots
        acc = a
        shift = 1
        rotations = 0
        while shift < span:
            rot = self.rotate(acc, shift)
            acc = self.add(acc, rot)
            shift <<= 1
            rotations += 1
        self.counter.record(OpType.INNER_SUM, 1)
        acc.meta["inner_sum_rotations"] = rotations
        return acc

    def dot(self, a: CT, b: CT, span: Optional[int] = None) -> CT:
        """Encrypted dot product of two packed vectors: elementwise mul then inner-sum."""
        prod = self.mul(a, b)
        return self.inner_sum(prod, span=span)

    def matvec(self, rows: Sequence[CT], x: CT, span: Optional[int] = None) -> list:
        """Naive packed matrix-vector product: one dot per encrypted row.

        Real systems use diagonal/BSGS packing; this default gives a correct, op-counted
        baseline. Backends may override for the optimized variant.
        """
        return [self.dot(r, x, span=span) for r in rows]


class TFHEBackend(abc.ABC):
    """Abstract TFHE / binFHE (control-heavy) backend."""

    def __init__(self, params: Optional[TFHEParams] = None) -> None:
        self.params = params or TFHEParams()
        self.counter = OpCounter()
        self._key_bytes: int = 0
        self.setup(self.params)

    @property
    @abc.abstractmethod
    def capabilities(self) -> BackendCapabilities: ...

    @abc.abstractmethod
    def setup(self, params: TFHEParams) -> None: ...

    def key_bytes(self) -> int:
        return self._key_bytes

    # -- (de)encryption ---------------------------------------------------------------
    @abc.abstractmethod
    def encrypt_int(self, value: int) -> CT: ...

    @abc.abstractmethod
    def decrypt_int(self, ct: CT) -> Any: ...

    # -- primitives -------------------------------------------------------------------
    @abc.abstractmethod
    def add(self, a: CT, b: CT) -> CT: ...

    @abc.abstractmethod
    def scalar_mul(self, a: CT, c: int) -> CT: ...

    @abc.abstractmethod
    def pbs(self, a: CT, lut: Callable[[int], int]) -> CT:
        """Programmable bootstrap: refresh ``a`` and apply lookup-table ``lut``."""

    @abc.abstractmethod
    def compare(self, a: CT, b: CT, op: str = ">=") -> CT:
        """Encrypted comparison returning an encrypted boolean (0/1)."""

    @abc.abstractmethod
    def mux(self, sel: CT, a: CT, b: CT) -> CT:
        """Controlled select: returns a if sel==1 else b (CMUX)."""

    # -- composite control (provided) -------------------------------------------------
    def sign(self, a: CT) -> CT:
        return self.pbs(a, lambda v: 1 if v >= 0 else 0)

    def argmax_pair(self, a: CT, b: CT) -> tuple:
        """Return (max_ct, idx_bit) for two values; idx_bit==1 if b>a."""
        gt = self.compare(b, a, ">")
        mx = self.mux(gt, b, a)
        return mx, gt


class ConversionBackend(abc.ABC):
    """Abstract CKKS<->TFHE conversion boundary."""

    def __init__(self, ckks: CKKSBackend, tfhe: TFHEBackend) -> None:
        self.ckks = ckks
        self.tfhe = tfhe
        self.counter = OpCounter()

    @property
    @abc.abstractmethod
    def capabilities(self) -> BackendCapabilities: ...

    @abc.abstractmethod
    def ckks_to_tfhe(self, ct: CT, n_values: int) -> list:
        """Extract ``n_values`` CKKS slots to a list of TFHE/LWE ciphertexts."""

    @abc.abstractmethod
    def tfhe_to_ckks(self, cts: Sequence[CT], slots: int) -> CT:
        """Repack a list of TFHE/LWE ciphertexts into one CKKS ciphertext."""


# --------------------------------------------------------------------------------------
# Bundle: a co-design backend triple
# --------------------------------------------------------------------------------------
@dataclass
class BackendBundle:
    """A coherent (CKKS, TFHE, Conversion) triple used by components/pipelines.

    ``label`` names the bundle (e.g. ``"openfhe"``, ``"cost_model"``, ``"numpy"``).
    Components and the pipeline take a bundle and never import a concrete backend class,
    so swapping analytical <-> real is a one-line change.
    """

    label: str
    ckks: CKKSBackend
    tfhe: TFHEBackend
    conversion: ConversionBackend

    @property
    def combined_counter(self) -> OpCounter:
        c = OpCounter()
        c.merge(self.ckks.counter)
        c.merge(self.tfhe.counter)
        c.merge(self.conversion.counter)
        return c

    def reset_counters(self) -> None:
        self.ckks.counter.reset()
        self.tfhe.counter.reset()
        self.conversion.counter.reset()

    def total_key_bytes(self) -> int:
        return self.ckks.key_bytes() + self.tfhe.key_bytes()
