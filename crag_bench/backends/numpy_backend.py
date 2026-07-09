"""Plaintext-emulation backends (the *correctness oracle*).

This module implements the :mod:`crag_bench.backends.base` ABCs in pure NumPy /
Python, running the real numerics in the clear so that **utility** (recall,
ranking agreement, numerical error) and **functional correctness** can be
measured cheaply, deterministically, and without any FHE library installed.

It is the reference oracle the test-suite and the real-FHE backends are checked
against (Sec. 6.1, Level-1/2 of the benchmark ladder):

* :class:`NumpyCKKS` emulates CKKS SIMD arithmetic.  A ciphertext payload is an
  ``np.ndarray`` of ``num_slots`` real slots.  ``add``/``sub``/``mul`` and the
  plaintext variants are elementwise; ``rotate(a, k)`` is ``np.roll(payload, -k)``;
  the inherited ``inner_sum``/``dot``/``matvec`` composites therefore reduce
  correctly.  To make the reported ``score_*`` error metrics realistic (Sec. 6.3,
  Group-3 utility), CKKS-style *approximation noise* of relative magnitude
  ``~2**(-scale_bits)`` is injected on encryption and after every multiply, and it
  accumulates with multiplicative depth -- small but non-trivial, exactly the kind
  of error a real CKKS evaluation exhibits.

* :class:`NumpyTFHE` emulates exact integer/control evaluation (Sec. 2.3, the
  control-heavy stages).  A ciphertext payload is a Python ``int`` message; ``pbs``
  applies the look-up table exactly, ``compare`` returns ``0``/``1`` exactly, and
  ``mux`` selects -- there is *no* noise on the control path, mirroring TFHE's
  exact bootstrapped semantics.

* :class:`NumpyConversion` moves CKKS slot values <-> TFHE integer messages
  *losslessly* (subject to a fixed-point quantization), recording the same
  ``EXTRACT``/``KEYSWITCH``/``REPACK`` and ``CONV_*`` op counts a real switching
  library would (Sec. 5, conversion-boundary accounting).

All randomness flows through :func:`crag_bench.utils.seed.rng` so results are
deterministic given a seed.  Op counts are recorded identically to the cost-model
and real backends, so a numpy run is directly comparable on the cryptographic
metric axis (``computes_values=True``, ``is_real=False``).
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

import numpy as np

from ..utils.seed import rng
from .base import (BackendCapabilities, CKKSBackend, CKKSParams, ConversionBackend,
                   CT, OpType, TFHEBackend, TFHEParams)

# Emulation clamp: real CKKS plaintext slots are bounded by the scaling factor, so the
# emulation keeps multiply results finite. The bound is far above any legitimate value
# (similarity ~O(1), generation ~O(hidden)); it only catches the runaway repeated-squaring
# of a pathological CKKS-only high-degree sign-polynomial chain, whose values are discarded.
_CKKS_CLIP = 1e100


# --------------------------------------------------------------------------------------
# CKKS plaintext emulation
# --------------------------------------------------------------------------------------
class NumpyCKKS(CKKSBackend):
    """CKKS arithmetic emulated in the clear with calibrated approximation noise.

    The ciphertext payload is a length-``num_slots`` ``np.ndarray`` (real slots).
    Operations are elementwise / rotate-and-add and therefore numerically faithful;
    the only departure from a plaintext computation is the injected CKKS-style noise
    (Sec. 6.3) which lets the suite report meaningful ``score_mae``/``rmse``/
    ``max_abs_err``/``cosine`` against an exact reference.
    """

    def __init__(self, params: Optional[CKKSParams] = None, *, seed: int = 1234) -> None:
        self._seed = seed
        super().__init__(params)

    # -- lifecycle --------------------------------------------------------------------
    def setup(self, params: CKKSParams) -> None:
        """Initialise the slot count, the noise RNG, and the modeled key size."""
        self.params = params
        self._num_slots = int(params.num_slots or (params.ring_dim // 2))
        # Relative noise standard deviation per multiplicative level, ~ 2**-scale_bits.
        self._noise_sigma = 2.0 ** (-float(params.scale_bits))
        self._rng = rng(self._seed)
        # The oracle holds no real keys, but report a representative size so that
        # eval-key metrics are populated identically to the cost-model backend.
        from ..crypto_params.security import ckks_keymaterial_bytes
        self._key_bytes = int(ckks_keymaterial_bytes(params))

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            name="numpy_ckks",
            is_real=False,
            computes_values=True,
            supports_ckks=True,
            supports_bootstrap=True,
            max_slots=self._num_slots,
            notes=("Plaintext CKKS emulation with calibrated approximation noise "
                   "(~2**-scale_bits, accumulating with multiplicative depth)."),
        )

    # -- helpers ----------------------------------------------------------------------
    def _pad(self, values: Sequence[float]) -> np.ndarray:
        """Coerce ``values`` to a real array padded with zeros to ``num_slots``."""
        arr = np.asarray(values, dtype=np.float64).ravel()
        n = self._num_slots
        if arr.size > n:
            arr = arr[:n]
        out = np.zeros(n, dtype=np.float64)
        out[: arr.size] = arr
        return out

    def _noise(self, payload: np.ndarray, depth: int) -> np.ndarray:
        """Inject relative Gaussian CKKS noise that grows with multiplicative depth.

        The per-element standard deviation is ``sigma * (1 + |slot|) * sqrt(depth+1)``;
        scaling by ``(1 + |slot|)`` makes the perturbation *relative* (CKKS error tracks
        the magnitude of the encoded value), and the ``sqrt(depth+1)`` factor models the
        random-walk growth of approximation error through a multiplication chain. Non-finite
        slots (which can only arise in the discarded values of a pathological CKKS-only
        high-degree polynomial chain) are sanitized to keep the emulation NaN-free.
        """
        depth = max(0, int(depth))
        payload = np.nan_to_num(payload, nan=0.0, posinf=_CKKS_CLIP, neginf=-_CKKS_CLIP)
        sigma = self._noise_sigma * np.sqrt(depth + 1.0)
        scale = (1.0 + np.abs(payload)) * sigma
        return payload + self._rng.normal(0.0, 1.0, size=payload.shape) * scale

    def _wrap(self, payload: np.ndarray, *, level: int, depth: int,
              scale_bits: Optional[float] = None) -> CT:
        ct = CT(
            payload=np.asarray(payload, dtype=np.float64),
            slots=self._num_slots,
            level=int(level),
            scale_bits=float(self.params.scale_bits if scale_bits is None else scale_bits),
            kind="ckks",
            meta={"depth": int(depth)},
        )
        return ct

    @staticmethod
    def _depth(ct: CT) -> int:
        return int(ct.meta.get("depth", 0))

    # -- encoding / (de)encryption ----------------------------------------------------
    def encrypt(self, values: Sequence[float], slots: Optional[int] = None) -> CT:
        """Encode + encrypt: pad to ``num_slots`` and add fresh-ciphertext noise."""
        payload = self._pad(values)
        self.counter.record(OpType.ENCODE, 1)
        self.counter.record(OpType.ENCRYPT, 1)
        noisy = self._noise(payload, depth=0)
        return self._wrap(noisy, level=self.params.mult_depth, depth=0)

    def decrypt(self, ct: CT) -> Any:
        """Return the de-padded slot vector (the approximate plaintext)."""
        self.counter.record(OpType.DECRYPT, 1)
        return np.array(ct.payload, dtype=np.float64, copy=True)

    # -- arithmetic primitives --------------------------------------------------------
    def add(self, a: CT, b: CT) -> CT:
        self.counter.record(OpType.ADD_CC, 1)
        depth = max(self._depth(a), self._depth(b))
        return self._wrap(a.payload + b.payload, level=min(a.level, b.level), depth=depth)

    def add_plain(self, a: CT, values: Sequence[float]) -> CT:
        self.counter.record(OpType.ADD_CP, 1)
        return self._wrap(a.payload + self._pad(values), level=a.level, depth=self._depth(a))

    def sub(self, a: CT, b: CT) -> CT:
        self.counter.record(OpType.SUB_CC, 1)
        depth = max(self._depth(a), self._depth(b))
        return self._wrap(a.payload - b.payload, level=min(a.level, b.level), depth=depth)

    def mul(self, a: CT, b: CT) -> CT:
        """Ciphertext-ciphertext multiply: MUL_CC + RELIN + RESCALE, drops a level.

        Adds CKKS approximation noise at the new (deeper) multiplicative depth so the
        accumulated error is realistic.
        """
        self.counter.record(OpType.MUL_CC, 1)
        self.counter.record(OpType.RELIN, 1)
        self.counter.record(OpType.RESCALE, 1)
        depth = max(self._depth(a), self._depth(b)) + 1
        self.counter.note_depth(depth)
        with np.errstate(over="ignore", invalid="ignore"):
            prod = np.clip(a.payload * b.payload, -_CKKS_CLIP, _CKKS_CLIP)
        noisy = self._noise(prod, depth=depth)
        return self._wrap(noisy, level=max(0, min(a.level, b.level) - 1), depth=depth)

    def mul_plain(self, a: CT, values: Sequence[float]) -> CT:
        """Ciphertext-plaintext multiply: MUL_CP + RESCALE, drops a level (no relin)."""
        self.counter.record(OpType.MUL_CP, 1)
        self.counter.record(OpType.RESCALE, 1)
        depth = self._depth(a) + 1
        self.counter.note_depth(depth)
        with np.errstate(over="ignore", invalid="ignore"):
            prod = np.clip(a.payload * self._pad(values), -_CKKS_CLIP, _CKKS_CLIP)
        noisy = self._noise(prod, depth=depth)
        return self._wrap(noisy, level=max(0, a.level - 1), depth=depth)

    def rotate(self, a: CT, k: int) -> CT:
        """Cyclic slot rotation: ``rotate(a, k)`` brings slot ``k`` to slot ``0``."""
        self.counter.record(OpType.ROTATE, 1)
        rolled = np.roll(a.payload, -int(k))
        return self._wrap(rolled, level=a.level, depth=self._depth(a))

    def rescale(self, a: CT) -> CT:
        """Explicit rescale: drops one modulus level (numerics unchanged in emulation)."""
        self.counter.record(OpType.RESCALE, 1)
        return self._wrap(np.array(a.payload, copy=True), level=max(0, a.level - 1),
                          depth=self._depth(a))

    def bootstrap(self, a: CT) -> CT:
        """Refresh levels back to ``mult_depth`` and reset the noise-depth accumulator.

        In real CKKS bootstrapping restores the modulus budget while adding its own
        (small) error; here we reset the emulated depth so subsequent error growth
        starts afresh, matching the level-refresh semantics.
        """
        self.counter.record(OpType.BOOTSTRAP, 1)
        refreshed = self._noise(np.array(a.payload, copy=True), depth=0)
        return self._wrap(refreshed, level=self.params.mult_depth, depth=0)


# --------------------------------------------------------------------------------------
# TFHE plaintext emulation (exact integer/control semantics)
# --------------------------------------------------------------------------------------
class NumpyTFHE(TFHEBackend):
    """TFHE / binFHE control evaluation emulated exactly over integer messages.

    The ciphertext payload is a Python ``int`` in the configured message space
    ``[0, 2**plaintext_bits)``.  All control ops are *exact* (no noise): ``pbs``
    applies the LUT, ``compare`` returns a crisp ``0``/``1`` bit, ``mux`` selects.
    This is the oracle against which CKKS polynomial-approximation control accuracy
    is measured (Sec. 6.3).
    """

    def __init__(self, params: Optional[TFHEParams] = None, *, seed: int = 1234) -> None:
        self._seed = seed
        super().__init__(params)

    # -- lifecycle --------------------------------------------------------------------
    def setup(self, params: TFHEParams) -> None:
        self.params = params
        self._modulus = 1 << int(params.plaintext_bits)  # message space size
        self._rng = rng(self._seed)
        from ..crypto_params.security import tfhe_keymaterial_bytes
        self._key_bytes = int(tfhe_keymaterial_bytes(params))

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            name="numpy_tfhe",
            is_real=False,
            computes_values=True,
            supports_tfhe=True,
            supports_pbs=True,
            max_slots=1,
            notes=(f"Exact TFHE control emulation over {self.params.plaintext_bits}-bit "
                   "integer messages (no approximation noise on the control path)."),
        )

    # -- helpers ----------------------------------------------------------------------
    def _wrap(self, value: int) -> CT:
        return CT(payload=int(value), slots=1, level=0,
                  scale_bits=0.0, kind="tfhe", meta={"plaintext_bits": self.params.plaintext_bits})

    @staticmethod
    def _msg(ct: CT) -> int:
        return int(ct.payload)

    # -- (de)encryption ---------------------------------------------------------------
    def encrypt_int(self, value: int) -> CT:
        self.counter.record(OpType.TFHE_ENCRYPT, 1)
        return self._wrap(int(value))

    def decrypt_int(self, ct: CT) -> Any:
        self.counter.record(OpType.TFHE_DECRYPT, 1)
        return int(ct.payload)

    # -- primitives -------------------------------------------------------------------
    def add(self, a: CT, b: CT) -> CT:
        """LWE addition (cheap, no bootstrap): exact integer sum."""
        self.counter.record(OpType.TFHE_ADD, 1)
        return self._wrap(self._msg(a) + self._msg(b))

    def scalar_mul(self, a: CT, c: int) -> CT:
        """Multiply an LWE ciphertext by a public integer scalar (exact)."""
        self.counter.record(OpType.TFHE_SCALAR_MUL, 1)
        return self._wrap(self._msg(a) * int(c))

    def pbs(self, a: CT, lut: Callable[[int], int]) -> CT:
        """Programmable bootstrap: apply ``lut`` to the message exactly (one PBS)."""
        self.counter.record(OpType.PBS, 1)
        return self._wrap(int(lut(self._msg(a))))

    def compare(self, a: CT, b: CT, op: str = ">=") -> CT:
        """Encrypted comparison returning an exact 0/1 bit (costs one PBS).

        Supported operators: ``>=``, ``>``, ``<=``, ``<``, ``==``, ``!=``.

        Records only ``COMPARE`` (its semantic op type), identically to the cost-model and
        real backends -- the headline "PBS count" metric aggregates all bootstrap-class
        ops (PBS/COMPARE/SIGN/MUX/GATE) downstream, so recording an extra ``PBS`` here would
        double-count. A comparison is realized by one programmable bootstrap.
        """
        self.counter.record(OpType.COMPARE, 1)
        x, y = self._msg(a), self._msg(b)
        cmp = {
            ">=": x >= y, ">": x > y, "<=": x <= y,
            "<": x < y, "==": x == y, "!=": x != y,
        }
        if op not in cmp:
            raise ValueError(f"unsupported compare op: {op!r}")
        return self._wrap(1 if cmp[op] else 0)

    def mux(self, sel: CT, a: CT, b: CT) -> CT:
        """Controlled select (CMUX): return ``a`` if ``sel`` is truthy else ``b``."""
        self.counter.record(OpType.MUX, 1)
        return self._wrap(self._msg(a) if self._msg(sel) else self._msg(b))


# --------------------------------------------------------------------------------------
# CKKS <-> TFHE conversion boundary (lossless fixed-point transfer)
# --------------------------------------------------------------------------------------
class NumpyConversion(ConversionBackend):
    """Emulated CKKS<->TFHE conversion boundary (Sec. 5).

    Moves data between CKKS real slots and TFHE integer messages with the same op
    schedule a real switching library would: per direction it records the high-level
    ``CONV_*`` op once and the underlying low-level steps (``EXTRACT``/``KEYSWITCH``
    per scalar on the CKKS->TFHE side, ``KEYSWITCH``/``REPACK`` per scalar on the
    TFHE->CKKS side).  Values transfer losslessly modulo the fixed-point quantization
    used to land continuous CKKS slots in the integer message space.
    """

    # Fixed-point scale used to map real CKKS slots into TFHE integer messages.
    _FIXED_POINT_SCALE = 1 << 8

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            name="numpy_conversion",
            is_real=False,
            computes_values=True,
            supports_ckks=True,
            supports_tfhe=True,
            supports_conversion=True,
            max_slots=getattr(self.ckks, "_num_slots", 0),
            notes="Emulated lossless CKKS<->TFHE transfer with EXTRACT/KEYSWITCH/REPACK accounting.",
        )

    def ckks_to_tfhe(self, ct: CT, n_values: int) -> list:
        """Sample-extract the first ``n_values`` CKKS slots to TFHE/LWE ciphertexts.

        Records one ``CONV_CKKS_TO_TFHE`` plus, per extracted value, one ``EXTRACT``
        (coefficient/sample extraction) and one ``KEYSWITCH`` (LWE key-switch to the
        binFHE key), matching the real conversion's op schedule.
        """
        n = int(n_values)
        slots = np.asarray(ct.payload, dtype=np.float64).ravel()
        self.counter.record(OpType.CONV_CKKS_TO_TFHE, 1)
        self.counter.record(OpType.EXTRACT, n)
        self.counter.record(OpType.KEYSWITCH, n)
        out: list = []
        for i in range(n):
            val = slots[i] if i < slots.size else 0.0
            # Carry the full fixed-point integer message so the oracle's transfer is
            # exactly invertible; a real backend caps this at 2**plaintext_bits, but the
            # correctness oracle deliberately preserves the value losslessly.
            msg = int(round(float(val) * self._FIXED_POINT_SCALE))
            out.append(CT(payload=msg, slots=1, level=0, scale_bits=0.0, kind="tfhe",
                          meta={"plaintext_bits": self.tfhe.params.plaintext_bits,
                                "fixed_point_scale": self._FIXED_POINT_SCALE,
                                "from_ckks": True}))
        return out

    def tfhe_to_ckks(self, cts: Sequence[CT], slots: int) -> CT:
        """Repack a list of TFHE/LWE ciphertexts into one CKKS ciphertext.

        Records one ``CONV_TFHE_TO_CKKS`` plus, per input value, one ``KEYSWITCH``
        (LWE->RLWE key-switch) and one ``REPACK`` (slot placement), matching the real
        conversion's op schedule.  Values that were produced by :meth:`ckks_to_tfhe`
        are de-quantized with their recorded fixed-point scale so the round-trip is
        lossless up to that quantization.
        """
        cts = list(cts)
        n = len(cts)
        n_slots = int(slots) or getattr(self.ckks, "_num_slots", n)
        self.counter.record(OpType.CONV_TFHE_TO_CKKS, 1)
        self.counter.record(OpType.KEYSWITCH, n)
        self.counter.record(OpType.REPACK, n)
        payload = np.zeros(n_slots, dtype=np.float64)
        for i, c in enumerate(cts):
            if i >= n_slots:
                break
            fp = c.meta.get("fixed_point_scale") if isinstance(c.meta, dict) else None
            raw = int(c.payload)
            payload[i] = raw / float(fp) if fp else float(raw)
        return CT(payload=payload, slots=n_slots, level=self.ckks.params.mult_depth,
                  scale_bits=float(self.ckks.params.scale_bits), kind="ckks",
                  meta={"depth": 0, "from_tfhe": True})
