"""Real CKKS backend backed by the Microsoft SEAL wrapper ``tenseal``.

This is the Windows-friendly *real-FHE* CKKS backend referenced in the operator map
(Table 1) and used for the arithmetic-heavy RAG stages -- query embedding (s1),
similarity (s2), and generation (s5) -- in the paper's stage-aware co-design
(Sec. 2 / Sec. 6.3). Unlike the analytical cost model it performs genuine homomorphic
evaluation and reports *measured* wall-clock through the timing layer, while recording
the *same* :class:`OpType` counts as every other backend so a real run and a modeled run
are directly comparable on the cryptographic-metric axis (Sec. 6.3, Group 2).

Implementation notes / TenSEAL specifics
-----------------------------------------
* ``tenseal`` (0.3.x) wraps SEAL. CKKS rescaling and relinearization are performed
  *automatically* by the library (``auto_rescale`` / ``auto_relin`` are on by default),
  so :meth:`rescale` and :meth:`relin` here are op-count-only no-ops that keep the
  cryptographic-metric accounting identical to OpenFHE / the cost model.
* SEAL/TenSEAL provide no CKKS bootstrapping; :meth:`bootstrap` is therefore an
  op-counted no-op and ``capabilities.supports_bootstrap`` is ``False`` (Sec. 5 notes
  the absence of bootstrapping is exactly why deep CKKS-only generation is expensive).
* ``CKKSVector`` exposes no public single-step slot rotation. :meth:`rotate` is emulated
  by decrypt -> ``np.roll`` -> re-encrypt (documented in ``capabilities.notes``), while
  still recording :data:`OpType.ROTATE` so rotation *counts* match the other backends.
  The packed reductions :meth:`inner_sum` and :meth:`dot` instead use TenSEAL's native
  ``CKKSVector.sum`` / ``CKKSVector.dot`` (genuine Galois-rotation reductions) and record
  the same op types the abstract composites would.
* ``poly_modulus_degree`` is capped to ``16384`` -- the practical TenSEAL/SEAL ceiling
  for fast context construction on commodity hardware. If the requested ``ring_dim``
  exceeds the cap it is downshifted and the deviation is reported in
  ``capabilities.notes`` (and reflected back into ``self.params``).
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence

from .base import (BackendCapabilities, CKKSBackend, CKKSParams, CT, OpType)

# TenSEAL/SEAL practical ceiling for the polynomial modulus degree. Larger rings build
# slowly and blow up evaluation-key memory; the suite caps here and notes any downshift.
_TENSEAL_MAX_POLY_DEGREE = 16384


class TenSEALCKKS(CKKSBackend):
    """REAL CKKS via the ``tenseal`` library (SEAL backend).

    See the module docstring for the TenSEAL-specific accommodations. ``capabilities``
    reports ``is_real=True``, ``computes_values=True``, ``supports_bootstrap=False``.
    """

    # ----------------------------------------------------------------------------------
    # Lifecycle
    # ----------------------------------------------------------------------------------
    def setup(self, params: CKKSParams) -> None:
        """Build the CKKS context and evaluation keys from ``params``.

        ``coeff_mod_bit_sizes = [first_mod_bits] + [scale_bits]*depth_limbs +
        [first_mod_bits]`` where ``depth_limbs`` is the requested ``mult_depth`` clamped
        so the total modulus budget Q stays under the HE-standard table for the chosen
        ring dimension (``crag_bench.crypto_params.security``). Galois keys (for the
        ``sum``/``dot`` Galois rotations) and relinearization keys (for ``ct*ct``) are
        generated up front.
        """
        try:
            import tenseal as ts  # noqa: F401  (guarded optional dependency)
        except ImportError as exc:  # pragma: no cover - exercised only without tenseal
            raise ImportError(
                "TenSEALCKKS requires the optional 'tenseal' package. "
                "Install it with `pip install tenseal` (prebuilt wheels exist for "
                "Windows/Linux/macOS, Python 3.8-3.13)."
            ) from exc

        # Local import keeps the module load order-independent (the spine's
        # crypto_params<->backends import edge is order-sensitive).
        from ..crypto_params.security import _maxq_table

        self._ts = ts
        self._notes: List[str] = []

        scale_bits = int(params.scale_bits)
        first_mod_bits = int(params.first_mod_bits)

        # -- ring dimension: cap to the TenSEAL practical ceiling --------------------
        requested_N = int(params.ring_dim)
        poly_modulus_degree = min(requested_N, _TENSEAL_MAX_POLY_DEGREE)
        if poly_modulus_degree < requested_N:
            self._notes.append(
                f"ring_dim downshifted {requested_N}->{poly_modulus_degree} "
                f"(TenSEAL/SEAL cap {_TENSEAL_MAX_POLY_DEGREE})"
            )

        # -- multiplicative depth: clamp so total Q stays under the HE-std budget -----
        log_n = poly_modulus_degree.bit_length() - 1            # log2(N)
        max_q = _maxq_table(int(params.security_level)).get(log_n)
        # Reserve the two boundary primes; the remaining budget holds depth limbs.
        budget = max_q if max_q is not None else (2 * first_mod_bits + scale_bits)
        usable = budget - 2 * first_mod_bits
        max_depth_by_budget = max(1, usable // scale_bits)
        depth_limbs = max(1, min(int(params.mult_depth), int(max_depth_by_budget)))
        if depth_limbs < int(params.mult_depth):
            self._notes.append(
                f"mult_depth clamped {params.mult_depth}->{depth_limbs} to keep "
                f"total Q under HE-std budget {budget} bits at N={poly_modulus_degree}"
            )

        coeff_mod_bit_sizes = (
            [first_mod_bits] + [scale_bits] * depth_limbs + [first_mod_bits]
        )

        # -- effective params reported by the suite (post-downshift) ------------------
        self.params = CKKSParams(
            ring_dim=poly_modulus_degree,
            num_slots=poly_modulus_degree // 2,
            scale_bits=scale_bits,
            first_mod_bits=first_mod_bits,
            mult_depth=depth_limbs,
            security_level=int(params.security_level),
            enable_bootstrap=False,                  # TenSEAL has no CKKS bootstrap
        )
        self._depth_limbs = depth_limbs
        self._coeff_mod_bit_sizes = coeff_mod_bit_sizes

        # -- build context + keys -----------------------------------------------------
        ctx = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=poly_modulus_degree,
            coeff_mod_bit_sizes=coeff_mod_bit_sizes,
        )
        ctx.global_scale = 2 ** scale_bits
        ctx.generate_galois_keys()
        ctx.generate_relin_keys()
        self._ctx = ctx

        # -- evaluation-key material size (galois + relin keys), reported as key_bytes -
        try:
            self._key_bytes = len(ctx.serialize(save_secret_key=False))
        except Exception:
            self._key_bytes = 0

    @property
    def capabilities(self) -> BackendCapabilities:
        notes = ("Real CKKS via TenSEAL/SEAL. Rescale & relinearization are automatic "
                 "(op-counted no-ops); no CKKS bootstrapping; slot rotation emulated by "
                 "decrypt/roll/re-encrypt while inner_sum/dot use native Galois reductions.")
        if self._notes:
            notes = notes + " " + "; ".join(self._notes)
        return BackendCapabilities(
            name="tenseal_ckks",
            is_real=True,
            computes_values=True,
            supports_ckks=True,
            supports_tfhe=False,
            supports_bootstrap=False,
            supports_pbs=False,
            supports_conversion=False,
            max_slots=self.params.num_slots,
            notes=notes,
        )

    # ----------------------------------------------------------------------------------
    # Encoding / (de)encryption
    # ----------------------------------------------------------------------------------
    def _wrap(self, vec: Any, slots: int, level: int) -> CT:
        return CT(payload=vec, slots=slots, level=level,
                  scale_bits=self.params.scale_bits, kind="ckks")

    def encrypt(self, values: Sequence[float], slots: Optional[int] = None) -> CT:
        """Encrypt ``values`` into a TenSEAL ``CKKSVector`` (records ENCODE + ENCRYPT)."""
        data = [float(v) for v in values]
        if slots is not None and slots != len(data):
            if slots < len(data):
                data = data[:slots]
            else:
                data = data + [0.0] * (slots - len(data))
        vec = self._ts.ckks_vector(self._ctx, data)
        self.counter.record(OpType.ENCODE, 1)
        self.counter.record(OpType.ENCRYPT, 1)
        return self._wrap(vec, slots=len(data), level=self._depth_limbs)

    def decrypt(self, ct: CT) -> Any:
        """Return the approximate plaintext slot vector via ``CKKSVector.decrypt``."""
        self.counter.record(OpType.DECRYPT, 1)
        return ct.payload.decrypt()

    # ----------------------------------------------------------------------------------
    # Arithmetic primitives
    # ----------------------------------------------------------------------------------
    def add(self, a: CT, b: CT) -> CT:
        out = a.payload + b.payload
        self.counter.record(OpType.ADD_CC, 1)
        return self._wrap(out, slots=a.slots, level=min(a.level, b.level))

    def sub(self, a: CT, b: CT) -> CT:
        out = a.payload - b.payload
        self.counter.record(OpType.SUB_CC, 1)
        return self._wrap(out, slots=a.slots, level=min(a.level, b.level))

    def add_plain(self, a: CT, values: Sequence[float]) -> CT:
        vals = [float(v) for v in values]
        out = a.payload + vals
        self.counter.record(OpType.ADD_CP, 1)
        return self._wrap(out, slots=a.slots, level=a.level)

    def mul_plain(self, a: CT, values: Sequence[float]) -> CT:
        """Ciphertext * plaintext vector (consumes a level; TenSEAL auto-rescales)."""
        vals = [float(v) for v in values]
        out = a.payload * vals
        self.counter.record(OpType.MUL_CP, 1)
        self.counter.record(OpType.RESCALE, 1)        # automatic in TenSEAL; counted
        new_level = max(0, a.level - 1)
        self.counter.note_depth(self._depth_limbs - new_level)
        return self._wrap(out, slots=a.slots, level=new_level)

    def mul(self, a: CT, b: CT) -> CT:
        """Ciphertext * ciphertext: records MUL_CC + RELIN + RESCALE and drops a level.

        TenSEAL relinearizes and rescales automatically; the RELIN/RESCALE counts are
        recorded so the cryptographic metrics match OpenFHE and the cost model.
        """
        out = a.payload * b.payload
        self.counter.record(OpType.MUL_CC, 1)
        self.counter.record(OpType.RELIN, 1)          # automatic; counted
        self.counter.record(OpType.RESCALE, 1)        # automatic; counted
        new_level = max(0, min(a.level, b.level) - 1)
        self.counter.note_depth(self._depth_limbs - new_level)
        return self._wrap(out, slots=a.slots, level=new_level)

    def rotate(self, a: CT, k: int) -> CT:
        """Cyclic slot rotation by ``k`` (left rotation, matching ``np.roll(x, -k)``).

        TenSEAL's ``CKKSVector`` exposes no public single-step rotation primitive, so this
        is emulated by decrypt -> roll -> re-encrypt under the same context. The numerics
        are correct and :data:`OpType.ROTATE` is still recorded so rotation counts agree
        with the other backends; see ``capabilities.notes`` for the caveat that this
        particular op is not evaluated homomorphically.
        """
        import numpy as np
        slots = a.slots or self.params.num_slots
        plain = np.asarray(a.payload.decrypt(), dtype=float)[:slots]
        rolled = np.roll(plain, -int(k))
        vec = self._ts.ckks_vector(self._ctx, rolled.tolist())
        self.counter.record(OpType.ROTATE, 1)
        return self._wrap(vec, slots=slots, level=a.level)

    def rescale(self, a: CT) -> CT:
        """No-op (TenSEAL rescales automatically); records RESCALE for parity."""
        self.counter.record(OpType.RESCALE, 1)
        new_level = max(0, a.level - 1)
        return self._wrap(a.payload, slots=a.slots, level=new_level)

    def relin(self, a: CT) -> CT:
        """No-op (TenSEAL relinearizes automatically); records RELIN for parity."""
        self.counter.record(OpType.RELIN, 1)
        return self._wrap(a.payload, slots=a.slots, level=a.level)

    def bootstrap(self, a: CT) -> CT:
        """Unsupported in SEAL/TenSEAL: op-counted no-op (level is NOT refreshed).

        Recording :data:`OpType.BOOTSTRAP` keeps cross-backend op counts aligned; the
        ciphertext is returned unchanged because no level refresh is possible here.
        """
        self.counter.record(OpType.BOOTSTRAP, 1)
        return self._wrap(a.payload, slots=a.slots, level=a.level)

    # ----------------------------------------------------------------------------------
    # Composite reductions (override the spine defaults to use native TenSEAL ops)
    # ----------------------------------------------------------------------------------
    def inner_sum(self, a: CT, span: Optional[int] = None) -> CT:
        """Sum all packed slots into every slot via TenSEAL's native ``CKKSVector.sum``.

        Records :data:`OpType.INNER_SUM` plus the ``ceil(log2(span))`` Galois
        :data:`OpType.ROTATE` / :data:`OpType.ADD_CC` ops the underlying rotate-and-add
        tree performs, matching the abstract composite's accounting.
        """
        span = span or a.slots or self.params.num_slots
        rotations = max(0, (max(1, span) - 1).bit_length())
        out = a.payload.sum()
        for _ in range(rotations):
            self.counter.record(OpType.ROTATE, 1)
            self.counter.record(OpType.ADD_CC, 1)
        self.counter.record(OpType.INNER_SUM, 1)
        ct = self._wrap(out, slots=a.slots, level=a.level)
        ct.meta["inner_sum_rotations"] = rotations
        return ct

    def dot(self, a: CT, b: CT, span: Optional[int] = None) -> CT:
        """Encrypted dot product via TenSEAL's native ``CKKSVector.dot``.

        Records the same op types as the abstract composite (``mul`` then ``inner_sum``):
        MUL_CC + RELIN + RESCALE for the elementwise product, then the INNER_SUM reduction
        with its log2-many ROTATE/ADD_CC ops.
        """
        span = span or a.slots or self.params.num_slots
        out = a.payload.dot(b.payload)
        # elementwise product accounting (TenSEAL relin/rescale are automatic)
        self.counter.record(OpType.MUL_CC, 1)
        self.counter.record(OpType.RELIN, 1)
        self.counter.record(OpType.RESCALE, 1)
        # rotate-and-add reduction accounting
        rotations = max(0, (max(1, span) - 1).bit_length())
        for _ in range(rotations):
            self.counter.record(OpType.ROTATE, 1)
            self.counter.record(OpType.ADD_CC, 1)
        self.counter.record(OpType.INNER_SUM, 1)
        new_level = max(0, min(a.level, b.level) - 1)
        self.counter.note_depth(self._depth_limbs - new_level)
        ct = self._wrap(out, slots=a.slots, level=new_level)
        ct.meta["inner_sum_rotations"] = rotations
        return ct

    # ----------------------------------------------------------------------------------
    # Key material
    # ----------------------------------------------------------------------------------
    def key_bytes(self) -> int:
        """Serialized evaluation-key material size (Galois + relin keys), in bytes."""
        return int(self._key_bytes)
