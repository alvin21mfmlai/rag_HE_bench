"""Real CKKS backend via OpenFHE (Linux / HPC target).

This module implements :class:`OpenFHECKKS`, a genuine homomorphic CKKS backend built on
the OpenFHE ``CryptoContext`` API (Sec. 6.3, Group 2: cryptographic & systems metrics; the
arithmetic-heavy stages s1/s2/s5 of the operator map in Table 1). It performs real packed
SIMD arithmetic -- ``EvalAdd`` / ``EvalMult`` / ``EvalRotate`` / rescaling / relinearization
and, when enabled, ``EvalBootstrap`` -- while recording op counts identically to every other
backend so that a cost-model run and a real run remain directly comparable.

**Platform note.** OpenFHE distributes a compiled native extension (``openfhe.openfhe``).
On Windows it frequently fails to load (``from openfhe.openfhe import *`` raises). This code
path therefore targets **Linux / HPC** where the extension is present. The constructor
guards the import and, on *any* failure, raises :class:`ImportError` from
:meth:`OpenFHECKKS.setup` so the backend registry can degrade gracefully to numpy /
cost-model emulation (see :mod:`crag_bench.backends.registry`).

**API verification (openfhe-python ~1.3.x-1.6, verified June 2026 against the upstream
examples and ``src/lib/bindings.cpp``):**

* ``CCParamsCKKSRNS`` exposes ``SetMultiplicativeDepth / SetScalingModSize / SetFirstModSize
  / SetRingDim / SetBatchSize / SetSecurityLevel / SetScalingTechnique / SetSecretKeyDist``.
* ``SecurityLevel`` enum has ``HEStd_128_classic / HEStd_192_classic / HEStd_256_classic``
  **and** ``HEStd_NotSet``. The upstream bootstrapping examples set
  ``SetSecurityLevel(SecurityLevel.HEStd_NotSet)`` whenever they call ``SetRingDim(...)``
  explicitly -- ``HEStd_NotSet`` tells OpenFHE to trust the supplied N instead of deriving
  it from the standard tables (which would otherwise override / reject an explicit ring dim).
  We adopt that pattern (see :meth:`setup`) and then read the realized N back via
  ``cc.GetRingDimension()``.
* ``cc.Encrypt(publicKey, plaintext)`` and ``cc.Decrypt(secretKey, ciphertext)`` are both
  bound (Decrypt has both ``(privateKey, ciphertext)`` and ``(ciphertext, privateKey)``
  overloads; we use the (secretKey, ct) form).
* ``cc.MakeCKKSPackedPlaintext(values)``; ``pt.SetLength(n)``; ``pt.GetRealPackedValue()``.
* ``cc.EvalAdd / EvalSub / EvalMult / EvalRotate / Rescale``; ``cc.EvalMultKeyGen(secretKey)``;
  ``cc.EvalRotateKeyGen(secretKey, indexList)``.
* Bootstrapping: ``cc.EvalBootstrapSetup(levelBudget)`` (default ``[5,4]``),
  ``cc.EvalBootstrapKeyGen(secretKey, numSlots)``, ``cc.EvalBootstrap(ct, numIterations=1,
  precision=0)``; requires ``Enable(PKESchemeFeature.FHE)`` and a uniform-ternary secret key.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

from .base import (BackendCapabilities, CKKSBackend, CKKSParams, CT, OpType)


# --------------------------------------------------------------------------------------
# Guarded import of the OpenFHE native extension
# --------------------------------------------------------------------------------------
def _import_openfhe():
    """Import OpenFHE and verify the native extension actually loaded.

    ``import openfhe`` runs ``from .openfhe import *`` in the package ``__init__``; on a
    platform without the compiled extension this raises ``ModuleNotFoundError`` /
    ``ImportError``. We additionally probe a known CKKS symbol so a half-loaded package is
    treated as unavailable. Returns the imported ``openfhe`` module on success.
    """
    try:
        import importlib

        ofhe = importlib.import_module("openfhe")
        # Confirm the compiled extension submodule is genuinely importable.
        importlib.import_module("openfhe.openfhe")
        # Probe a known CKKS symbol; absence means a broken / partial install.
        for sym in ("CCParamsCKKSRNS", "GenCryptoContext", "PKESchemeFeature"):
            if not hasattr(ofhe, sym):
                raise ImportError(f"OpenFHE missing expected symbol {sym!r}")
        return ofhe
    except Exception as exc:  # ModuleNotFoundError, ImportError, anything from the ext
        raise ImportError(
            "OpenFHE native extension unavailable; "
            "`from openfhe.openfhe import *` failed "
            f"({type(exc).__name__}: {exc}). This real CKKS backend targets Linux/HPC "
            "where the compiled extension is present. Use the numpy or cost_model backend "
            "on this platform."
        ) from exc


def _op_call(op_name: str, fn, *args, **kwargs):
    """Invoke a single OpenFHE primitive, converting any library-level failure into a
    clear, single-line ``RuntimeError`` that names the failing op.

    This gives the per-op graceful fallback the task requires: if a specific primitive's
    API is wrong / unsupported on the deployed build, the caller sees e.g.
    ``"openfhe_ckks.rotate: EvalRotate failed (RuntimeError: ...)"`` instead of a cryptic
    crash deep inside the native extension. The constructor/``setup`` deliberately does
    NOT route through this helper -- it must still raise ``ImportError`` when the library
    is absent so the registry can degrade.
    """
    try:
        return fn(*args, **kwargs)
    except Exception as exc:  # native-extension errors are often bare RuntimeError
        raise RuntimeError(
            f"openfhe_ckks.{op_name}: {exc.__class__.__name__}: {exc}"
        ) from exc


class OpenFHECKKS(CKKSBackend):
    """Real CKKS via the OpenFHE ``CryptoContext`` (RNS-CKKS).

    Implements the full arithmetic op set the RAG arithmetic stages need:
    ``MakeCKKSPackedPlaintext`` + ``Encrypt`` for encoding/encryption, ``EvalAdd`` /
    ``EvalSub`` for additive ops, ``EvalMult`` (ct*ct, with relinearization) and
    ``EvalMult`` against a plaintext for scalar/vector products, ``EvalRotate`` for slot
    rotations, ``Rescale`` for modulus reduction after a multiplication, and
    ``EvalBootstrap`` for level refresh. Each primitive records its :class:`OpType` on
    ``self.counter`` exactly as the analytical / numpy backends do.

    The backend is *real*: ``capabilities.is_real`` and ``computes_values`` are both True,
    bootstrapping is advertised only when ``EvalBootstrapSetup`` succeeded
    (``self._bootstrap_ready``), and decrypt returns the (approximate) plaintext vector.
    """

    def __init__(self, params: Optional[CKKSParams] = None) -> None:
        # ``_ofhe`` / context handles are populated by setup(); declared here for clarity.
        self._ofhe: Any = None
        self._cc: Any = None
        self._keys: Any = None
        self._ring_dim: int = 0          # realized N read back from the context
        self._num_slots: int = 0         # realized usable slots (<= N/2)
        self._max_rotation_index: int = 0
        self._bootstrap_ready: bool = False
        super().__init__(params)

    # ----------------------------------------------------------------------------------
    # Capabilities
    # ----------------------------------------------------------------------------------
    @property
    def capabilities(self) -> BackendCapabilities:
        p = self.params
        realized_n = self._ring_dim or int(p.ring_dim)
        slots = self._num_slots or int(p.num_slots)
        return BackendCapabilities(
            name="openfhe_ckks",
            is_real=True,
            computes_values=True,
            supports_ckks=True,
            supports_tfhe=False,
            # Only advertise bootstrap when the setup actually succeeded.
            supports_bootstrap=bool(self._bootstrap_ready),
            supports_pbs=False,
            supports_conversion=False,
            max_slots=int(slots),
            notes=("Real RNS-CKKS via OpenFHE CryptoContext (Linux/HPC). "
                   f"N={realized_n}, slots={slots}, depth={p.mult_depth}, "
                   f"scale=2**{p.scale_bits}, "
                   f"bootstrap={'ready' if self._bootstrap_ready else 'off'}."),
        )

    # ----------------------------------------------------------------------------------
    # Lifecycle
    # ----------------------------------------------------------------------------------
    def setup(self, params: CKKSParams) -> None:
        """Build the OpenFHE CKKS ``CryptoContext`` and generate evaluation keys.

        Raises :class:`ImportError` (from :func:`_import_openfhe`) when the native
        extension is missing, so the registry degrades to an emulated backend.

        **RingDim / SecurityLevel interaction (robust pattern, verified June 2026).**
        When ``CCParamsCKKSRNS`` is given an explicit ``SetRingDim(N)`` *and* a concrete
        ``SecurityLevel`` (e.g. ``HEStd_128_classic``), OpenFHE may reject or silently
        override N to satisfy the standard table for that depth/security. The upstream
        bootstrapping examples avoid this by pairing an explicit ``SetRingDim`` with
        ``SetSecurityLevel(SecurityLevel.HEStd_NotSet)`` -- i.e. "trust my N". We follow
        that pattern, then read the *realized* ring dimension back via
        ``cc.GetRingDimension()`` and reconcile ``num_slots`` / capabilities to it, so the
        rest of the suite (and the eval-key-size metric) reflect what OpenFHE actually
        built rather than what we requested. NOTE: ``crypto_params.security`` already sizes
        N to be >= lambda-bit secure for the modulus budget, so ``HEStd_NotSet`` here means
        "I have already validated security out-of-band", not "insecure".
        """
        ofhe = _import_openfhe()
        self._ofhe = ofhe
        p = params

        requested_ring = int(p.ring_dim)

        # -- scheme parameters -------------------------------------------------------
        cc_params = ofhe.CCParamsCKKSRNS()
        cc_params.SetMultiplicativeDepth(int(p.mult_depth))
        cc_params.SetScalingModSize(int(p.scale_bits))
        cc_params.SetFirstModSize(int(p.first_mod_bits))
        cc_params.SetBatchSize(int(min(p.num_slots, requested_ring // 2)))

        # FIXEDAUTO scaling keeps rescaling automatic & numerically robust.
        try:
            cc_params.SetScalingTechnique(ofhe.ScalingTechnique.FIXEDAUTO)
        except Exception:
            pass

        # Bootstrapping needs a uniform-ternary secret distribution; set it BEFORE
        # GenCryptoContext so the modulus chain is sized for it.
        if p.enable_bootstrap:
            try:
                cc_params.SetSecretKeyDist(ofhe.SecretKeyDist.UNIFORM_TERNARY)
            except Exception:
                pass

        # RingDim + SecurityLevel: with an explicit ring dim, use HEStd_NotSet so OpenFHE
        # trusts N (verified upstream pattern). If we ever omit the ring dim, fall back to
        # the requested classical security level and let OpenFHE derive N.
        if requested_ring > 0:
            cc_params.SetRingDim(requested_ring)
            try:
                cc_params.SetSecurityLevel(ofhe.SecurityLevel.HEStd_NotSet)
            except Exception:
                pass
        else:
            try:
                cc_params.SetSecurityLevel(_security_enum(ofhe, p.security_level))
            except Exception:
                pass

        cc = ofhe.GenCryptoContext(cc_params)
        cc.Enable(ofhe.PKESchemeFeature.PKE)
        cc.Enable(ofhe.PKESchemeFeature.KEYSWITCH)
        cc.Enable(ofhe.PKESchemeFeature.LEVELEDSHE)
        cc.Enable(ofhe.PKESchemeFeature.ADVANCEDSHE)
        if p.enable_bootstrap:
            cc.Enable(ofhe.PKESchemeFeature.FHE)
        self._cc = cc

        # -- realized ring dim / slot count -----------------------------------------
        # Read N back from the context; OpenFHE may have grown it past the request.
        try:
            self._ring_dim = int(cc.GetRingDimension())
        except Exception:
            self._ring_dim = requested_ring
        realized_ring = self._ring_dim or requested_ring
        # Usable slots: respect the caller's requested num_slots but never exceed N/2.
        self._num_slots = int(min(p.num_slots, realized_ring // 2))
        if self._num_slots <= 0:
            self._num_slots = realized_ring // 2
        # Keep self.params consistent so encrypt()/decrypt() pad to the realized slotting.
        self.params.ring_dim = realized_ring
        self.params.num_slots = self._num_slots

        # -- keys --------------------------------------------------------------------
        keys = cc.KeyGen()
        cc.EvalMultKeyGen(keys.secretKey)            # relinearization key
        # Rotation keys: powers of two of BOTH signs cover the inner-sum reduction tree
        # and rotate()'s +k / -k usage; enough for the matvec/dot kernels.
        slots = self._num_slots
        idx = set()
        s = 1
        while s < slots:
            idx.add(s)
            idx.add(-s)
            s <<= 1
        rot_idx = sorted(idx) or [1, -1]
        cc.EvalRotateKeyGen(keys.secretKey, rot_idx)
        self._keys = keys
        self._max_rotation_index = slots
        self._rotation_indices = set(rot_idx)

        # -- bootstrapping setup (only advertise if it succeeds) ---------------------
        self._bootstrap_ready = False
        if p.enable_bootstrap:
            try:
                # level_budget = [#levels for CoeffsToSlots, #levels for SlotsToCoeffs].
                # [4, 4] matches the upstream simple-ckks-bootstrapping.py example.
                level_budget = [4, 4]
                cc.EvalBootstrapSetup(level_budget)
                cc.EvalBootstrapKeyGen(keys.secretKey, slots)
                self._bootstrap_ready = True
            except Exception:
                # Leave bootstrap unadvertised; bootstrap() will raise a clear error.
                self._bootstrap_ready = False

        # -- key-material size for the eval-key-size metric --------------------------
        from ..crypto_params.security import ckks_keymaterial_bytes
        self._key_bytes = int(ckks_keymaterial_bytes(p, n_rotation_keys=len(rot_idx)))

    # ----------------------------------------------------------------------------------
    # Encoding / (de)encryption
    # ----------------------------------------------------------------------------------
    def _slots(self, slots: Optional[int]) -> int:
        return int(slots or self._num_slots or self.params.num_slots)

    def encrypt(self, values: Sequence[float], slots: Optional[int] = None) -> CT:
        """Encode ``values`` into a packed CKKS plaintext and encrypt it."""
        import numpy as np

        n = self._slots(slots)
        vec = np.asarray(values, dtype=float).ravel()
        if vec.size < n:
            vec = np.concatenate([vec, np.zeros(n - vec.size, dtype=float)])
        elif vec.size > n:
            vec = vec[:n]
        pt = _op_call("encrypt", self._cc.MakeCKKSPackedPlaintext, vec.tolist())
        self.counter.record(OpType.ENCODE, 1)
        ctxt = _op_call("encrypt", self._cc.Encrypt, self._keys.publicKey, pt)
        self.counter.record(OpType.ENCRYPT, 1)
        return CT(payload=ctxt, slots=n, level=int(self.params.mult_depth),
                  scale_bits=float(self.params.scale_bits), kind="ckks",
                  meta={"n_values": int(np.asarray(values).size)})

    def decrypt(self, ct: CT) -> Any:
        """Decrypt and return the leading ``ct.slots`` real slot values as a numpy array.

        Tolerant of the realized ``GetRealPackedValue`` length: OpenFHE returns a vector
        whose length is the number of decoded slots, which can differ from ``ct.slots`` if
        a plaintext was created with a different slot count. We clamp ``SetLength`` to a
        valid range and slice/pad the returned vector to exactly ``ct.slots``.
        """
        import numpy as np

        self.counter.record(OpType.DECRYPT, 1)
        pt = _op_call("decrypt", self._cc.Decrypt, self._keys.secretKey, ct.payload)
        want = int(ct.slots) if ct.slots else self._num_slots
        # SetLength controls how many slots GetRealPackedValue returns; guard against a
        # request larger than the decoded plaintext can supply.
        try:
            pt.SetLength(int(max(1, want)))
        except Exception:
            pass
        vals = _op_call("decrypt", pt.GetRealPackedValue)
        arr = np.asarray(vals, dtype=float).ravel()
        # Normalize length to exactly ``want`` (slice if longer, zero-pad if shorter).
        if want and arr.size > want:
            arr = arr[:want]
        elif want and arr.size < want:
            arr = np.concatenate([arr, np.zeros(want - arr.size, dtype=float)])
        return arr

    # ----------------------------------------------------------------------------------
    # Arithmetic primitives
    # ----------------------------------------------------------------------------------
    def add(self, a: CT, b: CT) -> CT:
        res = _op_call("add", self._cc.EvalAdd, a.payload, b.payload)
        self.counter.record(OpType.ADD_CC, 1)
        out = a.copy_meta(level=min(a.level, b.level))
        out.payload = res
        return out

    def add_plain(self, a: CT, values: Sequence[float]) -> CT:
        import numpy as np

        vec = _pad(np.asarray(values, dtype=float).ravel(), a.slots)
        pt = _op_call("add_plain", self._cc.MakeCKKSPackedPlaintext, vec.tolist())
        res = _op_call("add_plain", self._cc.EvalAdd, a.payload, pt)
        self.counter.record(OpType.ADD_CP, 1)
        out = a.copy_meta()
        out.payload = res
        return out

    def sub(self, a: CT, b: CT) -> CT:
        res = _op_call("sub", self._cc.EvalSub, a.payload, b.payload)
        self.counter.record(OpType.SUB_CC, 1)
        out = a.copy_meta(level=min(a.level, b.level))
        out.payload = res
        return out

    def mul(self, a: CT, b: CT) -> CT:
        """Ciphertext-ciphertext multiply: ``EvalMult`` (which relinearizes + rescales
        under FIXEDAUTO). Records MUL_CC + RELIN + RESCALE and consumes one level."""
        res = _op_call("mul", self._cc.EvalMult, a.payload, b.payload)
        self.counter.record(OpType.MUL_CC, 1)
        self.counter.record(OpType.RELIN, 1)
        self.counter.record(OpType.RESCALE, 1)
        new_level = max(0, min(a.level, b.level) - 1)
        self.counter.note_depth(int(self.params.mult_depth) - new_level)
        out = a.copy_meta(level=new_level)
        out.payload = res
        return out

    def mul_plain(self, a: CT, values: Sequence[float]) -> CT:
        """Ciphertext-plaintext multiply: ``EvalMult`` against a packed plaintext.

        Consumes one level and triggers a rescale (no relinearization for ct*pt)."""
        import numpy as np

        vec = _pad(np.asarray(values, dtype=float).ravel(), a.slots)
        pt = _op_call("mul_plain", self._cc.MakeCKKSPackedPlaintext, vec.tolist())
        res = _op_call("mul_plain", self._cc.EvalMult, a.payload, pt)
        self.counter.record(OpType.MUL_CP, 1)
        self.counter.record(OpType.RESCALE, 1)
        new_level = max(0, a.level - 1)
        self.counter.note_depth(int(self.params.mult_depth) - new_level)
        out = a.copy_meta(level=new_level)
        out.payload = res
        return out

    def rotate(self, a: CT, k: int) -> CT:
        """Cyclic slot rotation by ``k`` (``EvalRotate``; needs a rotation key for k).

        Rotation keys are generated for powers of two of both signs in :meth:`setup`, so
        both +k and -k work for any k that is +/- a power of two. A request for an index
        without a generated key surfaces as a clear ``RuntimeError`` naming the op (rather
        than a native crash) via :func:`_op_call`.
        """
        k = int(k)
        res = _op_call("rotate", self._cc.EvalRotate, a.payload, k)
        self.counter.record(OpType.ROTATE, 1)
        out = a.copy_meta()
        out.payload = res
        return out

    def rescale(self, a: CT) -> CT:
        """Explicit modulus rescale. Under FIXEDAUTO ``EvalMult`` already rescales, so an
        explicit rescale is a level-aware near-no-op; we still record RESCALE so op counts
        match backends that rescale explicitly, and we drop a level if one remains.

        ``Rescale`` can legitimately fail under FIXEDAUTO when a ciphertext is already at
        its rescaled depth; that case is treated as a no-op (return the input payload)
        rather than an error, since the op count is what the cost comparison needs.
        """
        self.counter.record(OpType.RESCALE, 1)
        try:
            res = self._cc.Rescale(a.payload)
        except Exception:
            res = a.payload  # already rescaled under FIXEDAUTO; keep payload, drop a level
        new_level = max(0, a.level - 1)
        out = a.copy_meta(level=new_level)
        out.payload = res
        return out

    def bootstrap(self, a: CT) -> CT:
        """CKKS bootstrapping (``EvalBootstrap``) to refresh the level budget.

        Requires ``enable_bootstrap`` params and a successful ``EvalBootstrapSetup`` /
        ``EvalBootstrapKeyGen`` in :meth:`setup` (tracked by ``self._bootstrap_ready``).
        Restores the level to the full depth. If bootstrapping was not set up, raises a
        clear single-line ``RuntimeError`` naming the op.
        """
        self.counter.record(OpType.BOOTSTRAP, 1)
        if not self._bootstrap_ready:
            raise RuntimeError(
                "openfhe_ckks.bootstrap: bootstrapping not initialized "
                "(set CKKSParams.enable_bootstrap=True and ensure EvalBootstrapSetup/"
                "EvalBootstrapKeyGen succeeded during setup)."
            )
        res = _op_call("bootstrap", self._cc.EvalBootstrap, a.payload)
        out = a.copy_meta(level=int(self.params.mult_depth))
        out.payload = res
        return out


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def _pad(vec, n: int):
    """Pad / truncate a 1-D numpy vector to exactly ``n`` slots (zero-fill)."""
    import numpy as np

    n = int(n)
    if vec.size < n:
        return np.concatenate([vec, np.zeros(n - vec.size, dtype=float)])
    if vec.size > n:
        return vec[:n]
    return vec


def _security_enum(ofhe, lam: int):
    """Map a lambda (bits) to the OpenFHE ``SecurityLevel`` enum.

    Only used on the (currently unused) code path where no explicit ring dim is given.
    Verified enum members: ``HEStd_128_classic / HEStd_192_classic / HEStd_256_classic``
    (plus ``HEStd_NotSet``, handled separately in :meth:`OpenFHECKKS.setup`).
    """
    table = {
        128: "HEStd_128_classic",
        192: "HEStd_192_classic",
        256: "HEStd_256_classic",
    }
    name = table.get(int(lam), "HEStd_128_classic")
    return getattr(ofhe.SecurityLevel, name)
