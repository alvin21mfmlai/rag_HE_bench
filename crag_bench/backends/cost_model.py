"""Literature-calibrated *analytical* backend (Level-4 extrapolation engine).

This backend performs **no** homomorphic computation. Instead, every operator
increments the shared :class:`~crag_bench.backends.base.OpCounter` (identically to the
real/numpy backends, so the cryptographic-metric axis is directly comparable) and
attributes a *modeled* wall-clock latency drawn from a calibration table and scaled by
the concrete scheme parameters (ring dimension, multiplicative depth, LWE dimension,
PBS decomposition level). This is the engine the paper uses to extrapolate measured
component costs to large workloads (Sec. 6.1 "Level 4 -- analytical composition" and the
cost-model discussion in Sec. 5).

Design contract (see ``docs/INTERNAL_API.md`` -> "cost_model.py"):

* ``CT.payload`` is always ``None`` -- there is no ciphertext to carry.
* ``decrypt`` / ``decrypt_int`` return ``None`` (no values are computed).
* ``capabilities.is_real = False`` and ``capabilities.computes_values = False``.
* Each op calls ``counter.record(op, n, modeled_seconds=...)`` with a latency derived
  from :data:`CALIBRATION`, and CKKS multiplications additionally record ``RELIN`` and
  ``RESCALE``, decrement the ciphertext ``level``, and note the consumed depth.

Calibration philosophy
----------------------
The constants in :data:`CALIBRATION` are *per-op seconds at a reference parameter set*.
Each is annotated with the public benchmark/literature figure it is traced to. We then
apply closed-form *scaling laws* so latencies move sensibly as parameters change:

* CKKS polynomial arithmetic on an RNS ciphertext with ``L`` residue limbs costs
  ``O(L * N log N)`` (one NTT/limb of size ``N``). We scale the reference ms by
  ``(N log2 N) / (N_ref log2 N_ref)`` and by ``L / L_ref`` where ``L`` grows with
  ``mult_depth`` (each ct*ct multiplication consumes one ~scale_bits-wide limb). Key-
  switching ops (rotate, relin) carry an extra digit-decomposition factor, folded into
  their reference constant.
* CKKS bootstrapping is dominated by a long chain of rotations + a high-degree
  approximate modular reduction; it scales with ``N log N`` and is reported as an
  amortized per-call figure (tens of seconds at N=2^16).
* TFHE programmable bootstrapping (PBS) is dominated by ``n`` external products, each a
  decomposition into ``ell = pbs_level`` digits times an FFT over the accumulator ring;
  cost ~ ``O(n * ell * N_acc log N_acc)``. We scale the reference ms by
  ``(lwe_dim / n_ref) * (pbs_level / ell_ref)``.
* CKKS<->TFHE conversion is a *per-value* cost: sample-extract (cheap) + LWE key-switch
  (~ms) + repack; total a few ms per scalar, scaled by the relevant dimension and
  multiplied by the number of values crossing the boundary.

All randomness (none is needed here, but for API symmetry) would route through
``crag_bench.utils.seed.rng``; this module is fully deterministic.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Optional, Sequence

from .base import (BackendCapabilities, CKKSBackend, CKKSParams, ConversionBackend,
                   CT, OpType, TFHEBackend, TFHEParams)


# ======================================================================================
# Reference parameter sets the calibration constants are measured at
# ======================================================================================
# CKKS reference: N = 2^16, ~ (mult_depth+2) RNS limbs of ~ scale_bits each. This matches
# the large OpenFHE CKKS parameter sets typically reported in microbenchmarks.
_REF_RING_DIM = 1 << 16
_REF_LOG_N = 16
_REF_CKKS_LIMBS = 12          # reference number of residue (RNS) limbs in the ct modulus

# TFHE/binFHE reference: STD128-class set with LWE dimension n=630 and a 3-digit
# decomposition for the (programmable) bootstrap, accumulator ring N_acc=1024.
_REF_LWE_DIM = 630
_REF_PBS_LEVEL = 3


# ======================================================================================
# CALIBRATION -- per-op seconds at the reference parameter set, with citations
# ======================================================================================
# Each value is the wall-clock cost of ONE invocation of the op at the reference
# parameters above. Sources (public benchmarks / standard references):
#
#   * OpenFHE CKKS microbenchmarks (Al Badawi et al., "OpenFHE: Open-Source FHE Library",
#     WAHC 2022) and the OpenFHE benchmark suite: at N=2^16 a ciphertext-ciphertext
#     multiply followed by relinearization is on the order of a few milliseconds; a slot
#     rotation (a key-switch) is of comparable magnitude; rescale (mod-drop) is cheaper;
#     a ciphertext add is tens of microseconds.
#   * CKKS bootstrapping (Cheon et al., "Bootstrapping for Approximate Homomorphic
#     Encryption", EUROCRYPT 2018; OpenFHE FHECKKSRNS bootstrap benchmarks): order of
#     ~10-30 s per call at N=2^16 for a full-precision bootstrap (amortized over many
#     slots), here taken as ~15 s reference.
#   * TFHE / binFHE PBS (Chillotti et al., "TFHE", J. Cryptology 2020; TFHE-rs and
#     OpenFHE binFHE benchmarks): a single programmable/gate bootstrap is ~5-15 ms on a
#     CPU core for STD128 parameters; we take ~9 ms reference. An LWE addition is ~a few
#     microseconds (no bootstrap); a scalar (cleartext) multiply similarly cheap; a
#     key-switch is sub-millisecond to ~1 ms.
#   * Scheme switching / CKKS<->TFHE conversion (e.g. CHIMERA, Boura et al. 2020;
#     PEGASUS, Lu et al., IEEE S&P 2021): a sample-extract is cheap, an LWE->LWE
#     key-switch is ~ms, and repacking LWE ciphertexts back into RLWE/CKKS slots is the
#     dominant term; per-value conversion cost is on the order of a few milliseconds.
#
# These are intentionally round, defensible order-of-magnitude figures: the paper reports
# *modeled* latencies (clearly flagged ``modeled=True``) whose purpose is relative
# cross-design comparison and large-workload extrapolation, not absolute prediction.
CALIBRATION: dict = {
    # ---- CKKS arithmetic (seconds, at N=2^16, ~12 RNS limbs) -------------------------
    OpType.ENCODE:    5.0e-5,    # CRT-encode a slot vector (NTT of the plaintext)
    OpType.ENCRYPT:   3.0e-4,    # encode + sample noise + RLWE encrypt
    OpType.DECRYPT:   1.5e-4,    # one RNS decode + inverse-NTT (not used: returns None)
    OpType.ADD_CC:    4.0e-5,    # ct+ct: limb-wise modular add (~tens of microseconds)
    OpType.ADD_CP:    3.0e-5,    # ct+pt
    OpType.SUB_CC:    4.0e-5,    # ct-ct, same as add
    OpType.NEGATE:    2.0e-5,    # limb-wise negate
    OpType.MUL_CC:    2.5e-3,    # ct*ct tensor product (the raw multiply, pre-relin)
    OpType.MUL_CP:    3.0e-4,    # ct*pt (no relin, no key-switch)
    OpType.RELIN:     2.0e-3,    # relinearization key-switch after ct*ct
    OpType.ROTATE:    2.2e-3,    # slot rotation = automorphism + key-switch (~ a few ms)
    OpType.RESCALE:   3.0e-4,    # modulus rescale / drop one limb (cheaper than mul)
    OpType.BOOTSTRAP: 1.5e1,     # CKKS bootstrap: ~15 s amortized at N=2^16
    OpType.INNER_SUM: 0.0,       # composite: cost is the recorded ROTATE/ADD it issues

    # ---- TFHE / binFHE control (seconds, at n=630, pbs_level=3) ----------------------
    OpType.TFHE_ENCRYPT: 2.0e-5,  # LWE encrypt (sample mask + noise)
    OpType.TFHE_DECRYPT: 5.0e-6,  # LWE decrypt (not used: returns None)
    OpType.TFHE_ADD:     3.0e-6,  # LWE + LWE (microseconds, no bootstrap)
    OpType.TFHE_SCALAR_MUL: 4.0e-6,  # cleartext-scalar multiply of an LWE ct
    OpType.PBS:          9.0e-3,  # programmable bootstrap (the dominant TFHE cost)
    OpType.COMPARE:      9.0e-3,  # threshold comparison ~ one PBS
    OpType.SIGN:         9.0e-3,  # sign / step function ~ one PBS
    OpType.MUX:          9.5e-3,  # CMUX ~ one (slightly heavier) bootstrap
    OpType.GATE:         9.0e-3,  # boolean gate via bootstrap

    # ---- Cross-scheme conversion boundary (seconds, per value) -----------------------
    OpType.EXTRACT:           5.0e-5,  # sample-extract one LWE ct from an RLWE/CKKS slot
    OpType.KEYSWITCH:         1.0e-3,  # LWE/RLWE key-switch (~1 ms)
    OpType.REPACK:            2.0e-3,  # pack LWE cts back into RLWE/CKKS slots
    OpType.CONV_CKKS_TO_TFHE: 3.0e-3,  # per-value: extract + keyswitch + LUT prep
    OpType.CONV_TFHE_TO_CKKS: 3.0e-3,  # per-value: keyswitch + repack into a slot
}


def apply_calibration_overrides(factors: dict) -> None:
    """Multiply :data:`CALIBRATION` entries by per-op factors (validate -> recalibrate loop).

    ``factors`` maps an :class:`OpType` *value* (e.g. ``"ckks.rotate"``) to a measured/modeled
    multiplier produced by ``experiments/validate_cost_model.py``. Applying them retunes the
    analytical model to a *measured* backend so the Level-4 extrapolations become
    backend-accurate (Sec. 6: measured -> modeled closure). Unknown op keys are ignored.
    """
    by_value = {op.value: op for op in OpType}
    for key, mult in (factors or {}).items():
        op = by_value.get(key)
        if op is not None and op in CALIBRATION and mult and mult > 0:
            CALIBRATION[op] = CALIBRATION[op] * float(mult)


def _load_env_calibration() -> None:
    """Apply recalibration factors from ``$CRAG_CALIBRATION_OVERRIDE`` (a JSON file) if set.

    Lets a real-FHE validation run feed its per-op multipliers back into the cost model:
    ``CRAG_CALIBRATION_OVERRIDE=results/validation/recal_openfhe.json``. The JSON is either a
    flat ``{op_value: multiplier}`` map or the validation report's
    ``{"recalibration_factors": {...}}`` wrapper.
    """
    import json
    import os
    path = os.environ.get("CRAG_CALIBRATION_OVERRIDE")
    if not path or not os.path.exists(path):
        return
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        factors = data.get("recalibration_factors", data) if isinstance(data, dict) else {}
        apply_calibration_overrides(factors)
    except Exception:  # pragma: no cover - override is best-effort
        pass


_load_env_calibration()


# ======================================================================================
# Scaling laws
# ======================================================================================
def _ntt_factor(ring_dim: int) -> float:
    """Relative cost of one length-``ring_dim`` NTT vs. the reference, ~ O(N log N)."""
    log_n = max(1.0, math.log2(max(2, ring_dim)))
    return (ring_dim * log_n) / (_REF_RING_DIM * _REF_LOG_N)


def _ckks_limbs(params: CKKSParams) -> int:
    """Number of RNS residue limbs in the fresh-ciphertext modulus.

    Q ~= first_mod + mult_depth*scale_bits + first_mod (+ bootstrap reserve), partitioned
    into ~scale_bits-wide limbs. This is the number of NTTs a limb-wise op must perform,
    so it is the leading multiplicative factor on top of the per-limb NTT cost.
    """
    boot = (15 * params.scale_bits) if params.enable_bootstrap else 0
    q_bits = 2 * params.first_mod_bits + params.mult_depth * params.scale_bits + boot
    return max(1, q_bits // max(1, params.scale_bits))


def _ckks_scale(params: CKKSParams, *, with_limbs: bool = True) -> float:
    """Scaling multiplier for a CKKS polynomial op vs. the reference parameter set.

    ``with_limbs=True`` for limb-wise ops (add/mul/rotate/rescale) whose cost grows with
    the number of residue limbs; ``False`` for ops whose dominant work is a single NTT.
    """
    f = _ntt_factor(params.ring_dim)
    if with_limbs:
        f *= _ckks_limbs(params) / _REF_CKKS_LIMBS
    return f


def _tfhe_scale(params: TFHEParams) -> float:
    """Scaling multiplier for a TFHE bootstrap vs. the reference set.

    PBS cost ~ O(n * ell * N_acc log N_acc); for fixed accumulator ring this is linear in
    the LWE dimension ``n`` and the decomposition level ``ell = pbs_level``.
    """
    return (params.lwe_dim / _REF_LWE_DIM) * (params.pbs_level / _REF_PBS_LEVEL)


def _tfhe_linear_scale(params: TFHEParams) -> float:
    """Scaling for non-bootstrapped LWE ops (add/scalar-mul): linear in the LWE dim."""
    return params.lwe_dim / _REF_LWE_DIM


# ======================================================================================
# CKKS analytical backend
# ======================================================================================
class CostModelCKKS(CKKSBackend):
    """Analytical CKKS backend: counts ops + accumulates modeled latency, computes nothing.

    Latency for each op is ``CALIBRATION[op] * scale``, where ``scale`` follows the
    ``O(num_limbs * N log N)`` cost of RNS-CKKS polynomial arithmetic (Sec. 5 cost model).
    Multiplication additionally issues ``RELIN`` + ``RESCALE``, decrements the ciphertext
    ``level``, and notes the consumed multiplicative depth.
    """

    def setup(self, params: CKKSParams) -> None:  # noqa: D401 - imperative is fine
        """Cache the parameter-dependent scaling factors; generate no keys."""
        self._lin_scale = _ckks_scale(params, with_limbs=True)    # add/mul/rotate/rescale
        self._ntt_scale = _ckks_scale(params, with_limbs=False)   # encode/encrypt
        self._limbs = _ckks_limbs(params)
        # No real key material; report a literature-calibrated key size for completeness
        # so reports that read key_bytes() are populated (Sec. 6.3 eval-key-size metric).
        from ..crypto_params.security import ckks_keymaterial_bytes
        self._key_bytes = int(ckks_keymaterial_bytes(params))

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            name="cost_model_ckks",
            is_real=False,
            computes_values=False,
            supports_ckks=True,
            supports_bootstrap=True,
            supports_conversion=False,
            max_slots=self.params.num_slots,
            notes=("Analytical CKKS cost model (no ciphertext computed). Latencies are "
                   "modeled from the CALIBRATION table scaled by ring_dim/mult_depth."),
        )

    # -- helpers -----------------------------------------------------------------------
    def _cost(self, op: OpType, scale: float) -> float:
        return CALIBRATION[op] * scale

    def _fresh_ct(self, slots: Optional[int]) -> CT:
        s = slots or self.params.num_slots
        return CT(payload=None, slots=s, level=self._limbs,
                  scale_bits=float(self.params.scale_bits), kind="ckks")

    # -- encoding / (de)encryption -----------------------------------------------------
    def encrypt(self, values: Sequence[float], slots: Optional[int] = None) -> CT:
        ct = self._fresh_ct(slots)
        self.counter.record(OpType.ENCODE, 1, modeled_seconds=self._cost(OpType.ENCODE, self._ntt_scale))
        self.counter.record(OpType.ENCRYPT, 1, modeled_seconds=self._cost(OpType.ENCRYPT, self._ntt_scale))
        return ct

    def decrypt(self, ct: CT) -> Any:
        """Record the decrypt op for cost symmetry, but return None (no value computed)."""
        self.counter.record(OpType.DECRYPT, 1, modeled_seconds=self._cost(OpType.DECRYPT, self._ntt_scale))
        return None

    # -- arithmetic primitives ---------------------------------------------------------
    def add(self, a: CT, b: CT) -> CT:
        out = a.copy_meta(level=min(a.level, b.level))
        self.counter.record(OpType.ADD_CC, 1, modeled_seconds=self._cost(OpType.ADD_CC, self._lin_scale))
        return out

    def add_plain(self, a: CT, values: Sequence[float]) -> CT:
        out = a.copy_meta()
        self.counter.record(OpType.ADD_CP, 1, modeled_seconds=self._cost(OpType.ADD_CP, self._lin_scale))
        return out

    def sub(self, a: CT, b: CT) -> CT:
        out = a.copy_meta(level=min(a.level, b.level))
        self.counter.record(OpType.SUB_CC, 1, modeled_seconds=self._cost(OpType.SUB_CC, self._lin_scale))
        return out

    def mul(self, a: CT, b: CT) -> CT:
        """ct*ct: record MUL_CC + RELIN + RESCALE, drop one level, note the depth.

        A ciphertext-ciphertext multiply in RNS-CKKS is a tensor product (``MUL_CC``)
        followed by relinearization (``RELIN``, a key-switch) and a rescale (``RESCALE``,
        a modulus drop), which together consume one multiplicative level. We mirror that
        exactly so the recorded op profile matches the real backends (Sec. 5).
        """
        lvl_in = min(a.level, b.level)
        out = a.copy_meta(level=max(0, lvl_in - 1))
        self.counter.record(OpType.MUL_CC, 1, modeled_seconds=self._cost(OpType.MUL_CC, self._lin_scale))
        self.counter.record(OpType.RELIN, 1, modeled_seconds=self._cost(OpType.RELIN, self._lin_scale))
        self.counter.record(OpType.RESCALE, 1, modeled_seconds=self._cost(OpType.RESCALE, self._lin_scale))
        depth = int(out.meta.get("depth", 0)) + 1
        out.meta["depth"] = depth
        self.counter.note_depth(depth)
        return out

    def mul_plain(self, a: CT, values: Sequence[float]) -> CT:
        """ct*pt: a rescale-consuming multiply, but no relinearization (no key-switch)."""
        out = a.copy_meta(level=max(0, a.level - 1))
        self.counter.record(OpType.MUL_CP, 1, modeled_seconds=self._cost(OpType.MUL_CP, self._lin_scale))
        self.counter.record(OpType.RESCALE, 1, modeled_seconds=self._cost(OpType.RESCALE, self._lin_scale))
        depth = int(out.meta.get("depth", 0)) + 1
        out.meta["depth"] = depth
        self.counter.note_depth(depth)
        return out

    def rotate(self, a: CT, k: int) -> CT:
        out = a.copy_meta()
        self.counter.record(OpType.ROTATE, 1, modeled_seconds=self._cost(OpType.ROTATE, self._lin_scale))
        return out

    def rescale(self, a: CT) -> CT:
        out = a.copy_meta(level=max(0, a.level - 1))
        self.counter.record(OpType.RESCALE, 1, modeled_seconds=self._cost(OpType.RESCALE, self._lin_scale))
        return out

    def bootstrap(self, a: CT) -> CT:
        """Level refresh: restore the ciphertext to full modulus depth.

        Bootstrapping latency scales with the NTT cost (``O(N log N)``) and a large
        constant for the long rotation chain + high-degree mod-reduction polynomial.
        """
        out = a.copy_meta(level=self._limbs)
        out.meta["depth"] = 0
        self.counter.record(OpType.BOOTSTRAP, 1,
                            modeled_seconds=self._cost(OpType.BOOTSTRAP, self._ntt_scale))
        return out


# ======================================================================================
# TFHE analytical backend
# ======================================================================================
class CostModelTFHE(TFHEBackend):
    """Analytical TFHE/binFHE backend: counts control ops + accumulates modeled latency.

    The dominant cost is the programmable bootstrap (``PBS``); comparisons, sign and the
    CMUX select all cost on the order of one PBS. Bootstrapped-op latency scales linearly
    with ``lwe_dim`` and ``pbs_level`` (Sec. 5 cost model). LWE add / scalar-mul are
    cheap, bootstrap-free ops scaling only with the LWE dimension.
    """

    def setup(self, params: TFHEParams) -> None:
        self._pbs_scale = _tfhe_scale(params)
        self._lin_scale = _tfhe_linear_scale(params)
        from ..crypto_params.security import tfhe_keymaterial_bytes
        self._key_bytes = int(tfhe_keymaterial_bytes(params))

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            name="cost_model_tfhe",
            is_real=False,
            computes_values=False,
            supports_tfhe=True,
            supports_pbs=True,
            supports_conversion=False,
            max_slots=1,
            notes=("Analytical TFHE cost model (no ciphertext computed). PBS-class "
                   "latencies are modeled from CALIBRATION scaled by lwe_dim/pbs_level."),
        )

    def _cost(self, op: OpType, scale: float) -> float:
        return CALIBRATION[op] * scale

    def _fresh_ct(self) -> CT:
        return CT(payload=None, slots=1, level=0,
                  scale_bits=0.0, kind="lwe",
                  meta={"plaintext_bits": self.params.plaintext_bits})

    # -- (de)encryption ----------------------------------------------------------------
    def encrypt_int(self, value: int) -> CT:
        ct = self._fresh_ct()
        self.counter.record(OpType.TFHE_ENCRYPT, 1,
                            modeled_seconds=self._cost(OpType.TFHE_ENCRYPT, self._lin_scale))
        return ct

    def decrypt_int(self, ct: CT) -> Any:
        """Record the decrypt op for symmetry, but return None (no value computed)."""
        self.counter.record(OpType.TFHE_DECRYPT, 1,
                            modeled_seconds=self._cost(OpType.TFHE_DECRYPT, self._lin_scale))
        return None

    # -- primitives --------------------------------------------------------------------
    def add(self, a: CT, b: CT) -> CT:
        out = self._fresh_ct()
        self.counter.record(OpType.TFHE_ADD, 1,
                            modeled_seconds=self._cost(OpType.TFHE_ADD, self._lin_scale))
        return out

    def scalar_mul(self, a: CT, c: int) -> CT:
        out = self._fresh_ct()
        self.counter.record(OpType.TFHE_SCALAR_MUL, 1,
                            modeled_seconds=self._cost(OpType.TFHE_SCALAR_MUL, self._lin_scale))
        return out

    def pbs(self, a: CT, lut: Callable[[int], int]) -> CT:
        """Programmable bootstrap: refresh + apply ``lut``; the dominant TFHE cost."""
        out = self._fresh_ct()
        self.counter.record(OpType.PBS, 1, modeled_seconds=self._cost(OpType.PBS, self._pbs_scale))
        return out

    def compare(self, a: CT, b: CT, op: str = ">=") -> CT:
        """Encrypted comparison -> encrypted boolean; ~ one PBS."""
        out = self._fresh_ct()
        self.counter.record(OpType.COMPARE, 1,
                            modeled_seconds=self._cost(OpType.COMPARE, self._pbs_scale))
        return out

    def mux(self, sel: CT, a: CT, b: CT) -> CT:
        """Controlled select (CMUX); ~ one (slightly heavier) bootstrap."""
        out = self._fresh_ct()
        self.counter.record(OpType.MUX, 1, modeled_seconds=self._cost(OpType.MUX, self._pbs_scale))
        return out


# ======================================================================================
# Conversion analytical backend
# ======================================================================================
class CostModelConversion(ConversionBackend):
    """Analytical CKKS<->TFHE scheme-switching cost model (Sec. 5 conversion boundary).

    Conversion is a *per-value* cost: extracting CKKS slots to LWE ciphertexts
    (sample-extract + key-switch) and repacking LWE ciphertexts back into CKKS slots.
    The per-value constants are scaled by the relevant dimensions so the boundary cost
    moves with the parameter sets, and multiplied by the number of values crossing.
    """

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            name="cost_model_conversion",
            is_real=False,
            computes_values=False,
            supports_conversion=True,
            max_slots=self.ckks.params.num_slots,
            notes=("Analytical CKKS<->TFHE conversion cost model: per-value "
                   "extract+keyswitch+repack, scaled by ring/LWE dimensions."),
        )

    # -- scaling: conversion touches both schemes --------------------------------------
    def _ckks_factor(self) -> float:
        # Repacking into CKKS slots performs an NTT-scale RLWE operation.
        return _ntt_factor(self.ckks.params.ring_dim)

    def _tfhe_factor(self) -> float:
        # LWE key-switch cost scales with the target LWE dimension.
        return _tfhe_linear_scale(self.tfhe.params)

    def ckks_to_tfhe(self, ct: CT, n_values: int) -> list:
        """Extract ``n_values`` CKKS slots into ``n_values`` LWE ciphertexts.

        Per value: one sample-extract (``EXTRACT``) + one LWE key-switch (``KEYSWITCH``),
        plus the bundled ``CONV_CKKS_TO_TFHE`` accounting op. All counts scale by
        ``n_values`` (Sec. 5: conversion is linear in the number of boundary values).
        """
        n = max(0, int(n_values))
        tf = self._tfhe_factor()
        extract_s = CALIBRATION[OpType.EXTRACT] * self._ckks_factor()
        ks_s = CALIBRATION[OpType.KEYSWITCH] * tf
        conv_s = CALIBRATION[OpType.CONV_CKKS_TO_TFHE] * tf
        self.counter.record(OpType.EXTRACT, n, modeled_seconds=extract_s * n)
        self.counter.record(OpType.KEYSWITCH, n, modeled_seconds=ks_s * n)
        self.counter.record(OpType.CONV_CKKS_TO_TFHE, n, modeled_seconds=conv_s * n)
        return [CT(payload=None, slots=1, level=0, kind="lwe",
                   meta={"plaintext_bits": self.tfhe.params.plaintext_bits})
                for _ in range(n)]

    def tfhe_to_ckks(self, cts: Sequence[CT], slots: int) -> CT:
        """Repack a list of LWE ciphertexts into one CKKS ciphertext of ``slots`` slots.

        Per input value: one LWE key-switch (``KEYSWITCH``) + one repack (``REPACK``),
        plus the bundled ``CONV_TFHE_TO_CKKS`` accounting op. Repack carries the CKKS
        NTT-scale factor; counts scale with the number of values being packed.
        """
        n = len(cts)
        ck = self._ckks_factor()
        tf = self._tfhe_factor()
        ks_s = CALIBRATION[OpType.KEYSWITCH] * tf
        repack_s = CALIBRATION[OpType.REPACK] * ck
        conv_s = CALIBRATION[OpType.CONV_TFHE_TO_CKKS] * ck
        self.counter.record(OpType.KEYSWITCH, n, modeled_seconds=ks_s * n)
        self.counter.record(OpType.REPACK, n, modeled_seconds=repack_s * n)
        self.counter.record(OpType.CONV_TFHE_TO_CKKS, n, modeled_seconds=conv_s * n)
        return CT(payload=None, slots=slots or self.ckks.params.num_slots, level=0,
                  scale_bits=float(self.ckks.params.scale_bits), kind="ckks")
