"""Security-parameter selection for CKKS and TFHE.

Maps a target security level lambda (a member of the permitted leakage L_base) onto
concrete scheme parameters, following the Homomorphic Encryption Standard tables and
the parameterizations used by OpenFHE / TenSEAL / TFHE-rs. These are the parameters the
benchmark *reports* and that the cost model is *calibrated against*, so they are kept in
one place and referenced by every backend.

References:
  * Albrecht et al., "Homomorphic Encryption Standard" (2018).
  * OpenFHE CKKS / binFHE default parameter sets.
  * Chillotti et al., TFHE (J. Cryptology 2020), and TFHE-rs default parameter sets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from ..backends.base import CKKSParams, TFHEParams


# --------------------------------------------------------------------------------------
# CKKS parameter presets keyed by (lambda, mult_depth tier)
# --------------------------------------------------------------------------------------
# Ring dimension N is chosen as the smallest power of two providing >= lambda-bit
# security for the total modulus implied by the multiplicative depth. The total coeff
# modulus budget Q (in bits) must satisfy the HE-standard table for the given N.
#
# Conservative HE-standard max log2(Q) for 128-bit classical security (uniform-ternary):
#     N=2^12 -> 109,  N=2^13 -> 218,  N=2^14 -> 438,  N=2^15 -> 881,  N=2^16 -> 1772.
_HE_STD_MAXQ_128: Dict[int, int] = {12: 109, 13: 218, 14: 438, 15: 881, 16: 1772, 17: 3553}
_HE_STD_MAXQ_192: Dict[int, int] = {12: 75, 13: 152, 14: 305, 15: 611, 16: 1228, 17: 2455}
_HE_STD_MAXQ_256: Dict[int, int] = {12: 58, 13: 118, 14: 237, 15: 476, 16: 953, 17: 1908}


def _maxq_table(lam: int) -> Dict[int, int]:
    if lam <= 128:
        return _HE_STD_MAXQ_128
    if lam <= 192:
        return _HE_STD_MAXQ_192
    return _HE_STD_MAXQ_256


def select_ckks_params(
    lam: int = 128,
    mult_depth: int = 10,
    scale_bits: int = 40,
    first_mod_bits: int = 60,
    enable_bootstrap: bool = False,
) -> CKKSParams:
    """Pick the smallest secure CKKS ring dimension for the requested depth.

    Total modulus budget Q ~= first_mod_bits + mult_depth*scale_bits + first_mod_bits
    (special primes for key-switching add ~one extra limb tier; bootstrapping needs a
    larger budget which we approximate by reserving extra depth).
    """
    eff_depth = mult_depth + (15 if enable_bootstrap else 0)
    q_bits = first_mod_bits + eff_depth * scale_bits + first_mod_bits
    table = _maxq_table(lam)
    chosen_logN = None
    for logN in sorted(table):
        if table[logN] >= q_bits:
            chosen_logN = logN
            break
    if chosen_logN is None:
        chosen_logN = max(table)  # clamp to largest tabulated ring
    N = 1 << chosen_logN
    return CKKSParams(
        ring_dim=N,
        num_slots=N // 2,
        scale_bits=scale_bits,
        first_mod_bits=first_mod_bits,
        mult_depth=mult_depth,
        security_level=lam,
        enable_bootstrap=enable_bootstrap,
    )


# --------------------------------------------------------------------------------------
# TFHE / binFHE parameter presets keyed by lambda and message precision
# --------------------------------------------------------------------------------------
# Representative LWE dimensions for the bootstrapping key, matching TFHE-rs / OpenFHE
# binFHE default sets (STD128, STD192_4, STD256_4 families).
_TFHE_LWE_DIM = {128: 630, 192: 870, 256: 1024}


def select_tfhe_params(
    lam: int = 128,
    plaintext_bits: int = 4,
    method: str = "GINX",
) -> TFHEParams:
    """Pick representative TFHE/binFHE parameters for a given security level."""
    lwe = _TFHE_LWE_DIM.get(lam, 630)
    # Decomposition (base_log, level) grows with precision; defaults match binFHE.
    base_log = 7 if plaintext_bits <= 4 else 6
    level = 3 if plaintext_bits <= 4 else 4
    return TFHEParams(
        lwe_dim=lwe,
        plaintext_bits=plaintext_bits,
        security_level=lam,
        pbs_base_log=base_log,
        pbs_level=level,
        method=method,
    )


# --------------------------------------------------------------------------------------
# Key-material size estimates (bytes), reported as eval-key-size metric
# --------------------------------------------------------------------------------------
def ckks_keymaterial_bytes(p: CKKSParams, n_rotation_keys: int = 32) -> int:
    """Approximate evaluation-key material size for CKKS.

    Each key-switching key is roughly 2 * N * (num_limbs) * 8 bytes per digit; rotation
    and relinearization keys dominate. Bootstrapping keys add a large constant.
    """
    limbs = max(1, (p.first_mod_bits * 2 + p.mult_depth * p.scale_bits) // 60 + 1)
    per_key = 2 * p.ring_dim * limbs * 8           # bytes per key-switch key (rough)
    relin = per_key
    rotations = n_rotation_keys * per_key
    boot = 0
    if p.enable_bootstrap:
        boot = 20 * per_key                        # bootstrapping precomputation keys
    return int(relin + rotations + boot)


def tfhe_keymaterial_bytes(p: TFHEParams) -> int:
    """Approximate bootstrapping + key-switching key size for TFHE/binFHE."""
    N = 1024                                       # RLWE ring dim for the accumulator
    bsk = p.lwe_dim * p.pbs_level * 2 * N * 8      # bootstrapping key
    ksk = N * p.pbs_level * p.lwe_dim * 8          # key-switching key
    return int(bsk + ksk)


@dataclass
class SecurityProfile:
    """A resolved (CKKS, TFHE) parameter pair for a given lambda + depth tier."""
    lam: int
    ckks: CKKSParams
    tfhe: TFHEParams

    def to_dict(self) -> dict:
        return {
            "lambda": self.lam,
            "ckks": {
                "ring_dim": self.ckks.ring_dim, "num_slots": self.ckks.num_slots,
                "scale_bits": self.ckks.scale_bits, "mult_depth": self.ckks.mult_depth,
                "enable_bootstrap": self.ckks.enable_bootstrap,
                "key_bytes": ckks_keymaterial_bytes(self.ckks),
            },
            "tfhe": {
                "lwe_dim": self.tfhe.lwe_dim, "plaintext_bits": self.tfhe.plaintext_bits,
                "method": self.tfhe.method, "key_bytes": tfhe_keymaterial_bytes(self.tfhe),
            },
        }


def resolve_security(lam: int = 128, mult_depth: int = 10,
                     enable_bootstrap: bool = False) -> SecurityProfile:
    return SecurityProfile(
        lam=lam,
        ckks=select_ckks_params(lam, mult_depth, enable_bootstrap=enable_bootstrap),
        tfhe=select_tfhe_params(lam),
    )
