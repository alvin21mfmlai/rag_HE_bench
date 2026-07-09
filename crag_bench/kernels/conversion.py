"""Level-1 CKKS<->TFHE conversion-boundary kernels (Sec. 6.1 / Sec. 5).

The stage-aware co-design hands data between CKKS (arithmetic) and TFHE (control) at the
conversion boundaries derived from the placement (Sec. 4.3). These kernels isolate the
two directions of that boundary so its overhead -- the metric the paper highlights as the
price of hybridization -- can be measured and calibrated:

  * ``ckks_to_tfhe``: extract a small number of CKKS slots to individual TFHE/LWE
    ciphertexts (records ``CONV_CKKS_TO_TFHE`` plus ``EXTRACT``/``KEYSWITCH``). This is the
    s2_similarity -> s3_topk and s5_generation -> s6_token_control hand-off.
  * ``tfhe_to_ckks``: repack a list of TFHE/LWE ciphertexts back into CKKS slots
    (records ``CONV_TFHE_TO_CKKS`` plus ``REPACK``/``KEYSWITCH``). This is the
    s4_context -> s5_generation hand-off.

Each returns an :class:`~crag_bench.metrics.OpOutcome` with ``scheme="hybrid"``. Inputs
are small non-negative integers within the TFHE plaintext precision so a faithful
(lossless) conversion round-trips them exactly; correctness is verified against that
reference wherever the bundle computes values.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional

import numpy as np

from ..backends.base import CT, BackendBundle
from ..config.schema import Workload
from ..metrics import OpOutcome, time_repeat
from ..utils.seed import rng


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def _precision_max(bundle: BackendBundle) -> int:
    bits = int(getattr(bundle.tfhe.params, "plaintext_bits", 4))
    return max(1, (1 << bits) - 1)


def _n_values(bundle: BackendBundle, workload: Workload) -> int:
    """How many slots/ints to move: ``workload.k`` capped to a small microbenchmark size."""
    return max(1, min(int(workload.k), 8))


def _as_int(value) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(np.asarray(value).ravel()[0]) if hasattr(value, "__len__") else int(value)
    except (TypeError, ValueError):
        return None


def _as_array(value) -> Optional[np.ndarray]:
    if value is None:
        return None
    try:
        arr = np.asarray(value, dtype=float).ravel()
    except (TypeError, ValueError):
        return None
    return arr if arr.size else None


# --------------------------------------------------------------------------------------
# Kernels
# --------------------------------------------------------------------------------------
def bench_ckks_to_tfhe(bundle: BackendBundle, workload: Workload, *,
                       repeats: int = 5, warmup: int = 1) -> OpOutcome:
    """Extract ``n`` CKKS slots into ``n`` TFHE ciphertexts (CKKS->TFHE boundary).

    Measures the sample-extract + key-switch hand-off from arithmetic to control stages
    (Sec. 5). ``n = min(workload.k, 8)`` keeps it a microbenchmark.
    """
    conv = bundle.conversion
    caps = conv.capabilities
    n = _n_values(bundle, workload)
    vmax = _precision_max(bundle)
    g = rng(8001 + workload.k + workload.d)
    values = g.integers(0, vmax + 1, size=n).astype(float)
    expected = [int(round(v)) for v in values.tolist()]

    bundle.reset_counters()
    src = bundle.ckks.encrypt(values.tolist())
    baseline = conv.counter.snapshot()

    result_box: Dict[str, List[CT]] = {}

    def fn() -> None:
        result_box["cts"] = conv.ckks_to_tfhe(src, n)

    timing = time_repeat(fn, repeats=repeats, warmup=warmup)
    counter = conv.counter.diff(baseline).scaled(1.0 / (repeats + warmup))

    out = OpOutcome(name="ckks_to_tfhe", scheme="hybrid", timing=timing, counter=counter,
                    modeled=not caps.is_real, is_real_fhe=caps.is_real,
                    ciphertext_count=n)
    if caps.computes_values:
        cts = result_box["cts"]
        got = [_as_int(bundle.tfhe.decrypt_int(ct)) for ct in cts]
        if all(v is not None for v in got):
            # The conversion may carry a fixed-point scale to land continuous CKKS slots in
            # the integer message space losslessly (see NumpyConversion); recover the raw
            # value by dividing it back out so correctness is checked against the input.
            recovered = []
            for ct, g_ in zip(cts, got):
                fp = ct.meta.get("fixed_point_scale") if isinstance(ct.meta, dict) else None
                recovered.append(int(round(g_ / float(fp))) if fp else int(g_))
            out.error = float(max(abs(r - e) for r, e in zip(recovered, expected)))
            out.correct = bool(out.error == 0.0)
            out.extra["recovered"] = recovered
    out.extra.update({"n_values": n, "expected": expected})
    return out


def bench_tfhe_to_ckks(bundle: BackendBundle, workload: Workload, *,
                       repeats: int = 5, warmup: int = 1) -> OpOutcome:
    """Repack ``n`` TFHE ciphertexts into one CKKS ciphertext (TFHE->CKKS boundary).

    Measures the repack + key-switch hand-off from control back to arithmetic stages
    (Sec. 5, s4_context -> s5_generation). Correctness compares the first ``n`` decrypted
    CKKS slots against the integer inputs.
    """
    conv = bundle.conversion
    caps = conv.capabilities
    n = _n_values(bundle, workload)
    slots = max(n, min(int(bundle.ckks.params.num_slots), 1 << 12))
    vmax = _precision_max(bundle)
    g = rng(8002 + workload.k + workload.T_max)
    values = g.integers(0, vmax + 1, size=n).astype(int)
    expected = values.astype(float)

    bundle.reset_counters()
    cts = [bundle.tfhe.encrypt_int(int(v)) for v in values.tolist()]
    baseline = conv.counter.snapshot()

    result_box: Dict[str, CT] = {}

    def fn() -> None:
        result_box["ct"] = conv.tfhe_to_ckks(cts, slots)

    timing = time_repeat(fn, repeats=repeats, warmup=warmup)
    counter = conv.counter.diff(baseline).scaled(1.0 / (repeats + warmup))

    out = OpOutcome(name="tfhe_to_ckks", scheme="hybrid", timing=timing, counter=counter,
                    modeled=not caps.is_real, is_real_fhe=caps.is_real,
                    ciphertext_count=n)
    if caps.computes_values:
        approx = _as_array(bundle.ckks.decrypt(result_box["ct"]))
        if approx is not None:
            m = min(n, approx.size)
            out.error = float(np.max(np.abs(approx[:m] - expected[:m]))) if m else None
            if out.error is not None:
                out.correct = bool(out.error <= 1e-2 * (float(vmax) + 1.0))
    out.extra.update({"n_values": n, "slots": slots})
    return out


# --------------------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------------------
CONVERSION_KERNELS: Dict[str, Callable[..., OpOutcome]] = {
    "ckks_to_tfhe": bench_ckks_to_tfhe,
    "tfhe_to_ckks": bench_tfhe_to_ckks,
}
