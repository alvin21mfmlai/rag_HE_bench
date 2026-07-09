"""Level-1 TFHE / binFHE control kernels (Sec. 6.1, "kernel" rung of the ladder).

Each ``bench_*`` function measures one *isolated* TFHE control operator and returns a
uniform :class:`~crag_bench.metrics.OpOutcome`. These kernels populate the control axis
of the operator map (Table 1): encrypted comparison (top-k / routing bits, s3_topk), a
programmable bootstrap applying a lookup table (the universal TFHE primitive and dominant
cost), pairwise argmax (token control, s6_token_control), and a CMUX select (oblivious
context assembly, s4_context).

The measurement protocol mirrors the CKKS kernels (Sec. 6.3): reset counters, snapshot
the TFHE sub-backend counter, build deterministic integer inputs via
:func:`crag_bench.utils.seed.rng` within the configured plaintext precision, measure with
:func:`crag_bench.metrics.time_repeat`, diff the counter, set ``modeled`` /
``is_real_fhe`` from capabilities, and verify exact integer correctness against a numpy /
Python reference wherever the backend computes values (TFHE is exact, unlike CKKS).
"""

from __future__ import annotations

from typing import Callable, Dict, Optional

import numpy as np

from ..backends.base import CT, BackendBundle
from ..config.schema import Workload
from ..metrics import OpOutcome, time_repeat
from ..utils.seed import rng


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def _precision_max(bundle: BackendBundle) -> int:
    """Largest representable message value for the configured TFHE precision."""
    bits = int(getattr(bundle.tfhe.params, "plaintext_bits", 4))
    return max(1, (1 << bits) - 1)


def _as_int(value) -> Optional[int]:
    """Coerce a decrypted TFHE payload to a python int, or ``None`` if not computable."""
    if value is None:
        return None
    try:
        return int(np.asarray(value).ravel()[0]) if hasattr(value, "__len__") else int(value)
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------------------
# Kernels
# --------------------------------------------------------------------------------------
def bench_tfhe_compare(bundle: BackendBundle, workload: Workload, *,
                       repeats: int = 5, warmup: int = 1) -> OpOutcome:
    """Encrypted ``a >= b`` comparison (records ``COMPARE``; one or more PBS).

    The routing/threshold bit that drives top-k membership and stopping (Sec. 5, s3_topk).
    """
    tfhe = bundle.tfhe
    caps = tfhe.capabilities
    vmax = _precision_max(bundle)
    g = rng(7001 + workload.k)
    a_val = int(g.integers(0, vmax + 1))
    b_val = int(g.integers(0, vmax + 1))
    expected = 1 if a_val >= b_val else 0

    bundle.reset_counters()
    a_ct = tfhe.encrypt_int(a_val)
    b_ct = tfhe.encrypt_int(b_val)
    baseline = tfhe.counter.snapshot()

    result_box: Dict[str, CT] = {}

    def fn() -> None:
        result_box["ct"] = tfhe.compare(a_ct, b_ct, ">=")

    timing = time_repeat(fn, repeats=repeats, warmup=warmup)
    counter = tfhe.counter.diff(baseline).scaled(1.0 / (repeats + warmup))

    out = OpOutcome(name="tfhe_compare", scheme="tfhe", timing=timing, counter=counter,
                    modeled=not caps.is_real, is_real_fhe=caps.is_real,
                    ciphertext_count=2)
    if caps.computes_values:
        got = _as_int(tfhe.decrypt_int(result_box["ct"]))
        if got is not None:
            out.correct = bool(got == expected)
            out.error = float(abs(got - expected))
    out.extra.update({"a": a_val, "b": b_val, "expected": expected})
    return out


def bench_tfhe_pbs_lut(bundle: BackendBundle, workload: Workload, *,
                       repeats: int = 5, warmup: int = 1) -> OpOutcome:
    """Programmable bootstrap applying a lookup table (records ``PBS``).

    The universal TFHE primitive: refresh + arbitrary function evaluation. Here the LUT is
    a squaring map reduced modulo the precision, exercised exactly (Sec. 2.3).
    """
    tfhe = bundle.tfhe
    caps = tfhe.capabilities
    vmax = _precision_max(bundle)
    modulus = vmax + 1
    g = rng(7002 + workload.k)
    x_val = int(g.integers(0, modulus))

    def lut(v: int) -> int:
        return (int(v) * int(v)) % modulus

    expected = lut(x_val)

    bundle.reset_counters()
    x_ct = tfhe.encrypt_int(x_val)
    baseline = tfhe.counter.snapshot()

    result_box: Dict[str, CT] = {}

    def fn() -> None:
        result_box["ct"] = tfhe.pbs(x_ct, lut)

    timing = time_repeat(fn, repeats=repeats, warmup=warmup)
    counter = tfhe.counter.diff(baseline).scaled(1.0 / (repeats + warmup))

    out = OpOutcome(name="tfhe_pbs_lut", scheme="tfhe", timing=timing, counter=counter,
                    modeled=not caps.is_real, is_real_fhe=caps.is_real,
                    ciphertext_count=1)
    if caps.computes_values:
        got = _as_int(tfhe.decrypt_int(result_box["ct"]))
        if got is not None:
            out.correct = bool(got == expected)
            out.error = float(abs(got - expected))
    out.extra.update({"x": x_val, "expected": expected})
    return out


def bench_tfhe_argmax(bundle: BackendBundle, workload: Workload, *,
                      repeats: int = 5, warmup: int = 1) -> OpOutcome:
    """Pairwise encrypted argmax (records ``COMPARE`` + ``MUX`` via ``argmax_pair``).

    The select-the-larger primitive composed into the token-control argmax tree (Sec. 5,
    s6_token_control). Returns both the encrypted max value and the selection index bit.
    """
    tfhe = bundle.tfhe
    caps = tfhe.capabilities
    vmax = _precision_max(bundle)
    g = rng(7003 + workload.vocab_subset)
    a_val = int(g.integers(0, vmax + 1))
    b_val = int(g.integers(0, vmax + 1))
    expected_max = max(a_val, b_val)
    expected_bit = 1 if b_val > a_val else 0

    bundle.reset_counters()
    a_ct = tfhe.encrypt_int(a_val)
    b_ct = tfhe.encrypt_int(b_val)
    baseline = tfhe.counter.snapshot()

    result_box: Dict[str, tuple] = {}

    def fn() -> None:
        result_box["pair"] = tfhe.argmax_pair(a_ct, b_ct)

    timing = time_repeat(fn, repeats=repeats, warmup=warmup)
    counter = tfhe.counter.diff(baseline).scaled(1.0 / (repeats + warmup))

    out = OpOutcome(name="tfhe_argmax", scheme="tfhe", timing=timing, counter=counter,
                    modeled=not caps.is_real, is_real_fhe=caps.is_real,
                    ciphertext_count=2)
    if caps.computes_values:
        mx_ct, bit_ct = result_box["pair"]
        got_max = _as_int(tfhe.decrypt_int(mx_ct))
        got_bit = _as_int(tfhe.decrypt_int(bit_ct))
        if got_max is not None and got_bit is not None:
            out.correct = bool(got_max == expected_max and got_bit == expected_bit)
            out.error = float(abs(got_max - expected_max) + abs(got_bit - expected_bit))
    out.extra.update({"a": a_val, "b": b_val,
                      "expected_max": expected_max, "expected_bit": expected_bit})
    return out


def bench_tfhe_mux(bundle: BackendBundle, workload: Workload, *,
                   repeats: int = 5, warmup: int = 1) -> OpOutcome:
    """Controlled select / CMUX: ``sel ? a : b`` (records ``MUX``).

    The oblivious-selection primitive behind data-independent context assembly (Sec. 5,
    s4_context). The selector bit is fixed deterministically; correctness is exact.
    """
    tfhe = bundle.tfhe
    caps = tfhe.capabilities
    vmax = _precision_max(bundle)
    g = rng(7004 + workload.T_max)
    a_val = int(g.integers(0, vmax + 1))
    b_val = int(g.integers(0, vmax + 1))
    sel_val = int(g.integers(0, 2))
    expected = a_val if sel_val == 1 else b_val

    bundle.reset_counters()
    sel_ct = tfhe.encrypt_int(sel_val)
    a_ct = tfhe.encrypt_int(a_val)
    b_ct = tfhe.encrypt_int(b_val)
    baseline = tfhe.counter.snapshot()

    result_box: Dict[str, CT] = {}

    def fn() -> None:
        result_box["ct"] = tfhe.mux(sel_ct, a_ct, b_ct)

    timing = time_repeat(fn, repeats=repeats, warmup=warmup)
    counter = tfhe.counter.diff(baseline).scaled(1.0 / (repeats + warmup))

    out = OpOutcome(name="tfhe_mux", scheme="tfhe", timing=timing, counter=counter,
                    modeled=not caps.is_real, is_real_fhe=caps.is_real,
                    ciphertext_count=3)
    if caps.computes_values:
        got = _as_int(tfhe.decrypt_int(result_box["ct"]))
        if got is not None:
            out.correct = bool(got == expected)
            out.error = float(abs(got - expected))
    out.extra.update({"sel": sel_val, "a": a_val, "b": b_val, "expected": expected})
    return out


# --------------------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------------------
TFHE_KERNELS: Dict[str, Callable[..., OpOutcome]] = {
    "tfhe_compare": bench_tfhe_compare,
    "tfhe_pbs_lut": bench_tfhe_pbs_lut,
    "tfhe_argmax": bench_tfhe_argmax,
    "tfhe_mux": bench_tfhe_mux,
}
