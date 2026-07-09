"""Backend-layer tests: op-counting, numpy correctness, cost-model scaling, conversion.

These pin the central invariant of the suite (Sec. 6.1): every backend records the same
op taxonomy, the numpy oracle is numerically faithful, and the cost model produces
positive, parameter-sensitive modeled latency. Real backends (TenSEAL) are exercised when
importable and skipped otherwise.
"""

from __future__ import annotations

import numpy as np
import pytest

from crag_bench.backends.base import OpType
from crag_bench.backends.cost_model import CostModelCKKS, CostModelTFHE
from crag_bench.backends.numpy_backend import NumpyCKKS, NumpyTFHE
from crag_bench.crypto_params.security import select_ckks_params, select_tfhe_params


# --------------------------------------------------------------------------------------
# numpy CKKS correctness + op counting
# --------------------------------------------------------------------------------------
def test_numpy_ckks_dot_is_accurate():
    ckks = NumpyCKKS(select_ckks_params(128, mult_depth=6))
    a = np.arange(8, dtype=float)
    b = np.arange(8, dtype=float)[::-1].copy()
    ea, eb = ckks.encrypt(a.tolist()), ckks.encrypt(b.tolist())
    out = ckks.decrypt(ckks.dot(ea, eb, span=8))
    assert abs(float(out[0]) - float(np.dot(a, b))) < 1e-2


def test_numpy_ckks_add_mul_elementwise():
    ckks = NumpyCKKS(select_ckks_params(128, mult_depth=6))
    a = np.array([1.0, 2.0, 3.0, 4.0])
    b = np.array([0.5, 0.5, 0.5, 0.5])
    ea, eb = ckks.encrypt(a.tolist()), ckks.encrypt(b.tolist())
    assert np.allclose(ckks.decrypt(ckks.add(ea, eb))[:4], a + b, atol=1e-2)
    assert np.allclose(ckks.decrypt(ckks.mul(ea, eb))[:4], a * b, atol=1e-2)


def test_numpy_ckks_mul_records_relin_and_rescale_and_depth():
    ckks = NumpyCKKS(select_ckks_params(128, mult_depth=6))
    ea = ckks.encrypt([1.0, 2.0])
    eb = ckks.encrypt([3.0, 4.0])
    base = ckks.counter.snapshot()
    ckks.mul(ea, eb)
    diff = ckks.counter.diff(base)
    assert diff.total(OpType.MUL_CC) == 1
    assert diff.total(OpType.RELIN) == 1
    assert diff.total(OpType.RESCALE) == 1
    assert diff.mult_depth >= 1


def test_numpy_ckks_rotate_brings_slot_k_to_front():
    # CKKS rotation acts over ALL slots (the short vector is zero-padded to num_slots), so
    # rotate-left by 3 brings slots 3..7 to the front and the wrap-in slots are padding (0),
    # NOT a wrap of the first eight values.
    ckks = NumpyCKKS(select_ckks_params(128, mult_depth=6))
    v = np.arange(8, dtype=float)
    ev = ckks.encrypt(v.tolist())
    rotated = ckks.decrypt(ckks.rotate(ev, 3))[:8]
    assert np.allclose(rotated[:5], [3.0, 4.0, 5.0, 6.0, 7.0], atol=1e-2)
    assert np.allclose(rotated[5:8], [0.0, 0.0, 0.0], atol=1e-2)


# --------------------------------------------------------------------------------------
# numpy TFHE exact control
# --------------------------------------------------------------------------------------
def test_numpy_tfhe_compare_mux_pbs_exact():
    tfhe = NumpyTFHE(select_tfhe_params(128, plaintext_bits=4))
    a, b = tfhe.encrypt_int(5), tfhe.encrypt_int(3)
    assert tfhe.decrypt_int(tfhe.compare(a, b, ">=")) == 1
    assert tfhe.decrypt_int(tfhe.compare(b, a, ">=")) == 0
    sel = tfhe.encrypt_int(1)
    assert tfhe.decrypt_int(tfhe.mux(sel, a, b)) == 5
    assert tfhe.decrypt_int(tfhe.pbs(a, lambda x: (x * x) % 16)) == (5 * 5) % 16


def test_numpy_tfhe_compare_records_compare_not_pbs():
    # compare must record COMPARE only (the headline PBS metric aggregates bootstrap-class
    # ops downstream; double-recording PBS here would double-count).
    tfhe = NumpyTFHE(select_tfhe_params(128))
    a, b = tfhe.encrypt_int(2), tfhe.encrypt_int(1)
    base = tfhe.counter.snapshot()
    tfhe.compare(a, b, ">=")
    diff = tfhe.counter.diff(base)
    assert diff.total(OpType.COMPARE) == 1
    assert diff.total(OpType.PBS) == 0


# --------------------------------------------------------------------------------------
# cost model: positive, parameter-sensitive modeled latency
# --------------------------------------------------------------------------------------
def test_cost_model_ckks_latency_positive_and_scales_with_ring():
    small = CostModelCKKS(select_ckks_params(128, mult_depth=4))
    large = CostModelCKKS(select_ckks_params(128, mult_depth=20))  # bigger ring + more limbs

    def mul_cost(b):
        b.counter.reset()
        b.mul(b.encrypt([1.0]), b.encrypt([1.0]))
        return b.counter.total_modeled_seconds()

    cs, cl = mul_cost(small), mul_cost(large)
    assert cs > 0 and cl > 0
    assert cl > cs  # larger ring / more limbs => strictly more modeled time


def test_cost_model_ckks_returns_no_values():
    ckks = CostModelCKKS(select_ckks_params(128, mult_depth=6))
    assert ckks.decrypt(ckks.encrypt([1.0, 2.0])) is None
    assert ckks.capabilities.is_real is False
    assert ckks.capabilities.computes_values is False


def test_cost_model_tfhe_pbs_scales_with_lwe_dim():
    a = CostModelTFHE(select_tfhe_params(128))
    b = CostModelTFHE(select_tfhe_params(256))  # larger LWE dim => costlier PBS

    def pbs_cost(t):
        t.counter.reset()
        t.pbs(t.encrypt_int(1), lambda x: x)
        return t.counter.total_modeled_seconds()

    assert pbs_cost(b) > pbs_cost(a) > 0


# --------------------------------------------------------------------------------------
# conversion round-trips through the numpy oracle
# --------------------------------------------------------------------------------------
def test_numpy_conversion_roundtrip(numpy_bundle):
    conv = numpy_bundle.conversion
    src = numpy_bundle.ckks.encrypt([1.0, 2.0, 3.0, 4.0])
    lwes = conv.ckks_to_tfhe(src, 4)
    assert len(lwes) == 4
    back = numpy_bundle.ckks.decrypt(conv.tfhe_to_ckks(lwes, slots=4))
    assert np.allclose(back[:4], [1.0, 2.0, 3.0, 4.0], atol=1e-1)
    # conversion ops are recorded
    c = conv.counter
    assert c.total(OpType.CONV_CKKS_TO_TFHE) >= 1
    assert c.total(OpType.CONV_TFHE_TO_CKKS) >= 1


# --------------------------------------------------------------------------------------
# real CKKS via TenSEAL (skipped if unavailable)
# --------------------------------------------------------------------------------------
@pytest.mark.fhe
def test_tenseal_real_ckks_dot(availability):
    if not availability.get("tenseal"):
        pytest.skip("tenseal not available")
    from crag_bench.backends.tenseal_ckks import TenSEALCKKS
    ckks = TenSEALCKKS(select_ckks_params(128, mult_depth=4))
    assert ckks.capabilities.is_real is True
    a = np.random.default_rng(0).standard_normal(8)
    b = np.random.default_rng(1).standard_normal(8)
    out = ckks.decrypt(ckks.dot(ckks.encrypt(a.tolist()), ckks.encrypt(b.tolist()), span=8))
    assert abs(float(np.asarray(out).ravel()[0]) - float(np.dot(a, b))) < 1e-2
