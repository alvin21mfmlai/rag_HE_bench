"""Level-1 kernel tests: each kernel returns a well-formed OpOutcome with the expected ops.

Verifies the kernel measurement protocol (Sec. 6.1/6.3): per-invocation op counts (not
inflated by the timing loop), the dominant op present for each kernel, and exact-value
correctness on the numpy oracle where the operator is exact.
"""

from __future__ import annotations

import numpy as np
import pytest

from crag_bench.backends.base import OpType
from crag_bench.kernels import ALL_KERNELS, run_kernel
from crag_bench.metrics.outcome import OpOutcome


def test_all_kernels_registered():
    expected = {
        "ckks_dot", "ckks_matvec", "ckks_rotation", "ckks_rescale", "ckks_mul",
        "ckks_bootstrap", "tfhe_compare", "tfhe_pbs_lut", "tfhe_argmax", "tfhe_mux",
        "ckks_to_tfhe", "tfhe_to_ckks",
    }
    assert expected.issubset(set(ALL_KERNELS))


@pytest.mark.parametrize("name", sorted(ALL_KERNELS))
def test_kernel_returns_outcome_with_counts(name, numpy_bundle, tiny_workload):
    out = run_kernel(name, numpy_bundle, tiny_workload, repeats=2, warmup=1)
    assert isinstance(out, OpOutcome)
    assert out.name == name
    assert sum(out.counter.counts.values()) > 0
    assert out.latency_s >= 0.0


def test_ckks_dot_per_invocation_counts(cost_model_bundle):
    # d=64 dot => exactly 1 multiply + ceil(log2 64)=6 rotations, regardless of repeats.
    from crag_bench.config.schema import Workload
    wl = Workload(D=8, d=64, k=3, T_max=16, L_max=4)
    out = run_kernel("ckks_dot", cost_model_bundle, wl, repeats=5, warmup=2)
    assert out.counter.total(OpType.MUL_CC) == 1
    assert out.counter.total(OpType.ROTATE) == 6
    assert out.counter.total(OpType.INNER_SUM) == 1


def test_ckks_dot_correct_on_numpy(numpy_bundle, tiny_workload):
    out = run_kernel("ckks_dot", numpy_bundle, tiny_workload, repeats=2, warmup=1)
    assert out.correct is True


def test_tfhe_compare_has_compare_op(numpy_bundle, tiny_workload):
    out = run_kernel("tfhe_compare", numpy_bundle, tiny_workload, repeats=2, warmup=1)
    assert out.counter.total(OpType.COMPARE) == 1
    assert out.correct is True


def test_tfhe_pbs_lut_has_pbs(numpy_bundle, tiny_workload):
    out = run_kernel("tfhe_pbs_lut", numpy_bundle, tiny_workload, repeats=2, warmup=1)
    assert out.counter.total(OpType.PBS) == 1


def test_conversion_kernels_count_conversions(numpy_bundle, tiny_workload):
    c2t = run_kernel("ckks_to_tfhe", numpy_bundle, tiny_workload, repeats=2, warmup=1)
    t2c = run_kernel("tfhe_to_ckks", numpy_bundle, tiny_workload, repeats=2, warmup=1)
    assert c2t.counter.total(OpType.CONV_CKKS_TO_TFHE) >= 1
    assert t2c.counter.total(OpType.CONV_TFHE_TO_CKKS) >= 1


def test_cost_model_kernel_latency_is_modeled(cost_model_bundle, tiny_workload):
    out = run_kernel("ckks_mul", cost_model_bundle, tiny_workload, repeats=3, warmup=1)
    assert out.modeled is True
    assert out.latency_s > 0.0  # modeled FHE latency, not the counting wall-clock
