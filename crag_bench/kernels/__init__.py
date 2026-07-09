"""Level-1 kernel benchmarks: isolated encrypted operators (Sec. 6.1).

This package collects the microbenchmarks for the three operator families of the
co-design and exposes them through a single registry so the runner can iterate over
every kernel uniformly:

  * CKKS arithmetic  -- :mod:`crag_bench.kernels.ckks_kernels`
    (dot, matvec, rotation, rescale, mul, bootstrap).
  * TFHE control     -- :mod:`crag_bench.kernels.tfhe_kernels`
    (compare, pbs_lut, argmax, mux).
  * Conversion       -- :mod:`crag_bench.kernels.conversion`
    (ckks_to_tfhe, tfhe_to_ckks).

Every kernel has the signature ``bench_<name>(bundle, workload, *, repeats=5, warmup=1)``
and returns a uniform :class:`~crag_bench.metrics.OpOutcome`. ``ALL_KERNELS`` merges the
three sub-registries and :func:`run_kernel` dispatches by name.
"""

from __future__ import annotations

from typing import Callable, Dict

from ..metrics import OpOutcome
from .ckks_kernels import (CKKS_KERNELS, bench_ckks_bootstrap, bench_ckks_dot,
                           bench_ckks_matvec, bench_ckks_mul, bench_ckks_rescale,
                           bench_ckks_rotation)
from .conversion import (CONVERSION_KERNELS, bench_ckks_to_tfhe, bench_tfhe_to_ckks)
from .tfhe_kernels import (TFHE_KERNELS, bench_tfhe_argmax, bench_tfhe_compare,
                           bench_tfhe_mux, bench_tfhe_pbs_lut)


# Merged registry of every Level-1 kernel, keyed by canonical name.
ALL_KERNELS: Dict[str, Callable[..., OpOutcome]] = {
    **CKKS_KERNELS,
    **TFHE_KERNELS,
    **CONVERSION_KERNELS,
}


def run_kernel(name: str, bundle, workload, **kw) -> OpOutcome:
    """Dispatch a kernel by name against ``bundle``/``workload``.

    ``**kw`` are forwarded to the kernel (``repeats``, ``warmup``). Raises ``KeyError``
    with the list of known kernels if ``name`` is unrecognised.
    """
    try:
        fn = ALL_KERNELS[name]
    except KeyError:
        raise KeyError(
            f"unknown kernel {name!r}; known kernels: {sorted(ALL_KERNELS)}"
        ) from None
    return fn(bundle, workload, **kw)


__all__ = [
    "ALL_KERNELS", "run_kernel",
    "CKKS_KERNELS", "TFHE_KERNELS", "CONVERSION_KERNELS",
    "bench_ckks_dot", "bench_ckks_matvec", "bench_ckks_rotation",
    "bench_ckks_rescale", "bench_ckks_mul", "bench_ckks_bootstrap",
    "bench_tfhe_compare", "bench_tfhe_pbs_lut", "bench_tfhe_argmax", "bench_tfhe_mux",
    "bench_ckks_to_tfhe", "bench_tfhe_to_ckks",
]
