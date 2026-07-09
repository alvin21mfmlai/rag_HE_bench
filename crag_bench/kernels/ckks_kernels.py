"""Level-1 CKKS arithmetic kernels (Sec. 6.1, "kernel" rung of the ladder).

Each ``bench_*`` function measures one *isolated* CKKS operator on a backend bundle and
returns a uniform :class:`~crag_bench.metrics.OpOutcome`. These kernels populate the
arithmetic axis of the operator map (Table 1) and the per-op cost calibration used by the
Level-4 analytical composition: encrypted dot product and matrix-vector product (the core
of similarity scoring and generation matvecs), slot rotation, modulus rescaling, a single
ciphertext-ciphertext multiplication, and CKKS bootstrapping.

The measurement protocol is identical for every kernel (Sec. 6.3):

    1. ``bundle.reset_counters()`` so op counts reflect only this kernel.
    2. Snapshot the CKKS sub-backend counter as a baseline.
    3. Build deterministic inputs from the workload via :func:`crag_bench.utils.seed.rng`.
    4. Measure the operator closure with :func:`crag_bench.metrics.time_repeat`.
    5. Record ``outcome.counter = bundle.ckks.counter.diff(baseline)``.
    6. ``modeled = not capabilities.is_real``; ``is_real_fhe = capabilities.is_real``.
    7. Where the backend computes real values (emulation or real FHE) verify the result
       against a plaintext numpy reference and set ``outcome.correct`` / ``outcome.error``.

All randomness flows through ``rng(seed)`` so a kernel is deterministic given its seed.
"""

from __future__ import annotations

from typing import Callable, Dict, Optional

import numpy as np

from ..backends.base import CT, BackendBundle, OpType, estimate_bytes
from ..config.schema import Workload
from ..metrics import OpOutcome, time_repeat
from ..utils.seed import rng


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def _as_array(values) -> Optional[np.ndarray]:
    """Coerce a decrypted payload to a float ndarray, or ``None`` if not computable."""
    if values is None:
        return None
    try:
        arr = np.asarray(values, dtype=float).ravel()
    except (TypeError, ValueError):
        return None
    if arr.size == 0:
        return None
    return arr


def _rel_error(approx: Optional[np.ndarray], exact: np.ndarray) -> Optional[float]:
    """Max-abs error of ``approx`` vs ``exact`` over the compared span (None if N/A)."""
    if approx is None:
        return None
    n = min(approx.size, exact.size)
    if n == 0:
        return None
    return float(np.max(np.abs(approx[:n] - exact[:n])))


def _correct(error: Optional[float], tol: float) -> Optional[bool]:
    return None if error is None else bool(error <= tol)


def _ct_payload_bytes(cts) -> int:
    total = 0
    for ct in cts:
        if isinstance(ct, CT) and ct.payload is not None:
            total += estimate_bytes(ct.payload)
    return total


# --------------------------------------------------------------------------------------
# Kernels
# --------------------------------------------------------------------------------------
def bench_ckks_dot(bundle: BackendBundle, workload: Workload, *,
                   repeats: int = 5, warmup: int = 1) -> OpOutcome:
    """Encrypted dot product of two packed vectors of dimension ``workload.d``.

    Exercises elementwise multiply + rotate-and-add reduction (``MUL_CC``/``INNER_SUM``),
    the dominant pattern in CKKS similarity scoring (Sec. 5, s2_similarity).
    """
    ckks = bundle.ckks
    caps = ckks.capabilities
    g = rng(1001 + workload.d)
    d = max(1, int(workload.d))
    a_vec = g.standard_normal(d).astype(float)
    b_vec = g.standard_normal(d).astype(float)
    exact = np.array([float(np.dot(a_vec, b_vec))], dtype=float)

    bundle.reset_counters()
    a_ct = ckks.encrypt(a_vec.tolist())
    b_ct = ckks.encrypt(b_vec.tolist())
    baseline = ckks.counter.snapshot()

    result_box: Dict[str, CT] = {}

    def fn() -> None:
        result_box["ct"] = ckks.dot(a_ct, b_ct, span=d)

    timing = time_repeat(fn, repeats=repeats, warmup=warmup)
    counter = ckks.counter.diff(baseline).scaled(1.0 / (repeats + warmup))

    out = OpOutcome(name="ckks_dot", scheme="ckks", timing=timing, counter=counter,
                    modeled=not caps.is_real, is_real_fhe=caps.is_real,
                    ciphertext_count=2)
    if caps.computes_values:
        approx = _as_array(ckks.decrypt(result_box["ct"]))
        out.error = _rel_error(approx, exact)
        out.correct = _correct(out.error, tol=1e-2 * (abs(exact[0]) + 1.0))
    out.extra["d"] = d
    out.comm_bytes = _ct_payload_bytes([a_ct, b_ct])
    return out


def bench_ckks_matvec(bundle: BackendBundle, workload: Workload, *,
                      repeats: int = 5, warmup: int = 1) -> OpOutcome:
    """Encrypted matrix-vector product: ``m`` encrypted rows of dim ``workload.d``.

    The naive one-dot-per-row baseline (Sec. 5, s5_generation arithmetic). ``m`` is kept
    small (min of ``workload.k`` and a cap) so the kernel stays a microbenchmark.
    """
    ckks = bundle.ckks
    caps = ckks.capabilities
    d = max(1, int(workload.d))
    m = max(1, min(int(workload.k), 8))
    g = rng(2002 + workload.d + 31 * m)
    mat = g.standard_normal((m, d)).astype(float)
    x_vec = g.standard_normal(d).astype(float)
    exact = mat @ x_vec  # one scalar per row, lands in slot 0 of each output ct

    bundle.reset_counters()
    rows = [ckks.encrypt(mat[i].tolist()) for i in range(m)]
    x_ct = ckks.encrypt(x_vec.tolist())
    baseline = ckks.counter.snapshot()

    result_box: Dict[str, list] = {}

    def fn() -> None:
        result_box["cts"] = ckks.matvec(rows, x_ct, span=d)

    timing = time_repeat(fn, repeats=repeats, warmup=warmup)
    counter = ckks.counter.diff(baseline).scaled(1.0 / (repeats + warmup))

    out = OpOutcome(name="ckks_matvec", scheme="ckks", timing=timing, counter=counter,
                    modeled=not caps.is_real, is_real_fhe=caps.is_real,
                    ciphertext_count=m + 1)
    if caps.computes_values:
        approx = np.array([_as_array(ckks.decrypt(ct))[0] for ct in result_box["cts"]],
                          dtype=float)
        out.error = _rel_error(approx, exact)
        scale = float(np.max(np.abs(exact))) + 1.0
        out.correct = _correct(out.error, tol=1e-2 * scale)
    out.extra.update({"d": d, "rows": m})
    out.comm_bytes = _ct_payload_bytes(rows + [x_ct])
    return out


def bench_ckks_rotation(bundle: BackendBundle, workload: Workload, *,
                        repeats: int = 5, warmup: int = 1) -> OpOutcome:
    """Single slot rotation by ``k`` positions (records ``ROTATE``; needs a rotation key).

    Rotations dominate packed reductions and diagonal matvecs; isolating one calibrates
    the rotation cost used everywhere arithmetic packing is reduced (Sec. 5).
    """
    ckks = bundle.ckks
    caps = ckks.capabilities
    d = max(2, int(workload.d))
    g = rng(3003 + workload.d)
    vec = g.standard_normal(d).astype(float)
    k = max(1, int(workload.k) % d)
    exact = np.roll(vec, -k)  # CKKS rotate-left by k matches numpy roll(-k)

    bundle.reset_counters()
    ct = ckks.encrypt(vec.tolist())
    baseline = ckks.counter.snapshot()

    result_box: Dict[str, CT] = {}

    def fn() -> None:
        result_box["ct"] = ckks.rotate(ct, k)

    timing = time_repeat(fn, repeats=repeats, warmup=warmup)
    counter = ckks.counter.diff(baseline).scaled(1.0 / (repeats + warmup))

    out = OpOutcome(name="ckks_rotation", scheme="ckks", timing=timing, counter=counter,
                    modeled=not caps.is_real, is_real_fhe=caps.is_real,
                    ciphertext_count=1)
    if caps.computes_values:
        approx = _as_array(ckks.decrypt(result_box["ct"]))
        out.error = _rel_error(approx, exact)
        out.correct = _correct(out.error, tol=1e-2 * (float(np.max(np.abs(vec))) + 1.0))
    out.extra.update({"d": d, "k": k})
    out.comm_bytes = _ct_payload_bytes([ct])
    return out


def bench_ckks_rescale(bundle: BackendBundle, workload: Workload, *,
                       repeats: int = 5, warmup: int = 1) -> OpOutcome:
    """Single modulus rescaling (records ``RESCALE``; consumes one CKKS level).

    Rescaling follows every ciphertext-ciphertext multiply; isolating it calibrates the
    level-management cost. Measured on a fresh ciphertext per repeat so the rescale does
    not exhaust the modulus chain over the trial loop.
    """
    ckks = bundle.ckks
    caps = ckks.capabilities
    d = max(1, int(workload.d))
    g = rng(4004 + workload.d)
    vec = g.standard_normal(d).astype(float)

    bundle.reset_counters()
    baseline = ckks.counter.snapshot()

    result_box: Dict[str, CT] = {}

    def fn() -> None:
        ct = ckks.encrypt(vec.tolist())
        result_box["ct"] = ckks.rescale(ct)

    timing = time_repeat(fn, repeats=repeats, warmup=warmup)
    counter = ckks.counter.diff(baseline).scaled(1.0 / (repeats + warmup))

    out = OpOutcome(name="ckks_rescale", scheme="ckks", timing=timing, counter=counter,
                    modeled=not caps.is_real, is_real_fhe=caps.is_real,
                    ciphertext_count=1)
    if caps.computes_values:
        approx = _as_array(ckks.decrypt(result_box["ct"]))
        out.error = _rel_error(approx, vec)
        out.correct = _correct(out.error, tol=1e-2 * (float(np.max(np.abs(vec))) + 1.0))
    out.extra["d"] = d
    return out


def bench_ckks_mul(bundle: BackendBundle, workload: Workload, *,
                   repeats: int = 5, warmup: int = 1) -> OpOutcome:
    """Single ciphertext-ciphertext multiply (records ``MUL_CC`` + ``RELIN`` + ``RESCALE``).

    The level-consuming primitive whose depth budget gates bootstrapping (Sec. 2.3).
    A fresh pair of operands is encrypted per repeat so the modulus chain is not depleted.
    """
    ckks = bundle.ckks
    caps = ckks.capabilities
    d = max(1, int(workload.d))
    g = rng(5005 + workload.d)
    a_vec = g.standard_normal(d).astype(float)
    b_vec = g.standard_normal(d).astype(float)
    exact = a_vec * b_vec

    bundle.reset_counters()
    baseline = ckks.counter.snapshot()

    result_box: Dict[str, CT] = {}

    def fn() -> None:
        a_ct = ckks.encrypt(a_vec.tolist())
        b_ct = ckks.encrypt(b_vec.tolist())
        result_box["ct"] = ckks.mul(a_ct, b_ct)

    timing = time_repeat(fn, repeats=repeats, warmup=warmup)
    counter = ckks.counter.diff(baseline).scaled(1.0 / (repeats + warmup))

    out = OpOutcome(name="ckks_mul", scheme="ckks", timing=timing, counter=counter,
                    modeled=not caps.is_real, is_real_fhe=caps.is_real,
                    ciphertext_count=2)
    if caps.computes_values:
        approx = _as_array(ckks.decrypt(result_box["ct"]))
        out.error = _rel_error(approx, exact)
        out.correct = _correct(out.error, tol=1e-2 * (float(np.max(np.abs(exact))) + 1.0))
    out.extra["d"] = d
    return out


def bench_ckks_bootstrap(bundle: BackendBundle, workload: Workload, *,
                         repeats: int = 5, warmup: int = 1) -> OpOutcome:
    """Single CKKS bootstrapping / level refresh (records ``BOOTSTRAP``).

    Bootstrapping is the most expensive CKKS primitive (tens of seconds amortized) and
    is what stage-aware placement tries to avoid by routing control to TFHE (Sec. 5).
    A fresh ciphertext is encrypted per repeat to keep the input at a consistent level.
    """
    ckks = bundle.ckks
    caps = ckks.capabilities
    d = max(1, int(workload.d))
    g = rng(6006 + workload.d)
    vec = g.standard_normal(d).astype(float)

    bundle.reset_counters()
    baseline = ckks.counter.snapshot()

    result_box: Dict[str, CT] = {}

    def fn() -> None:
        ct = ckks.encrypt(vec.tolist())
        result_box["ct"] = ckks.bootstrap(ct)

    timing = time_repeat(fn, repeats=repeats, warmup=warmup)
    counter = ckks.counter.diff(baseline).scaled(1.0 / (repeats + warmup))

    out = OpOutcome(name="ckks_bootstrap", scheme="ckks", timing=timing, counter=counter,
                    modeled=not caps.is_real, is_real_fhe=caps.is_real,
                    ciphertext_count=1)
    if caps.computes_values:
        approx = _as_array(ckks.decrypt(result_box["ct"]))
        out.error = _rel_error(approx, vec)
        # Bootstrapping is approximate; tolerate a looser bound than ordinary ops.
        out.correct = _correct(out.error, tol=1e-1 * (float(np.max(np.abs(vec))) + 1.0))
    out.extra["d"] = d
    return out


# --------------------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------------------
CKKS_KERNELS: Dict[str, Callable[..., OpOutcome]] = {
    "ckks_dot": bench_ckks_dot,
    "ckks_matvec": bench_ckks_matvec,
    "ckks_rotation": bench_ckks_rotation,
    "ckks_rescale": bench_ckks_rescale,
    "ckks_mul": bench_ckks_mul,
    "ckks_bootstrap": bench_ckks_bootstrap,
}
