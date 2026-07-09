"""Shared pytest fixtures for the crag_bench suite.

Provides the small, fast, fully-deterministic building blocks every test layer needs:

  * a **numpy** :class:`BackendBundle` -- the plaintext-emulation oracle (``is_real=False``,
    ``computes_values=True``) used to check functional correctness / utility cheaply
    (Sec. 6.1, Level-1/2 oracle);
  * a **cost-model** :class:`BackendBundle` -- the analytical engine (``modeled=True``,
    no values) used to check that modeled latency is positive and parameter-sensitive;
  * a tiny **synthetic** :class:`RetrievalDataset` with planted relevant docs so retrieval
    utility is meaningful without any network access (Sec. 6.1);
  * a tiny **Workload** sized so the bounded end-to-end pipeline runs in well under a second
    across all four designs.

All bundles share one resolved low-depth :class:`SecurityProfile` so ring dimensions stay
small (fast construction). Marker registration (``fhe`` / ``data`` / ``slow``) is already
declared in ``pyproject.toml``; tests apply them where appropriate.
"""

from __future__ import annotations

import numpy as np
import pytest

from crag_bench.backends.registry import build_bundle, probe_availability
from crag_bench.config.presets import make_designs
from crag_bench.config.schema import BackendKind, BackendSelection, Workload
from crag_bench.crypto_params.security import resolve_security
from crag_bench.datasets import make_synthetic


# Small workload dimensions used across the suite -- chosen so a full six-stage e2e run on
# the numpy oracle completes in a fraction of a second for every design.
_TINY_D = 40
_TINY_d = 16
_TINY_K = 3
_TINY_T = 16
_TINY_L = 8


@pytest.fixture(scope="session")
def security():
    """A resolved low-depth (CKKS, TFHE) security profile (small ring => fast construction)."""
    return resolve_security(lam=128, mult_depth=6, enable_bootstrap=False)


@pytest.fixture
def numpy_bundle(security):
    """A numpy plaintext-emulation :class:`BackendBundle` (the correctness/utility oracle)."""
    return build_bundle(
        BackendSelection(BackendKind.NUMPY, BackendKind.NUMPY, BackendKind.NUMPY),
        security, label="numpy",
    )


@pytest.fixture
def cost_model_bundle(security):
    """A cost-model :class:`BackendBundle` (analytical: counts ops + modeled latency only)."""
    return build_bundle(
        BackendSelection(BackendKind.COST_MODEL, BackendKind.COST_MODEL,
                         BackendKind.COST_MODEL),
        security, label="cost_model",
    )


@pytest.fixture
def tiny_workload():
    """A minimal :class:`Workload` exercising every stage cheaply."""
    return Workload(
        D=_TINY_D, d=_TINY_d, k=_TINY_K, T_max=_TINY_T, L_max=_TINY_L, b=1, lam=128,
        hidden=32, layers=2, heads=2, vocab=100, vocab_subset=16, name="tiny",
    )


@pytest.fixture
def synthetic_dataset():
    """A tiny synthetic :class:`RetrievalDataset` with planted relevant documents."""
    return make_synthetic(
        D=_TINY_D, d=_TINY_d, n_queries=4, k_relevant=_TINY_K, n_clusters=3, seed=0,
    )


@pytest.fixture
def all_designs():
    """The canonical {name -> DesignSpec} comparison set (four designs)."""
    return make_designs()


@pytest.fixture(scope="session")
def availability():
    """Which real backends are importable in this environment (drives ``fhe`` skips)."""
    return probe_availability()


@pytest.fixture
def rng_seeded():
    """A deterministic numpy Generator for tests that need ad-hoc random arrays."""
    return np.random.default_rng(20270611)
