"""Shared helpers for the Level 1-4 experiment scripts (Sec. 6.1).

Every ``run_levelN_*.py`` script follows the same recipe: build (or load) an
:class:`~crag_bench.config.schema.ExperimentConfig`, optionally shrink it for a quick
smoke run, hand it to :func:`crag_bench.runner.run_experiment`, and print a short summary.
This module factors out the bits they share so each entry-point stays a thin wrapper:

* :func:`resolve_backend`  -- map a ``--backend`` name onto a typed
  :class:`~crag_bench.config.schema.BackendSelection` (mirrors the CLI's mapping so a
  Windows-friendly ``tenseal`` CKKS pairs with a cost-model TFHE, etc.).
* :func:`load_or_build`    -- read ``configs/<name>.yaml`` if it exists, else assemble the
  config from the level's presets.
* :func:`shrink_for_quick` -- subsample workloads / datasets and cap repeats so a
  ``--quick`` run finishes in seconds on this machine (cost_model + TenSEAL + numpy).
* :func:`print_summary`    -- a compact, deterministic stdout summary of the records.

The module is import-light (no FHE / dataset packages) so it never breaks
``import crag_bench``-style availability.
"""

from __future__ import annotations

import os
from typing import List, Optional

from crag_bench.config.presets import (
    WORKLOADS_BY_LEVEL,
    make_designs,
)
from crag_bench.config.schema import (
    BackendKind,
    BackendSelection,
    ExperimentConfig,
    Level,
    RunControl,
)
from crag_bench.metrics import MeasurementRecord

# Repository layout: <root>/experiments/_common.py -> <root>/configs/<name>.yaml
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(_REPO_ROOT, "configs")


# --------------------------------------------------------------------------------------
# Backend selection (mirrors crag_bench.runner.cli._resolve_backend)
# --------------------------------------------------------------------------------------
_BACKEND_ALIASES = {
    "auto": BackendKind.AUTO,
    "cost_model": BackendKind.COST_MODEL, "cost": BackendKind.COST_MODEL,
    "model": BackendKind.COST_MODEL,
    "numpy": BackendKind.NUMPY, "np": BackendKind.NUMPY,
    "tenseal": BackendKind.TENSEAL,
    "openfhe": BackendKind.OPENFHE,
    "concrete": BackendKind.CONCRETE,
}


def resolve_backend(name: str) -> BackendSelection:
    """Map a backend name onto a coherent :class:`BackendSelection` (Sec. 6.2).

    ``tenseal`` (real CKKS, Windows-friendly) pairs with a cost-model TFHE + conversion;
    ``concrete`` (real TFHE) pairs with a cost-model CKKS; ``openfhe`` drives both sides.
    ``auto`` / ``cost_model`` / ``numpy`` apply one kind to all three slots.
    """
    key = (name or "auto").strip().lower()
    if key not in _BACKEND_ALIASES:
        raise SystemExit(
            f"unknown backend {name!r}; choose one of {sorted(_BACKEND_ALIASES)}"
        )
    kind = _BACKEND_ALIASES[key]
    if kind == BackendKind.TENSEAL:
        return BackendSelection(ckks=BackendKind.TENSEAL, tfhe=BackendKind.COST_MODEL,
                                conversion=BackendKind.COST_MODEL)
    if kind == BackendKind.CONCRETE:
        return BackendSelection(ckks=BackendKind.COST_MODEL, tfhe=BackendKind.CONCRETE,
                                conversion=BackendKind.NUMPY)
    if kind == BackendKind.OPENFHE:
        return BackendSelection(ckks=BackendKind.OPENFHE, tfhe=BackendKind.OPENFHE,
                                conversion=BackendKind.NUMPY)
    return BackendSelection(ckks=kind, tfhe=kind, conversion=kind)


def config_path(stem: str) -> str:
    """Absolute path to ``configs/<stem>.yaml`` (whether or not it exists)."""
    return os.path.join(CONFIG_DIR, stem + ".yaml")


# --------------------------------------------------------------------------------------
# Build-from-presets fallback
# --------------------------------------------------------------------------------------
def build_from_presets(
    level: Level,
    *,
    name: str,
    designs_for_level: bool,
    datasets: Optional[List[str]] = None,
    repeats: int = 3,
    seed: int = 1234,
    out: str = "results",
) -> ExperimentConfig:
    """Assemble an :class:`ExperimentConfig` from the level's preset ladder (Sec. 6.1)."""
    design_list = [] if not designs_for_level else list(make_designs().values())
    return ExperimentConfig(
        name=name,
        level=level,
        backends=BackendSelection(BackendKind.AUTO, BackendKind.AUTO, BackendKind.AUTO),
        designs=design_list,
        workloads=list(WORKLOADS_BY_LEVEL[level]()),
        datasets=list(datasets or []),
        control=RunControl(repeats=repeats, warmup=1, seed=seed),
        output_dir=out,
    )


def load_or_build(
    stem: str,
    level: Level,
    *,
    designs_for_level: bool,
    datasets: Optional[List[str]] = None,
    repeats: int = 3,
) -> ExperimentConfig:
    """Load ``configs/<stem>.yaml`` if present, else build from presets (Sec. 6.1).

    The matching YAML is authoritative; only when it is absent do we synthesise an
    equivalent config from the preset workloads/designs for the level.
    """
    path = config_path(stem)
    if os.path.exists(path):
        from crag_bench.config.schema import ExperimentConfig as _EC
        from crag_bench.utils.io import load_yaml
        raw = load_yaml(path)
        return _EC.from_dict(raw)
    return build_from_presets(
        level, name=stem, designs_for_level=designs_for_level,
        datasets=datasets, repeats=repeats,
    )


# --------------------------------------------------------------------------------------
# --quick shrinking
# --------------------------------------------------------------------------------------
def shrink_for_quick(config: ExperimentConfig, *, max_workloads: int = 2,
                     max_datasets: int = 1, max_repeats: int = 2) -> ExperimentConfig:
    """Shrink a config for a fast smoke run: fewer workloads/datasets, fewer repeats.

    Keeps the *first* ``max_workloads`` workloads and ``max_datasets`` datasets (the
    smallest by preset ordering) and caps repeats, so ``--quick`` finishes in seconds on
    cost_model + TenSEAL + numpy while still exercising every dispatch path.
    """
    if config.workloads:
        config.workloads = config.workloads[:max_workloads]
    if config.datasets:
        config.datasets = config.datasets[:max_datasets]
    config.control.repeats = min(config.control.repeats, max_repeats)
    config.control.warmup = min(config.control.warmup, 1)
    if not config.name.endswith("_quick"):
        config.name = config.name + "_quick"
    return config


# --------------------------------------------------------------------------------------
# Summary printing
# --------------------------------------------------------------------------------------
def print_summary(config: ExperimentConfig, records: List[MeasurementRecord]) -> None:
    """Print a compact, deterministic summary of an experiment's records."""
    out_dir = os.path.join(config.output_dir, config.name)
    n = len(records)
    backends = sorted({r.backend_label for r in records})
    designs = sorted({r.design for r in records if r.design and r.design != "n/a"})
    components = sorted({r.component for r in records if r.component})
    datasets = sorted({r.dataset for r in records})
    n_real = sum(1 for r in records if r.is_real_fhe)
    n_modeled = sum(1 for r in records if r.crypto.modeled)
    n_extrap = sum(1 for r in records if r.is_extrapolated)

    print(f"[{config.name}] level={config.level.value} -> {n} records")
    print(f"  output_dir : {out_dir}")
    print(f"  backends   : {backends}")
    if designs:
        print(f"  designs    : {designs}")
    if components:
        print(f"  components : {components}")
    if datasets:
        print(f"  datasets   : {datasets}")
    print(f"  real_fhe={n_real}  modeled={n_modeled}  extrapolated={n_extrap}")

    # Headline: median e2e latency per backend (robust to FHE tails).
    import statistics
    by_backend: dict = {}
    for r in records:
        by_backend.setdefault(r.backend_label, []).append(r.crypto.e2e_latency_s)
    for label in sorted(by_backend):
        lats = [x for x in by_backend[label] if x is not None]
        med = statistics.median(lats) if lats else 0.0
        print(f"  - {label:<28} median e2e latency = {med:.4g}s ({len(lats)} pts)")
