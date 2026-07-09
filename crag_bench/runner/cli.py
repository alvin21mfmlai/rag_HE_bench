"""Command-line interface for the confidential-RAG benchmark (Sec. 6).

Exposes the ``crag-bench`` console entry point (see ``pyproject.toml``) with four
subcommands:

* ``run``    -- run an experiment, either from a YAML ``--config`` or assembled on the fly
  from a ``--level`` plus preset designs / workloads (``--backend``, ``--designs``,
  ``--datasets``, ``--out``, ``--repeats`` refine the default).
* ``report`` -- aggregate one or more results files / directories and emit the paper's
  LaTeX tables and matplotlib figures (Sec. 6.3). The reporting layer is optional: when it
  is not installed the command degrades to a plain summary so the CLI never hard-fails.
* ``list``   -- enumerate the available levels, designs, datasets, kernels, and components.
* ``probe``  -- print backend availability (:func:`probe_availability`) and the captured
  environment, so a user can see which real FHE backends a run would pick up.

The module performs no cryptography itself -- it builds an
:class:`~crag_bench.config.schema.ExperimentConfig` and hands it to
:func:`crag_bench.runner.experiment.run_experiment`.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from ..config.presets import WORKLOADS_BY_LEVEL, make_designs
from ..config.schema import (
    BackendKind,
    BackendSelection,
    ExperimentConfig,
    Level,
    RunControl,
)
from .experiment import run_config_file, run_experiment


# --------------------------------------------------------------------------------------
# Level / backend name resolution
# --------------------------------------------------------------------------------------
# Accept both the canonical Level values ("level1_kernel") and convenient short aliases.
_LEVEL_ALIASES = {
    "kernel": Level.KERNEL, "level1": Level.KERNEL, "level1_kernel": Level.KERNEL,
    "component": Level.COMPONENT, "level2": Level.COMPONENT,
    "level2_component": Level.COMPONENT,
    "small_e2e": Level.SMALL_E2E, "e2e": Level.SMALL_E2E, "level3": Level.SMALL_E2E,
    "level3_small_e2e": Level.SMALL_E2E,
    "large": Level.LARGE, "level4": Level.LARGE, "level4_large": Level.LARGE,
}

_BACKEND_ALIASES = {
    "auto": BackendKind.AUTO,
    "cost_model": BackendKind.COST_MODEL, "cost": BackendKind.COST_MODEL,
    "model": BackendKind.COST_MODEL,
    "numpy": BackendKind.NUMPY, "np": BackendKind.NUMPY,
    "tenseal": BackendKind.TENSEAL,
    "openfhe": BackendKind.OPENFHE,
    "concrete": BackendKind.CONCRETE,
}


def _resolve_level(name: str) -> Level:
    key = name.strip().lower()
    if key in _LEVEL_ALIASES:
        return _LEVEL_ALIASES[key]
    try:
        return Level(name)
    except ValueError:
        raise SystemExit(
            f"unknown level {name!r}; choose one of "
            f"{sorted({l.value for l in Level})} (or aliases kernel/component/e2e/large)"
        )


def _resolve_backend(name: str) -> BackendSelection:
    """Map a backend name onto a :class:`BackendSelection`.

    A single backend name is applied to all three slots (CKKS/TFHE/conversion); ``auto``
    lets the registry pick the best available real backend per slot. ``tenseal`` (CKKS
    only) pairs with a cost-model TFHE + conversion; ``concrete`` (TFHE only) pairs with a
    cost-model CKKS so the bundle is coherent on Windows where only one side is real.
    """
    key = name.strip().lower()
    if key not in _BACKEND_ALIASES:
        raise SystemExit(
            f"unknown backend {name!r}; choose one of "
            f"{sorted(_BACKEND_ALIASES)}"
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
    # auto / cost_model / numpy: same kind across all three slots.
    return BackendSelection(ckks=kind, tfhe=kind, conversion=kind)


# --------------------------------------------------------------------------------------
# Default config assembly (when --config is absent)
# --------------------------------------------------------------------------------------
def build_default_config(
    level: Level,
    *,
    backend: str = "cost_model",
    designs: Optional[List[str]] = None,
    datasets: Optional[List[str]] = None,
    out: str = "results",
    repeats: Optional[int] = None,
    name: Optional[str] = None,
) -> ExperimentConfig:
    """Assemble an :class:`ExperimentConfig` for ``level`` from the presets (Sec. 6.1).

    Workloads come from the level's preset ladder
    (:data:`crag_bench.config.presets.WORKLOADS_BY_LEVEL`); designs default to the full
    comparison set for the component / e2e / large levels and are irrelevant for the kernel
    level (kept empty). The backend selection is built from ``--backend``.
    """
    all_designs = make_designs()
    if designs:
        chosen = []
        for dname in designs:
            if dname not in all_designs:
                raise SystemExit(
                    f"unknown design {dname!r}; choose from {sorted(all_designs)}"
                )
            chosen.append(all_designs[dname])
        design_list = chosen
    elif level == Level.KERNEL:
        design_list = []  # kernels are design-agnostic
    else:
        design_list = list(all_designs.values())

    workloads = list(WORKLOADS_BY_LEVEL[level]())

    control = RunControl()
    if repeats is not None:
        control.repeats = int(repeats)

    ds_list = list(datasets) if datasets else (["synthetic"] if level == Level.SMALL_E2E
                                               else [])

    return ExperimentConfig(
        name=name or level.value,
        level=level,
        backends=_resolve_backend(backend),
        designs=design_list,
        workloads=workloads,
        datasets=ds_list,
        control=control,
        output_dir=out,
    )


def _split_csv(value: Optional[str]) -> Optional[List[str]]:
    if not value:
        return None
    return [v.strip() for v in value.split(",") if v.strip()]


# --------------------------------------------------------------------------------------
# Subcommand handlers
# --------------------------------------------------------------------------------------
def _cmd_run(args: argparse.Namespace) -> int:
    if args.config:
        records = run_config_file(args.config)
    else:
        if not args.level:
            raise SystemExit("`run` requires either --config or --level")
        level = _resolve_level(args.level)
        config = build_default_config(
            level,
            backend=args.backend,
            designs=_split_csv(args.designs),
            datasets=_split_csv(args.datasets),
            out=args.out,
            repeats=args.repeats,
        )
        records = run_experiment(config)
    print(f"wrote {len(records)} records")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    """Aggregate results and emit tables + figures, degrading gracefully if reporting absent."""
    try:
        from ..reporting.aggregate import load_records, summarize, to_dataframe
    except Exception as exc:  # pragma: no cover - reporting layer is optional
        return _report_fallback(args, reason=f"reporting layer unavailable: {exc}")

    records = _collect_records(load_records, args.results)
    if not records:
        print(f"no records found at {args.results!r}")
        return 0

    df = to_dataframe(records)
    from ..utils.io import ensure_dir, write_json
    out_dir = ensure_dir(args.out)
    summary = summarize(df)
    write_json(f"{out_dir}/report_summary.json", _jsonable(summary))

    # -- LaTeX tables ---------------------------------------------------------------
    try:
        from ..reporting import tables as _tables
        levels = sorted(df["level"].unique()) if "level" in df.columns else []
        for lvl in levels:
            tex = _tables.results_table(df, lvl)
            with open(f"{out_dir}/table_{lvl}.tex", "w", encoding="utf-8") as f:
                f.write(tex)
        with open(f"{out_dir}/table_design_comparison.tex", "w", encoding="utf-8") as f:
            f.write(_tables.design_comparison_table(df))
    except Exception as exc:  # pragma: no cover - tables are best-effort
        print(f"warning: table emission failed: {exc}")

    # -- figures --------------------------------------------------------------------
    try:
        from ..reporting import figures as _figures
        _figures.scaling_curves(df, x="wl_D", out=f"{out_dir}/scaling_curves")
    except Exception as exc:  # pragma: no cover - figures are best-effort
        print(f"warning: figure emission failed: {exc}")

    print(f"report written to {out_dir}")
    return 0


def _collect_records(load_records, results: str) -> List[dict]:
    """Load records from a single results file or every ``*.jsonl``/``*.json`` under a dir.

    ``load_records`` parses one file (JSONL or JSON list); when ``results`` is a directory
    we walk it and concatenate every records file found, so ``report`` can target either a
    single run's ``records.jsonl`` or a parent directory spanning many runs.
    """
    import os

    if os.path.isdir(results):
        records: List[dict] = []
        for root, _dirs, files in os.walk(results):
            for fn in files:
                if fn.endswith((".jsonl", ".json")) and fn != "summary.json":
                    records.extend(load_records(os.path.join(root, fn)))
        return records
    return load_records(results)


def _report_fallback(args: argparse.Namespace, *, reason: str) -> int:
    """Minimal report: load JSONL/JSON records directly and print a plain summary."""
    import os

    from ..utils.io import ensure_dir, read_jsonl, write_json

    print(f"note: {reason}; emitting plain summary")
    paths: List[str] = []
    if os.path.isdir(args.results):
        for root, _dirs, files in os.walk(args.results):
            for fn in files:
                if fn.endswith(".jsonl"):
                    paths.append(os.path.join(root, fn))
    else:
        paths.append(args.results)

    records: List[dict] = []
    for p in paths:
        records.extend(read_jsonl(p))

    out_dir = ensure_dir(args.out)
    summary = {
        "n_records": len(records),
        "sources": paths,
        "levels": sorted({r.get("level") for r in records if r.get("level")}),
        "designs": sorted({r.get("design") for r in records if r.get("design")}),
        "backends": sorted({r.get("backend_label") for r in records
                            if r.get("backend_label")}),
    }
    write_json(f"{out_dir}/report_summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    from ..components import COMPONENTS
    from ..datasets import DATASET_REGISTRY
    from ..kernels import ALL_KERNELS

    listing = {
        "levels": sorted({l.value for l in Level}),
        "designs": sorted(make_designs().keys()),
        "datasets": sorted(DATASET_REGISTRY.keys()),
        "kernels": sorted(ALL_KERNELS.keys()),
        "components": sorted(COMPONENTS.keys()),
    }
    if getattr(args, "json", False):
        print(json.dumps(listing, indent=2))
        return 0
    for category, items in listing.items():
        print(f"{category}:")
        for item in items:
            print(f"  - {item}")
    return 0


def _cmd_probe(args: argparse.Namespace) -> int:
    from ..backends.registry import probe_availability
    from ..utils.env import capture_env

    info = {
        "availability": probe_availability(),
        "env": capture_env(),
    }
    print(json.dumps(_jsonable(info), indent=2))
    return 0


# --------------------------------------------------------------------------------------
# JSON coercion helper
# --------------------------------------------------------------------------------------
def _jsonable(obj):
    """Best-effort coercion to a JSON-serialisable structure (for report/probe output)."""
    try:
        json.dumps(obj)
        return obj
    except TypeError:
        if isinstance(obj, dict):
            return {str(k): _jsonable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_jsonable(v) for v in obj]
        if hasattr(obj, "to_dict"):
            return _jsonable(obj.to_dict())
        return str(obj)


# --------------------------------------------------------------------------------------
# Argument parser
# --------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="crag-bench",
        description="Stage-aware CKKS/TFHE confidential-RAG benchmark (ACNS 2027).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # -- run --------------------------------------------------------------------------
    p_run = sub.add_parser("run", help="run a benchmark experiment")
    p_run.add_argument("--config", default=None,
                       help="path to a YAML experiment config (overrides --level)")
    p_run.add_argument("--level", default=None,
                       help="benchmark level: kernel|component|e2e|large "
                            "(or level1_kernel..level4_large)")
    p_run.add_argument("--backend", default="cost_model",
                       help="backend: auto|cost_model|numpy|tenseal|openfhe|concrete")
    p_run.add_argument("--designs", default=None,
                       help="comma-separated design ids (default: all)")
    p_run.add_argument("--datasets", default=None,
                       help="comma-separated dataset ids (default: synthetic for e2e)")
    p_run.add_argument("--out", default="results", help="output directory")
    p_run.add_argument("--repeats", type=int, default=None,
                       help="measured trials per data point (overrides default)")
    p_run.set_defaults(func=_cmd_run)

    # -- report -----------------------------------------------------------------------
    p_rep = sub.add_parser("report", help="aggregate results, emit tables + figures")
    p_rep.add_argument("--results", required=True,
                       help="results directory or records.jsonl/json file")
    p_rep.add_argument("--out", default="results/report", help="report output directory")
    p_rep.set_defaults(func=_cmd_report)

    # -- list -------------------------------------------------------------------------
    p_list = sub.add_parser("list", help="list levels/designs/datasets/kernels/components")
    p_list.add_argument("--json", action="store_true", help="emit JSON")
    p_list.set_defaults(func=_cmd_list)

    # -- probe ------------------------------------------------------------------------
    p_probe = sub.add_parser("probe", help="print backend availability + environment")
    p_probe.set_defaults(func=_cmd_probe)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Console entry point for ``crag-bench`` (see ``pyproject.toml`` ``[project.scripts]``)."""
    parser = build_parser()
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])
    return int(args.func(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
