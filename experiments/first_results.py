"""First comprehensive results: the full ladder across backends, merged into one report.

This driver produces the paper's *first* end-to-end result set (Sec. 6). It runs each rung
of the benchmark ladder under the backends that are meaningful for it on this machine and
merges every record into a single report (tables + figures):

  * Level 1 (kernels)     -- cost_model (modeled FHE), numpy (correctness oracle), and
                             TenSEAL (REAL CKKS) so the arithmetic kernels carry measured
                             wall-clock alongside the analytical model.
  * Level 2 (components)  -- cost_model across all four designs (ckks_only / tfhe_assisted /
                             alt_hybrid / tfhe_only) + TenSEAL for the CKKS-side components.
  * Level 3 (small e2e)   -- cost_model + numpy across all four designs on the synthetic
                             corpus (recall/agreement are exact and fast; real BEIR corpora
                             are added by ``scripts/download_datasets.py`` + a follow-up run).
  * Level 4 (large)       -- cost_model analytical composition across all four designs
                             (clearly flagged ``extrapolated``).

Measured (TenSEAL, numpy) and modeled/extrapolated (cost_model) records are kept in the
same frame but never conflated: every record carries ``is_real_fhe`` / ``crypto.modeled`` /
``is_extrapolated`` so the report and the paper can separate them (Sec. 6.1).

    python experiments/first_results.py --out results/first
    python experiments/first_results.py --out results/first --quick     # fast smoke
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(_HERE), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from crag_bench.config.presets import WORKLOADS_BY_LEVEL, make_designs
from crag_bench.config.schema import (BackendKind, BackendSelection, ExperimentConfig,
                                       Level, RunControl)
from crag_bench.metrics import MeasurementRecord
from crag_bench.runner import run_experiment

from _common import print_summary, resolve_backend

# Backends to exercise per level. (label, backend-name) -> resolve_backend(name).
_LEVEL_PLAN = {
    Level.KERNEL: ["cost_model", "numpy", "tenseal"],
    Level.COMPONENT: ["cost_model", "tenseal"],
    Level.SMALL_E2E: ["cost_model", "numpy"],
    Level.LARGE: ["cost_model"],
}
_DESIGN_AWARE = {Level.KERNEL: False, Level.COMPONENT: True,
                 Level.SMALL_E2E: True, Level.LARGE: True}


def _workloads(level: Level, quick: bool) -> list:
    wls = list(WORKLOADS_BY_LEVEL[level]())
    if quick:
        wls = wls[:2]
    elif level == Level.KERNEL:
        wls = wls[:6]          # the dimension sweep is enough for kernel calibration
    elif level == Level.LARGE:
        wls = wls[:8]
    return wls


def _build_config(level: Level, backend: str, *, quick: bool, out: str) -> ExperimentConfig:
    sel = resolve_backend(backend)
    designs = list(make_designs().values()) if _DESIGN_AWARE[level] else []
    if quick and designs:
        designs = [d for d in designs if d.kind.value in ("ckks_only", "tfhe_assisted")]
    datasets = ["synthetic"] if level in (Level.SMALL_E2E,) else []
    repeats = 1 if quick else (2 if level in (Level.SMALL_E2E, Level.LARGE) else 3)
    return ExperimentConfig(
        name=f"{level.value}__{backend}",
        level=level,
        backends=sel,
        designs=designs,
        workloads=_workloads(level, quick),
        datasets=datasets,
        control=RunControl(repeats=repeats, warmup=1, seed=1234),
        output_dir=out,
    )


def emit_reports(records: List[MeasurementRecord], out: str) -> None:
    """Aggregate every record and write all paper tables + figures (Sec. 6.4)."""
    report_dir = os.path.join(out, "report")
    fig_dir = os.path.join(report_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    from crag_bench.reporting import (benchmark_template_table, conversion_overhead,
                                      design_comparison_table, operator_map_table,
                                      pareto_latency_utility, per_stage_breakdown,
                                      results_table, scaling_curves, summarize,
                                      to_dataframe)
    from crag_bench.utils.io import write_json

    df = to_dataframe(records)
    summary = summarize(df)
    write_json(os.path.join(report_dir, "report_summary.json"),
               summary.to_dict(orient="records") if not summary.empty else [])
    write_json(os.path.join(report_dir, "all_records.json"),
               [r.to_dict() for r in records])

    operator_map_table(out=os.path.join(report_dir, "table_operator_map.tex"))
    benchmark_template_table(out=os.path.join(report_dir, "table_reporting_template.tex"))
    design_comparison_table(df, out=os.path.join(report_dir, "table_design_comparison.tex"))
    levels = sorted(df["level"].unique()) if ("level" in df.columns and not df.empty) else []
    for lvl in levels:
        results_table(df, lvl, out=os.path.join(report_dir, f"table_{lvl}.tex"))

    # Case-distinct stems (Windows/macOS filesystems are case-insensitive: "_D" and "_d"
    # would collide). Scaling uses the Level-4 single-variable sweeps where available.
    is_true = lambda v: str(v).lower() == "true" or v is True
    l4 = df[(df.get("level") == "level4_large")] if "level" in df.columns else df.iloc[0:0]
    if not l4.empty and "wl_name" in l4.columns:
        l4 = l4[l4["is_extrapolated"].map(is_true)]
        nm = l4["wl_name"].astype(str)
        scaling_curves(l4[nm.str.startswith("large_D")], x="wl_D",
                       out=os.path.join(fig_dir, "scaling_corpus"))
        scaling_curves(l4[nm.str.startswith("large_d")], x="wl_d",
                       out=os.path.join(fig_dir, "scaling_dim"))
    pareto_latency_utility(df, out=os.path.join(fig_dir, "pareto_latency_utility"))
    conversion_overhead(df, out=os.path.join(fig_dir, "conversion_overhead"))
    # Per-stage breakdown for the headline e2e comparison (first e2e record per design).
    e2e = [r for r in records if r.level == "level3_small_e2e"]
    for design in ("ckks_only", "tfhe_assisted"):
        rec = next((r for r in e2e if r.design == design and r.crypto.modeled), None)
        if rec is not None:
            per_stage_breakdown(rec, out=os.path.join(fig_dir, f"per_stage_{design}"))

    print(f"\n[report] {len(records)} records -> {report_dir}")
    print(f"[report] {len(levels)} per-level tables + operator-map + template + design-comparison")
    print(f"[report] figures in {fig_dir}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="First comprehensive result set (Sec. 6).")
    parser.add_argument("--out", default="results/first", help="output directory")
    parser.add_argument("--quick", action="store_true", help="fast smoke configuration")
    parser.add_argument("--skip-tenseal", action="store_true",
                        help="skip the real-TenSEAL runs (modeled + numpy only)")
    args = parser.parse_args(argv)

    all_records: List[MeasurementRecord] = []
    for level in (Level.KERNEL, Level.COMPONENT, Level.SMALL_E2E, Level.LARGE):
        for backend in _LEVEL_PLAN[level]:
            if backend == "tenseal" and args.skip_tenseal:
                continue
            cfg = _build_config(level, backend, quick=args.quick, out=args.out)
            try:
                records = run_experiment(cfg)
            except Exception as exc:  # keep going; one backend failing must not abort the set
                print(f"[warn] {cfg.name} failed: {type(exc).__name__}: {exc}")
                continue
            print_summary(cfg, records)
            all_records.extend(records)

    if all_records:
        emit_reports(all_records, args.out)
    print(f"\n[first_results] total {len(all_records)} records -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
