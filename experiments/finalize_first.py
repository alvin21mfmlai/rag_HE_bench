"""Finish the first result set: run the fast remaining levels, then report from disk.

Levels 1-2 (kernels + components), including the real-TenSEAL runs, are already on disk
under ``results/first/<exp>/records.jsonl``. This driver runs the two fast remaining
levels -- Level 3 (bounded end-to-end on the synthetic corpus, cost_model + numpy) and
Level 4 (large analytical composition, cost_model) -- and then assembles every paper table
and figure from the *union* of all records on disk (so the real-CKKS Level-1 measurements
are included alongside the modeled ladder).

    python experiments/finalize_first.py --out results/first
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from typing import List

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(_HERE), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from crag_bench.config.schema import Level
from crag_bench.metrics import MeasurementRecord
from crag_bench.runner import run_experiment
from crag_bench.utils.io import read_jsonl, write_json

from _common import print_summary
from first_results import _build_config


def _run_remaining(out: str) -> List[MeasurementRecord]:
    """Run Level 3 (cost_model + numpy) and Level 4 (cost_model); return their records."""
    recs: List[MeasurementRecord] = []
    plan = [(Level.SMALL_E2E, "cost_model"), (Level.SMALL_E2E, "numpy"),
            (Level.LARGE, "cost_model")]
    for level, backend in plan:
        cfg = _build_config(level, backend, quick=False, out=out)
        records = run_experiment(cfg)
        print_summary(cfg, records)
        recs.extend(records)
    return recs


def _load_all_disk(out: str) -> List[dict]:
    """Load every record JSONL written under ``out`` (dicts)."""
    disk: List[dict] = []
    for path in sorted(glob.glob(os.path.join(out, "**", "records.jsonl"), recursive=True)):
        disk.extend(read_jsonl(path))
    return disk


def emit(out: str, e2e_records: List[MeasurementRecord]) -> None:
    """Assemble all tables + figures from the union of on-disk records (Sec. 6.4)."""
    from crag_bench.reporting import (benchmark_template_table, breakeven_plot,
                                      conversion_overhead, design_comparison_table,
                                      operator_map_table, pareto_latency_utility,
                                      per_stage_breakdown, results_table, scaling_curves,
                                      summarize, to_dataframe)

    report_dir = os.path.join(out, "report")
    fig_dir = os.path.join(report_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    disk = _load_all_disk(out)
    df = to_dataframe(disk)
    print(f"[report] aggregating {len(disk)} records on disk "
          f"({0 if df.empty else df['level'].nunique()} levels, "
          f"{0 if df.empty else df['backend'].nunique()} backends)")

    summary = summarize(df)
    write_json(os.path.join(report_dir, "report_summary.json"),
               summary.to_dict(orient="records") if not summary.empty else [])
    write_json(os.path.join(report_dir, "all_records.json"), disk)

    # Tables.
    operator_map_table(out=os.path.join(report_dir, "table_operator_map.tex"))
    benchmark_template_table(out=os.path.join(report_dir, "table_reporting_template.tex"))
    design_comparison_table(df, out=os.path.join(report_dir, "table_design_comparison.tex"))
    levels = sorted(df["level"].unique()) if ("level" in df.columns and not df.empty) else []
    for lvl in levels:
        results_table(df, lvl, out=os.path.join(report_dir, f"table_{lvl}.tex"))

    # Figures. Scaling curves use the controlled single-variable Level-4 sweeps (filtered
    # by workload-name prefix) so each curve isolates one variable; file stems are
    # case-distinct because Windows/macOS filesystems are case-insensitive.
    is_true = lambda v: str(v).lower() == "true" or v is True
    if not df.empty and "level" in df.columns:
        l4 = df[(df["level"] == "level4_large") & df["is_extrapolated"].map(is_true)].copy()
        nm = l4["wl_name"].astype(str) if "wl_name" in l4.columns else None
        if nm is not None:
            scaling_curves(l4[nm.str.startswith("large_D")], x="wl_D",
                           out=os.path.join(fig_dir, "scaling_corpus"),
                           title="Level-4 e2e latency vs. corpus size |D| (extrapolated)")
            scaling_curves(l4[nm.str.startswith("large_d")], x="wl_d",
                           out=os.path.join(fig_dir, "scaling_dim"),
                           title="Level-4 e2e latency vs. embedding dim d (extrapolated)")
            scaling_curves(l4[nm.str.startswith("large_L")], x="wl_L_max",
                           out=os.path.join(fig_dir, "scaling_genlen"),
                           title="Level-4 e2e latency vs. generation length (extrapolated)")
            breakeven_plot(l4[nm.str.startswith("large_D")], x="wl_D",
                           out=os.path.join(fig_dir, "breakeven_corpus"),
                           title="Break-even vs. |D| (Level 4)")
    pareto_latency_utility(df, out=os.path.join(fig_dir, "pareto_latency_utility"))
    conversion_overhead(df, out=os.path.join(fig_dir, "conversion_overhead"))
    for design in ("ckks_only", "tfhe_assisted", "alt_hybrid", "tfhe_only"):
        rec = next((r for r in e2e_records
                    if r.level == "level3_small_e2e" and r.design == design
                    and r.crypto.modeled), None)
        if rec is not None:
            per_stage_breakdown(rec, out=os.path.join(fig_dir, f"per_stage_{design}"))

    print(f"[report] {len(levels)} per-level tables + operator-map + template + comparison")
    print(f"[report] figures in {fig_dir}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Finish + report the first result set.")
    parser.add_argument("--out", default="results/first")
    args = parser.parse_args(argv)
    e2e = _run_remaining(args.out)
    emit(args.out, e2e)
    print(f"\n[finalize_first] report ready at {os.path.join(args.out, 'report')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
