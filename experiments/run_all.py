"""Run all four benchmark levels, then emit the paper's tables + figures (Sec. 6).

This is the one-shot driver: it runs Level 1 (kernels), Level 2 (components), Level 3
(small end-to-end), and Level 4 (large / analytical composition) in order -- each from its
``configs/<name>.yaml`` if present, else from presets -- collects every produced record,
and hands the aggregate to the reporting layer to write the LaTeX results / design-
comparison tables and the scaling / break-even / Pareto / conversion-overhead figures.

    python experiments/run_all.py --backend auto --quick
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List

# Make the repo root (for ``crag_bench``) and this dir (for ``_common``) importable
# regardless of the current working directory.
_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(_HERE), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from crag_bench.config.schema import Level
from crag_bench.metrics import MeasurementRecord
from crag_bench.runner import run_experiment

from _common import (
    load_or_build,
    print_summary,
    resolve_backend,
    shrink_for_quick,
)

# (config stem, level, design-aware?, dataset list) for the four ladder levels.
_LEVELS = [
    ("level1_kernels", Level.KERNEL, False, None),
    ("level2_components", Level.COMPONENT, True, None),
    ("level3_small_e2e", Level.SMALL_E2E, True,
     ["synthetic", "scifact", "nfcorpus", "fiqa"]),
    ("level4_large", Level.LARGE, True,
     ["synthetic", "scifact", "nfcorpus", "fiqa", "msmarco", "nq", "hotpotqa"]),
]


def _run_one(stem, level, design_aware, datasets, args) -> List[MeasurementRecord]:
    config = load_or_build(stem, level, designs_for_level=design_aware,
                           datasets=datasets, repeats=3)
    config.backends = resolve_backend(args.backend)
    config.output_dir = args.out
    if args.quick:
        config = shrink_for_quick(config, max_workloads=2, max_datasets=1, max_repeats=1)
        if design_aware and config.designs:
            config.designs = config.designs[:2]
    records = run_experiment(config)
    print_summary(config, records)
    return records


def emit_reports(records: List[MeasurementRecord], out: str) -> None:
    """Aggregate all records and write the paper's tables + figures (Sec. 6.4)."""
    report_dir = os.path.join(out, "report")
    os.makedirs(report_dir, exist_ok=True)
    fig_dir = os.path.join(report_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    from crag_bench.reporting import (
        conversion_overhead,
        design_comparison_table,
        operator_map_table,
        pareto_latency_utility,
        results_table,
        scaling_curves,
        summarize,
        to_dataframe,
    )
    from crag_bench.utils.io import write_json

    df = to_dataframe(records)
    summary = summarize(df)
    write_json(os.path.join(report_dir, "report_summary.json"),
               summary.to_dict(orient="records") if not summary.empty else [])

    # -- LaTeX tables --------------------------------------------------------------
    operator_map_table(out=os.path.join(report_dir, "table_operator_map.tex"))
    design_comparison_table(df, out=os.path.join(report_dir, "table_design_comparison.tex"))
    levels = sorted(df["level"].unique()) if ("level" in df.columns and not df.empty) else []
    for lvl in levels:
        results_table(df, lvl, out=os.path.join(report_dir, f"table_{lvl}.tex"))

    # -- figures -------------------------------------------------------------------
    scaling_curves(df, x="wl_D", out=os.path.join(fig_dir, "scaling_curves"))
    pareto_latency_utility(df, out=os.path.join(fig_dir, "pareto_latency_utility"))
    conversion_overhead(df, out=os.path.join(fig_dir, "conversion_overhead"))

    print(f"[report] {len(records)} records -> {report_dir}")
    print(f"[report] tables: table_operator_map.tex, table_design_comparison.tex, "
          f"{len(levels)} per-level tables")
    print(f"[report] figures in {fig_dir}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Run all four levels then emit tables + figures (Sec. 6).")
    parser.add_argument("--backend", default="auto",
                        help="auto|cost_model|numpy|tenseal|openfhe|concrete")
    parser.add_argument("--out", default="results", help="output directory")
    parser.add_argument("--quick", action="store_true",
                        help="shrink every level for a fast end-to-end smoke run")
    args = parser.parse_args(argv)

    all_records: List[MeasurementRecord] = []
    for stem, level, design_aware, datasets in _LEVELS:
        all_records.extend(_run_one(stem, level, design_aware, datasets, args))

    emit_reports(all_records, args.out)
    print(f"[run_all] total {len(all_records)} records across {len(_LEVELS)} levels")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
