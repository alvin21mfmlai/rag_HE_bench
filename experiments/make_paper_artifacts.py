"""Generate every LaTeX table + figure for the paper from existing results (Sec. 6.4).

Loads all measurement records found under a results directory (every ``records.jsonl`` /
``*.json`` written by the runner, recursively) and emits the full artifact set into
``results/paper_artifacts/`` (override with ``--out``):

Tables (``.tex``):
  * ``table_operator_map.tex``        -- Table 1, default stage -> scheme operator map.
  * ``table_reporting_template.tex``  -- Sec. 6.4 three-group reporting template.
  * ``table_results_<level>.tex``     -- per-level measured results (one per level present).
  * ``table_design_comparison.tex``   -- CKKS-only vs. TFHE-assisted vs. alt-hybrid.

Figures (``.pdf`` + ``.png`` at 300 dpi, under ``figures/``):
  * ``scaling_curves``                -- cost vs. |D| per design.
  * ``breakeven``                     -- design cost curves with crossover marked.
  * ``pareto_latency_utility``        -- latency vs. utility Pareto frontier.
  * ``conversion_overhead``           -- conversion count/time per design.
  * ``per_stage_<design>``            -- per-stage latency breakdown for one e2e record.

Run the levels first (e.g. ``python experiments/run_all.py``), then::

    python experiments/make_paper_artifacts.py --results results --out results/paper_artifacts
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List

# Make the repo root (for ``crag_bench``) and this dir importable regardless of cwd.
_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(_HERE), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def collect_records(results: str) -> List[dict]:
    """Load every record from a results file or recursively under a results directory."""
    from crag_bench.reporting import load_records

    if os.path.isfile(results):
        return load_records(results)
    records: List[dict] = []
    for root, _dirs, files in os.walk(results):
        for fn in files:
            if fn.endswith((".jsonl", ".json")) and fn not in ("summary.json",
                                                               "report_summary.json"):
                records.extend(load_records(os.path.join(root, fn)))
    return records


def _pick_e2e_record(records: List[dict]) -> dict | None:
    """Pick a record that actually has multiple per-stage entries (for the breakdown)."""
    best = None
    best_stages = 0
    for r in records:
        stages = ((r.get("crypto") or {}).get("stages")) or []
        if len(stages) > best_stages:
            best, best_stages = r, len(stages)
    return best if best_stages >= 1 else None


def generate(records: List[dict], out: str) -> dict:
    """Emit all tables + figures into ``out``; return a manifest of written paths."""
    from crag_bench.reporting import (
        benchmark_template_table,
        breakeven_plot,
        conversion_overhead,
        design_comparison_table,
        operator_map_table,
        pareto_latency_utility,
        per_stage_breakdown,
        results_table,
        scaling_curves,
        to_dataframe,
    )

    os.makedirs(out, exist_ok=True)
    fig_dir = os.path.join(out, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    df = to_dataframe(records)
    manifest: dict = {"tables": [], "figures": []}

    def _tab(path: str) -> None:
        manifest["tables"].append(path)

    def _fig(paths: List[str]) -> None:
        manifest["figures"].extend(paths)

    # -- LaTeX tables --------------------------------------------------------------
    _tab(operator_map_table(out=os.path.join(out, "table_operator_map.tex")) and
         os.path.join(out, "table_operator_map.tex"))
    benchmark_template_table(out=os.path.join(out, "table_reporting_template.tex"))
    manifest["tables"].append(os.path.join(out, "table_reporting_template.tex"))
    design_comparison_table(df, out=os.path.join(out, "table_design_comparison.tex"))
    manifest["tables"].append(os.path.join(out, "table_design_comparison.tex"))

    levels = sorted(df["level"].unique()) if ("level" in df.columns and not df.empty) else []
    for lvl in levels:
        p = os.path.join(out, f"table_results_{lvl}.tex")
        results_table(df, lvl, out=p)
        manifest["tables"].append(p)

    # -- figures -------------------------------------------------------------------
    _fig(scaling_curves(df, x="wl_D", out=os.path.join(fig_dir, "scaling_curves")))
    _fig(breakeven_plot(df, x="wl_D", out=os.path.join(fig_dir, "breakeven")))
    _fig(pareto_latency_utility(df, out=os.path.join(fig_dir, "pareto_latency_utility")))
    _fig(conversion_overhead(df, out=os.path.join(fig_dir, "conversion_overhead")))

    e2e = _pick_e2e_record(records)
    if e2e is not None:
        design = e2e.get("design", "record")
        _fig(per_stage_breakdown(
            e2e, out=os.path.join(fig_dir, f"per_stage_{design}")))

    # Drop any accidental None from the table list.
    manifest["tables"] = [p for p in manifest["tables"] if p]
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate every LaTeX table + figure for the paper (Sec. 6.4).")
    parser.add_argument("--results", default="results",
                        help="results directory or a records.jsonl/json file")
    parser.add_argument("--out", default=os.path.join("results", "paper_artifacts"),
                        help="output directory for tables + figures")
    args = parser.parse_args(argv)

    records = collect_records(args.results)
    if not records:
        print(f"no records found under {args.results!r}; "
              "run experiments/run_all.py first")
        # Still emit the static (data-independent) tables so the artifact set exists.
    manifest = generate(records, args.out)
    print(f"[artifacts] {len(records)} records -> {args.out}")
    print(f"[artifacts] {len(manifest['tables'])} tables, "
          f"{len(manifest['figures'])} figure files")
    for p in manifest["tables"]:
        print(f"  table  {p}")
    for p in manifest["figures"]:
        print(f"  figure {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
