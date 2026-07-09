"""Level-3 end-to-end on REAL retrieval corpora (refinement #1).

Runs the confidential-RAG pipeline over real BEIR corpora (with real dense embeddings:
sentence-transformers MiniLM when torch is available, else the torch-free scikit-learn LSA
encoder) so the utility metrics (recall@k / nDCG@k / MRR) are genuine, not synthetic. The
crypto/systems cost is modeled (cost_model) and the CKKS numerical fidelity is measured on
the numpy oracle; both share the same real retrieval, so recall is identical across designs
and backends (it is plaintext retrieval) while the FHE cost differs per design.

Datasets: synthetic (control) + scifact, nfcorpus, fiqa, arguana, scidocs (BEIR small).
MS MARCO / NQ are intentionally excluded here: their relevant passages are scattered across
millions of documents, so a clean subsample needs the full multi-GB corpus download — see
docs/REPRODUCIBILITY.md for the HPC recipe.

    python experiments/run_level3_real.py --out results/level3_real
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

from crag_bench.config.presets import make_designs
from crag_bench.config.schema import (BackendKind, BackendSelection, ExperimentConfig,
                                       Level, RunControl, Workload)
from crag_bench.metrics import MeasurementRecord
from crag_bench.runner import run_experiment

REAL_DATASETS = ["synthetic", "scifact", "nfcorpus", "fiqa", "arguana", "scidocs"]


def _workloads(quick: bool) -> list:
    # d=384 matches the MiniLM / LSA embedding dimension; k=10 for recall@10 reporting.
    small = Workload(D=1000, d=384, k=10, T_max=256, L_max=32, b=1, lam=128,
                     hidden=768, layers=12, heads=12, vocab=30522, vocab_subset=256,
                     name="e2e_real")
    if quick:
        return [Workload(D=300, d=384, k=10, T_max=128, L_max=16, hidden=384, layers=6,
                         vocab_subset=128, name="e2e_real_quick")]
    return [small]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Level-3 e2e on real BEIR corpora.")
    ap.add_argument("--out", default="results/level3_real")
    ap.add_argument("--datasets", default=",".join(REAL_DATASETS),
                    help="comma-separated dataset ids")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    designs = list(make_designs().values())
    workloads = _workloads(args.quick)
    all_records: List[MeasurementRecord] = []
    for backend in (BackendKind.COST_MODEL, BackendKind.NUMPY):
        cfg = ExperimentConfig(
            name=f"level3_real__{backend.value}", level=Level.SMALL_E2E,
            backends=BackendSelection(backend, backend, backend),
            designs=designs, workloads=workloads, datasets=datasets,
            control=RunControl(repeats=1, warmup=1, seed=1234), output_dir=args.out)
        recs = run_experiment(cfg)
        all_records.extend(recs)
        print(f"[{backend.value}] {len(recs)} records")

    _emit(all_records, args.out)
    print(f"\n[run_level3_real] {len(all_records)} records -> {args.out}")
    return 0


def _emit(records: List[MeasurementRecord], out: str) -> None:
    """Recall-per-dataset table + the standard design-comparison/figures (Sec. 6.4)."""
    from crag_bench.reporting import (conversion_overhead, design_comparison_table,
                                      pareto_latency_utility, summarize, to_dataframe)
    from crag_bench.reporting.tables import _fmt, _wrap_table, tex_escape
    from crag_bench.utils.io import write_json

    rep = os.path.join(out, "report")
    os.makedirs(os.path.join(rep, "figures"), exist_ok=True)
    df = to_dataframe(records)
    write_json(os.path.join(rep, "report_summary.json"),
               summarize(df).to_dict(orient="records") if not df.empty else [])

    # Real-retrieval-quality table: one row per dataset (recall is design-independent).
    rows = []
    if not df.empty:
        nb = df[df["backend"].astype(str).str.startswith("numpy")]
        src = nb if not nb.empty else df
        for ds in sorted(src["dataset"].astype(str).unique()):
            d = src[src["dataset"].astype(str) == ds]

            def med(col):
                import pandas as pd
                s = pd.to_numeric(d[col], errors="coerce").dropna() if col in d.columns else None
                return float(s.median()) if s is not None and len(s) else None
            rows.append("    " + " & ".join([
                tex_escape(ds),
                _fmt(int(med("wl_D")) if med("wl_D") else None),
                _fmt(med("util_recall_at_k")), _fmt(med("util_ndcg_at_k")),
                _fmt(med("util_mrr")), _fmt(med("util_topk_agreement")),
                _fmt(med("util_score_max_abs_err")),
            ]) + r" \\")
    header = (r"\textbf{Dataset} & \textbf{|D|} & \textbf{Recall@k} & \textbf{nDCG@k} & "
              r"\textbf{MRR} & \textbf{Top-k agr.} & \textbf{CKKS err}")
    tex = _wrap_table("\n".join(rows) or "    \\multicolumn{7}{c}{no data} \\\\",
                      col_spec="lrrrrrr", header=header,
                      caption=("Level-3 end-to-end retrieval quality on real BEIR corpora "
                               "(real dense embeddings). Recall is plaintext and identical "
                               "across designs; encrypted top-k agreement vs.\\ plaintext and "
                               "CKKS numerical error are reported (Sec. 6.3)."),
                      label="tab:level3-real")
    with open(os.path.join(rep, "table_level3_real_recall.tex"), "w", encoding="utf-8") as f:
        f.write(tex)

    design_comparison_table(df, level="level3_small_e2e",
                            out=os.path.join(rep, "table_design_comparison_real.tex"))
    pareto_latency_utility(df, out=os.path.join(rep, "figures", "pareto_real"))
    conversion_overhead(df, out=os.path.join(rep, "figures", "conversion_overhead_real"))
    print(f"[report] tables + figures -> {rep}")
    print("\n" + tex)


if __name__ == "__main__":
    raise SystemExit(main())
