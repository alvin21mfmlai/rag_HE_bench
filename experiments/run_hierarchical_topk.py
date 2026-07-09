"""Evaluate the hierarchical CKKS->TFHE top-k operator (paper Sec. 5/6 novelty).

Produces the numbers for the paper's hierarchical-top-k table and prose:

  (A) Real corpora (BEIR five + MS MARCO/NQ 20K): per-dataset flat-TFHE vs hierarchical
      s3 cost (modeled), empirical agreement over the full query set (honest clear model),
      band-size / overflow statistics, and the e2e effect on the proposed design.
  (B) |D| scaling of the s3 stage alone (synthetic scores, cost model), incl. the
      break-even point where the hierarchical pre-screen starts to pay off.

    python experiments/run_hierarchical_topk.py --out results/hierarchical
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from crag_bench.backends.registry import build_bundle
from crag_bench.components import run_component
from crag_bench.components.topk import _hier_params, _hierarchical_resolved_topk
from crag_bench.config.presets import make_designs, make_hierarchical_design
from crag_bench.config.schema import BackendKind, BackendSelection, Workload
from crag_bench.crypto_params.security import resolve_security
from crag_bench.datasets import load_dataset
from crag_bench.metrics.utility_metrics import topk_set_agreement
from crag_bench.pipeline import ConfidentialRAGPipeline
from crag_bench.utils.io import ensure_dir, write_json

DATASETS = ("scifact", "nfcorpus", "fiqa", "arguana", "scidocs")
K = 10


def _bundles():
    sec = resolve_security(128, mult_depth=24, enable_bootstrap=True)
    cm = build_bundle(BackendSelection(BackendKind.COST_MODEL, BackendKind.COST_MODEL,
                                       BackendKind.COST_MODEL), sec, label="cost_model")
    return sec, cm


def real_corpora(out: dict) -> None:
    """(A) Per-dataset s3 cost + full-query-set agreement + band stats + e2e effect."""
    sec, cm = _bundles()
    wl_e2e = Workload(D=1000, d=384, k=K, T_max=256, L_max=32, b=1, lam=128,
                      hidden=768, layers=12, heads=12, vocab=30522, vocab_subset=256,
                      name="e2e_hier")
    rows = []
    for name in DATASETS + ("msmarco", "nq"):
        if name in ("msmarco", "nq"):
            sys.path.insert(0, os.path.join(_ROOT, "scripts"))
            from prefetch_large_datasets import load_cached_dataset
            ds = load_cached_dataset(name)
        else:
            ds = load_dataset(name, max_docs=1000, seed=0, embed=True)
        De, Qe = np.asarray(ds.doc_emb, float), np.asarray(ds.query_emb, float)
        D_eff = ds.num_docs

        # -- s3 cost on a representative query (modeled, full pool) -------------------
        s = De @ Qe[0]
        flat = run_component("topk", cm, wl_e2e, scores=s, k=K,
                             design_scheme="tfhe", repeats=1, warmup=0)
        hier = run_component("topk", cm, wl_e2e, scores=s, k=K,
                             design_scheme="hybrid", repeats=1, warmup=0)

        # -- honest agreement + band stats over the FULL query set --------------------
        agrs, bands, overflow_q = [], [], 0
        for qi in range(Qe.shape[0]):
            sq = De @ Qe[qi]
            true_idx = np.sort(np.argsort(-sq, kind="stable")[:K])
            sel, st = _hierarchical_resolved_topk(sq, K)
            agrs.append(topk_set_agreement(sel.tolist(), true_idx.tolist()))
            bands.append(st["band_size"])
            overflow_q += 1 if st["overflow"] > 0 else 0
        b_max, delta_abs, rounds = _hier_params(K, D_eff)
        rows.append({
            "dataset": name, "D_eff": D_eff, "n_queries": int(Qe.shape[0]),
            "flat_s3_s": flat.latency_s, "flat_pbs": flat.extra["pbs"],
            "hier_s3_s": hier.latency_s, "hier_pbs": hier.extra["pbs"],
            "speedup": flat.latency_s / hier.latency_s,
            "agreement": float(np.mean(agrs)),
            "band_mean": float(np.mean(bands)), "band_p95": float(np.percentile(bands, 95)),
            "b_max": b_max, "overflow_query_frac": overflow_q / max(1, Qe.shape[0]),
        })
        r = rows[-1]
        print(f"{name:9s} |D|={D_eff:6d} flat={r['flat_s3_s']:8.2f}s/{r['flat_pbs']:6d}PBS  "
              f"hier={r['hier_s3_s']:6.2f}s/{r['hier_pbs']:4d}PBS  x{r['speedup']:5.1f}  "
              f"agr={r['agreement']:.3f}  band(mean/p95)={r['band_mean']:.0f}/{r['band_p95']:.0f} "
              f"(Bmax={r['b_max']}, ovf {100*r['overflow_query_frac']:.0f}% of queries)")
    out["real_corpora"] = rows

    # -- e2e effect on MS MARCO-20K (proposed vs proposed+hierarchical) ---------------
    from prefetch_large_datasets import load_cached_dataset
    ds = load_cached_dataset("msmarco")
    wl = Workload(D=ds.num_docs, d=384, k=K, T_max=256, L_max=32, b=1, lam=128,
                  hidden=768, layers=12, heads=12, vocab=30522, vocab_subset=256,
                  name="e2e_msmarco_hier")
    e2e = {}
    for label, design in (("tfhe_assisted", make_designs()["tfhe_assisted"]),
                          ("tfhe_assisted_h", make_hierarchical_design())):
        rec = ConfidentialRAGPipeline(cm, design, dataset=ds).run(wl, repeats=1, warmup=0)
        s3 = next(s for s in rec.crypto.stages if s.stage == "s3_topk")
        e2e[label] = {"e2e_s": rec.crypto.e2e_latency_s, "s3_s": s3.latency_s,
                      "pbs": rec.crypto.total_pbs, "conv": rec.crypto.total_conversions,
                      "topk_agreement": rec.utility.topk_agreement}
        print(f"e2e msmarco-20K {label:16s}: e2e={e2e[label]['e2e_s']:.1f}s  "
              f"s3={e2e[label]['s3_s']:.1f}s  pbs={e2e[label]['pbs']}  "
              f"agr={e2e[label]['topk_agreement']}")
    out["e2e_msmarco"] = e2e


def d_scaling(out: dict) -> None:
    """(B) s3-only |D| scaling incl. the hierarchical break-even (synthetic scores)."""
    sec, cm = _bundles()
    wl = Workload(D=1000, d=384, k=K, T_max=256, L_max=32)
    rows = []
    for D in (100, 300, 1000, 3000, 10_000, 100_000, 1_000_000):
        g = np.random.default_rng(D)
        s = np.clip(g.normal(0.3, 0.15, D), -1, 1)
        flat = run_component("topk", cm, wl, scores=s, k=K,
                             design_scheme="tfhe", repeats=1, warmup=0)
        hier = run_component("topk", cm, wl, scores=s, k=K,
                             design_scheme="hybrid", repeats=1, warmup=0)
        rows.append({"D": D, "flat_s": flat.latency_s, "hier_s": hier.latency_s,
                     "flat_pbs": flat.extra["pbs"], "hier_pbs": hier.extra["pbs"],
                     "speedup": flat.latency_s / hier.latency_s})
        print(f"D={D:8d}  flat={flat.latency_s:9.2f}s  hier={hier.latency_s:7.2f}s  "
              f"x{rows[-1]['speedup']:6.1f}   (PBS {flat.extra['pbs']} -> {hier.extra['pbs']})")
    out["d_scaling"] = rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/hierarchical")
    args = ap.parse_args(argv)
    ensure_dir(args.out)
    out: dict = {}
    print("== (A) real corpora ==")
    real_corpora(out)
    print("\n== (B) |D| scaling of s3 ==")
    d_scaling(out)
    write_json(os.path.join(args.out, "hierarchical_results.json"), out)
    print(f"\nwrote {args.out}/hierarchical_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
