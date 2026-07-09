"""Regenerate the paper's three result figures from the current records.

Produces (into --out, default the paper source figures/ dir):
  benchmark_stage_breakdown.{pdf,png}  -- per-stage bars, TFHE-assisted MS MARCO-20K,
                                          with per-bar fidelity annotations (M3 fix)
  benchmark_pareto.{pdf,png}           -- Level-3 latency vs top-k agreement, real BEIR
  benchmark_scaling_corpus.{pdf,png}   -- Level-4 |D| sweep (subtitle: modeled bases)

Styles replicate the 2Jul26 draft figures; values come from results/level3_real,
results/level3_real_large, and results/first (post must-fix rerun).
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BEIR = ("scifact", "nfcorpus", "fiqa", "arguana", "scidocs")
COLORS = {"tfhe_assisted": "#1f77b4", "ckks_only": "#ff7f0e",
          "alt_hybrid": "#7f7f7f", "tfhe_only": "#d62728"}
MARKERS = {"tfhe_assisted": "s", "ckks_only": "o", "alt_hybrid": "^", "tfhe_only": "D"}
PRETTY = {"tfhe_assisted": "TFHE-assisted", "ckks_only": "CKKS-only",
          "alt_hybrid": "Alt. hybrid", "tfhe_only": "TFHE-only"}


def load(d):
    out = []
    for p in sorted(glob.glob(os.path.join(ROOT, d, "**", "records.jsonl"), recursive=True)):
        for line in open(p, encoding="utf-8"):
            if line.strip():
                out.append(json.loads(line))
    return out


base = lambda r: str(r.get("dataset", "")).split("[")[0]
is_cm = lambda r: str(r.get("backend_label", "")).startswith("cost_model")
is_np = lambda r: str(r.get("backend_label", "")).startswith("numpy")


def _save(fig, out_dir, stem):
    for ext in (".pdf", ".png"):
        fig.savefig(os.path.join(out_dir, stem + ext), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {stem}.pdf/.png")


def fmt_secs(v):
    return f"{v/60:.1f}m" if v >= 60 else (f"{v:.2f}s" if v < 1 else f"{v:.1f}s")


# ---------------------------------------------------------------- stage breakdown
def stage_breakdown(large, out_dir):
    rec = next(r for r in large if base(r) == "msmarco" and is_cm(r)
               and r["design"] == "tfhe_assisted")
    stages, conv = {}, 0.0
    for s in rec["crypto"]["stages"]:
        nm = s.get("stage", "")
        if nm.startswith("conv_"):
            conv += s.get("latency_s", 0.0)
        else:
            stages[nm] = s.get("latency_s", 0.0)
    labels = [
        ("s1 query embed\n(256-row sample)", stages["s1_query_embed"], "#1f77b4"),
        ("s2 similarity\n(256-row sample)", stages["s2_similarity"], "#1f77b4"),
        ("s3 top-k\n(full 20K pool)", stages["s3_topk"], "#ff7f0e"),
        ("s4 context", stages["s4_context"], "#ff7f0e"),
        ("s5 generation\n(8x128 tile, 1 step)", stages["s5_generation"], "#1f77b4"),
        ("s6 token control\n(1 round)", stages["s6_token_control"], "#ff7f0e"),
        ("3 conversions", conv, "#d62728"),
    ]
    fig, ax = plt.subplots(figsize=(10.6, 5.8))
    ys = range(len(labels) - 1, -1, -1)
    for y, (lab, val, color) in zip(ys, labels):
        ax.barh(y, val, height=0.62, color=color, edgecolor="black", linewidth=0.8)
        ax.text(val + 2.2, y, fmt_secs(val), va="center", fontsize=13)
    ax.set_yticks(list(ys))
    ax.set_yticklabels([l for l, _, _ in labels], fontsize=13)
    ax.set_xlabel("Modeled latency (s)", fontsize=15)
    ax.set_title("Stage breakdown for TFHE-assisted MS MARCO-20K run "
                 "(bounded Level-3 fidelity)", fontsize=16)
    ax.set_xlim(0, max(v for _, v, _ in labels) * 1.10)
    ax.grid(axis="x", linestyle=":", alpha=0.6)
    ax.text(0.98, 0.04, "blue=CKKS, orange=TFHE, red=CKKS↔TFHE conversion",
            transform=ax.transAxes, ha="right", fontsize=12.5)
    fig.tight_layout()
    _save(fig, out_dir, "benchmark_stage_breakdown")


# ---------------------------------------------------------------- pareto
def pareto(recs, out_dir):
    fig, ax = plt.subplots(figsize=(10.6, 5.6))
    for design in ("alt_hybrid", "ckks_only", "tfhe_assisted", "tfhe_only"):
        pts = []
        for ds in BEIR:
            lat = [r["crypto"]["e2e_latency_s"] for r in recs
                   if r["design"] == design and is_cm(r) and base(r) == ds]
            agr = [r["utility"].get("topk_agreement") for r in recs
                   if r["design"] == design and is_np(r) and base(r) == ds]
            if lat and agr and agr[0] is not None:
                pts.append((lat[0], agr[0]))
        if not pts:
            continue
        xs, ys_ = zip(*pts)
        ax.scatter(xs, ys_, s=190, marker=MARKERS[design], color=COLORS[design],
                   edgecolor="black", linewidth=0.9, alpha=0.85, label=PRETTY[design])
        mx, my = sum(xs) / len(xs), sum(ys_) / len(ys_)
        ax.scatter([mx], [my], s=560, marker=MARKERS[design], color=COLORS[design],
                   edgecolor="black", linewidth=2.4, zorder=5)
    ax.set_xscale("log")
    ax.set_ylim(0.93, 1.005)
    ax.set_xlabel("Modeled end-to-end latency (s), log scale", fontsize=15)
    ax.set_ylabel("Top-k agreement vs. plaintext", fontsize=15)
    ax.set_title("Level-3 real-corpus design comparison", fontsize=16)
    ax.grid(True, which="both", linestyle=":", alpha=0.55)
    handles, lbls = ax.get_legend_handles_labels()
    order = sorted(range(len(lbls)), key=lambda i: lbls[i])
    ax.legend([handles[i] for i in order], [lbls[i] for i in order],
              fontsize=13, loc="lower left")
    ax.text(0.98, 0.06, "points = BEIR datasets; large marker = mean",
            transform=ax.transAxes, ha="right", fontsize=12.5)
    fig.tight_layout()
    _save(fig, out_dir, "benchmark_pareto")


# ---------------------------------------------------------------- level-4 scaling
def scaling(first, out_dir):
    l4 = [r for r in first if r.get("level") == "level4_large" and r.get("is_extrapolated")
          and str(r.get("workload", {}).get("name", "")).startswith("large_D")]
    Ds = (10_000, 100_000, 1_000_000)
    fig, ax = plt.subplots(figsize=(10.6, 5.6))
    for design in ("tfhe_assisted", "ckks_only", "alt_hybrid", "tfhe_only"):
        ys_ = []
        for D in Ds:
            rows = [r for r in l4 if r["workload"]["D"] == D and r["design"] == design]
            ys_.append(sum(r["crypto"]["e2e_latency_s"] for r in rows) / len(rows))
        ax.plot(Ds, ys_, marker=MARKERS[design], color=COLORS[design], linewidth=4,
                markersize=13, markeredgecolor="black" if design == "tfhe_only" else None,
                label=PRETTY[design])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Candidate set size |D|", fontsize=15)
    ax.set_ylabel("Composed modeled latency (s), log scale", fontsize=15)
    ax.set_title("Level-4 corpus-size scaling (extrapolated from modeled component bases)",
                 fontsize=16)
    ax.grid(True, which="both", linestyle=":", alpha=0.55)
    ax.legend(fontsize=13, loc="center right")
    ax.text(0.02, 0.04, "D sweep: d=768, k=10, T_max=512, L_max=128, λ=128",
            transform=ax.transAxes, fontsize=13)
    fig.tight_layout()
    _save(fig, out_dir, "benchmark_scaling_corpus")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output figures directory")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    recs = load("results/level3_real")
    large = load("results/level3_real_large")
    first = load("results/first")
    stage_breakdown(large, args.out)
    pareto(recs, args.out)
    scaling(first, args.out)


if __name__ == "__main__":
    main()
