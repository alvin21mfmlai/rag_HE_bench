"""Render the crag_bench architecture / data-flow figure (PDF + PNG).

Top half  : the software data-flow  Inputs -> Backend abstraction -> benchmark ladder ->
            metrics -> reports.
Bottom half: the confidential-RAG pipeline (the proposed tfhe_assisted placement) that
            Level 3 executes, with CKKS (blue) / TFHE (orange) stages and the CKKS<->TFHE
            conversion boundaries.

Run:  python scripts/make_architecture_figure.py
Out:  docs/architecture.pdf , docs/architecture.png
Matches the visual style of make_threat_model_figure.py.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

fig, ax = plt.subplots(figsize=(9.6, 6.4))
ax.set_xlim(0, 100)
ax.set_ylim(0, 70)
ax.axis("off")

blue = "#1f5fbf"; blue_fill = "#eaf2ff"
orange = "#df6b21"; orange_fill = "#fff0e4"
green = "#2e7d32"; green_fill = "#ecf7ec"
gray = "#444444"; gray_fill = "#f3f3f3"
purple = "#7b4fa2"; purple_fill = "#f5effa"
red = "#c62828"


def box(x, y, w, h, text="", fc="white", ec=gray, lw=0.9, ls="-", fs=5.0,
        weight="normal", color="black", ha="center", va="center", radius=1.2, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                 boxstyle=f"round,pad=0.18,rounding_size={radius}",
                 linewidth=lw, edgecolor=ec, facecolor=fc, linestyle=ls, zorder=z))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha=ha, va=va, fontsize=fs,
                weight=weight, color=color, zorder=z + 1, linespacing=1.12)


def title(x, y, text, color="black", fs=5.4):
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, weight="bold", color=color)


def arrow(x1, y1, x2, y2, color=gray, lw=1.1, ms=9, ls="-", z=4, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=ms,
                 linewidth=lw, color=color, linestyle=ls, zorder=z,
                 connectionstyle=f"arc3,rad={rad}"))


# ---- Title -------------------------------------------------------------------------
ax.text(50, 67.2, "crag_bench — architecture and data flow",
        ha="center", va="center", fontsize=9.2, weight="bold")
ax.text(50, 64.2, "Stage-aware CKKS/TFHE co-design and benchmarking for confidential RAG inference",
        ha="center", va="center", fontsize=5.6, style="italic", color="0.35")

# ====================================================================================
# TOP HALF — software data flow (Inputs -> Backends -> Ladder -> Metrics -> Reports)
# ====================================================================================
row_y, row_h = 38.0, 23.0

# 1) Inputs / config -----------------------------------------------------------------
box(1.5, row_y, 17.5, row_h, "", fc=green_fill, ec=green, lw=1.0, ls=(0, (4, 3)), radius=1.6)
title(10.2, row_y + row_h - 1.8, "Inputs / config", green, 5.4)
ax.text(2.6, row_y + row_h - 4.6,
        "Workload  $B$=(|D|,d,k,\n$T_{max}$,$L_{max}$,b,$\\lambda$)\n\n"
        "Designs:  ckks_only,\n  tfhe_assisted,\n  alt_hybrid, tfhe_only\n\n"
        "Datasets: BEIR, MS MARCO,\n  NQ, synthetic\n\n"
        "Security: $\\lambda\\!\\to\\!$ N, LWE dim",
        ha="left", va="top", fontsize=4.5, linespacing=1.3)

# 2) Backend abstraction -------------------------------------------------------------
box(22.0, row_y, 24.5, row_h, "", fc="white", ec=gray, lw=1.0, radius=1.4)
title(34.2, row_y + row_h - 1.8, "Backend abstraction", gray, 5.4)
ax.text(34.2, row_y + row_h - 4.2, "uniform op-counting", ha="center", va="center",
        fontsize=4.3, style="italic", color="0.4")
box(23.4, row_y + 11.0, 6.4, 5.6, "CKKS\narith.", fc=blue_fill, ec=blue, lw=0.8, fs=4.4,
    weight="bold", color=blue, radius=0.8)
box(30.3, row_y + 11.0, 6.4, 5.6, "TFHE\ncontrol", fc=orange_fill, ec=orange, lw=0.8, fs=4.4,
    weight="bold", color=orange, radius=0.8)
box(37.2, row_y + 11.0, 7.7, 5.6, "Conv.\nboundary", fc=gray_fill, ec=gray, lw=0.8, fs=4.4,
    weight="bold", color=gray, radius=0.8)
ax.text(34.2, row_y + 8.2,
        "3 families:\ncost_model (modeled) · numpy (oracle)\nreal: TenSEAL / OpenFHE / Concrete",
        ha="center", va="center", fontsize=4.2, linespacing=1.25)
ax.text(34.2, row_y + 3.0,
        "OpCounter: rotations · mults · rescales\nbootstraps · PBS · conversions",
        ha="center", va="center", fontsize=4.2, linespacing=1.25, color="0.25")

# 3) Benchmark ladder ----------------------------------------------------------------
box(49.5, row_y, 19.5, row_h, "", fc="white", ec=gray, lw=1.0, radius=1.4)
title(59.2, row_y + row_h - 1.8, "Benchmark ladder", gray, 5.4)
ladder = [
    ("L1  Kernels", "12 isolated operators", blue_fill, blue),
    ("L2  Components", "5 RAG components", orange_fill, orange),
    ("L3  Small e2e", "full pipeline, measured", green_fill, green),
    ("L4  Large", "analytical, extrapolated", purple_fill, purple),
]
ly = row_y + 14.6
for lab, sub, fc, ec in ladder:
    box(50.6, ly, 17.3, 3.7, "", fc=fc, ec=ec, lw=0.8, radius=0.7)
    ax.text(51.5, ly + 2.45, lab, ha="left", va="center", fontsize=4.5, weight="bold", color=ec)
    ax.text(51.5, ly + 1.05, sub, ha="left", va="center", fontsize=3.8, color="0.3")
    ly -= 4.55
for i in range(3):
    yy = row_y + 14.6 - i * 4.55
    arrow(59.2, yy, 59.2, yy - 0.85, color="0.5", lw=0.8, ms=6)

# 4) Metrics + reports ---------------------------------------------------------------
box(72.0, row_y, 26.5, row_h, "", fc="white", ec=gray, lw=1.0, radius=1.4)
title(85.2, row_y + row_h - 1.8, "Metrics  →  reports", gray, 5.4)
box(73.2, row_y + 13.8, 24.1, 5.2, "", fc=gray_fill, ec=gray, lw=0.7, radius=0.7)
ax.text(85.2, row_y + 16.3, "MeasurementRecord", ha="center", va="center",
        fontsize=4.6, weight="bold")
ax.text(85.2, row_y + 14.6,
        "G1 leakage · G2 crypto/systems · G3 utility\nflags: is_real_fhe / modeled / extrapolated",
        ha="center", va="center", fontsize=3.9, linespacing=1.2)
ax.text(73.6, row_y + 11.2,
        "G1  protected assets, $L_{base}$, conversions,\n      secret-branch neutralization",
        ha="left", va="top", fontsize=3.8, linespacing=1.2)
ax.text(73.6, row_y + 7.7,
        "G2  e2e/per-stage latency, throughput, memory,\n      key bytes, rot/mul/rescale/boot/PBS/conv",
        ha="left", va="top", fontsize=3.8, linespacing=1.2)
ax.text(73.6, row_y + 4.2,
        "G3  recall@k, nDCG, MRR, top-k/token agreement,\n      Kendall-$\\tau$, CKKS error",
        ha="left", va="top", fontsize=3.8, linespacing=1.2)
box(73.2, row_y + 0.4, 24.1, 2.4, "JSONL/CSV  →  LaTeX tables + figures (PDF/PNG)",
    fc="white", ec=purple, lw=0.8, fs=3.9, color=purple, radius=0.6)

# main left->right arrows
for x1, x2 in [(19.0, 22.0), (46.5, 49.5), (69.0, 72.0)]:
    arrow(x1, row_y + row_h / 2, x2, row_y + row_h / 2, color=gray, lw=1.3, ms=10)

# ====================================================================================
# BOTTOM HALF — the 6-stage confidential-RAG pipeline (proposed placement)
# ====================================================================================
py = 9.5
ax.add_patch(FancyBboxPatch((1.5, 4.2), 97.0, 24.0,
             boxstyle="round,pad=0.2,rounding_size=1.6", linewidth=1.0,
             edgecolor="0.6", facecolor="#fbfbfb", linestyle="-", zorder=0))
ax.text(50, 26.2,
        "Confidential RAG pipeline  —  Level 3 executes this (proposed tfhe_assisted placement)",
        ha="center", va="center", fontsize=5.6, weight="bold")
# connector from L3 ladder box down into the pipeline band
arrow(59.2, row_y + 0.2, 50.0, 28.2, color=green, lw=1.0, ms=7, ls=(0, (3, 2)), rad=-0.1)

# trusted client (encrypt)
box(2.6, py - 0.5, 8.4, 9.0, "Client\nEncrypt\n$x,D,sk$", fc=green_fill, ec=green, lw=0.9,
    fs=4.4, weight="bold", color=green, radius=1.0)

stages = [
    ("s1\nquery\nembed", blue_fill, blue, "CKKS"),
    ("s2\nsimilarity", blue_fill, blue, "CKKS"),
    ("s3\ntop-$k$", orange_fill, orange, "TFHE"),
    ("s4\ncontext", orange_fill, orange, "TFHE"),
    ("s5\ngeneration", blue_fill, blue, "CKKS"),
    ("s6\ntoken\ncontrol", orange_fill, orange, "TFHE"),
]
x0, w, gap = 13.5, 11.6, 1.7
centers = []
for i, (lab, fc, ec, tag) in enumerate(stages):
    x = x0 + i * (w + gap)
    box(x, py, w, 8.0, "", fc=fc, ec=ec, lw=0.95, radius=0.9)
    ax.text(x + w / 2, py + 5.6, lab, ha="center", va="center", fontsize=4.5,
            weight="bold", linespacing=1.0)
    box(x + w / 2 - 3.0, py + 0.7, 6.0, 2.1, tag, fc=ec, ec=ec, lw=0, fs=4.2,
        weight="bold", color="white", radius=0.5, z=5)
    centers.append((x, x + w))

# flow arrows + conversion-boundary markers (s2->s3, s4->s5, s5->s6)
conv_pairs = {(1, 2), (3, 4), (4, 5)}
arrow(11.2, py + 4.0, 13.5, py + 4.0, color=gray, lw=1.0, ms=8)
for i in range(len(stages) - 1):
    xa = centers[i][1]; xb = centers[i + 1][0]
    if i in conv_pairs:
        midx = (xa + xb) / 2
        ax.add_patch(plt.Circle((midx, py + 4.0), 1.15, facecolor="white",
                     edgecolor=red, linewidth=1.0, zorder=6))
        ax.text(midx, py + 4.0, "⇄", ha="center", va="center", fontsize=5.0,
                color=red, zorder=7, weight="bold")
        arrow(xa, py + 4.0, midx - 1.2, py + 4.0, color=gray, lw=1.0, ms=7)
        arrow(midx + 1.2, py + 4.0, xb, py + 4.0, color=gray, lw=1.0, ms=7)
    else:
        arrow(xa, py + 4.0, xb, py + 4.0, color=gray, lw=1.0, ms=8)

# trusted client (decrypt)
box(89.0, py - 0.5, 8.4, 9.0, "Client\nDecrypt\n$y$", fc=green_fill, ec=green, lw=0.9,
    fs=4.4, weight="bold", color=green, radius=1.0)
arrow(centers[-1][1], py + 4.0, 89.0, py + 4.0, color=gray, lw=1.0, ms=8)

# legend
ax.text(50, 5.6,
        "blue = CKKS arithmetic   ·   orange = TFHE control   ·   "
        "red $\\rightleftarrows$ = CKKS$\\leftrightarrow$TFHE conversion boundary   ·   "
        "green = trusted client",
        ha="center", va="center", fontsize=4.4, style="italic", color="0.3")

plt.tight_layout(pad=0.3)
out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs")
os.makedirs(out_dir, exist_ok=True)
fig.savefig(os.path.join(out_dir, "architecture.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(out_dir, "architecture.png"), bbox_inches="tight", dpi=300)
print("wrote", os.path.join(out_dir, "architecture.pdf"), "and .png")
