"""Matplotlib figure generation for the paper (Sec. 6, Figs.).

All plots use the non-interactive ``Agg`` backend (no display required) and are saved at
300 dpi in **both** ``.pdf`` (vector, for the camera-ready) and ``.png`` (raster, for quick
inspection) under ``results/figures/`` by default. Every function:

* accepts the flat DataFrame from :func:`crag_bench.reporting.aggregate.to_dataframe`
  (except :func:`per_stage_breakdown`, which takes a single record), and
* tolerates empty / tiny / single-point inputs -- a missing or degenerate frame produces a
  small "no data" placeholder figure rather than raising -- so a partial benchmark run can
  always be reported.

Figures:

* :func:`scaling_curves`        -- cost vs. workload size, one curve per design (Sec. 6).
* :func:`breakeven_plot`        -- two design cost curves with their crossover marked.
* :func:`pareto_latency_utility`-- latency vs. utility scatter / Pareto frontier.
* :func:`per_stage_breakdown`   -- stacked bar of per-stage latency for one record.
* :func:`conversion_overhead`   -- conversion count / time per design.
"""

from __future__ import annotations

import os
from typing import Any, List, Optional, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")  # headless backend: must be set before pyplot import.
import matplotlib.pyplot as plt  # noqa: E402

try:
    import pandas as pd
except Exception:  # pragma: no cover
    pd = None  # type: ignore

from ..metrics.results import MeasurementRecord
from .aggregate import find_break_even

# Default output directory and DPI for all figures (Sec. 6).
FIGURE_DIR = os.path.join("results", "figures")
DPI = 300

# Canonical stage order for the per-stage breakdown.
_STAGE_ORDER = (
    "s1_query_embed", "s2_similarity", "s3_topk",
    "s4_context", "s5_generation", "s6_token_control",
)


# --------------------------------------------------------------------------------------
# Save helper
# --------------------------------------------------------------------------------------
def _save(fig: "plt.Figure", out: Optional[str]) -> List[str]:
    """Save ``fig`` as both .pdf and .png at 300 dpi; return the written paths.

    ``out`` may be a path with or without an extension; the stem is reused for both
    formats. ``None`` falls back to ``results/figures/figure``. The figure is always closed
    to release memory (important when generating many figures in a sweep).
    """
    if not out:
        out = os.path.join(FIGURE_DIR, "figure")
    stem, _ext = os.path.splitext(out)
    parent = os.path.dirname(os.path.abspath(stem)) or "."
    os.makedirs(parent, exist_ok=True)

    paths: List[str] = []
    for ext in (".pdf", ".png"):
        path = stem + ext
        fig.savefig(path, dpi=DPI, bbox_inches="tight")
        paths.append(path)
    plt.close(fig)
    return paths


def _empty_figure(message: str, out: Optional[str]) -> List[str]:
    """Render a small placeholder figure carrying ``message`` (for empty inputs)."""
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.text(0.5, 0.5, message, ha="center", va="center",
            transform=ax.transAxes, fontsize=11, color="0.4")
    ax.set_axis_off()
    return _save(fig, out)


def _numeric(df: "pd.DataFrame", col: str) -> "pd.Series":
    """Return a numeric coercion of ``df[col]`` (NaN where non-numeric)."""
    return pd.to_numeric(df[col], errors="coerce")


def _has(df: "pd.DataFrame", *cols: str) -> bool:
    """True iff ``df`` is a non-empty DataFrame containing all ``cols``."""
    if pd is None or df is None or getattr(df, "empty", True):
        return False
    return all(c in df.columns for c in cols)


# The real placement designs; kernel records carry a non-design label ("n/a" / "") that
# must not appear as a curve/bar in a design-grouped figure.
_REAL_DESIGNS = {"ckks_only", "tfhe_assisted", "alt_hybrid", "tfhe_only"}


def _drop_nondesigns(df: "pd.DataFrame", hue: str) -> "pd.DataFrame":
    """When grouping by design, drop non-design rows (kernels) -- unless that empties the
    frame (a kernel-only frame is left untouched so the caller still renders something)."""
    if (pd is None or df is None or getattr(df, "empty", True)
            or hue != "design" or "design" not in df.columns):
        return df
    filt = df[df["design"].astype(str).isin(_REAL_DESIGNS)]
    return filt if not filt.empty else df


# --------------------------------------------------------------------------------------
# Scaling curves
# --------------------------------------------------------------------------------------
def scaling_curves(
    df: "pd.DataFrame",
    x: str = "wl_D",
    y: str = "e2e_latency_s",
    hue: str = "design",
    *,
    out: Optional[str] = None,
    logx: bool = True,
    logy: bool = True,
    title: Optional[str] = None,
) -> List[str]:
    """Plot cost ``y`` vs. workload size ``x``, one curve per ``hue`` value (Sec. 6).

    Each curve aggregates to the median ``y`` at every distinct ``x`` (robust to repeats).
    Log axes by default (workload sizes span orders of magnitude). Saves .pdf + .png at 300
    dpi. Degenerate inputs (missing columns / empty frame) yield a placeholder figure.
    """
    out = out or os.path.join(FIGURE_DIR, "scaling_curves")
    if not _has(df, x, y):
        return _empty_figure("no data for scaling curves", out)
    df = _drop_nondesigns(df, hue)

    fig, ax = plt.subplots(figsize=(6, 4))
    plotted = 0
    if hue in df.columns:
        groups = list(df.groupby(hue, dropna=False))
    else:
        groups = [("all", df)]

    for name, sub in groups:
        s = sub[[x, y]].copy()
        s[x] = pd.to_numeric(s[x], errors="coerce")
        s[y] = pd.to_numeric(s[y], errors="coerce")
        s = s.dropna()
        if s.empty:
            continue
        curve = s.groupby(x)[y].median().sort_index()
        if curve.empty:
            continue
        ax.plot(curve.index.to_numpy(), curve.to_numpy(),
                marker="o", markersize=4, linewidth=1.6, label=str(name))
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        return _empty_figure("no numeric data for scaling curves", out)

    # Only switch to log scale when all data are positive (avoids matplotlib warnings).
    if logx and (_numeric(df, x) > 0).all():
        ax.set_xscale("log")
    if logy and (_numeric(df, y) > 0).all():
        ax.set_yscale("log")
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(title or f"{y} vs. {x}")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    if plotted > 1 or hue in df.columns:
        ax.legend(title=hue, fontsize=8)
    fig.tight_layout()
    return _save(fig, out)


# --------------------------------------------------------------------------------------
# Break-even plot
# --------------------------------------------------------------------------------------
def breakeven_plot(
    df: "pd.DataFrame",
    x: str = "wl_D",
    cost: str = "e2e_latency_s",
    hue: str = "design",
    *,
    out: Optional[str] = None,
    logx: bool = True,
    logy: bool = True,
    title: Optional[str] = None,
) -> List[str]:
    """Plot per-design cost curves and annotate the break-even crossover(s) (Sec. 5.3).

    Draws one median cost curve per ``hue`` value and marks, with a vertical guide and a
    dot, each crossing point found by :func:`find_break_even`. Saves .pdf + .png at 300 dpi.
    Tolerates empty / single-curve / non-crossing inputs (the crossover annotation is just
    omitted).
    """
    out = out or os.path.join(FIGURE_DIR, "breakeven")
    if not _has(df, x, cost):
        return _empty_figure("no data for break-even plot", out)
    df = _drop_nondesigns(df, hue)

    fig, ax = plt.subplots(figsize=(6, 4))
    groups = list(df.groupby(hue, dropna=False)) if hue in df.columns else [("all", df)]
    plotted = 0
    for name, sub in groups:
        s = sub[[x, cost]].copy()
        s[x] = pd.to_numeric(s[x], errors="coerce")
        s[cost] = pd.to_numeric(s[cost], errors="coerce")
        s = s.dropna()
        if s.empty:
            continue
        curve = s.groupby(x)[cost].median().sort_index()
        if curve.empty:
            continue
        ax.plot(curve.index.to_numpy(), curve.to_numpy(),
                marker="o", markersize=4, linewidth=1.6, label=str(name))
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        return _empty_figure("no numeric data for break-even plot", out)

    # Mark crossovers.
    crossings = find_break_even(df, group_cols=(hue,), x_col=x, cost_col=cost)
    for cr in crossings:
        xb, cb = cr["x_break"], cr["cost_at_break"]
        ax.axvline(xb, color="0.5", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.plot([xb], [cb], marker="*", markersize=12, color="black", zorder=5)
        ax.annotate(f"break-even\nx={xb:.3g}", xy=(xb, cb),
                    xytext=(6, 6), textcoords="offset points", fontsize=7)

    if logx and (_numeric(df, x) > 0).all():
        ax.set_xscale("log")
    if logy and (_numeric(df, cost) > 0).all():
        ax.set_yscale("log")
    ax.set_xlabel(x)
    ax.set_ylabel(cost)
    ax.set_title(title or f"Break-even: {cost} vs. {x}")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend(title=hue, fontsize=8)
    fig.tight_layout()
    return _save(fig, out)


# --------------------------------------------------------------------------------------
# Pareto: latency vs utility
# --------------------------------------------------------------------------------------
def pareto_latency_utility(
    df: "pd.DataFrame",
    latency: str = "e2e_latency_s",
    utility: str = "util_recall_at_k",
    hue: str = "design",
    *,
    out: Optional[str] = None,
    logx: bool = True,
    title: Optional[str] = None,
) -> List[str]:
    """Scatter latency (x) vs. utility (y) per point, with the Pareto frontier traced.

    Lower latency and higher utility are better, so the frontier is the upper-left
    envelope. Points are coloured by ``hue`` (design). The frontier (non-dominated points)
    is drawn as a connected line. Saves .pdf + .png at 300 dpi. Falls back to the first
    available utility column if the requested one is absent, and to a placeholder if no
    utility column exists at all.
    """
    out = out or os.path.join(FIGURE_DIR, "pareto_latency_utility")
    if not _has(df, latency):
        return _empty_figure("no data for Pareto plot", out)

    # Pick a utility column that actually exists / has data.
    util_col = utility if (utility in df.columns) else None
    if util_col is None:
        for cand in ("util_recall_at_k", "util_topk_agreement", "util_token_agreement",
                     "util_ndcg_at_k", "util_score_cosine"):
            if cand in df.columns:
                util_col = cand
                break
    if util_col is None:
        return _empty_figure("no utility column for Pareto plot", out)
    df = _drop_nondesigns(df, hue)

    fig, ax = plt.subplots(figsize=(6, 4))
    groups = list(df.groupby(hue, dropna=False)) if hue in df.columns else [("all", df)]
    all_pts: List[Tuple[float, float]] = []
    plotted = 0
    for name, sub in groups:
        xs = pd.to_numeric(sub[latency], errors="coerce")
        ys = pd.to_numeric(sub[util_col], errors="coerce")
        mask = xs.notna() & ys.notna()
        xs, ys = xs[mask], ys[mask]
        if len(xs) == 0:
            continue
        ax.scatter(xs, ys, s=30, alpha=0.8, label=str(name))
        all_pts.extend(zip(xs.tolist(), ys.tolist()))
        plotted += 1

    if not all_pts:
        plt.close(fig)
        return _empty_figure("no numeric data for Pareto plot", out)

    # Pareto frontier: minimize latency, maximize utility.
    frontier = _pareto_frontier(all_pts)
    if len(frontier) >= 2:
        fx = [p[0] for p in frontier]
        fy = [p[1] for p in frontier]
        ax.plot(fx, fy, color="black", linewidth=1.4, linestyle="-",
                alpha=0.8, label="Pareto frontier", zorder=1)

    if logx and (pd.to_numeric(df[latency], errors="coerce") > 0).all():
        ax.set_xscale("log")
    ax.set_xlabel(latency)
    ax.set_ylabel(util_col)
    ax.set_title(title or f"{util_col} vs. {latency}")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    if plotted >= 1:
        ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, out)


def _pareto_frontier(points: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Non-dominated set minimizing x (latency) and maximizing y (utility).

    Sorted by ascending latency; a point is on the frontier if no cheaper point has at
    least its utility. Returns the frontier sorted by latency.
    """
    pts = sorted(set(points), key=lambda p: (p[0], -p[1]))
    frontier: List[Tuple[float, float]] = []
    best_util = float("-inf")
    for x, y in pts:
        if y > best_util:
            frontier.append((x, y))
            best_util = y
    return frontier


# --------------------------------------------------------------------------------------
# Per-stage breakdown (single record)
# --------------------------------------------------------------------------------------
def per_stage_breakdown(
    record: Union[MeasurementRecord, dict, None],
    *,
    out: Optional[str] = None,
    title: Optional[str] = None,
) -> List[str]:
    """Stacked horizontal bar of per-stage latency for one record (Sec. 6).

    ``record`` is a :class:`MeasurementRecord` or its ``to_dict()`` form. The per-stage
    latencies are read from ``crypto.stages``; each stage is a coloured segment, annotated
    with its placement scheme. A record with no stage data yields a placeholder figure.
    Saves .pdf + .png at 300 dpi.
    """
    out = out or os.path.join(FIGURE_DIR, "per_stage_breakdown")
    stages = _extract_stages(record)
    if not stages:
        return _empty_figure("no per-stage data", out)

    # Order stages canonically; keep any unknown stages after, in arrival order.
    order_index = {s: i for i, s in enumerate(_STAGE_ORDER)}
    stages.sort(key=lambda s: order_index.get(s.get("stage", ""), len(_STAGE_ORDER)))

    labels = [s.get("stage", "?") for s in stages]
    lats = [float(s.get("latency_s", 0.0) or 0.0) for s in stages]
    schemes = [s.get("scheme", "") for s in stages]

    fig, ax = plt.subplots(figsize=(7, 2.4))
    left = 0.0
    cmap = plt.get_cmap("tab10")
    for i, (lab, lat, scheme) in enumerate(zip(labels, lats, schemes)):
        ax.barh(0, lat, left=left, height=0.6, color=cmap(i % 10),
                edgecolor="white", label=f"{lab} ({scheme})" if scheme else lab)
        if lat > 0:
            ax.text(left + lat / 2.0, 0, lab.replace("s", "S", 1),
                    ha="center", va="center", fontsize=6, color="white", rotation=0)
        left += lat

    total = sum(lats)
    ax.set_xlim(0, max(total, 1e-9) * 1.02)
    ax.set_yticks([])
    ax.set_xlabel("latency (s)")
    design = _record_field(record, "design", "")
    ax.set_title(title or (f"Per-stage latency"
                           + (f" -- {design}" if design else "")
                           + f" (total {total:.3g}s)"))
    ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.35))
    fig.tight_layout()
    return _save(fig, out)


def _extract_stages(record: Union[MeasurementRecord, dict, None]) -> List[dict]:
    """Return the list of per-stage dicts ({stage, scheme, latency_s, ...}) from a record."""
    if record is None:
        return []
    if isinstance(record, MeasurementRecord):
        crypto = record.crypto
        out = []
        for s in crypto.stages:
            out.append(s.to_dict() if hasattr(s, "to_dict") else dict(s))
        return out
    if isinstance(record, dict):
        crypto = record.get("crypto") or {}
        stages = crypto.get("stages") or []
        return [dict(s) for s in stages if isinstance(s, dict)]
    return []


def _record_field(record: Union[MeasurementRecord, dict, None], field: str, default: Any) -> Any:
    if isinstance(record, MeasurementRecord):
        return getattr(record, field, default)
    if isinstance(record, dict):
        return record.get(field, default)
    return default


# --------------------------------------------------------------------------------------
# Conversion overhead
# --------------------------------------------------------------------------------------
def conversion_overhead(
    df: "pd.DataFrame",
    hue: str = "design",
    *,
    count_col: str = "conversions",
    time_col: str = "conversion_time_s",
    out: Optional[str] = None,
    title: Optional[str] = None,
) -> List[str]:
    """Bar chart of conversion count and conversion time per ``hue`` (design) (Sec. 5.3).

    Two grouped bars per design: the median number of CKKS<->TFHE conversions and the
    median conversion time, on twin y-axes. Saves .pdf + .png at 300 dpi. An empty frame or
    a frame lacking both conversion columns yields a placeholder.
    """
    out = out or os.path.join(FIGURE_DIR, "conversion_overhead")
    df = _drop_nondesigns(df, hue)
    has_count = _has(df, count_col)
    has_time = _has(df, time_col)
    if not (has_count or has_time) or hue not in (df.columns if pd is not None and df is not None else []):
        return _empty_figure("no conversion data", out)

    groups = []
    for name, sub in df.groupby(hue, dropna=False):
        cnt = float(pd.to_numeric(sub[count_col], errors="coerce").median()) if has_count else float("nan")
        tim = float(pd.to_numeric(sub[time_col], errors="coerce").median()) if has_time else float("nan")
        groups.append((str(name), cnt, tim))

    if not groups:
        return _empty_figure("no conversion data", out)

    names = [g[0] for g in groups]
    counts = [g[1] for g in groups]
    times = [g[2] for g in groups]
    import numpy as np
    idx = np.arange(len(names))
    width = 0.38

    fig, ax = plt.subplots(figsize=(6, 4))
    bars1 = ax.bar(idx - width / 2, _nan_to_zero(counts), width=width,
                   color="#4C72B0", label="conversions")
    ax.set_ylabel("conversion count", color="#4C72B0")
    ax.set_xticks(idx)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.tick_params(axis="y", labelcolor="#4C72B0")

    ax2 = ax.twinx()
    bars2 = ax2.bar(idx + width / 2, _nan_to_zero(times), width=width,
                    color="#DD8452", label="conversion time (s)")
    ax2.set_ylabel("conversion time (s)", color="#DD8452")
    ax2.tick_params(axis="y", labelcolor="#DD8452")

    ax.set_title(title or "Conversion overhead per design")
    # Combined legend.
    handles = [bars1, bars2]
    labels = ["conversions", "conversion time (s)"]
    ax.legend(handles, labels, fontsize=8, loc="upper left")
    fig.tight_layout()
    return _save(fig, out)


def _nan_to_zero(xs: Sequence[float]) -> List[float]:
    return [0.0 if (v is None or v != v) else float(v) for v in xs]


__all__ = [
    "scaling_curves",
    "breakeven_plot",
    "pareto_latency_utility",
    "per_stage_breakdown",
    "conversion_overhead",
    "FIGURE_DIR",
    "DPI",
]
