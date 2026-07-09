r"""LaTeX table emission for the paper (Tables 1-4, Sec. 6.4).

Every function returns a LaTeX ``tabular``/``table`` string in the paper's style and can
optionally write it to a ``.tex`` file (``out=...``). All dynamic text is run through
:func:`tex_escape`, which escapes ``_`` and the other LaTeX-special characters so design
names like ``tfhe_assisted`` and column keys like ``e2e_latency_s`` typeset correctly.

Tables produced:

* :func:`operator_map_table`       -- Table 1, the default stage -> scheme operator map.
* :func:`benchmark_template_table` -- the Sec. 6.4 reporting template (the three metric
  groups every record reports).
* :func:`results_table`            -- per-level measured results, one row per
  (design, backend) with median latency / headline counters / utility.
* :func:`design_comparison_table`  -- CKKS-only vs. tfhe_assisted vs. alt_hybrid on
  latency / utility / conversions.

The functions consume the flat DataFrame produced by
:func:`crag_bench.reporting.aggregate.to_dataframe`; all tolerate empty / partial frames.
"""

from __future__ import annotations

import os
from typing import Any, List, Optional, Sequence

try:
    import pandas as pd
except Exception:  # pragma: no cover
    pd = None  # type: ignore

from ..config.presets import PROPOSED_PLACEMENT, make_designs
from ..config.schema import DesignKind, DesignSpec
from .aggregate import summarize


# --------------------------------------------------------------------------------------
# LaTeX escaping + small helpers
# --------------------------------------------------------------------------------------
_TEX_REPLACEMENTS = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def tex_escape(text: Any) -> str:
    """Escape LaTeX-special characters in arbitrary text (``_`` -> ``\\_`` etc.).

    Backslash is handled first to avoid double-escaping the replacement sequences.
    """
    s = str(text)
    # Replace backslash first so the substitutions we inject are not re-escaped.
    s = s.replace("\\", _TEX_REPLACEMENTS["\\"])
    for ch, rep in _TEX_REPLACEMENTS.items():
        if ch == "\\":
            continue
        s = s.replace(ch, rep)
    return s


def _fmt(value: Any, kind: str = "auto") -> str:
    """Format a cell value for LaTeX (handles None/NaN, scientific/large numbers)."""
    if value is None:
        return "--"
    try:
        if pd is not None and pd.isna(value):
            return "--"
    except (TypeError, ValueError):
        pass
    if isinstance(value, bool):
        return r"\checkmark" if value else "--"
    if isinstance(value, (int,)) and not isinstance(value, bool):
        return f"{value:,}"
    if isinstance(value, float):
        if value != value:  # NaN
            return "--"
        if value == 0.0:
            return "0"
        av = abs(value)
        if av >= 1e6 or (0 < av < 1e-3):
            return f"{value:.2e}"
        if av >= 100:
            return f"{value:,.1f}"
        return f"{value:.3g}"
    return tex_escape(value)


def _write(latex: str, out: Optional[str]) -> str:
    """Optionally write ``latex`` to ``out`` (creating parent dirs); always return it."""
    if out:
        parent = os.path.dirname(os.path.abspath(out))
        os.makedirs(parent, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            f.write(latex)
    return latex


def _wrap_table(
    body: str, *, col_spec: str, header: str, caption: str, label: str,
    note: str = "",
) -> str:
    """Wrap a tabular body in the paper's ``table`` float boilerplate."""
    lines = [
        r"\begin{table}[t]",
        r"  \centering",
        r"  \caption{" + caption + "}",
        r"  \label{" + label + "}",
        r"  \begin{tabular}{" + col_spec + "}",
        r"    \toprule",
        "    " + header + r" \\",
        r"    \midrule",
    ]
    lines.append(body)
    lines.append(r"    \bottomrule")
    lines.append(r"  \end{tabular}")
    if note:
        lines.append(r"  \par\smallskip")
        lines.append(r"  \footnotesize " + note)
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------
# Stage / operator metadata (Table 1)
# --------------------------------------------------------------------------------------
# Human-readable stage names and the dominant operator class for the operator map.
_STAGE_PRETTY = {
    "s1_query_embed": "Query embedding",
    "s2_similarity": "Similarity scoring",
    "s3_topk": "Top-k selection",
    "s4_context": "Context assembly",
    "s5_generation": "Generation block",
    "s6_token_control": "Token control",
}
_STAGE_OPERATORS = {
    "s1_query_embed": "Packed linear algebra (matvec)",
    "s2_similarity": "Dot products / distances",
    "s3_topk": "Comparisons, routing bits",
    "s4_context": "Oblivious selection (MUX)",
    "s5_generation": "Attention / FFN matvecs",
    "s6_token_control": "Argmax, sampling proxy, stop",
}
_STAGE_DOMINANT = {
    "s1_query_embed": "Arithmetic",
    "s2_similarity": "Arithmetic",
    "s3_topk": "Control",
    "s4_context": "Control",
    "s5_generation": "Arithmetic",
    "s6_token_control": "Control",
}
_SCHEME_PRETTY = {"ckks": "CKKS", "tfhe": "TFHE", "hybrid": "Hybrid"}


# --------------------------------------------------------------------------------------
# Table 1: default operator map
# --------------------------------------------------------------------------------------
def operator_map_table(
    placement: Optional[dict] = None,
    *,
    out: Optional[str] = None,
    caption: str = ("Default stage-aware operator map: each RAG stage is assigned to the "
                    "scheme whose cost/leakage profile matches its dominant operator "
                    "class (Sec. 5)."),
    label: str = "tab:operator-map",
) -> str:
    """Reproduce Table 1: the default stage -> scheme operator map.

    Columns: stage, dominant operators, dominant operator class, assigned scheme. The
    assignment defaults to the paper's :data:`PROPOSED_PLACEMENT`; pass ``placement`` to
    render any other ``{stage -> scheme}`` map. Conversion boundaries (adjacent stages with
    differing schemes) are noted in the table footnote. Always returns the LaTeX string;
    writes it to ``out`` if given.
    """
    placement = dict(placement or PROPOSED_PLACEMENT)
    stages = DesignSpec.STAGES

    rows: List[str] = []
    for s in stages:
        scheme = placement.get(s, "ckks")
        cells = [
            tex_escape(_STAGE_PRETTY.get(s, s)),
            tex_escape(_STAGE_OPERATORS.get(s, "")),
            tex_escape(_STAGE_DOMINANT.get(s, "")),
            _SCHEME_PRETTY.get(scheme, tex_escape(scheme)),
        ]
        rows.append("    " + " & ".join(cells) + r" \\")

    # Conversion boundaries for the footnote.
    spec = DesignSpec(kind=DesignKind.TFHE_ASSISTED, placement=placement)
    boundaries = spec.conversion_boundaries()
    if boundaries:
        bstr = ", ".join(
            f"{_STAGE_PRETTY.get(a, a)}$\\to${_STAGE_PRETTY.get(b, b)}"
            for a, b in boundaries
        )
        note = "Conversion boundaries: " + bstr + "."
    else:
        note = "No CKKS$\\leftrightarrow$TFHE conversion boundaries."

    header = (r"\textbf{Stage} & \textbf{Dominant operators} & "
              r"\textbf{Class} & \textbf{Scheme}")
    return _write(
        _wrap_table("\n".join(rows), col_spec="llll", header=header,
                    caption=caption, label=label, note=note),
        out,
    )


# --------------------------------------------------------------------------------------
# Sec. 6.4 reporting template
# --------------------------------------------------------------------------------------
# The three metric groups the paper prescribes (Sec. 6.3 / 6.4), with the headline
# fields reported under each.
_TEMPLATE_GROUPS = [
    ("Security \\& leakage", [
        ("Protected assets", "Query, embeddings, scores, indices, context, tokens"),
        ("$L_\\mathrm{base}$", "$\\lambda$, $|D|$, $d$, $k$, $T_{\\max}$, $L_{\\max}$, $b$, ct sizes, schedule"),
        ("Secret-dependent branches", "count removed / padded oblivious"),
        ("CKKS$\\leftrightarrow$TFHE conversions", "count"),
        ("Data-independent control", "yes / no"),
    ]),
    ("Cryptographic \\& systems", [
        ("End-to-end latency", "median $\\pm$ IQR (s)"),
        ("Per-stage latency", "median (s) per $S_j$"),
        ("Throughput", "queries / s"),
        ("Ciphertext count / memory", "count / peak bytes"),
        ("Eval-key size", "bytes"),
        ("Rotations / mults / rescales", "counts"),
        ("CKKS bootstraps / TFHE PBS", "counts"),
        ("Conversion time / comm.", "s / bytes"),
    ]),
    ("Utility", [
        ("Recall@$k$ / nDCG@$k$ / MRR", "retrieval quality"),
        ("Top-k agreement / Kendall-$\\tau$", "ranking fidelity"),
        ("Exact match / task score", "answer quality"),
        ("Token agreement", "vs.\\ plaintext decode"),
        ("CKKS numerical error", "MAE / RMSE / max / cosine"),
    ]),
]


def benchmark_template_table(
    *,
    out: Optional[str] = None,
    caption: str = ("Reporting template: the three metric groups recorded for every "
                    "benchmark data point (Sec. 6.4)."),
    label: str = "tab:reporting-template",
) -> str:
    """Reproduce the Sec. 6.4 reporting template as a grouped LaTeX table.

    Three blocks (security \\& leakage, cryptographic \\& systems, utility), each listing
    the metrics reported under it and how they are reported. Returns the LaTeX string and
    optionally writes it to ``out``.
    """
    rows: List[str] = []
    for gi, (group, fields) in enumerate(_TEMPLATE_GROUPS):
        if gi > 0:
            rows.append(r"    \midrule")
        rows.append(r"    \multicolumn{2}{l}{\textbf{" + group + r"}} \\")
        for metric, how in fields:
            rows.append("    " + r"\quad " + metric + " & " + how + r" \\")

    header = r"\textbf{Metric} & \textbf{Reported as}"
    body = "\n".join(rows)
    # Build without the auto-inserted leading midrule duplication.
    lines = [
        r"\begin{table}[t]",
        r"  \centering",
        r"  \caption{" + caption + "}",
        r"  \label{" + label + "}",
        r"  \begin{tabular}{p{0.42\linewidth}p{0.5\linewidth}}",
        r"    \toprule",
        "    " + header + r" \\",
        r"    \midrule",
        body,
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ]
    return _write("\n".join(lines) + "\n", out)


# --------------------------------------------------------------------------------------
# Per-level measured results
# --------------------------------------------------------------------------------------
_RESULTS_COLUMNS = [
    ("design", "Design"),
    ("backend", "Backend"),
    ("e2e_latency_s", "Latency (s)"),
    ("rotations", "Rot."),
    ("multiplications", "Mul."),
    ("bootstraps", "Boot."),
    ("pbs", "PBS"),
    ("conversions", "Conv."),
    ("util_recall_at_k", "Recall@k"),
    ("util_score_rmse", "Score RMSE"),
]


def results_table(
    df: "pd.DataFrame",
    level: Optional[str] = None,
    *,
    out: Optional[str] = None,
    columns: Optional[Sequence] = None,
    caption: Optional[str] = None,
    label: Optional[str] = None,
) -> str:
    """Per-level measured-results table: one row per (design, backend) after summarizing.

    ``df`` is the flat DataFrame from :func:`to_dataframe`. If ``level`` is given the frame
    is filtered to that level first. The reported value per cell is the *median* over the
    group's rows (via :func:`summarize`). Missing columns / empty frames yield a table with
    a single ``no data`` row rather than an error. Returns the LaTeX string; writes to
    ``out`` if given.
    """
    cols = list(columns) if columns is not None else list(_RESULTS_COLUMNS)
    lvl = level or "all"
    caption = caption or (f"Measured results for {tex_escape(lvl)} "
                          "(median over repeated trials).")
    label = label or f"tab:results-{str(lvl).replace('_', '-')}"

    header = " & ".join(r"\textbf{" + h + "}" for _, h in cols)
    col_spec = "l" * len(cols)

    if pd is None or df is None or getattr(df, "empty", True):
        body = "    \\multicolumn{%d}{c}{no data} \\\\" % len(cols)
        return _write(
            _wrap_table(body, col_spec=col_spec, header=header,
                        caption=caption, label=label),
            out,
        )

    sub = df
    if level is not None and "level" in df.columns:
        sub = df[df["level"] == level]

    summary = summarize(sub, group_cols=("level", "design", "backend"))
    if summary is None or summary.empty:
        body = "    \\multicolumn{%d}{c}{no data} \\\\" % len(cols)
        return _write(
            _wrap_table(body, col_spec=col_spec, header=header,
                        caption=caption, label=label),
            out,
        )

    rows: List[str] = []
    for _, r in summary.iterrows():
        cells = [_fmt(r[key]) if key in summary.columns else "--" for key, _ in cols]
        rows.append("    " + " & ".join(cells) + r" \\")

    return _write(
        _wrap_table("\n".join(rows), col_spec=col_spec, header=header,
                    caption=caption, label=label),
        out,
    )


# --------------------------------------------------------------------------------------
# Design comparison (CKKS-only vs tfhe_assisted vs alt_hybrid)
# --------------------------------------------------------------------------------------
_COMPARISON_DESIGNS = [
    (DesignKind.CKKS_ONLY.value, "CKKS-only"),
    (DesignKind.TFHE_ASSISTED.value, "TFHE-assisted"),
    (DesignKind.ALT_HYBRID.value, "Alt.\\ hybrid"),
]
# (summary column, row label, formatter hint)
_COMPARISON_METRICS = [
    ("e2e_latency_s", "End-to-end latency (s)"),
    ("e2e_latency_iqr_s", "Latency IQR (s)"),
    ("conversions", "CKKS$\\leftrightarrow$TFHE conversions"),
    ("conversion_time_s", "Conversion time (s)"),
    ("bootstraps", "CKKS bootstraps"),
    ("pbs", "TFHE PBS"),
    ("util_recall_at_k", "Recall@k"),
    ("util_topk_agreement", "Top-k agreement"),
    ("util_token_agreement", "Token agreement"),
    ("util_score_rmse", "Score RMSE"),
]


def design_comparison_table(
    df: "pd.DataFrame",
    *,
    designs: Optional[Sequence] = None,
    level: Optional[str] = "level3_small_e2e",
    out: Optional[str] = None,
    caption: str = ("Design comparison on the bounded end-to-end RAG workload under a "
                    "common leakage profile: CKKS-only vs.\\ the proposed TFHE-assisted "
                    "hybrid vs.\\ the alternative coarse hybrid (Sec. 6)."),
    label: str = "tab:design-comparison",
) -> str:
    """Compare CKKS-only / TFHE-assisted / alt-hybrid on latency, utility, conversions.

    One column per design, one row per metric (latency + IQR, conversion count/time,
    bootstrap/PBS counts, retrieval/ranking/token utility, CKKS score error). Values are
    the per-design median taken from :func:`summarize`. To keep the comparison meaningful,
    the frame is restricted to the *end-to-end* records (``level``, default
    ``level3_small_e2e``) where the full six-stage pipeline and its conversion boundaries
    actually run -- mixing in kernel/component records would wash out the conversion and
    per-stage costs. Falls back to the whole frame if that level is absent. Designs missing
    from ``df`` render a ``--`` column so the table is always complete. Returns the LaTeX
    string; writes to ``out`` if given.
    """
    design_list = list(designs) if designs is not None else list(_COMPARISON_DESIGNS)

    header_cells = [r"\textbf{Metric}"] + [
        r"\textbf{" + pretty + "}" for _, pretty in design_list
    ]
    header = " & ".join(header_cells)
    col_spec = "l" + "r" * len(design_list)

    # Restrict to the end-to-end level so conversions / per-stage costs are not washed out.
    sub = df
    if (pd is not None and df is not None and not getattr(df, "empty", True)
            and level is not None and "level" in df.columns):
        e2e = df[df["level"] == level]
        if not e2e.empty:
            sub = e2e

    # Map design value -> summary row (median over backends/workloads for that design).
    per_design: dict = {}
    if pd is not None and sub is not None and not getattr(sub, "empty", True) \
            and "design" in sub.columns:
        summary = summarize(sub, group_cols=("design",))
        if summary is not None and not summary.empty:
            for _, r in summary.iterrows():
                per_design[str(r.get("design"))] = r

    rows: List[str] = []
    for col_key, row_label in _COMPARISON_METRICS:
        cells = [row_label]
        for dval, _ in design_list:
            r = per_design.get(dval)
            if r is not None and col_key in r.index:
                cells.append(_fmt(r[col_key]))
            else:
                cells.append("--")
        rows.append("    " + " & ".join(cells) + r" \\")

    return _write(
        _wrap_table("\n".join(rows), col_spec=col_spec, header=header,
                    caption=caption, label=label),
        out,
    )


# --------------------------------------------------------------------------------------
# Per-kernel results (Level 1): one row per kernel, op counts + per-backend latency
# --------------------------------------------------------------------------------------
def kernel_table(
    df: "pd.DataFrame",
    *,
    level: str = "level1_kernel",
    out: Optional[str] = None,
    caption: str = ("Level-1 encrypted-kernel microbenchmarks: per-invocation operation "
                    "counts (backend-independent) with modeled vs.\\ measured (real CKKS) "
                    "latency (Sec. 6.1)."),
    label: str = "tab:kernel-results",
) -> str:
    """One row per kernel: op counts + modeled (cost_model) and real (TenSEAL) latency.

    Unlike :func:`results_table` (which medians across kernels), this keeps each kernel
    distinct -- the meaningful Level-1 view. Op counts are taken from the cost-model rows
    (identical across backends by construction); latency columns report the median for the
    cost-model (modeled) and any real backend present (e.g. ``tenseal+cost_model``).
    Tolerates missing backends/columns. Returns the LaTeX string; writes to ``out`` if given.
    """
    header_cols = [
        ("component", "Kernel"), ("rotations", "Rot."), ("multiplications", "Mul."),
        ("rescales", "Resc."), ("bootstraps", "Boot."), ("pbs", "PBS"),
        ("conversions", "Conv."), ("lat_model", "Modeled (s)"), ("lat_real", "Real (s)"),
    ]
    header = " & ".join(r"\textbf{" + h + "}" for _, h in header_cols)
    col_spec = "l" + "r" * (len(header_cols) - 1)

    if pd is None or df is None or getattr(df, "empty", True) or "component" not in df.columns:
        body = "    \\multicolumn{%d}{c}{no data} \\\\" % len(header_cols)
        return _write(_wrap_table(body, col_spec=col_spec, header=header,
                                  caption=caption, label=label), out)

    sub = df[df["level"] == level] if "level" in df.columns else df
    if sub.empty:
        body = "    \\multicolumn{%d}{c}{no data} \\\\" % len(header_cols)
        return _write(_wrap_table(body, col_spec=col_spec, header=header,
                                  caption=caption, label=label), out)

    def _truthy(frame, col):
        # Robust boolean mask for a column that may hold bools or the strings "True"/"False".
        if col not in frame.columns:
            return frame.index == -1  # all-False mask
        return frame[col].map(lambda v: str(v).lower() == "true" or v is True)

    rows: List[str] = []
    for comp in sorted(sub["component"].dropna().unique()):
        c = sub[sub["component"] == comp]
        # Modeled latency comes from cost-model records (crypto.modeled True); real latency
        # comes from records that performed genuine homomorphic computation (is_real_fhe).
        # These are per-record flags, NOT the bundle label -- the tenseal+cost_model bundle
        # is real only on its CKKS kernels, modeled on its TFHE kernels.
        model = c[_truthy(c, "modeled")]
        real = c[_truthy(c, "is_real_fhe")]
        basis = model if not model.empty else c

        def _med(frame, col):
            if frame is None or frame.empty or col not in frame.columns:
                return None
            s = pd.to_numeric(frame[col], errors="coerce").dropna()
            return float(s.median()) if len(s) else None

        cells = [tex_escape(comp)]
        for key in ("rotations", "multiplications", "rescales", "bootstraps",
                    "pbs", "conversions"):
            v = _med(basis, key)
            cells.append(_fmt(int(v) if v is not None else None))
        cells.append(_fmt(_med(model, "e2e_latency_s")))
        cells.append(_fmt(_med(real, "e2e_latency_s")) if (real is not None and not real.empty) else "--")
        rows.append("    " + " & ".join(cells) + r" \\")

    return _write(_wrap_table("\n".join(rows), col_spec=col_spec, header=header,
                              caption=caption, label=label), out)


__all__ = [
    "tex_escape",
    "operator_map_table",
    "benchmark_template_table",
    "results_table",
    "kernel_table",
    "design_comparison_table",
]
