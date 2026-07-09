"""Record loading and tabular aggregation for the benchmark (Sec. 6.3 / 6.4).

The runner writes one :class:`~crag_bench.metrics.results.MeasurementRecord` per data
point to ``results/<name>/records.jsonl`` (and a JSON list mirror). This module loads
those records back, projects them onto the flat row shape produced by
:meth:`MeasurementRecord.flatten` (one level of nesting collapsed -- ``wl_*`` for the
workload tuple, headline crypto counters, ``util_*`` for utility, ``leak_*`` for the
leakage accounting), and provides the two aggregation primitives the tables/figures layer
consumes:

* :func:`summarize` -- group by (level, design, backend) and report *median* latency with
  IQR plus the headline utility, matching the robust-statistics convention used for the
  FHE microbenchmarks (Sec. 6.3).
* :func:`find_break_even` -- locate the workload size at which one design's cost curve
  overtakes another's (Sec. 5.3 break-even analysis), via linear interpolation of the
  crossing of two cost curves over a shared sweep axis.

Records may already be plain dicts (freshly deserialised JSON) or live
:class:`MeasurementRecord` instances; every entry point accepts both.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Sequence, Union

try:  # pandas is a hard dependency of the reporting layer, but guard so import never dies.
    import pandas as pd
except Exception:  # pragma: no cover - reporting requires pandas; degrade loudly later.
    pd = None  # type: ignore

from ..metrics.results import MeasurementRecord


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------
def load_records(path: str) -> List[dict]:
    """Load benchmark records from a JSONL file *or* a JSON list.

    Accepts either layout transparently:

    * **JSONL** -- one JSON object per non-blank line (``records.jsonl``), or
    * **JSON list** -- a single JSON array, or a ``{"records": [...]}`` wrapper.

    Returns a list of plain dicts (never raises on blank lines / trailing newlines). A
    missing path yields an empty list so downstream aggregation degrades gracefully.
    """
    if not path or not os.path.exists(path):
        return []

    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    stripped = text.strip()
    if not stripped:
        return []

    # Try a single JSON document first (list, or {"records": [...]} wrapper).
    if stripped[0] in "[{":
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, list):
            return [r for r in obj if isinstance(r, dict)]
        if isinstance(obj, dict):
            if isinstance(obj.get("records"), list):
                return [r for r in obj["records"] if isinstance(r, dict)]
            # A lone record object on one line: fall through to JSONL handling.

    # JSONL: parse line by line, skipping blanks and unparseable lines.
    out: List[dict] = []
    for line in stripped.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(rec, dict):
            out.append(rec)
    return out


# --------------------------------------------------------------------------------------
# DataFrame projection
# --------------------------------------------------------------------------------------
def _row_from_record(rec: Union[MeasurementRecord, dict]) -> dict:
    """Project a single record (dict or :class:`MeasurementRecord`) to a flat row.

    A :class:`MeasurementRecord` is flattened via its own :meth:`flatten`. A plain dict is
    flattened by reconstructing the same row shape from the nested ``crypto`` / ``utility``
    / ``leakage`` / ``workload`` sub-objects, so JSON loaded straight from disk produces
    columns identical to those from live record objects.
    """
    if isinstance(rec, MeasurementRecord):
        return rec.flatten()
    return _flatten_record_dict(rec)


def _flatten_record_dict(rec: dict) -> dict:
    """Replicate :meth:`MeasurementRecord.flatten` for an already-serialised dict.

    Defensive against partial records: every nested group defaults to ``{}`` and missing
    headline counters default to ``0`` / ``None`` so malformed entries never crash export.
    """
    crypto = rec.get("crypto") or {}
    utility = rec.get("utility") or {}
    leakage = rec.get("leakage") or {}
    workload = rec.get("workload") or {}

    row: Dict[str, Any] = {
        "level": rec.get("level"),
        "design": rec.get("design"),
        "backend": rec.get("backend_label"),
        "dataset": rec.get("dataset", "synthetic"),
        "component": rec.get("component", ""),
        "is_real_fhe": rec.get("is_real_fhe", False),
        "is_extrapolated": rec.get("is_extrapolated", False),
        "seed": rec.get("seed", 0),
    }
    for k, v in workload.items():
        row[f"wl_{k}"] = v

    row.update({
        "e2e_latency_s": crypto.get("e2e_latency_s", 0.0),
        "throughput_qps": crypto.get("throughput_qps", 0.0),
        "total_ciphertexts": crypto.get("total_ciphertexts", 0),
        "peak_memory_bytes": crypto.get("peak_memory_bytes", 0),
        "eval_key_bytes": crypto.get("eval_key_bytes", 0),
        "rotations": crypto.get("total_rotations", 0),
        "multiplications": crypto.get("total_multiplications", 0),
        "rescales": crypto.get("total_rescales", 0),
        "bootstraps": crypto.get("total_bootstraps", 0),
        "pbs": crypto.get("total_pbs", 0),
        "conversions": crypto.get("total_conversions", 0),
        "conversion_time_s": crypto.get("conversion_time_s", 0.0),
        "comm_bytes": crypto.get("comm_bytes", 0),
        "modeled": crypto.get("modeled", False),
    })

    # UtilityMetrics.to_dict() drops None values; mirror that (only present keys appear).
    for k, v in utility.items():
        row[f"util_{k}"] = v

    row.update({
        "leak_conversions": leakage.get("ckks_tfhe_conversions", 0),
        "leak_secret_branches": leakage.get("secret_dependent_branches", 0),
        "leak_branches_neutralized": leakage.get("branches_padded_or_removed", 0),
        "leak_data_independent": leakage.get("data_independent", True),
        "leak_consistent": leakage.get("leakage_consistent",
                                       leakage.get("leakage_consistent", True)),
    })
    return row


def to_dataframe(records: Sequence[Union[MeasurementRecord, dict]]) -> "pd.DataFrame":
    """Build a tidy DataFrame from a list of records (dicts and/or record objects).

    Uses the :meth:`MeasurementRecord.flatten` row shape (Sec. 6.4 reporting template).
    An empty input yields an empty DataFrame (no columns) rather than raising, so the
    figures/tables layer can be exercised on partial or absent results.
    """
    if pd is None:  # pragma: no cover - pandas missing
        raise ImportError(
            "crag_bench.reporting.aggregate requires pandas; install pandas to build "
            "the results DataFrame."
        )
    rows = [_row_from_record(r) for r in (records or [])]
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------------------
# Latency / count columns summarized by their median (robust to FHE tail effects).
_MEDIAN_COLS = (
    "e2e_latency_s", "throughput_qps", "conversion_time_s",
    "total_ciphertexts", "peak_memory_bytes", "eval_key_bytes",
    "rotations", "multiplications", "rescales", "bootstraps", "pbs",
    "conversions", "comm_bytes",
)
# Utility columns (median over repeats / queries) if present.
_UTILITY_COLS = (
    "util_recall_at_k", "util_ndcg_at_k", "util_mrr",
    "util_topk_agreement", "util_rank_kendall_tau", "util_rank_spearman",
    "util_exact_match", "util_token_agreement",
    "util_score_mae", "util_score_rmse", "util_score_max_abs_err", "util_score_cosine",
)
_DEFAULT_GROUP_COLS = ("level", "design", "backend")


def summarize(
    df: "pd.DataFrame",
    group_cols: Sequence[str] = _DEFAULT_GROUP_COLS,
) -> "pd.DataFrame":
    """Group by (level, design, backend) and report median latency + utility (Sec. 6.3).

    For each group, the median of every available latency / count / utility column is
    reported, plus the latency IQR (``e2e_latency_iqr_s`` = q75-q25 of ``e2e_latency_s``)
    and the number of contributing rows (``n``). Columns absent from ``df`` are simply
    skipped, and an empty DataFrame yields an empty summary -- both without error.
    """
    if pd is None:  # pragma: no cover
        raise ImportError("summarize requires pandas.")
    if df is None or df.empty:
        return pd.DataFrame()

    present_groups = [c for c in group_cols if c in df.columns]
    if not present_groups:
        # No grouping keys: summarize the whole frame as one group.
        df = df.assign(_all="all")
        present_groups = ["_all"]

    median_cols = [c for c in _MEDIAN_COLS if c in df.columns]
    util_cols = [c for c in _UTILITY_COLS if c in df.columns]

    out_rows: List[dict] = []
    for keys, sub in df.groupby(present_groups, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row: Dict[str, Any] = dict(zip(present_groups, keys))
        row["n"] = int(len(sub))
        for c in median_cols:
            series = pd.to_numeric(sub[c], errors="coerce").dropna()
            row[c] = float(series.median()) if len(series) else float("nan")
        # Latency dispersion: IQR of the e2e latency within the group.
        if "e2e_latency_s" in sub.columns:
            lat = pd.to_numeric(sub["e2e_latency_s"], errors="coerce").dropna()
            if len(lat):
                row["e2e_latency_iqr_s"] = float(lat.quantile(0.75) - lat.quantile(0.25))
            else:
                row["e2e_latency_iqr_s"] = float("nan")
        for c in util_cols:
            series = pd.to_numeric(sub[c], errors="coerce").dropna()
            if len(series):
                row[c] = float(series.median())
        out_rows.append(row)

    summary = pd.DataFrame(out_rows)
    if "_all" in summary.columns:
        summary = summary.drop(columns=["_all"])
    sort_cols = [c for c in present_groups if c in summary.columns and c != "_all"]
    if sort_cols:
        summary = summary.sort_values(sort_cols).reset_index(drop=True)
    return summary


# --------------------------------------------------------------------------------------
# Break-even analysis (Sec. 5.3)
# --------------------------------------------------------------------------------------
def find_break_even(
    df: "pd.DataFrame",
    group_cols: Sequence[str] = ("design",),
    x_col: str = "wl_D",
    cost_col: str = "e2e_latency_s",
) -> List[dict]:
    """Find crossover ``x`` values where one group's cost overtakes another's (Sec. 5.3).

    The frame is split into one cost curve per distinct value of ``group_cols`` (e.g. one
    curve per ``design``). Each curve is reduced to median ``cost_col`` at every distinct
    ``x_col`` value and sorted by ``x``. For every *pair* of curves sharing at least two
    overlapping ``x`` points, the function locates each ``x`` interval in which their cost
    ordering flips and reports the linearly-interpolated crossing point.

    Returns a list of dicts, one per detected crossing::

        {"group_a", "group_b", "x_break", "cost_at_break",
         "x_lo", "x_hi", "cheaper_below", "cheaper_above"}

    ``cheaper_below`` / ``cheaper_above`` name the group with the lower cost on either side
    of the crossing. Empty / single-curve / non-overlapping inputs yield ``[]`` -- never an
    error -- so the break-even figure tolerates sparse sweeps.
    """
    if pd is None:  # pragma: no cover
        raise ImportError("find_break_even requires pandas.")
    if df is None or df.empty:
        return []

    group_cols = [c for c in group_cols if c in df.columns]
    if not group_cols or x_col not in df.columns or cost_col not in df.columns:
        return []

    work = df.copy()
    work[x_col] = pd.to_numeric(work[x_col], errors="coerce")
    work[cost_col] = pd.to_numeric(work[cost_col], errors="coerce")
    work = work.dropna(subset=[x_col, cost_col])
    if work.empty:
        return []

    # Build {group_label -> {x -> median cost}} cost curves.
    curves: Dict[str, Dict[float, float]] = {}
    for keys, sub in work.groupby(group_cols, dropna=False):
        label = _group_label(keys, group_cols)
        per_x = (
            sub.groupby(x_col)[cost_col].median().sort_index()
        )
        curves[label] = {float(x): float(c) for x, c in per_x.items()}

    labels = sorted(curves)
    results: List[dict] = []
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            a, b = labels[i], labels[j]
            results.extend(_pairwise_break_even(a, curves[a], b, curves[b]))
    # Stable order: by crossing x then by group pair.
    results.sort(key=lambda r: (r["x_break"], r["group_a"], r["group_b"]))
    return results


def _group_label(keys: Any, group_cols: Sequence[str]) -> str:
    """Render a groupby key (scalar or tuple) into a compact, deterministic label."""
    if not isinstance(keys, tuple):
        keys = (keys,)
    parts = [f"{col}={val}" for col, val in zip(group_cols, keys)]
    if len(parts) == 1:
        # For a single grouping column, use the bare value for readability.
        return str(keys[0])
    return ",".join(parts)


def _pairwise_break_even(
    label_a: str, curve_a: Dict[float, float],
    label_b: str, curve_b: Dict[float, float],
) -> List[dict]:
    """Detect cost-curve crossings between two curves over their shared x support."""
    shared_x = sorted(set(curve_a) & set(curve_b))
    if len(shared_x) < 2:
        return []

    out: List[dict] = []
    for n in range(len(shared_x) - 1):
        x0, x1 = shared_x[n], shared_x[n + 1]
        # Difference d = cost_a - cost_b at the two endpoints.
        d0 = curve_a[x0] - curve_b[x0]
        d1 = curve_a[x1] - curve_b[x1]
        if d0 == 0.0 and d1 == 0.0:
            continue
        # A crossing exists in (x0, x1] when the sign of d flips (or touches zero at x1).
        if d0 == 0.0:
            # Exact tie at the left endpoint: report it only at the first interval.
            if n == 0:
                xb = x0
                cb = curve_a[x0]
                out.append(_crossing_record(label_a, label_b, xb, cb, x0, x1, d0, d1))
            continue
        if (d0 < 0) == (d1 < 0) and d1 != 0.0:
            continue  # no sign change -> no crossing in this interval
        # Linear interpolation of the zero of d over [x0, x1].
        if d1 == d0:
            xb = x0
        else:
            frac = d0 / (d0 - d1)
            frac = min(1.0, max(0.0, frac))
            xb = x0 + frac * (x1 - x0)
        # Interpolated cost at the crossing (use curve_a; both equal there by definition).
        ca0, ca1 = curve_a[x0], curve_a[x1]
        cb = ca0 + (ca1 - ca0) * ((xb - x0) / (x1 - x0) if x1 != x0 else 0.0)
        out.append(_crossing_record(label_a, label_b, xb, cb, x0, x1, d0, d1))
    return out


def _crossing_record(
    label_a: str, label_b: str, x_break: float, cost_at_break: float,
    x_lo: float, x_hi: float, d0: float, d1: float,
) -> dict:
    """Assemble a single crossing record with the cheaper group on either side."""
    # Below the crossing the sign of d=cost_a-cost_b is d0; cheaper = the smaller cost.
    cheaper_below = label_a if d0 < 0 else (label_b if d0 > 0 else "tie")
    cheaper_above = label_a if d1 < 0 else (label_b if d1 > 0 else "tie")
    return {
        "group_a": label_a,
        "group_b": label_b,
        "x_break": float(x_break),
        "cost_at_break": float(cost_at_break),
        "x_lo": float(x_lo),
        "x_hi": float(x_hi),
        "cheaper_below": cheaper_below,
        "cheaper_above": cheaper_above,
    }


__all__ = [
    "load_records",
    "to_dataframe",
    "summarize",
    "find_break_even",
]
