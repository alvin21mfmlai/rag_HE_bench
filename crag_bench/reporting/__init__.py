"""Reporting layer: load records, aggregate, and emit LaTeX tables + figures (Sec. 6.4).

This package turns the JSONL/JSON records written by the runner into the paper's
artifacts:

* :mod:`~crag_bench.reporting.aggregate` -- :func:`load_records`, :func:`to_dataframe`,
  :func:`summarize`, :func:`find_break_even`.
* :mod:`~crag_bench.reporting.tables`    -- :func:`operator_map_table`,
  :func:`benchmark_template_table`, :func:`results_table`, :func:`design_comparison_table`.
* :mod:`~crag_bench.reporting.figures`   -- :func:`scaling_curves`, :func:`breakeven_plot`,
  :func:`pareto_latency_utility`, :func:`per_stage_breakdown`, :func:`conversion_overhead`.

``pandas``/``matplotlib`` are imported lazily by the submodules so that
``import crag_bench`` never fails if they are absent; importing this package, however,
pulls in :mod:`aggregate` (pandas) eagerly since reporting requires it.
"""

from __future__ import annotations

from .aggregate import find_break_even, load_records, summarize, to_dataframe
from .tables import (
    benchmark_template_table,
    design_comparison_table,
    kernel_table,
    operator_map_table,
    results_table,
    tex_escape,
)


def _figures_module():
    """Lazily import the figures submodule (defers the matplotlib import)."""
    from . import figures
    return figures


def scaling_curves(*args, **kwargs):
    """Proxy to :func:`crag_bench.reporting.figures.scaling_curves` (lazy matplotlib)."""
    return _figures_module().scaling_curves(*args, **kwargs)


def breakeven_plot(*args, **kwargs):
    """Proxy to :func:`crag_bench.reporting.figures.breakeven_plot` (lazy matplotlib)."""
    return _figures_module().breakeven_plot(*args, **kwargs)


def pareto_latency_utility(*args, **kwargs):
    """Proxy to :func:`crag_bench.reporting.figures.pareto_latency_utility`."""
    return _figures_module().pareto_latency_utility(*args, **kwargs)


def per_stage_breakdown(*args, **kwargs):
    """Proxy to :func:`crag_bench.reporting.figures.per_stage_breakdown`."""
    return _figures_module().per_stage_breakdown(*args, **kwargs)


def conversion_overhead(*args, **kwargs):
    """Proxy to :func:`crag_bench.reporting.figures.conversion_overhead`."""
    return _figures_module().conversion_overhead(*args, **kwargs)


__all__ = [
    # aggregate
    "load_records", "to_dataframe", "summarize", "find_break_even",
    # tables
    "operator_map_table", "benchmark_template_table", "results_table",
    "kernel_table", "design_comparison_table", "tex_escape",
    # figures (lazy proxies)
    "scaling_curves", "breakeven_plot", "pareto_latency_utility",
    "per_stage_breakdown", "conversion_overhead",
]
