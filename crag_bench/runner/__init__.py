"""Runner: assemble and execute benchmark experiments (Sec. 6).

The runner is the top of the benchmark stack. It turns a declarative
:class:`~crag_bench.config.schema.ExperimentConfig` into a list of
:class:`~crag_bench.metrics.MeasurementRecord`\\ s by dispatching on the config's level
(kernel / component / small-e2e / large), iterating the right backends, designs,
workloads, and datasets, and serialising the results to disk
(``records.jsonl`` / ``summary.json`` / ``records.csv``).

Two public functions are exported:

* :func:`run_experiment` -- run an in-memory :class:`ExperimentConfig`.
* :func:`run_config_file` -- load a YAML config from disk and run it.

The :mod:`crag_bench.runner.cli` module provides the ``crag-bench`` console entry point
(``run`` / ``report`` / ``list`` / ``probe``) on top of these. Imports are kept
dependency-light so ``import crag_bench.runner`` never fails for want of an optional
backend or dataset package.
"""

from __future__ import annotations

from .experiment import run_config_file, run_experiment

__all__ = ["run_experiment", "run_config_file"]
