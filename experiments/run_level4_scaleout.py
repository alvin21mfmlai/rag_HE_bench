"""Level 4 -- large-scale measured-component + analytical composition (Sec. 6.1).

For every design the runner measures each component once at a *tractable sampled* size
(keeping those measured-basis records), then scales them to the large target workloads via
:func:`~crag_bench.pipeline.composition.analytical_compose`, emitting
``is_extrapolated=True`` records. Loads ``configs/level4_large.yaml`` when present, else
assembles from the large preset ladder + the small+large dataset list (BEIR/MS MARCO/NQ/
HotpotQA loaders fall back to sized synthetic corpora offline).

    python experiments/run_level4_scaleout.py --backend auto --quick
"""

from __future__ import annotations

import argparse
import os
import sys

# Make the repo root (for ``crag_bench``) and this dir (for ``_common``) importable
# regardless of the current working directory.
_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(_HERE), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from crag_bench.config.schema import Level
from crag_bench.runner import run_experiment

from _common import load_or_build, print_summary, resolve_backend, shrink_for_quick

# Small + large datasets for Level 4 (Sec. 6.1).
LARGE_DATASETS = ["synthetic", "scifact", "nfcorpus", "fiqa", "msmarco", "nq", "hotpotqa"]


def build_config(args: argparse.Namespace):
    """Load/assemble the Level-4 large config, applying CLI overrides."""
    config = load_or_build(
        "level4_large", Level.LARGE,
        designs_for_level=True,
        datasets=LARGE_DATASETS, repeats=2,
    )
    config.backends = resolve_backend(args.backend)
    config.output_dir = args.out
    if not config.datasets:
        config.datasets = list(LARGE_DATASETS)
    if args.quick:
        # A couple of large workloads, one design pair; the basis is always sampled-small.
        config = shrink_for_quick(config, max_workloads=2, max_datasets=1, max_repeats=1)
        if config.designs:
            config.designs = config.designs[:2]
    return config


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Level 4: large-scale measured + analytical composition (Sec. 6.1).")
    parser.add_argument("--backend", default="auto",
                        help="auto|cost_model|numpy|tenseal|openfhe|concrete")
    parser.add_argument("--out", default="results", help="output directory")
    parser.add_argument("--quick", action="store_true",
                        help="fewer large workloads/designs for a fast smoke run")
    args = parser.parse_args(argv)

    config = build_config(args)
    records = run_experiment(config)
    print_summary(config, records)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
