"""Level 3 -- bounded end-to-end confidential RAG on small corpora (Sec. 6.1).

Runs the full :class:`~crag_bench.pipeline.rag_pipeline.ConfidentialRAGPipeline` for every
design on each small dataset (synthetic, scifact, nfcorpus, fiqa -- the BEIR loaders fall
back to a sized synthetic corpus when the dataset packages / network are unavailable, so
this is runnable offline). Loads ``configs/level3_small_e2e.yaml`` when present, else
assembles from presets + the small dataset list.

    python experiments/run_level3_e2e.py --backend auto --quick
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

# Small datasets for Level 3 (Sec. 6.1); BEIR ids degrade to synthetic on failure.
SMALL_DATASETS = ["synthetic", "scifact", "nfcorpus", "fiqa"]


def build_config(args: argparse.Namespace):
    """Load/assemble the Level-3 e2e config, applying CLI overrides."""
    config = load_or_build(
        "level3_small_e2e", Level.SMALL_E2E,
        designs_for_level=True,
        datasets=SMALL_DATASETS, repeats=3,
    )
    config.backends = resolve_backend(args.backend)
    config.output_dir = args.out
    if not config.datasets:
        config.datasets = list(SMALL_DATASETS)
    if args.quick:
        # Smallest workload, synthetic only, fewer repeats.
        config = shrink_for_quick(config, max_workloads=1, max_datasets=1, max_repeats=2)
        if config.designs:
            config.designs = config.designs[:2]  # ckks_only + tfhe_assisted
    return config


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Level 3: bounded end-to-end confidential RAG (Sec. 6.1).")
    parser.add_argument("--backend", default="auto",
                        help="auto|cost_model|numpy|tenseal|openfhe|concrete")
    parser.add_argument("--out", default="results", help="output directory")
    parser.add_argument("--quick", action="store_true",
                        help="single design-subset/dataset/workload for a fast smoke run")
    args = parser.parse_args(argv)

    config = build_config(args)
    records = run_experiment(config)
    print_summary(config, records)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
