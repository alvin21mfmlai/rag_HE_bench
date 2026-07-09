"""Level 2 -- run the RAG components per design (Sec. 6.1).

Measures each component (similarity scoring, top-k selection, context assembly, a
generation block, token control) for every design in the comparison set across the preset
component workloads, on every available backend bundle. The design's per-stage scheme is
forwarded to the relevant components by the runner. Loads
``configs/level2_components.yaml`` when present, else assembles from presets.

    python experiments/run_level2_components.py --backend auto --quick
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


def build_config(args: argparse.Namespace):
    """Load/assemble the Level-2 component config, applying CLI overrides."""
    config = load_or_build(
        "level2_components", Level.COMPONENT,
        designs_for_level=True,  # all four designs
        datasets=None, repeats=3,
    )
    config.backends = resolve_backend(args.backend)
    config.output_dir = args.out
    if args.quick:
        # One design, two workloads keeps the smoke run fast but spans every component.
        config = shrink_for_quick(config, max_workloads=2, max_repeats=2)
        if config.designs:
            config.designs = config.designs[:1]
    return config


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Level 2: RAG components per design (Sec. 6.1).")
    parser.add_argument("--backend", default="auto",
                        help="auto|cost_model|numpy|tenseal|openfhe|concrete")
    parser.add_argument("--out", default="results", help="output directory")
    parser.add_argument("--quick", action="store_true",
                        help="shrink designs/workloads/repeats for a fast smoke run")
    args = parser.parse_args(argv)

    config = build_config(args)
    records = run_experiment(config)
    print_summary(config, records)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
