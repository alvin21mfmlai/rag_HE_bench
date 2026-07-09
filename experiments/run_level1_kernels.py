"""Level 1 -- run the isolated CKKS/TFHE/conversion kernels (Sec. 6.1).

Measures each kernel (CKKS dot/matvec/rotation/rescale/mul/bootstrap, TFHE
compare/PBS/argmax/mux, CKKS<->TFHE conversion) on every available backend bundle across
the preset kernel workload ladder. Loads ``configs/level1_kernels.yaml`` when present and
falls back to the preset ladder otherwise; results are written under
``<out>/<name>/`` as ``records.jsonl`` / ``summary.json`` / ``records.csv`` by the runner.

Runnable on this machine (cost_model + TenSEAL + numpy all present)::

    python experiments/run_level1_kernels.py --backend auto --quick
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
    """Load/assemble the Level-1 kernel config, applying CLI overrides."""
    config = load_or_build(
        "level1_kernels", Level.KERNEL,
        designs_for_level=False,  # kernels are design-agnostic
        datasets=None, repeats=5,
    )
    config.backends = resolve_backend(args.backend)
    config.output_dir = args.out
    if args.quick:
        config = shrink_for_quick(config, max_workloads=2, max_repeats=2)
    return config


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Level 1: isolated encrypted-operator kernels (Sec. 6.1).")
    parser.add_argument("--backend", default="auto",
                        help="auto|cost_model|numpy|tenseal|openfhe|concrete")
    parser.add_argument("--out", default="results", help="output directory")
    parser.add_argument("--quick", action="store_true",
                        help="shrink workloads/repeats for a fast smoke run")
    args = parser.parse_args(argv)

    config = build_config(args)
    records = run_experiment(config)
    print_summary(config, records)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
