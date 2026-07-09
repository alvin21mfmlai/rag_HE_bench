"""Turnkey HPC orchestrator: run the staged real-FHE validation on a CPU VM.

One entry point for the Kamatera (or any Linux) run. It auto-selects the best available real
backends (CKKS via OpenFHE, falling back to TenSEAL; TFHE via Concrete, falling back to OpenFHE
binFHE), then runs:

  Stage A -- Cost-model validation: real vs modeled per-kernel latency at matched parameters,
             emitting the measured-vs-predicted table and per-operation recalibration factors
             (the credibility anchor for the Level-4 extrapolations). This is the priority.
  Stage B -- Real measured kernels + components + one small real end-to-end RAG run on a real
             corpus, anchoring the dominant cost terms with genuine FHE.

Everything is tuned for ~8 CPU cores: small parameter sets, capped workloads, per-stage timeouts
and try/except so one failure never aborts the rest. Run the preflight first
(``python scripts/hpc_preflight.py``) and only proceed when CKKS + a TFHE backend pass.

    python experiments/run_hpc.py                 # auto backends, stages A+B
    python experiments/run_hpc.py --stages A      # validation only (fast)
    python experiments/run_hpc.py --ckks openfhe --tfhe concrete --out results/hpc
"""

from __future__ import annotations

import argparse
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _set_threads(cores: int) -> None:
    """Pin the FHE/BLAS thread pools to the available cores (OpenFHE uses OpenMP)."""
    n = str(int(max(1, cores)))
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, n)


def _resolve_backends(ckks: str, tfhe: str):
    """Choose concrete real backends from --ckks/--tfhe + what is actually importable."""
    from crag_bench.backends.registry import probe_availability
    from crag_bench.config.schema import BackendKind
    avail = probe_availability()

    if ckks == "auto":
        ckks = "openfhe" if avail.get("openfhe") else ("tenseal" if avail.get("tenseal") else "numpy")
    if tfhe == "auto":
        tfhe = "concrete" if avail.get("concrete") else ("openfhe" if avail.get("openfhe") else "cost_model")

    kmap = {"openfhe": BackendKind.OPENFHE, "tenseal": BackendKind.TENSEAL,
            "numpy": BackendKind.NUMPY, "cost_model": BackendKind.COST_MODEL}
    tmap = {"concrete": BackendKind.CONCRETE, "openfhe": BackendKind.OPENFHE,
            "numpy": BackendKind.NUMPY, "cost_model": BackendKind.COST_MODEL}
    return ckks, tfhe, kmap.get(ckks, BackendKind.NUMPY), tmap.get(tfhe, BackendKind.COST_MODEL)


# --------------------------------------------------------------------------------------
# Stage A: cost-model validation
# --------------------------------------------------------------------------------------
def stage_a(ckks_name: str, tfhe_name: str, out: str, repeats: int, warmup: int) -> None:
    """Validate the cost model against each available real backend (Sec. 6.6)."""
    from crag_bench.config.schema import Workload
    import validate_cost_model as V

    wls = [Workload(D=64, d=d, k=5, T_max=64, L_max=8, lam=128, name=f"d{d}")
           for d in (128, 256, 512)]
    targets = []
    if ckks_name in ("openfhe", "tenseal"):
        targets.append(ckks_name)
    if tfhe_name in ("concrete", "openfhe") and tfhe_name not in targets:
        targets.append(tfhe_name)
    for real in targets:
        print(f"\n########## Stage A: validate cost model vs real '{real}' ##########")
        try:
            result = V.validate(real, wls, repeats=repeats, warmup=warmup)
            V.emit(result, out)
        except Exception as exc:  # noqa: BLE001
            import traceback
            print(f"[stage A:{real}] FAILED: {exc}\n{traceback.format_exc()}")


# --------------------------------------------------------------------------------------
# Stage B: real measured kernels + components + one small real e2e
# --------------------------------------------------------------------------------------
def stage_b(ckks_kind, tfhe_kind, out: str, repeats: int, warmup: int, quick: bool) -> None:
    """Real Level-1/2 + one small real Level-3 e2e on a real corpus (Sec. 6.2-6.3)."""
    from crag_bench.config.presets import make_designs
    from crag_bench.config.schema import (BackendKind, BackendSelection, ExperimentConfig,
                                           Level, RunControl, Workload)
    from crag_bench.runner import run_experiment

    sel = BackendSelection(ckks_kind, tfhe_kind, BackendKind.NUMPY)
    rc = RunControl(repeats=repeats, warmup=warmup, seed=1234)

    # Small, CPU-friendly workloads (real FHE is slow; start small).
    kwl = [Workload(D=32, d=d, k=4, T_max=32, L_max=8, lam=128, name=f"hpc_d{d}")
           for d in ((128, 256) if quick else (128, 256, 512))]
    cwl = [Workload(D=128, d=256, k=5, T_max=64, L_max=8, hidden=64, layers=2,
                    vocab_subset=64, lam=128, name="hpc_comp")]

    # --- Level 1: real kernels ---
    print("\n########## Stage B.1: real kernels (Level 1) ##########")
    _safe_run(run_experiment, ExperimentConfig(
        name="hpc_level1", level=Level.KERNEL, backends=sel, designs=[],
        workloads=kwl, datasets=[], control=rc, output_dir=out))

    # --- Level 2: real components (proposed design's schemes) ---
    print("\n########## Stage B.2: real components (Level 2) ##########")
    proposed = [d for d in make_designs().values() if d.kind.value == "tfhe_assisted"]
    _safe_run(run_experiment, ExperimentConfig(
        name="hpc_level2", level=Level.COMPONENT, backends=sel, designs=proposed,
        workloads=cwl, datasets=[], control=rc, output_dir=out))

    # --- Level 3: one small real end-to-end on a real corpus (proposed design) ---
    print("\n########## Stage B.3: small real end-to-end (Level 3) ##########")
    ewl = [Workload(D=200, d=384, k=10, T_max=128, L_max=8, hidden=128, layers=2,
                    vocab_subset=64, lam=128, name="hpc_e2e")]
    _safe_run(run_experiment, ExperimentConfig(
        name="hpc_level3", level=Level.SMALL_E2E, backends=sel, designs=proposed,
        workloads=ewl, datasets=["scifact"] if not quick else ["synthetic"],
        control=RunControl(repeats=1, warmup=0, seed=1234), output_dir=out))


def _safe_run(fn, config) -> None:
    t0 = time.time()
    try:
        recs = fn(config)
        print(f"[{config.name}] {len(recs)} records in {time.time()-t0:.0f}s -> {config.output_dir}/{config.name}")
    except Exception as exc:  # noqa: BLE001
        import traceback
        print(f"[{config.name}] FAILED in {time.time()-t0:.0f}s: {exc}\n{traceback.format_exc()}")


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Staged real-FHE HPC validation (CPU VM).")
    ap.add_argument("--ckks", default="auto", choices=["auto", "openfhe", "tenseal", "numpy"])
    ap.add_argument("--tfhe", default="auto", choices=["auto", "concrete", "openfhe", "cost_model"])
    ap.add_argument("--stages", default="AB", help="which stages to run: A, B, or AB")
    ap.add_argument("--out", default="results/hpc")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--cores", type=int, default=os.cpu_count() or 8)
    ap.add_argument("--quick", action="store_true", help="smaller/faster smoke configuration")
    args = ap.parse_args(argv)

    _set_threads(args.cores)
    ckks_name, tfhe_name, ckks_kind, tfhe_kind = _resolve_backends(args.ckks, args.tfhe)

    from crag_bench.backends.registry import probe_availability
    from crag_bench.utils.env import capture_env
    print("=" * 70)
    print("crag_bench HPC validation run")
    print(f"  cores            : {args.cores} (threads pinned)")
    print(f"  availability     : {probe_availability()}")
    print(f"  CKKS backend     : {ckks_name}")
    print(f"  TFHE backend     : {tfhe_name}")
    print(f"  stages           : {args.stages}")
    print(f"  output           : {args.out}")
    print("=" * 70)
    if ckks_name in ("numpy",) and "B" in args.stages.upper():
        print("[warn] no REAL CKKS backend available -- Stage B will not be real FHE. "
              "Run scripts/hpc_preflight.py and install OpenFHE/TenSEAL first.")

    t0 = time.time()
    if "A" in args.stages.upper():
        stage_a(ckks_name, tfhe_name, args.out, args.repeats, args.warmup)
    if "B" in args.stages.upper():
        stage_b(ckks_kind, tfhe_kind, args.out, args.repeats, args.warmup, args.quick)

    # Provenance.
    from crag_bench.utils.io import write_json
    write_json(os.path.join(args.out, "hpc_run_env.json"), {
        "ckks": ckks_name, "tfhe": tfhe_name, "cores": args.cores,
        "stages": args.stages, "env": capture_env()})
    print(f"\n[run_hpc] done in {time.time()-t0:.0f}s. Results under {args.out}. "
          f"Retrieve with: scp -r <vm>:{_ROOT}/{args.out} .")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
