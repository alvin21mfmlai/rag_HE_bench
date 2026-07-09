"""Validate the analytical cost model against a REAL FHE backend (HPC validation pass).

The benchmark's Level-4 numbers are *extrapolated* from the analytical cost model. This
script closes that gap: it runs the same encrypted kernels (and, optionally, components) on
BOTH a real FHE backend and the cost model at *matched* security parameters, pairs the
measurements, and reports

  * a per-kernel measured-vs-predicted table (LaTeX + JSON),
  * aggregate model fit (geometric-mean ratio + median |error|), and
  * per-operation recalibration factors -- the multipliers that would make the cost model
    match the measured backend (feed them back into the CALIBRATION table to make the
    Level-4 extrapolations backend-accurate).

This turns every modeled number into a *validated* number and is itself a methodological
contribution ("our stage-cost model predicts real OpenFHE within X%").

Examples (run on a Linux VM with the real libraries installed):
    python experiments/validate_cost_model.py --real openfhe          # CKKS + TFHE + conversion
    python experiments/validate_cost_model.py --real concrete         # TFHE
    python experiments/validate_cost_model.py --real tenseal          # CKKS only (Windows-friendly)
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
from typing import Dict, List, Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from crag_bench.backends.base import ARITHMETIC_OPS, CONTROL_OPS, CONVERSION_OPS, OpType
from crag_bench.backends.registry import build_bundle, probe_availability
from crag_bench.config.schema import BackendKind, BackendSelection, Workload
from crag_bench.crypto_params.security import resolve_security
from crag_bench.kernels import ALL_KERNELS, run_kernel
from crag_bench.utils.io import ensure_dir, write_json

# Map a --real name to the backend selection (CKKS / TFHE / conversion slots it covers).
_REAL = {
    "tenseal": BackendSelection(BackendKind.TENSEAL, BackendKind.COST_MODEL, BackendKind.COST_MODEL),
    "openfhe": BackendSelection(BackendKind.OPENFHE, BackendKind.OPENFHE, BackendKind.NUMPY),
    "concrete": BackendSelection(BackendKind.COST_MODEL, BackendKind.CONCRETE, BackendKind.NUMPY),
}
# The single-operator kernels whose measured latency / op-count gives a clean per-op cost.
_SINGLE_OP_KERNEL = {
    "ckks_rotation": OpType.ROTATE, "ckks_rescale": OpType.RESCALE, "ckks_mul": OpType.MUL_CC,
    "ckks_bootstrap": OpType.BOOTSTRAP, "tfhe_pbs_lut": OpType.PBS, "tfhe_compare": OpType.COMPARE,
    "tfhe_mux": OpType.MUX,
}


def _covered_by(real: str, kernel: str) -> bool:
    """Whether the real backend actually computes this kernel (vs. a modeled slot)."""
    is_ckks = kernel.startswith("ckks_")
    is_tfhe = kernel.startswith("tfhe_")
    is_conv = kernel in ("ckks_to_tfhe", "tfhe_to_ckks")
    if real == "tenseal":
        # TenSEAL caveats: no bootstrap; `rotate` is EMULATED (decrypt -> roll ->
        # re-encrypt, see tenseal_ckks.py) and `rescale` is an automatic no-op recorded
        # only for op-count parity. Neither is a homomorphic measurement, so neither may
        # be used to validate/recalibrate the model -- restrict TenSEAL validation to the
        # genuinely homomorphic kernels (dot, matvec, mul).
        return is_ckks and kernel not in ("ckks_bootstrap", "ckks_rotation", "ckks_rescale")
    if real == "concrete":
        return is_tfhe
    if real == "openfhe":
        return is_ckks or is_tfhe or is_conv
    return False


def validate(real: str, workloads: List[Workload], repeats: int, warmup: int) -> dict:
    sec = resolve_security(lam=128, mult_depth=10)
    real_bundle = build_bundle(_REAL[real], sec, label=f"real_{real}")
    model_bundle = build_bundle(
        BackendSelection(BackendKind.COST_MODEL, BackendKind.COST_MODEL, BackendKind.COST_MODEL),
        sec, label="cost_model")

    rows: List[dict] = []
    for wl in workloads:
        for kname in ALL_KERNELS:
            if not _covered_by(real, kname):
                continue
            try:
                out_real = run_kernel(kname, real_bundle, wl, repeats=repeats, warmup=warmup)
                out_model = run_kernel(kname, model_bundle, wl, repeats=repeats, warmup=warmup)
            except Exception as exc:  # noqa: BLE001 - skip kernels the backend can't run
                print(f"[skip] {kname} @ {wl.label()}: {exc}")
                continue
            measured = float(out_real.latency_s)
            modeled = float(out_model.latency_s)
            if measured <= 0:
                continue
            ratio = modeled / measured
            rows.append({
                "kernel": kname, "workload": wl.label(),
                "measured_s": measured, "modeled_s": modeled,
                "ratio_modeled_over_measured": ratio,
                "abs_pct_error": 100.0 * abs(modeled - measured) / measured,
                "is_real": bool(out_real.is_real_fhe),
                "dominant_op": _dominant_op(kname),
            })

    # -- aggregate fit ----------------------------------------------------------------
    ratios = [r["ratio_modeled_over_measured"] for r in rows if r["ratio_modeled_over_measured"] > 0]
    geomean = (statistics.geometric_mean(ratios) if ratios else float("nan"))
    med_err = (statistics.median(r["abs_pct_error"] for r in rows) if rows else float("nan"))

    # -- per-op recalibration factors (from single-op kernels) ------------------------
    recal: Dict[str, float] = {}
    for r in rows:
        op = _SINGLE_OP_KERNEL.get(r["kernel"])
        if op is None:
            continue
        # ratio measured/modeled = factor to multiply the CALIBRATION constant by.
        f = (r["measured_s"] / r["modeled_s"]) if r["modeled_s"] > 0 else None
        if f:
            recal.setdefault(op.value, [])
            recal[op.value].append(f)
    recal_factors = {op: float(statistics.geometric_mean(v)) for op, v in recal.items() if v}

    return {"real": real, "rows": rows, "geomean_ratio": geomean,
            "median_abs_pct_error": med_err, "recalibration_factors": recal_factors,
            "n_kernels": len(rows)}


def _dominant_op(kname: str) -> str:
    if kname in _SINGLE_OP_KERNEL:
        return _SINGLE_OP_KERNEL[kname].value
    return {"ckks_dot": "ckks.rotate+mul", "ckks_matvec": "ckks.rotate+mul",
            "tfhe_argmax": "tfhe.compare+mux", "ckks_to_tfhe": "conv.ckks_to_tfhe",
            "tfhe_to_ckks": "conv.tfhe_to_ckks"}.get(kname, "")


def emit(result: dict, out_dir: str) -> None:
    from crag_bench.reporting.tables import _fmt, _wrap_table, tex_escape
    ensure_dir(out_dir)
    write_json(os.path.join(out_dir, f"validation_{result['real']}.json"), result)

    rows = sorted(result["rows"], key=lambda r: (r["kernel"], r["workload"]))
    body = []
    for r in rows:
        body.append("    " + " & ".join([
            tex_escape(r["kernel"]), tex_escape(r["workload"]),
            _fmt(r["measured_s"] * 1e3), _fmt(r["modeled_s"] * 1e3),
            _fmt(r["ratio_modeled_over_measured"]), _fmt(r["abs_pct_error"]),
        ]) + r" \\")
    header = (r"\textbf{Kernel} & \textbf{Workload} & \textbf{Measured (ms)} & "
              r"\textbf{Modeled (ms)} & \textbf{Model/Meas.} & \textbf{|err| \%}")
    cap = (f"Cost-model validation against real {tex_escape(result['real'])}: measured vs.\\ "
           f"predicted per-kernel latency at matched security parameters. Aggregate fit: "
           f"geometric-mean model/measured ratio "
           f"{result['geomean_ratio']:.2f}, median |error| "
           f"{result['median_abs_pct_error']:.0f}\\%.")
    tex = _wrap_table("\n".join(body) or "    \\multicolumn{6}{c}{no data} \\\\",
                      col_spec="llrrrr", header=header, caption=cap,
                      label=f"tab:cost-model-validation-{result['real']}")
    with open(os.path.join(out_dir, f"table_validation_{result['real']}.tex"), "w",
              encoding="utf-8") as f:
        f.write(tex)

    print(f"\n=== cost-model validation vs real {result['real']} ===")
    print(f"kernels paired      : {result['n_kernels']}")
    print(f"geomean model/meas. : {result['geomean_ratio']:.3f}  "
          f"(1.0 = perfect; <1 underpredicts, >1 overpredicts)")
    print(f"median |error|      : {result['median_abs_pct_error']:.1f}%")
    if result["recalibration_factors"]:
        print("suggested per-op CALIBRATION multipliers (measured/modeled):")
        for op, f in sorted(result["recalibration_factors"].items()):
            print(f"    {op:22s} x{f:.3f}")
    print(f"\nwrote table_validation_{result['real']}.tex + validation_{result['real']}.json -> {out_dir}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Validate the cost model vs a real FHE backend.")
    ap.add_argument("--real", default="tenseal", choices=sorted(_REAL))
    ap.add_argument("--out", default="results/validation")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=2)
    args = ap.parse_args(argv)

    print("backend availability:", probe_availability())
    # A small dimension sweep so per-op costs are measured at several parameterizations.
    wls = [Workload(D=64, d=d, k=5, T_max=64, L_max=8, lam=128, name=f"d{d}")
           for d in (128, 256, 512)]
    result = validate(args.real, wls, args.repeats, args.warmup)
    emit(result, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
