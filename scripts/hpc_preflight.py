#!/usr/bin/env python3
"""HPC preflight: verify the REAL FHE backends before any long crag_bench run.

This is the **first** thing to run on the Linux HPC VM (8-core Kamatera Ubuntu box)
after ``scripts/setup_hpc.sh``. It validates that the real CKKS (OpenFHE) and real TFHE
(Concrete preferred, OpenFHE binFHE secondary) backends actually *execute* on the
deployed wheels -- these backends were authored on a Windows box where OpenFHE/Concrete
do not load, so their library calls have never run. The preflight is the gate that says
"the long validation run will not crash on op #1".

It runs four sections, each fully isolated so one failure never stops the rest:

  (A) ENVIRONMENT     -- python / cpu / RAM, and import+version of openfhe & concrete
                         (via registry.probe_availability and direct imports).
  (B) RAW LIBRARY     -- bypasses crag_bench entirely: tiny OpenFHE CKKS context,
                         OpenFHE binFHE context, and a tiny Concrete circuit, each
                         exercised end-to-end (encrypt -> op -> decrypt -> value check).
  (C) BACKEND WRAPPER -- builds crag_bench bundles for {OPENFHE ckks}, {CONCRETE tfhe},
                         {OPENFHE tfhe} at a small SecurityProfile and checks each public
                         primitive (encrypt/dot/add/mul/rotate; encrypt_int/compare/pbs/mux)
                         against numpy, catching every op individually.
  (D) RECOMMENDATION  -- which real CKKS and which real TFHE backend to use for the runs.

A final PASS/FAIL matrix is printed and written to ``<out>/preflight.json``.

VERIFIED LIBRARY APIs (looked up against current upstream, 2026-06):
  * openfhe-python (~1.5.x), examples/pke/simple-real-numbers.py:
      - cc.Decrypt(ciphertext, secretKey)            # CKKS: CIPHERTEXT first
      - pt.SetLength(n); pt.GetCKKSPackedValue()      # GetRealPackedValue() in newer builds
      - EvalAdd / EvalMult / EvalRotate; EvalRotateKeyGen(sk, [idx,...])
  * openfhe-python (~1.5.x), examples/binfhe/{boolean,eval-function,eval-sign}.py:
      - cc.GenerateBinFHEContext(STD128, GINX)        # bare module-level constants
      - sk = cc.KeyGen(); cc.BTKeyGen(sk)
      - cc.Encrypt(sk, msg [, FRESH | BINFHE_OUTPUT.LARGE_DIM, p])
      - cc.Decrypt(sk, ct [, p])                      # binFHE: SECRET KEY first
      - cc.EvalBinGate(AND, ct1, ct2)                 # gate is a bare constant
      - p = cc.GetMaxPlaintextSpace()                 # message modulus for LUT/sign
  * concrete-python (~2.x), docs.zama.org table_lookups:
      - import concrete.fhe as fhe
      - @fhe.compiler({"a": "encrypted"}); circ = f.compile(inputset)
      - circ.encrypt_run_decrypt(a) / circ.encrypt(a); circ.run(enc); circ.decrypt(out)

Anything that could not be byte-for-byte confirmed from upstream examples is tried with a
fallback and flagged inline with a "VERIFY ON VM" comment.

Usage:
    python scripts/hpc_preflight.py                 # writes results/validation/preflight.json
    python scripts/hpc_preflight.py --out results/validation
    python scripts/hpc_preflight.py --quick         # skip the (slower) wrapper section

Dependency-light: numpy only beyond crag_bench (psutil used if present, else /proc).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import traceback
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

# Make the suite importable when this file is run directly as `python scripts/hpc_preflight.py`
# from the repo root: Python puts scripts/ (not the repo root) on sys.path[0], so add the
# repo root explicitly. This is a no-op when crag_bench is already pip-installed (-e .).
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np


# ======================================================================================
# Tiny output helpers (no external deps; ASCII only so it is safe over any HPC pty)
# ======================================================================================
_PASS = "PASS"
_FAIL = "FAIL"
_SKIP = "SKIP"


def _hr() -> None:
    print("-" * 78)


def section(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def line(label: str, status: str, detail: str = "") -> None:
    """One result row: '[PASS] label  -- detail'."""
    tag = {_PASS: "[PASS]", _FAIL: "[FAIL]", _SKIP: "[SKIP]"}.get(status, "[????]")
    msg = f"{tag} {label}"
    if detail:
        msg += f"  -- {detail}"
    print(msg)


def _short(exc: BaseException) -> str:
    """Single-line, compact error string for the matrix / json."""
    s = f"{type(exc).__name__}: {exc}"
    s = " ".join(s.split())            # collapse newlines/whitespace
    return s[:240]


class Recorder:
    """Collects (group, name) -> {status, detail} and renders the final matrix + json."""

    def __init__(self) -> None:
        self.results: Dict[str, Dict[str, Dict[str, str]]] = {}

    def record(self, group: str, name: str, status: str, detail: str = "") -> None:
        self.results.setdefault(group, {})[name] = {"status": status, "detail": detail}

    def run(self, group: str, name: str, fn: Callable[[], str]) -> bool:
        """Run ``fn`` (returns a detail string on success), record + print one row.

        Any exception is caught and recorded as FAIL with a single-line message, so a
        single broken op never aborts the preflight.
        """
        try:
            detail = fn() or ""
            self.record(group, name, _PASS, detail)
            line(name, _PASS, detail)
            return True
        except _Skip as sk:
            self.record(group, name, _SKIP, str(sk))
            line(name, _SKIP, str(sk))
            return False
        except Exception as exc:  # noqa: BLE001 -- deliberate: isolate every op
            detail = _short(exc)
            self.record(group, name, _FAIL, detail)
            line(name, _FAIL, detail)
            return False

    def group_ok(self, group: str) -> bool:
        g = self.results.get(group, {})
        return bool(g) and all(v["status"] == _PASS for v in g.values())

    def any_pass(self, group: str) -> bool:
        g = self.results.get(group, {})
        return any(v["status"] == _PASS for v in g.values())

    def status_of(self, group: str, name: str) -> str:
        return self.results.get(group, {}).get(name, {}).get("status", _SKIP)


class _Skip(Exception):
    """Raised inside a check to mark it SKIP (e.g. library absent) rather than FAIL."""


# ======================================================================================
# (A) ENVIRONMENT
# ======================================================================================
def _detect_ram_gb() -> Optional[float]:
    """Total system RAM in GB, without hard-depending on psutil."""
    # Preferred: psutil if installed.
    try:
        import psutil  # type: ignore

        return round(psutil.virtual_memory().total / (1024 ** 3), 2)
    except Exception:
        pass
    # Linux: os.sysconf gives pages * pagesize.
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return round((pages * page_size) / (1024 ** 3), 2)
    except Exception:
        pass
    # Last resort: parse /proc/meminfo.
    try:
        with open("/proc/meminfo", "r", encoding="ascii") as fh:
            for ln in fh:
                if ln.startswith("MemTotal:"):
                    kb = int(ln.split()[1])
                    return round(kb / (1024 ** 2), 2)
    except Exception:
        pass
    return None


def _module_version(modname: str) -> Tuple[bool, str]:
    """Import ``modname`` and return (ok, version-or-error). Fully guarded."""
    try:
        import importlib

        mod = importlib.import_module(modname)
        ver = getattr(mod, "__version__", None)
        if ver is None:
            # Try importlib.metadata on the top-level distribution name.
            try:
                from importlib import metadata as _md

                ver = _md.version(modname.split(".")[0])
            except Exception:
                ver = "(version unknown)"
        return True, str(ver)
    except Exception as exc:  # noqa: BLE001
        return False, _short(exc)


def section_environment(rec: Recorder) -> Dict[str, Any]:
    section("(A) ENVIRONMENT")
    env: Dict[str, Any] = {}

    env["python_version"] = sys.version.split()[0]
    env["python_impl"] = platform.python_implementation()
    env["platform"] = platform.platform()
    env["machine"] = platform.machine()

    # CPU count: os.cpu_count plus affinity-aware count where available.
    logical = os.cpu_count() or 0
    try:
        usable = len(os.sched_getaffinity(0))  # Linux: cores actually schedulable
    except Exception:
        usable = logical
    env["cpu_logical"] = logical
    env["cpu_usable"] = usable

    ram = _detect_ram_gb()
    env["ram_gb"] = ram

    print(f"  python           : {env['python_version']} ({env['python_impl']})")
    print(f"  platform         : {env['platform']} [{env['machine']}]")
    print(f"  cpu (logical)    : {logical}")
    print(f"  cpu (usable)     : {usable}")
    print(f"  RAM total (GB)   : {ram if ram is not None else 'unknown'}")
    _hr()

    # registry-level availability probe (the same one the registry uses to degrade).
    try:
        from crag_bench.backends.registry import probe_availability

        avail = probe_availability()
    except Exception as exc:  # noqa: BLE001
        avail = {"_error": _short(exc)}
    env["probe_availability"] = avail
    print("  registry.probe_availability():")
    for k, v in avail.items():
        print(f"      {k:10s}: {v}")
    _hr()

    # Direct imports + versions for the two real-FHE libraries we depend on.
    versions: Dict[str, Any] = {}
    for human, modname in (("openfhe", "openfhe"), ("concrete", "concrete.fhe"),
                           ("tenseal", "tenseal"), ("numpy", "numpy")):
        ok, ver = _module_version(modname)
        versions[human] = {"importable": ok, "version": ver}
        status = _PASS if ok else _SKIP
        rec.record("A_imports", human, status, ver if ok else ver)
        line(f"import {human}", status, ver)
    env["versions"] = versions

    return env


# ======================================================================================
# (B) RAW LIBRARY SMOKE (bypassing crag_bench)
# ======================================================================================
def _import_openfhe_or_skip():
    """Import openfhe and verify the native extension; raise _Skip if unavailable."""
    try:
        import importlib

        ofhe = importlib.import_module("openfhe")
        importlib.import_module("openfhe.openfhe")  # native extension must load
    except Exception as exc:  # noqa: BLE001
        raise _Skip(f"openfhe not importable ({_short(exc)})")
    return ofhe


def _ckks_packed_values(pt) -> np.ndarray:
    """Extract real slot values from an OpenFHE CKKS Plaintext, build-agnostically.

    Newer openfhe-python exposes GetRealPackedValue() (reals); older builds expose
    GetCKKSPackedValue() (complex). VERIFY ON VM: prefer the real accessor; fall back.
    """
    for accessor in ("GetRealPackedValue", "GetCKKSPackedValue"):
        fn = getattr(pt, accessor, None)
        if fn is None:
            continue
        vals = fn()
        arr = np.asarray(vals)
        if np.iscomplexobj(arr):
            arr = arr.real
        return arr.astype(float)
    raise RuntimeError("Plaintext exposes neither GetRealPackedValue nor GetCKKSPackedValue")


def raw_openfhe_ckks() -> str:
    """Tiny OpenFHE CKKS context: encrypt [1,2,3], EvalAdd + EvalMult, decrypt, check."""
    ofhe = _import_openfhe_or_skip()

    params = ofhe.CCParamsCKKSRNS()
    params.SetMultiplicativeDepth(2)        # tiny depth -> fast context build
    params.SetScalingModSize(50)
    params.SetBatchSize(8)
    # Leave RingDim unset so OpenFHE picks the smallest secure N for this tiny budget,
    # which keeps the smoke test fast. (SetSecurityLevel defaults to HEStd_128_classic.)

    cc = ofhe.GenCryptoContext(params)
    cc.Enable(ofhe.PKESchemeFeature.PKE)
    cc.Enable(ofhe.PKESchemeFeature.KEYSWITCH)
    cc.Enable(ofhe.PKESchemeFeature.LEVELEDSHE)

    keys = cc.KeyGen()
    cc.EvalMultKeyGen(keys.secretKey)
    cc.EvalRotateKeyGen(keys.secretKey, [1, -1])

    a = [1.0, 2.0, 3.0]
    b = [4.0, 5.0, 6.0]
    pa = cc.MakeCKKSPackedPlaintext(a)
    pb = cc.MakeCKKSPackedPlaintext(b)
    ca = cc.Encrypt(keys.publicKey, pa)
    cb = cc.Encrypt(keys.publicKey, pb)

    c_add = cc.EvalAdd(ca, cb)
    c_mul = cc.EvalMult(ca, cb)

    # VERIFIED: CKKS Decrypt takes (ciphertext, secretKey) -- ciphertext FIRST.
    pt_add = cc.Decrypt(c_add, keys.secretKey)
    pt_add.SetLength(len(a))
    got_add = _ckks_packed_values(pt_add)[: len(a)]

    pt_mul = cc.Decrypt(c_mul, keys.secretKey)
    pt_mul.SetLength(len(a))
    got_mul = _ckks_packed_values(pt_mul)[: len(a)]

    want_add = np.array(a) + np.array(b)
    want_mul = np.array(a) * np.array(b)
    err_add = float(np.max(np.abs(got_add - want_add)))
    err_mul = float(np.max(np.abs(got_mul - want_mul)))
    if err_add > 1e-2 or err_mul > 1e-2:
        raise RuntimeError(
            f"CKKS result mismatch (add_err={err_add:.2e}, mul_err={err_mul:.2e}; "
            f"add={got_add.tolist()}, mul={got_mul.tolist()})"
        )
    return f"add={np.round(got_add,3).tolist()} mul={np.round(got_mul,3).tolist()} (max_err={max(err_add,err_mul):.1e})"


def raw_openfhe_binfhe() -> str:
    """Tiny binFHE context: STD128/GINX, KeyGen+BTKeyGen, encrypt two bits, AND, decrypt."""
    ofhe = _import_openfhe_or_skip()

    for sym in ("BinFHEContext", "GenerateBinFHEContext"):
        if not hasattr(ofhe, sym):
            # Some symbols live only on the context instance; GenerateBinFHEContext is a method.
            if sym == "GenerateBinFHEContext":
                continue
            raise _Skip(f"openfhe build lacks binFHE symbol {sym!r}")

    cc = ofhe.BinFHEContext()
    # VERIFIED: bare module-level constants STD128 / GINX (from `from openfhe import *`).
    std128 = getattr(ofhe, "STD128")
    ginx = getattr(ofhe, "GINX")
    cc.GenerateBinFHEContext(std128, ginx)

    sk = cc.KeyGen()
    cc.BTKeyGen(sk)

    # Boolean-gate path uses the default FRESH output; Encrypt(sk, bit) is sufficient.
    ct1 = cc.Encrypt(sk, 1)
    ct0 = cc.Encrypt(sk, 0)

    and_gate = getattr(ofhe, "AND")
    # VERIFIED: EvalBinGate(GATE, ct1, ct2) with a bare gate constant.
    ct_and = cc.EvalBinGate(and_gate, ct1, ct0)
    ct_and2 = cc.EvalBinGate(and_gate, ct1, ct1)

    # VERIFIED: binFHE Decrypt takes (secretKey, ciphertext [, p]) -- SECRET KEY first.
    r10 = int(cc.Decrypt(sk, ct_and))     # 1 AND 0 -> 0
    r11 = int(cc.Decrypt(sk, ct_and2))    # 1 AND 1 -> 1
    if (r10, r11) != (0, 1):
        raise RuntimeError(f"binFHE AND wrong: 1&0={r10} (exp 0), 1&1={r11} (exp 1)")
    return f"AND(1,0)={r10} AND(1,1)={r11} [STD128/GINX]"


def raw_concrete() -> str:
    """Tiny Concrete circuit: compile an add over a small inputset, run, check."""
    try:
        import concrete.fhe as fhe  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise _Skip(f"concrete.fhe not importable ({_short(exc)})")

    # VERIFIED: @fhe.compiler({...}) -> f.compile(inputset) -> circ.encrypt_run_decrypt(...).
    @fhe.compiler({"a": "encrypted", "b": "encrypted"})
    def add(a, b):
        return a + b

    inputset = [(0, 0), (3, 4), (7, 7), (5, 2), (1, 6)]
    circuit = add.compile(inputset)

    # encrypt_run_decrypt handles (lazy) key generation internally on first call.
    got = int(circuit.encrypt_run_decrypt(3, 4))
    if got != 7:
        raise RuntimeError(f"Concrete add wrong: 3+4={got} (exp 7)")

    # A second value to confirm the compiled circuit is reusable.
    got2 = int(circuit.encrypt_run_decrypt(5, 2))
    if got2 != 7:
        raise RuntimeError(f"Concrete add wrong on reuse: 5+2={got2} (exp 7)")
    return f"3+4={got} 5+2={got2}"


def section_raw(rec: Recorder) -> None:
    section("(B) RAW LIBRARY SMOKE (bypass crag_bench)")
    rec.run("B_raw", "openfhe_ckks", raw_openfhe_ckks)
    rec.run("B_raw", "openfhe_binfhe", raw_openfhe_binfhe)
    rec.run("B_raw", "concrete", raw_concrete)


# ======================================================================================
# (C) BACKEND-WRAPPER TEST (via crag_bench)
# ======================================================================================
def _resolve_small_security():
    """resolve_security(128, mult_depth=3) -- the small profile used for the wrapper tests."""
    from crag_bench.crypto_params.security import resolve_security

    return resolve_security(128, mult_depth=3)


def _build_bundle_or_skip(ckks_kind, tfhe_kind, security, label: str):
    """Build a bundle and verify the requested REAL backends were not degraded.

    The registry silently degrades a requested real backend to numpy/cost_model when the
    library is unavailable. For a preflight we must *detect* that degradation and SKIP
    rather than test an emulated backend and call it a real PASS.
    """
    from crag_bench.backends.registry import build_bundle
    from crag_bench.config.schema import BackendKind, BackendSelection

    sel = BackendSelection(ckks=ckks_kind, tfhe=tfhe_kind, conversion=BackendKind.NUMPY)
    bundle = build_bundle(sel, security, label=label)

    # Detect degradation by checking the actual concrete class name of each sub-backend.
    ckks_real = type(bundle.ckks).__name__
    tfhe_real = type(bundle.tfhe).__name__
    if ckks_kind == BackendKind.OPENFHE and ckks_real != "OpenFHECKKS":
        raise _Skip(f"openfhe CKKS degraded to {ckks_real} (library unavailable)")
    if tfhe_kind == BackendKind.OPENFHE and tfhe_real != "OpenFHETFHE":
        raise _Skip(f"openfhe TFHE degraded to {tfhe_real} (library unavailable)")
    if tfhe_kind == BackendKind.CONCRETE and tfhe_real != "ConcreteTFHE":
        raise _Skip(f"concrete TFHE degraded to {tfhe_real} (library unavailable)")
    return bundle


# ---- CKKS wrapper checks -------------------------------------------------------------
def _ckks_checks(rec: Recorder, group: str, bundle) -> None:
    """Exercise the CKKS public primitives against numpy. Each op caught individually."""
    ckks = bundle.ckks
    n = 8
    rng = np.random.default_rng(0)
    av = rng.standard_normal(n)
    bv = rng.standard_normal(n)

    # encrypt/decrypt round-trip
    state: Dict[str, Any] = {}

    def _encrypt() -> str:
        ca = ckks.encrypt(av.tolist())
        cb = ckks.encrypt(bv.tolist())
        back = np.asarray(ckks.decrypt(ca))[:n]
        err = float(np.max(np.abs(back - av)))
        if err > 1e-2:
            raise RuntimeError(f"encrypt/decrypt roundtrip err={err:.2e}")
        state["ca"], state["cb"] = ca, cb
        return f"roundtrip max_err={err:.1e}"

    if not rec.run(group, "encrypt/decrypt", _encrypt):
        return  # nothing else can run without ciphertexts

    def _add() -> str:
        cc = ckks.add(state["ca"], state["cb"])
        got = np.asarray(ckks.decrypt(cc))[:n]
        err = float(np.max(np.abs(got - (av + bv))))
        if err > 1e-2:
            raise RuntimeError(f"add err={err:.2e}")
        return f"max_err={err:.1e}"

    def _mul() -> str:
        cc = ckks.mul(state["ca"], state["cb"])
        got = np.asarray(ckks.decrypt(cc))[:n]
        err = float(np.max(np.abs(got - (av * bv))))
        if err > 1e-2:
            raise RuntimeError(f"mul err={err:.2e}")
        return f"max_err={err:.1e}"

    def _rotate() -> str:
        cc = ckks.rotate(state["ca"], 1)
        got = np.asarray(ckks.decrypt(cc))[:n]
        want = np.roll(av, -1)            # EvalRotate(k>0) shifts slots left by k
        err = float(np.max(np.abs(got[: n - 1] - want[: n - 1])))
        if err > 1e-2:
            raise RuntimeError(f"rotate err={err:.2e} got={np.round(got,2).tolist()}")
        return f"max_err={err:.1e}"

    def _dot() -> str:
        cc = ckks.dot(state["ca"], state["cb"], span=n)
        got = np.asarray(ckks.decrypt(cc))
        want = float(np.dot(av, bv))
        err = abs(float(got[0]) - want)
        if err > 1e-1:                   # inner-sum accumulates more noise
            raise RuntimeError(f"dot err={err:.2e} got={float(got[0]):.4f} want={want:.4f}")
        return f"slot0={float(got[0]):.4f} want={want:.4f} err={err:.1e}"

    rec.run(group, "add", _add)
    rec.run(group, "mul", _mul)
    rec.run(group, "rotate", _rotate)
    rec.run(group, "dot", _dot)


# ---- TFHE wrapper checks -------------------------------------------------------------
def _tfhe_checks(rec: Recorder, group: str, bundle) -> None:
    """Exercise the TFHE public primitives against ground truth. Each op caught alone."""
    tfhe = bundle.tfhe
    bits = int(getattr(tfhe.params, "plaintext_bits", 4))
    mod = 1 << bits
    # Use small values well inside the message space so wrap-around never confuses checks.
    x_val = min(3, mod - 1)
    y_val = min(1, mod - 1)

    state: Dict[str, Any] = {}

    def _encrypt_int() -> str:
        cx = tfhe.encrypt_int(x_val)
        cy = tfhe.encrypt_int(y_val)
        back = int(tfhe.decrypt_int(cx))
        if back != x_val:
            raise RuntimeError(f"encrypt_int/decrypt_int roundtrip got {back} exp {x_val}")
        state["cx"], state["cy"] = cx, cy
        return f"roundtrip {x_val}->{back}"

    if not rec.run(group, "encrypt_int/decrypt_int", _encrypt_int):
        return

    def _compare() -> str:
        # x_val (3) >= y_val (1) -> 1
        cge = tfhe.compare(state["cx"], state["cy"], ">=")
        got = int(tfhe.decrypt_int(cge))
        if got != 1:
            raise RuntimeError(f"compare {x_val}>={y_val} got {got} exp 1")
        clt = tfhe.compare(state["cy"], state["cx"], ">=")
        got2 = int(tfhe.decrypt_int(clt))
        if got2 != 0:
            raise RuntimeError(f"compare {y_val}>={x_val} got {got2} exp 0")
        return f"{x_val}>={y_val}=1 {y_val}>={x_val}=0"

    def _pbs() -> str:
        # identity LUT must return the input value unchanged.
        cid = tfhe.pbs(state["cx"], lambda v: v % mod)
        got = int(tfhe.decrypt_int(cid))
        if got != x_val:
            raise RuntimeError(f"pbs(identity) got {got} exp {x_val}")
        # a non-trivial LUT: v -> (v+1) mod 2**bits
        cinc = tfhe.pbs(state["cx"], lambda v: (v + 1) % mod)
        got2 = int(tfhe.decrypt_int(cinc))
        if got2 != (x_val + 1) % mod:
            raise RuntimeError(f"pbs(+1) got {got2} exp {(x_val + 1) % mod}")
        return f"id={got} inc={got2}"

    def _mux() -> str:
        sel1 = tfhe.encrypt_int(1)
        sel0 = tfhe.encrypt_int(0)
        # sel==1 -> a (x_val); sel==0 -> b (y_val)
        ma = int(tfhe.decrypt_int(tfhe.mux(sel1, state["cx"], state["cy"])))
        mb = int(tfhe.decrypt_int(tfhe.mux(sel0, state["cx"], state["cy"])))
        if ma != x_val or mb != y_val:
            raise RuntimeError(f"mux sel1->{ma}(exp {x_val}) sel0->{mb}(exp {y_val})")
        return f"sel1->{ma} sel0->{mb}"

    rec.run(group, "compare", _compare)
    rec.run(group, "pbs", _pbs)
    rec.run(group, "mux", _mux)


def section_wrapper(rec: Recorder, quick: bool) -> None:
    section("(C) BACKEND-WRAPPER TEST (via crag_bench)")
    if quick:
        print("  --quick: skipping wrapper section.")
        return

    try:
        from crag_bench.config.schema import BackendKind
        security = _resolve_small_security()
    except Exception as exc:  # noqa: BLE001
        line("setup small SecurityProfile", _FAIL, _short(exc))
        rec.record("C_setup", "security_profile", _FAIL, _short(exc))
        return
    line("resolve_security(128, mult_depth=3)", _PASS,
         f"CKKS N={security.ckks.ring_dim} depth={security.ckks.mult_depth}; "
         f"TFHE n={security.tfhe.lwe_dim} bits={security.tfhe.plaintext_bits}")

    # --- {OPENFHE ckks} -------------------------------------------------------------
    _hr()
    print("  selection: OPENFHE CKKS")
    grp = "C_openfhe_ckks"

    def _b_ofhe_ckks():
        return _build_bundle_or_skip(BackendKind.OPENFHE, BackendKind.COST_MODEL,
                                     security, "preflight_openfhe_ckks")
    bundle = _safe_build(rec, grp, _b_ofhe_ckks)
    if bundle is not None:
        _ckks_checks(rec, grp, bundle)

    # --- {CONCRETE tfhe} ------------------------------------------------------------
    _hr()
    print("  selection: CONCRETE TFHE")
    grp = "C_concrete_tfhe"

    def _b_concrete():
        return _build_bundle_or_skip(BackendKind.NUMPY, BackendKind.CONCRETE,
                                     security, "preflight_concrete_tfhe")
    bundle = _safe_build(rec, grp, _b_concrete)
    if bundle is not None:
        _tfhe_checks(rec, grp, bundle)

    # --- {OPENFHE tfhe} -------------------------------------------------------------
    _hr()
    print("  selection: OPENFHE TFHE (binFHE)")
    grp = "C_openfhe_tfhe"

    def _b_ofhe_tfhe():
        return _build_bundle_or_skip(BackendKind.NUMPY, BackendKind.OPENFHE,
                                     security, "preflight_openfhe_tfhe")
    bundle = _safe_build(rec, grp, _b_ofhe_tfhe)
    if bundle is not None:
        _tfhe_checks(rec, grp, bundle)


def _safe_build(rec: Recorder, group: str, builder: Callable[[], Any]):
    """Build a bundle, recording the build itself as a check; return bundle or None."""
    holder: Dict[str, Any] = {}

    def _do() -> str:
        bundle = builder()
        holder["bundle"] = bundle
        return f"built bundle '{bundle.label}'"

    rec.run(group, "build_bundle", _do)
    return holder.get("bundle")


# ======================================================================================
# (D) RECOMMENDATION
# ======================================================================================
def section_recommendation(rec: Recorder, quick: bool) -> Dict[str, Any]:
    section("(D) RECOMMENDATION")

    # CKKS: only real candidate exercised here is openfhe.
    ckks_choice = None
    ckks_reason = ""
    if rec.group_ok("C_openfhe_ckks"):
        ckks_choice = "openfhe"
        ckks_reason = "openfhe CKKS wrapper passed all primitives"
    elif rec.status_of("B_raw", "openfhe_ckks") == _PASS:
        ckks_choice = "openfhe"
        ckks_reason = "raw OpenFHE CKKS smoke passed (wrapper not fully green -- inspect above)"
    else:
        ckks_reason = "no real CKKS backend passed; fall back to tenseal (Windows) or numpy emulation"

    # TFHE: prefer concrete, then openfhe binFHE.
    tfhe_choice = None
    tfhe_reason = ""
    concrete_ok = rec.group_ok("C_concrete_tfhe") or rec.status_of("B_raw", "concrete") == _PASS
    ofhe_tfhe_ok = rec.group_ok("C_openfhe_tfhe") or rec.status_of("B_raw", "openfhe_binfhe") == _PASS
    if concrete_ok:
        tfhe_choice = "concrete"
        tfhe_reason = ("concrete TFHE passed"
                       if rec.group_ok("C_concrete_tfhe")
                       else "raw concrete smoke passed (wrapper not fully green -- inspect above)")
    elif ofhe_tfhe_ok:
        tfhe_choice = "openfhe_tfhe"
        tfhe_reason = ("openfhe binFHE passed (concrete unavailable/failed)"
                       if rec.group_ok("C_openfhe_tfhe")
                       else "raw openfhe binFHE smoke passed; concrete unavailable")
    else:
        tfhe_reason = "no real TFHE backend passed; fall back to cost_model/numpy emulation"

    if quick:
        # In quick mode the wrapper groups are empty; rely on the raw smokes only.
        ckks_reason += " (quick mode: based on raw smoke only)"
        tfhe_reason += " (quick mode: based on raw smoke only)"

    print(f"  real CKKS backend  : {ckks_choice or 'NONE'}")
    print(f"      reason         : {ckks_reason}")
    print(f"  real TFHE backend  : {tfhe_choice or 'NONE'}")
    print(f"      reason         : {tfhe_reason}")
    _hr()
    if ckks_choice and tfhe_choice:
        print(f"  -> recommended bundle for runs: ckks={ckks_choice}, tfhe={tfhe_choice}")
        print(f"     (BackendSelection: ckks={ckks_choice}, "
              f"tfhe={tfhe_choice if tfhe_choice != 'openfhe_tfhe' else 'openfhe'})")
    else:
        print("  -> NOT READY for a real run: at least one scheme has no working real backend.")
        print("     Inspect the FAIL rows above; the suite will otherwise silently degrade")
        print("     to emulation (numpy/cost_model), which is not a real-FHE validation.")

    return {
        "ckks": ckks_choice,
        "ckks_reason": ckks_reason,
        "tfhe": tfhe_choice,
        "tfhe_reason": tfhe_reason,
        "ready_for_real_run": bool(ckks_choice and tfhe_choice),
    }


# ======================================================================================
# Final matrix + JSON
# ======================================================================================
def print_matrix(rec: Recorder) -> Dict[str, str]:
    section("PASS / FAIL MATRIX")
    overall: Dict[str, str] = {}
    for group in sorted(rec.results):
        for name, info in rec.results[group].items():
            key = f"{group}.{name}"
            overall[key] = info["status"]
            tag = {_PASS: "[PASS]", _FAIL: "[FAIL]", _SKIP: "[SKIP]"}.get(info["status"], "[????]")
            detail = info["detail"]
            row = f"  {tag} {key}"
            if detail:
                row += f"  -- {detail}"
            print(row)
    n_pass = sum(1 for s in overall.values() if s == _PASS)
    n_fail = sum(1 for s in overall.values() if s == _FAIL)
    n_skip = sum(1 for s in overall.values() if s == _SKIP)
    _hr()
    print(f"  totals: {n_pass} PASS, {n_fail} FAIL, {n_skip} SKIP "
          f"(of {len(overall)} checks)")
    return overall


def write_json(out_dir: str, env: Dict[str, Any], rec: Recorder,
               recommendation: Dict[str, Any], overall: Dict[str, str],
               started: float) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "preflight.json")
    payload = {
        "schema": "crag_bench.preflight/1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.time() - started, 3),
        "environment": env,
        "results": rec.results,
        "matrix": overall,
        "recommendation": recommendation,
        "summary": {
            "pass": sum(1 for s in overall.values() if s == _PASS),
            "fail": sum(1 for s in overall.values() if s == _FAIL),
            "skip": sum(1 for s in overall.values() if s == _SKIP),
            "total": len(overall),
        },
    }
    # numpy/json safety: coerce any stray numpy scalars to native types.
    def _default(o: Any):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.ndarray,)):
            return o.tolist()
        return str(o)

    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=_default)
    return path


# ======================================================================================
# main
# ======================================================================================
def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="HPC preflight for crag_bench real FHE backends (run me first).")
    parser.add_argument("--out", default=os.path.join("results", "validation"),
                        help="output directory for preflight.json (default: results/validation)")
    parser.add_argument("--quick", action="store_true",
                        help="skip the (slower) backend-wrapper section; run env + raw smoke only")
    args = parser.parse_args(argv)

    started = time.time()
    rec = Recorder()

    print("crag_bench HPC preflight -- verifying REAL FHE backends before a long run.")
    print(f"started: {datetime.now(timezone.utc).isoformat()}")

    # Make sure crag_bench is importable; if not, env section still runs (it guards imports).
    try:
        import crag_bench  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] could not import crag_bench from CWD ({_short(exc)}); "
              "run me from the repo root or `pip install -e .` first.")

    env = section_environment(rec)
    section_raw(rec)
    try:
        section_wrapper(rec, args.quick)
    except Exception as exc:  # noqa: BLE001 -- never let the wrapper section abort the run
        line("wrapper section", _FAIL, _short(exc))
        rec.record("C_setup", "section", _FAIL, _short(exc))
        traceback.print_exc()

    recommendation = section_recommendation(rec, args.quick)
    overall = print_matrix(rec)

    try:
        path = write_json(args.out, env, rec, recommendation, overall, started)
        print(f"\n  wrote {path}")
    except Exception as exc:  # noqa: BLE001
        print(f"\n[warn] failed to write preflight.json: {_short(exc)}")

    # Exit code: 0 if ready for a real run (a real CKKS AND a real TFHE backend passed),
    # else 1 so a CI / wrapper script can gate the long run on this.
    ready = recommendation.get("ready_for_real_run", False)
    print(f"\noverall: {'READY' if ready else 'NOT READY'} for a real-FHE run "
          f"(exit {0 if ready else 1}).")
    return 0 if ready else 1


if __name__ == "__main__":
    sys.exit(main())
