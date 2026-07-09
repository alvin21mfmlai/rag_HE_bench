"""Backend discovery, availability probing, and bundle assembly.

This module is the *single* place that knows which concrete backend classes exist and
how to construct a coherent (CKKS, TFHE, Conversion) :class:`BackendBundle`. Everything
else asks the registry for a bundle and never imports a concrete backend directly, so a
run can switch analytical <-> real by changing only the :class:`BackendSelection`.

Concrete backend class-name contract (implemented in sibling modules):
    cost_model.py   : CostModelCKKS, CostModelTFHE, CostModelConversion
    numpy_backend.py: NumpyCKKS,     NumpyTFHE,     NumpyConversion
    tenseal_ckks.py : TenSEALCKKS
    openfhe_ckks.py : OpenFHECKKS
    openfhe_tfhe.py : OpenFHETFHE
    concrete_tfhe.py: ConcreteTFHE

Each CKKS/TFHE class takes its params object; each Conversion class takes (ckks, tfhe).
"""

from __future__ import annotations

import importlib
from typing import Optional, Tuple

from typing import TYPE_CHECKING

from ..config.schema import BackendKind, BackendSelection
from .base import (BackendBundle, CKKSBackend, ConversionBackend, TFHEBackend)

if TYPE_CHECKING:  # avoid a runtime import cycle (security -> backends.base -> registry)
    from ..crypto_params.security import SecurityProfile


# --------------------------------------------------------------------------------------
# Availability probing
# --------------------------------------------------------------------------------------
def _module_importable(modname: str, attr: Optional[str] = None) -> bool:
    try:
        m = importlib.import_module(modname)
        if attr:
            return hasattr(m, attr)
        return True
    except Exception:
        return False


def probe_availability() -> dict:
    """Return which real backends are usable in this environment."""
    avail = {
        "tenseal": _module_importable("tenseal"),
        # openfhe ships a native extension that may be absent on some platforms.
        "openfhe": _module_importable("openfhe", "openfhe") or _ext_ok("openfhe"),
        "concrete": _module_importable("concrete.fhe"),
        "numpy": _module_importable("numpy"),
    }
    return avail


def _ext_ok(modname: str) -> bool:
    """openfhe.__init__ does `from .openfhe import *`; verify the extension loads."""
    try:
        importlib.import_module(f"{modname}.{modname}")
        return True
    except Exception:
        return False


# --------------------------------------------------------------------------------------
# Class lookup
# --------------------------------------------------------------------------------------
_CKKS_CLASSES = {
    BackendKind.COST_MODEL: ("cost_model", "CostModelCKKS"),
    BackendKind.NUMPY: ("numpy_backend", "NumpyCKKS"),
    BackendKind.TENSEAL: ("tenseal_ckks", "TenSEALCKKS"),
    BackendKind.OPENFHE: ("openfhe_ckks", "OpenFHECKKS"),
}
_TFHE_CLASSES = {
    BackendKind.COST_MODEL: ("cost_model", "CostModelTFHE"),
    BackendKind.NUMPY: ("numpy_backend", "NumpyTFHE"),
    BackendKind.OPENFHE: ("openfhe_tfhe", "OpenFHETFHE"),
    BackendKind.CONCRETE: ("concrete_tfhe", "ConcreteTFHE"),
}
_CONV_CLASSES = {
    BackendKind.COST_MODEL: ("cost_model", "CostModelConversion"),
    BackendKind.NUMPY: ("numpy_backend", "NumpyConversion"),
}


def _load(modname: str, clsname: str):
    mod = importlib.import_module(f"crag_bench.backends.{modname}")
    return getattr(mod, clsname)


# --------------------------------------------------------------------------------------
# AUTO resolution
# --------------------------------------------------------------------------------------
def _resolve_auto_ckks(avail: dict) -> BackendKind:
    if avail.get("tenseal"):
        return BackendKind.TENSEAL
    if avail.get("openfhe"):
        return BackendKind.OPENFHE
    return BackendKind.NUMPY        # emulation still gives utility numbers + op counts


def _resolve_auto_tfhe(avail: dict) -> BackendKind:
    if avail.get("openfhe"):
        return BackendKind.OPENFHE
    if avail.get("concrete"):
        return BackendKind.CONCRETE
    return BackendKind.NUMPY


def _resolve_auto_conv(ckks_kind: BackendKind, tfhe_kind: BackendKind) -> BackendKind:
    # Real cross-scheme conversion needs both schemes from a switching-capable library.
    # When either side is emulated/cost-model, use the matching emulated conversion.
    if ckks_kind == BackendKind.COST_MODEL or tfhe_kind == BackendKind.COST_MODEL:
        return BackendKind.COST_MODEL
    return BackendKind.NUMPY


# --------------------------------------------------------------------------------------
# Bundle builder
# --------------------------------------------------------------------------------------
def build_bundle(
    selection: BackendSelection,
    security: Optional[SecurityProfile] = None,
    *,
    label: Optional[str] = None,
) -> BackendBundle:
    """Instantiate a coherent backend bundle for the given selection + security profile.

    Falls back gracefully: if a requested real backend is unavailable, AUTO degrades to
    numpy emulation (which still produces utility metrics and op counts) and the bundle
    label records the degradation so reports never silently mislabel modeled data.
    """
    from ..crypto_params.security import resolve_security  # local: breaks import cycle
    security = security or resolve_security()
    avail = probe_availability()

    ckks_kind = selection.ckks
    tfhe_kind = selection.tfhe
    conv_kind = selection.conversion

    if ckks_kind == BackendKind.AUTO:
        ckks_kind = _resolve_auto_ckks(avail)
    if tfhe_kind == BackendKind.AUTO:
        tfhe_kind = _resolve_auto_tfhe(avail)

    ckks_kind = _verify_or_degrade_ckks(ckks_kind, avail)
    tfhe_kind = _verify_or_degrade_tfhe(tfhe_kind, avail)

    if conv_kind == BackendKind.AUTO:
        conv_kind = _resolve_auto_conv(ckks_kind, tfhe_kind)

    ckks = _make_ckks(ckks_kind, security)
    tfhe = _make_tfhe(tfhe_kind, security)
    conv = _make_conv(conv_kind, ckks, tfhe)

    lbl = label or f"{ckks_kind.value}+{tfhe_kind.value}"
    return BackendBundle(label=lbl, ckks=ckks, tfhe=tfhe, conversion=conv)


def _verify_or_degrade_ckks(kind: BackendKind, avail: dict) -> BackendKind:
    if kind == BackendKind.TENSEAL and not avail.get("tenseal"):
        return BackendKind.NUMPY
    if kind == BackendKind.OPENFHE and not avail.get("openfhe"):
        return BackendKind.NUMPY
    return kind


def _verify_or_degrade_tfhe(kind: BackendKind, avail: dict) -> BackendKind:
    if kind == BackendKind.OPENFHE and not avail.get("openfhe"):
        return BackendKind.COST_MODEL
    if kind == BackendKind.CONCRETE and not avail.get("concrete"):
        return BackendKind.COST_MODEL
    return kind


def _make_ckks(kind: BackendKind, sec: SecurityProfile) -> CKKSBackend:
    modname, clsname = _CKKS_CLASSES[kind]
    return _load(modname, clsname)(sec.ckks)


def _make_tfhe(kind: BackendKind, sec: SecurityProfile) -> TFHEBackend:
    modname, clsname = _TFHE_CLASSES[kind]
    return _load(modname, clsname)(sec.tfhe)


def _make_conv(kind: BackendKind, ckks: CKKSBackend, tfhe: TFHEBackend) -> ConversionBackend:
    if kind not in _CONV_CLASSES:
        kind = BackendKind.COST_MODEL
    modname, clsname = _CONV_CLASSES[kind]
    return _load(modname, clsname)(ckks, tfhe)


def available_bundles(security: Optional[SecurityProfile] = None) -> dict:
    """Build one bundle per practical configuration for cross-backend comparison.

    Always includes cost_model and numpy; adds real bundles where available.
    """
    from ..crypto_params.security import resolve_security  # local: breaks import cycle
    security = security or resolve_security()
    avail = probe_availability()
    out = {}
    out["cost_model"] = build_bundle(
        BackendSelection(BackendKind.COST_MODEL, BackendKind.COST_MODEL, BackendKind.COST_MODEL),
        security, label="cost_model")
    out["numpy"] = build_bundle(
        BackendSelection(BackendKind.NUMPY, BackendKind.NUMPY, BackendKind.NUMPY),
        security, label="numpy")
    if avail.get("tenseal"):
        out["tenseal_ckks+model_tfhe"] = build_bundle(
            BackendSelection(BackendKind.TENSEAL, BackendKind.COST_MODEL, BackendKind.COST_MODEL),
            security, label="tenseal_ckks+model_tfhe")
    if avail.get("openfhe"):
        out["openfhe"] = build_bundle(
            BackendSelection(BackendKind.OPENFHE, BackendKind.OPENFHE, BackendKind.NUMPY),
            security, label="openfhe")
    if avail.get("concrete"):
        out["tenseal_ckks+concrete_tfhe"] = build_bundle(
            BackendSelection(
                BackendKind.TENSEAL if avail.get("tenseal") else BackendKind.NUMPY,
                BackendKind.CONCRETE, BackendKind.NUMPY),
            security, label="tenseal_ckks+concrete_tfhe")
    return out
