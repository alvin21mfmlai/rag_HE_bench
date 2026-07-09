"""Backend abstraction and registry.

Concrete backends are imported lazily by the registry so that ``import crag_bench``
never fails when an optional FHE library is missing.
"""
from .base import (ARITHMETIC_OPS, CONTROL_OPS, CONVERSION_OPS, BackendBundle,
                   BackendCapabilities, CKKSBackend, CKKSParams, ConversionBackend,
                   CT, OpCounter, OpType, TFHEBackend, TFHEParams, estimate_bytes)
from .registry import (available_bundles, build_bundle, probe_availability)

__all__ = [
    "ARITHMETIC_OPS", "CONTROL_OPS", "CONVERSION_OPS", "BackendBundle",
    "BackendCapabilities", "CKKSBackend", "CKKSParams", "ConversionBackend", "CT",
    "OpCounter", "OpType", "TFHEBackend", "TFHEParams", "estimate_bytes",
    "available_bundles", "build_bundle", "probe_availability",
]
