"""Environment capture for provenance (recorded in every result file)."""

from __future__ import annotations

import platform
import sys
from typing import Any, Dict


def capture_env() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
    }
    try:
        import os
        info["cpu_count"] = os.cpu_count()
    except Exception:
        pass
    for mod in ("numpy", "scipy", "tenseal", "openfhe", "torch", "sentence_transformers"):
        try:
            m = __import__(mod)
            info[f"{mod}_version"] = getattr(m, "__version__", "present")
        except Exception:
            info[f"{mod}_version"] = None
    try:
        from ..backends.registry import probe_availability
        info["fhe_available"] = probe_availability()
    except Exception:
        pass
    return info
