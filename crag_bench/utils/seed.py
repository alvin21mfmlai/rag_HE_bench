"""Deterministic seeding across numpy / random / torch for reproducibility."""

from __future__ import annotations

import os
import random


def set_global_seed(seed: int = 1234) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed % (2**32 - 1))
    except Exception:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def rng(seed: int = 1234):
    """Return a numpy Generator for local, reproducible randomness."""
    import numpy as np
    return np.random.default_rng(seed)
