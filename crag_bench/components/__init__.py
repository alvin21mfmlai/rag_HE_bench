"""Level-2 component benchmarks: full RAG stages (Sec. 6.1, "component" rung).

Where the Level-1 kernels (:mod:`crag_bench.kernels`) isolate a single homomorphic
operator, a Level-2 *component* measures one whole RAG stage of the operator map (Table 1),
returning a uniform :class:`~crag_bench.metrics.OpOutcome` with its canonical ``stage`` set
and the stage's utility metrics populated (Sec. 6.3):

  * ``similarity``        -- s2_similarity  : encrypted query-vs-corpus scoring (CKKS).
  * ``topk``              -- s3_topk        : encrypted top-k selection (TFHE / CKKS).
  * ``context_assembly``  -- s4_context     : oblivious context marshalling (TFHE / CKKS).
  * ``generation_block``  -- s5_generation  : one transformer block (CKKS).
  * ``token_control``     -- s6_token_control: argmax/stopping decode decision (TFHE / CKKS).

``COMPONENTS`` maps name -> function and :func:`run_component` dispatches by name, deriving
the per-component arguments (e.g. ``topk`` needs a score array + ``k``) from the workload or
from forwarded keyword arguments. The query-embedding stage s1 is a plain CKKS linear-algebra
kernel already covered at Level 1, so it has no separate component here.
"""

from __future__ import annotations

from typing import Callable, Dict

import numpy as np

from ..config.schema import Workload
from ..metrics import OpOutcome
from ..utils.seed import rng
from .context_assembly import run_context_assembly
from .generation_block import run_generation_block
from .similarity import run_similarity
from .token_control import run_token_control
from .topk import run_topk


# Canonical component registry: name -> callable. Each callable returns an OpOutcome with
# its ``stage`` field set to the corresponding RAG stage.
COMPONENTS: Dict[str, Callable[..., OpOutcome]] = {
    "similarity": run_similarity,
    "topk": run_topk,
    "context_assembly": run_context_assembly,
    "generation_block": run_generation_block,
    "token_control": run_token_control,
}


def _synth_scores(workload: Workload) -> np.ndarray:
    """Deterministic plaintext score vector of length ``D`` for the top-k component."""
    D = max(1, int(workload.D))
    return rng(9300 + D).standard_normal(D).astype(float)


def run_component(name: str, bundle, workload: Workload, **kw) -> OpOutcome:
    """Dispatch a component by name against ``bundle`` / ``workload``.

    Every component is callable as ``run_component(name, bundle, workload, **kw)``. The
    ``topk`` component additionally needs a 1-D score array and ``k``; when not supplied in
    ``kw`` these are derived from the workload (deterministic synthetic scores, ``k`` from
    ``workload.k``). ``**kw`` are otherwise forwarded verbatim (``repeats``, ``warmup``,
    ``scheme``/``design_scheme``, ``metric``, ``doc_emb``/``query_emb``, ``n_tokens``).

    Raises ``KeyError`` listing the known components if ``name`` is unrecognised.
    """
    try:
        fn = COMPONENTS[name]
    except KeyError:
        raise KeyError(
            f"unknown component {name!r}; known components: {sorted(COMPONENTS)}"
        ) from None

    if name == "topk":
        scores = kw.pop("scores", None)
        if scores is None:
            scores = _synth_scores(workload)
        k = kw.pop("k", int(workload.k))
        return fn(bundle, scores, k, **kw)

    return fn(bundle, workload, **kw)


__all__ = [
    "COMPONENTS", "run_component",
    "run_similarity", "run_topk", "run_context_assembly",
    "run_generation_block", "run_token_control",
]
