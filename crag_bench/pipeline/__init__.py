"""Pipeline layer: stage-aware placement and end-to-end confidential RAG (Sec. 5).

This package ties the Level-2 components into the full six-stage confidential-RAG pipeline
(:class:`~crag_bench.pipeline.rag_pipeline.ConfidentialRAGPipeline`, Level 3) and the
analytical large-scale composition (:func:`~crag_bench.pipeline.composition.analytical_compose`,
Level 4), driven by the stage-aware placement policy of
:class:`~crag_bench.pipeline.placement.PlacementEngine` (Sec. 5.3).

The placement engine has no heavy dependencies and is always exported. The pipeline /
composition modules pull in the components layer; their imports are still guarded so a
missing optional dependency in a downstream component can never make
``import crag_bench.pipeline`` fail.
"""

from __future__ import annotations

from .placement import PlacementEngine, STAGE_TO_COMPONENT

__all__ = ["PlacementEngine", "STAGE_TO_COMPONENT"]

# -- end-to-end pipeline + Level-4 composition -----------------------------------------
try:  # pragma: no cover - guarded against optional-dependency import errors downstream
    from .rag_pipeline import ConfidentialRAGPipeline

    __all__.append("ConfidentialRAGPipeline")
except ImportError:
    pass

try:  # pragma: no cover - guarded against optional-dependency import errors downstream
    from .composition import analytical_compose

    __all__.append("analytical_compose")
except ImportError:
    pass
