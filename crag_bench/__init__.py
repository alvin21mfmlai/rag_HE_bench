"""crag_bench: Stage-Aware CKKS/TFHE Co-Design and Benchmarking for Confidential RAG Inference.

This package implements the small-to-large-scale benchmark *ladder* described in the
paper "Stage-Aware CKKS/TFHE Co-Design and Benchmarking for Confidential RAG Inference":

    Level 1 (kernel)     -- isolated encrypted operators (CKKS dot/rotate/rescale/bootstrap,
                            TFHE compare/PBS/argmax, CKKS<->TFHE conversion).
    Level 2 (component)  -- RAG components: similarity scoring, top-k selection, context
                            assembly, generation blocks, token control.
    Level 3 (small e2e)  -- bounded end-to-end confidential RAG on real corpora.
    Level 4 (large)      -- medium-to-large workloads; measured kernels composed with a
                            clearly-separated analytical model.

The design is *backend-agnostic*. Every encrypted operation is expressed against the
abstract :class:`~crag_bench.backends.base.CKKSBackend` /
:class:`~crag_bench.backends.base.TFHEBackend` interfaces, which are implemented by:

  * a calibrated analytical cost model (always available, pure-numpy),
  * a plaintext-emulation backend (real numerics for utility/correctness),
  * real FHE backends (OpenFHE CKKS + binFHE/TFHE; TenSEAL; Concrete).

Top-level imports here are deliberately dependency-light so that ``import crag_bench``
never fails because an optional FHE/embedding library is absent.
"""

from .version import __version__

__all__ = ["__version__"]
