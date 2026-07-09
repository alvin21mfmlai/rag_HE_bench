"""Level-2 component tests: similarity error, top-k / token agreement, generation cost.

Checks each RAG component (Sec. 5 stages s2..s6) on the numpy oracle: CKKS scoring is
numerically faithful, the TFHE control selections are exact, and the generation block
records real arithmetic work.
"""

from __future__ import annotations

import numpy as np
import pytest

from crag_bench.backends.base import OpType
from crag_bench.components import COMPONENTS, run_component


def test_components_registered():
    assert {"similarity", "topk", "context_assembly", "generation_block",
            "token_control"}.issubset(set(COMPONENTS))


def test_similarity_numerical_error_small(numpy_bundle, tiny_workload):
    out = run_component("similarity", numpy_bundle, tiny_workload, repeats=2, warmup=1)
    assert out.stage == "s2_similarity"
    assert out.error is not None and out.error < 1e-2
    assert out.utility["score_cosine"] > 0.99


def test_topk_agreement_exact_on_numpy(numpy_bundle, tiny_workload):
    scores = np.random.default_rng(0).standard_normal(tiny_workload.D)
    out = run_component("topk", numpy_bundle, tiny_workload, scores=scores,
                        k=tiny_workload.k, design_scheme="tfhe", repeats=2, warmup=1)
    assert out.stage == "s3_topk"
    assert out.utility["topk_agreement"] == pytest.approx(1.0)
    assert out.extra["pbs"] > 0  # bootstrap-class ops counted


def test_topk_ckks_scheme_consumes_depth(cost_model_bundle, tiny_workload):
    scores = np.random.default_rng(1).standard_normal(tiny_workload.D)
    out = run_component("topk", cost_model_bundle, tiny_workload, scores=scores,
                        k=tiny_workload.k, design_scheme="ckks", repeats=1, warmup=1)
    # CKKS-only top-k must pay multiplicative depth (it has no exact comparison).
    assert out.counter.total(OpType.MUL_CC) > 0
    assert out.extra["pbs"] == 0


def test_token_control_argmax_correct(numpy_bundle, tiny_workload):
    out = run_component("token_control", numpy_bundle, tiny_workload, scheme="tfhe",
                        repeats=2, warmup=1)
    assert out.stage == "s6_token_control"
    assert out.correct is True
    assert out.utility["token_agreement"] == pytest.approx(1.0)


def test_context_assembly_is_oblivious(numpy_bundle, tiny_workload):
    out = run_component("context_assembly", numpy_bundle, tiny_workload, scheme="tfhe",
                        repeats=2, warmup=1)
    assert out.stage == "s4_context"
    assert out.correct is True  # oblivious by construction
    assert 0.0 <= out.utility["padding_ratio"] <= 1.0


def test_generation_block_records_arithmetic(numpy_bundle, tiny_workload):
    out = run_component("generation_block", numpy_bundle, tiny_workload, repeats=1, warmup=1)
    assert out.stage == "s5_generation"
    mults = out.counter.total(OpType.MUL_CC) + out.counter.total(OpType.MUL_CP)
    assert mults > 0
    assert out.counter.total(OpType.ROTATE) > 0


# ---------------------------------------------------------------------------------
# Hierarchical CKKS->TFHE top-k (the intra-stage hybrid operator)
# ---------------------------------------------------------------------------------
def test_hierarchical_topk_agreement_exact(numpy_bundle, tiny_workload):
    scores = np.clip(np.random.default_rng(7).normal(0.3, 0.15, 500), -1, 1)
    out = run_component("topk", numpy_bundle, tiny_workload, scores=scores,
                        k=5, design_scheme="hybrid", repeats=1, warmup=0)
    assert out.utility["topk_agreement"] == pytest.approx(1.0)
    stats = out.extra["hierarchical"]
    assert stats["b_max"] >= 5 and stats["rounds"] >= 1


def test_hierarchical_pbs_constant_in_D(cost_model_bundle, tiny_workload):
    # PBS count must be O(B_max), independent of |D|; flat TFHE grows linearly.
    import numpy as _np
    pbs = {}
    for D in (500, 5000):
        s = _np.clip(_np.random.default_rng(D).normal(0.3, 0.15, D), -1, 1)
        out = run_component("topk", cost_model_bundle, tiny_workload, scores=s,
                            k=5, design_scheme="hybrid", repeats=1, warmup=0)
        pbs[D] = out.extra["pbs"]
        flat = run_component("topk", cost_model_bundle, tiny_workload, scores=s,
                             k=5, design_scheme="tfhe", repeats=1, warmup=0)
        assert flat.extra["pbs"] >= D  # flat is O(|D|)
    assert pbs[500] == pbs[5000]       # hierarchical is |D|-independent


def test_hierarchical_retention_no_overflow(numpy_bundle, tiny_workload):
    # Well-separated scores: band < B_max, lemma guarantees exact retention.
    import numpy as _np
    scores = _np.linspace(-0.9, 0.9, 200)  # maximally spread, tiny band
    out = run_component("topk", numpy_bundle, tiny_workload, scores=scores,
                        k=5, design_scheme="hybrid", repeats=1, warmup=0)
    assert out.extra["hierarchical"]["overflow"] == 0
    assert out.utility["topk_agreement"] == pytest.approx(1.0)
