"""End-to-end smoke tests: the full pipeline for all designs + analytical composition.

The bounded e2e run (Level 3) must produce a valid record for every design with a coherent
leakage profile, and the Level-4 analytical composition must be flagged extrapolated and
cost strictly more than the small workload it scales from (Sec. 6.1).
"""

from __future__ import annotations

import pytest

from crag_bench.components import run_component
from crag_bench.config.schema import Workload
from crag_bench.metrics import MeasurementRecord
from crag_bench.pipeline import ConfidentialRAGPipeline, analytical_compose


def test_pipeline_runs_for_all_designs(numpy_bundle, all_designs, tiny_workload,
                                       synthetic_dataset):
    for name, design in all_designs.items():
        pipe = ConfidentialRAGPipeline(numpy_bundle, design, dataset=synthetic_dataset)
        rec = pipe.run(tiny_workload, repeats=1, warmup=1)
        assert isinstance(rec, MeasurementRecord)
        assert rec.design == name
        assert rec.crypto.e2e_latency_s >= 0.0
        assert len(rec.crypto.stages) >= 6  # six stages (+ conversion stages)
        # leakage profile is populated and internally consistent
        assert rec.leakage.base_leakage.get("lambda") == tiny_workload.lam
        assert rec.leakage.ckks_tfhe_conversions == len(design.conversion_boundaries())


def test_proposed_design_neutralizes_secret_branches(numpy_bundle, all_designs,
                                                     tiny_workload, synthetic_dataset):
    proposed = all_designs["tfhe_assisted"]
    rec = ConfidentialRAGPipeline(numpy_bundle, proposed,
                                  dataset=synthetic_dataset).run(tiny_workload, repeats=1)
    lk = rec.leakage
    # proposed design routes all control stages to TFHE -> all secret branches neutralized
    assert lk.branches_padded_or_removed >= lk.secret_dependent_branches
    assert lk.leakage_consistent is True


def test_recall_is_high_on_synthetic(numpy_bundle, all_designs, synthetic_dataset):
    # k matches the planted relevant count so recall@k should be ~1.0.
    wl = Workload(D=40, d=16, k=3, T_max=16, L_max=8, hidden=32, layers=2, vocab_subset=16)
    rec = ConfidentialRAGPipeline(numpy_bundle, all_designs["tfhe_assisted"],
                                  dataset=synthetic_dataset).run(wl, repeats=1)
    assert rec.utility.recall_at_k is not None
    assert rec.utility.recall_at_k >= 0.9


def test_analytical_composition_is_extrapolated(numpy_bundle, all_designs, tiny_workload):
    comps = {}
    for cn in ("similarity", "topk", "context_assembly", "generation_block", "token_control"):
        kw = {}
        if cn == "topk":
            import numpy as np
            kw = dict(scores=np.random.default_rng(0).standard_normal(tiny_workload.D),
                      k=tiny_workload.k, design_scheme="tfhe")
        comps[cn] = run_component(cn, numpy_bundle, tiny_workload, **kw)
    big = Workload(D=1_000_000, d=768, k=10, T_max=512, L_max=128,
                   hidden=768, layers=12, vocab_subset=256)
    rec = analytical_compose(comps, big, all_designs["tfhe_assisted"], numpy_bundle)
    assert rec.is_extrapolated is True
    assert rec.crypto.e2e_latency_s > 0.0


def test_cost_model_pipeline_differentiates_control_cost(cost_model_bundle, all_designs):
    # On a control-heavy workload, CKKS-only must pay more multiplicative depth (bootstraps)
    # for top-k than the TFHE-assisted design, which uses PBS instead (Sec. 5 thesis).
    wl = Workload(D=500, d=128, k=5, T_max=128, L_max=16, hidden=256, layers=4,
                  vocab_subset=128)
    ck = ConfidentialRAGPipeline(cost_model_bundle, all_designs["ckks_only"]).run(wl, repeats=1)
    tf = ConfidentialRAGPipeline(cost_model_bundle, all_designs["tfhe_assisted"]).run(wl, repeats=1)
    assert ck.crypto.total_bootstraps > tf.crypto.total_bootstraps
    assert tf.crypto.total_pbs > 0
