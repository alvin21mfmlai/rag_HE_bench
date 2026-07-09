"""Placement-engine tests: conversion boundaries and the conservative placement rule."""

from __future__ import annotations

from crag_bench.config.presets import make_designs
from crag_bench.pipeline.placement import STAGE_TO_COMPONENT, PlacementEngine


def test_proposed_design_conversion_boundaries():
    proposed = make_designs()["tfhe_assisted"]
    assert proposed.conversion_boundaries() == [
        ("s2_similarity", "s3_topk"),
        ("s4_context", "s5_generation"),
        ("s5_generation", "s6_token_control"),
    ]


def test_ckks_only_has_no_conversions():
    ckks_only = make_designs()["ckks_only"]
    assert ckks_only.conversion_boundaries() == []


def test_alt_hybrid_single_boundary():
    alt = make_designs()["alt_hybrid"]
    # Coarse split: one CKKS->TFHE switch after similarity, then it stays in TFHE.
    assert alt.conversion_boundaries() == [("s2_similarity", "s3_topk")]


def test_placement_engine_recommend():
    eng = PlacementEngine(make_designs()["tfhe_assisted"])
    rec = eng.recommend({
        "s1_query_embed": "arithmetic",
        "s2_similarity": "arithmetic",
        "s3_topk": "control",
        "s4_context": "control",
        "s5_generation": "arithmetic",
        "s6_token_control": "control",
    })
    assert rec["s2_similarity"] == "CKKS"
    assert rec["s3_topk"] == "TFHE"
    assert rec["s6_token_control"] == "TFHE"


def test_placement_engine_classify_conversion_dominant():
    eng = PlacementEngine(make_designs()["tfhe_assisted"])
    rec = eng.recommend({"s4_context": "conversion"})
    assert rec["s4_context"] == "Boundary"


def test_stage_to_component_covers_all_stages():
    from crag_bench.config.schema import DesignSpec
    for stage in DesignSpec.STAGES:
        assert stage in STAGE_TO_COMPONENT
