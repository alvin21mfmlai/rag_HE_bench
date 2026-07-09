"""Metric-helper tests: retrieval quality, CKKS error, rank correlation, PBS aggregation."""

from __future__ import annotations

import numpy as np
import pytest

from crag_bench.backends.base import OpCounter, OpType
from crag_bench.metrics.crypto_metrics import pbs_class_count
from crag_bench.metrics.utility_metrics import (ckks_numerical_error, kendall_tau, mrr,
                                                ndcg_at_k, recall_at_k, token_agreement,
                                                topk_set_agreement)


def test_recall_at_k_hand_example():
    retrieved = ["d1", "d2", "d3", "d4"]
    relevant = {"d2", "d4", "d9"}
    # top-3 contains d2 only -> 1/3 of the 3 relevant.
    assert recall_at_k(retrieved, relevant, 3) == pytest.approx(1 / 3)
    assert recall_at_k(retrieved, relevant, 4) == pytest.approx(2 / 3)


def test_mrr_and_ndcg_reasonable():
    retrieved = ["d5", "d2", "d1"]
    relevant = {"d2"}
    assert mrr(retrieved, relevant) == pytest.approx(0.5)  # first relevant at rank 2
    assert 0.0 < ndcg_at_k(retrieved, relevant, 3) <= 1.0


def test_perfect_ranking_ndcg_is_one():
    retrieved = ["a", "b", "c"]
    relevant = {"a"}
    assert ndcg_at_k(retrieved, relevant, 3) == pytest.approx(1.0)


def test_ckks_numerical_error_zero_on_identical():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    err = ckks_numerical_error(x, x)
    assert err["mae"] == pytest.approx(0.0, abs=1e-12)
    assert err["rmse"] == pytest.approx(0.0, abs=1e-12)
    assert err["max_abs_err"] == pytest.approx(0.0, abs=1e-12)
    assert err["cosine"] == pytest.approx(1.0, abs=1e-9)


def test_topk_set_agreement():
    assert topk_set_agreement([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)
    assert topk_set_agreement([1, 2, 9], [1, 2, 3]) == pytest.approx(2 / 3)


def test_kendall_tau_monotonic():
    a = np.array([1.0, 2.0, 3.0, 4.0])
    assert kendall_tau(a, a) == pytest.approx(1.0)
    assert kendall_tau(a, a[::-1]) == pytest.approx(-1.0)


def test_token_agreement():
    assert token_agreement([3, 1, 4], [3, 1, 4]) == pytest.approx(1.0)
    assert token_agreement([3, 1, 4], [3, 9, 4]) == pytest.approx(2 / 3)


def test_pbs_class_count_aggregates_bootstrap_ops():
    c = OpCounter()
    c.record(OpType.PBS, 2)
    c.record(OpType.COMPARE, 3)
    c.record(OpType.MUX, 4)
    c.record(OpType.SIGN, 1)
    c.record(OpType.ADD_CC, 99)  # not bootstrap-class
    assert pbs_class_count(c) == 2 + 3 + 4 + 1
