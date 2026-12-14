"""Tests for colopola_mm.evaluation.stats.

Run: pytest test_stats.py
"""
import math
import sys
import os

import numpy as np
import pytest
from scipy import stats as sps

# Make sure we import from the source tree
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

try:
    import colopola_mm.evaluation.stats as S
except ImportError:
    # Fallback: allow running directly from the evaluation directory
    import stats as S


# ---------------------------------------------------------------------------
# wilson_ci
# ---------------------------------------------------------------------------

class TestWilsonCI:
    def test_n_zero_returns_full_interval(self):
        assert S.wilson_ci(0, 0) == (0.0, 1.0)
        assert S.wilson_ci(5, 0) == (0.0, 1.0)  # k ignored when n == 0

    def test_half_successes(self):
        lo, hi = S.wilson_ci(5, 10)
        assert 0.0 <= lo <= 0.5 <= hi <= 1.0
        # Wilson interval for 5/10 ~ around 0.5
        assert abs((lo + hi) - 1.0) < 1e-12  # symmetric around 0.5

    def test_all_successes(self):
        lo, hi = S.wilson_ci(10, 10)
        assert lo >= 0.0
        assert hi == pytest.approx(1.0, abs=1e-12)
        assert lo < hi

    def test_all_failures(self):
        lo, hi = S.wilson_ci(0, 10)
        assert lo == 0.0
        assert hi <= 1.0
        assert lo < hi

    def test_k_equals_n(self):
        lo, hi = S.wilson_ci(100, 100)
        assert hi == 1.0
        assert lo > 0.0

    def test_bounds_are_ordered(self):
        for k in range(0, 11):
            lo, hi = S.wilson_ci(k, 10)
            assert lo <= hi

    def test_monotonic_in_k(self):
        # Higher success count should give a CI centered higher
        lo5, hi5 = S.wilson_ci(5, 20)
        lo10, hi10 = S.wilson_ci(10, 20)
        assert lo10 >= lo5
        assert hi10 >= hi5

    def test_large_n_narrow_interval(self):
        lo_big, hi_big = S.wilson_ci(4950, 10000)
        lo_small, hi_small = S.wilson_ci(495, 1000)
        # Same proportion, more data -> narrower interval
        assert (hi_big - lo_big) <= (hi_small - lo_small)

    def test_zero_var_when_p_edge(self):
        # p = 0 or p = 1 -> the sqrt term still has z^2/(4n) so half > 0
        lo, hi = S.wilson_ci(0, 100)
        assert lo == pytest.approx(0.0, abs=1e-12) and hi > 0.0
        lo, hi = S.wilson_ci(100, 100)
        assert hi == pytest.approx(1.0, abs=1e-12) and lo < 1.0

    def test_known_value(self):
        # 1/1 with default z
        z = 1.959963984540054
        lo, hi = S.wilson_ci(1, 1, z=z)
        assert 0.0 <= lo <= hi <= 1.0


# ---------------------------------------------------------------------------
# t_ci_95
# ---------------------------------------------------------------------------

class TestTCI95:
    def test_empty_array(self):
        lo, hi = S.t_ci_95(np.array([]))
        assert math.isnan(lo) and math.isnan(hi)

    def test_single_value(self):
        lo, hi = S.t_ci_95(np.array([42.0]))
        assert lo == 42.0
        assert hi == 42.0

    def test_constant_values(self):
        arr = np.array([3.0, 3.0, 3.0, 3.0])
        lo, hi = S.t_ci_95(arr)
        assert lo == 3.0 and hi == 3.0

    def test_two_values(self):
        arr = np.array([1.0, 3.0])
        lo, hi = S.t_ci_95(arr)
        # mean = 2.0, ddof=1 std = sqrt(2)
        assert lo < 2.0 < hi
        assert lo == hi - (hi - lo)  # symmetric around mean

    def test_symmetric_around_mean(self):
        rng = np.random.default_rng(0)
        arr = rng.normal(5.0, 2.0, size=50)
        lo, hi = S.t_ci_95(arr)
        assert abs((lo + hi) / 2.0 - float(np.mean(arr))) < 1e-9

    def test_wider_with_more_spread(self):
        tight = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
        spread = np.array([0.0, 5.0, -3.0, 4.0, 1.0])
        lo_t, hi_t = S.t_ci_95(tight)
        lo_s, hi_s = S.t_ci_95(spread)
        assert hi_t - lo_t <= hi_s - lo_s

    def test_returns_floats(self):
        lo, hi = S.t_ci_95(np.array([1.0, 2.0, 3.0]))
        assert isinstance(lo, float)
        assert isinstance(hi, float)


# ---------------------------------------------------------------------------
# _compute_midrank
# ---------------------------------------------------------------------------

class TestMidrank:
    def test_simple_ordered(self):
        # 1, 2, 3 -> midranks are 1, 2, 3 (no ties)
        assert np.allclose(S._compute_midrank(np.array([1.0, 2.0, 3.0])),
                           [1.0, 2.0, 3.0])

    def test_all_ties(self):
        # all equal -> each gets 0.5*(0 + N - 1) + 1 = 0.5*(N-1)+1
        vals = np.array([7.0, 7.0, 7.0, 7.0])
        mr = S._compute_midrank(vals)
        expected = 0.5 * (4 - 1) + 1.0  # = 2.5
        assert np.allclose(mr, expected)

    def test_partial_ties(self):
        # [1, 1, 2] -> ranks: 1 and 2 tie -> midrank 1.5 each; 3 -> 3
        vals = np.array([1.0, 1.0, 2.0])
        mr = S._compute_midrank(vals)
        assert np.allclose(mr, [1.5, 1.5, 3.0])

    def test_reverse_order_input(self):
        vals = np.array([3.0, 1.0, 2.0])
        mr = S._compute_midrank(vals)
        assert np.allclose(mr, [3.0, 1.0, 2.0])

    def test_single_element(self):
        assert np.allclose(S._compute_midrank(np.array([5.0])), [1.0])

    def test_invariant_to_shifting(self):
        base = np.array([0.0, 1.0, 1.0, 2.0, 5.0])
        shifted = base + 100.0
        assert np.allclose(S._compute_midrank(base), S._compute_midrank(shifted))


# ---------------------------------------------------------------------------
# delong_roc_variance / delong_test
# ---------------------------------------------------------------------------

def _mk_binary(gt, preds):
    return np.asarray(gt, dtype=np.float64), np.asarray(preds, dtype=np.float64)


class TestDelongROCVariance:
    def test_perfect_predictions(self):
        gt = np.array([0, 0, 0, 1, 1, 1], dtype=np.float64)
        preds = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9], dtype=np.float64)
        auc, (v01, v10) = S.delong_roc_variance(gt, preds)
        assert auc == pytest.approx(1.0)
        assert len(v01) == 3  # m positives
        assert len(v10) == 3  # n negatives

    def test_reversed_predictions_auc_zero(self):
        gt = np.array([0, 0, 1, 1], dtype=np.float64)
        preds = np.array([0.9, 0.8, 0.2, 0.1], dtype=np.float64)
        auc, _ = S.delong_roc_variance(gt, preds)
        assert auc == pytest.approx(0.0)

    def test_auc_between_0_and_1(self):
        rng = np.random.default_rng(1)
        gt = rng.integers(0, 2, size=50).astype(np.float64)
        preds = rng.random(50)
        auc, _ = S.delong_roc_variance(gt, preds)
        assert 0.0 <= auc <= 1.0

    def test_m_or_n_zero(self):
        # All labels the same -> one group empty
        gt = np.array([1, 1, 1], dtype=np.float64)
        preds = np.array([0.5, 0.5, 0.5], dtype=np.float64)
        # label_1_count = 3, so neg = empty (n = 0)
        # AUC = tz[:m].sum() - tx.sum() over (m*n) = divide by 0 -> inf/nan
        # Guard: the source divides by m*n with m=3, n=0 -> ZeroDivisionError in Python?
        # numpy float divide -> inf with warning. We assert it does not raise.
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = S.delong_roc_variance(gt, preds)
        assert result is not None


class TestDelongTest:
    def test_identical_predictions_p_one(self):
        rng = np.random.default_rng(2)
        gt = rng.integers(0, 2, size=100).astype(np.float64)
        preds = rng.random(100)
        auc1, auc2, p = S.delong_test(gt, preds, preds.copy())
        assert auc1 == auc2
        assert p == 1.0

    def test_different_predictions_finite_p(self):
        rng = np.random.default_rng(3)
        gt = rng.integers(0, 2, size=200).astype(np.float64)
        p1 = rng.random(200)
        p2 = rng.random(200)
        auc1, auc2, p = S.delong_test(gt, p1, p2)
        assert 0.0 <= p <= 1.0
        assert 0.0 <= auc1 <= 1.0
        assert 0.0 <= auc2 <= 1.0

    def test_var_diff_tiny_returns_one(self):
        # Craft predictions where v01 and v10 are identical between p1 and p2
        # so var_diff == 0 -> p = 1.0
        gt = np.array([0, 0, 1, 1], dtype=np.float64)
        preds = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float64)
        auc1, auc2, p = S.delong_test(gt, preds, preds.copy())
        assert p == 1.0

    def test_return_types(self):
        gt = np.array([0, 0, 1, 1, 0, 1], dtype=np.float64)
        p1 = np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.7], dtype=np.float64)
        p2 = np.array([0.2, 0.1, 0.7, 0.8, 0.4, 0.6], dtype=np.float64)
        a1, a2, p = S.delong_test(gt, p1, p2)
        assert isinstance(a1, float)
        assert isinstance(a2, float)
        assert isinstance(p, float)


# ---------------------------------------------------------------------------
# exact_mcnemar
# ---------------------------------------------------------------------------

class TestExactMcNemar:
    def test_all_agree(self):
        t = np.array([0, 0, 1, 1])
        a = np.array([0, 0, 1, 1])
        b = np.array([0, 0, 1, 1])
        res = S.exact_mcnemar(t, a, b)
        assert res["a_correct_b_wrong"] == 0
        assert res["b_correct_a_wrong"] == 0
        assert res["discordant"] == 0
        assert res["p_mcnemar"] == 1.0

    def test_one_side_wins(self):
        t = np.array([0, 1, 0, 1])
        a = np.array([0, 1, 0, 0])  # a wrong on idx 3
        b = np.array([0, 1, 0, 1])  # b correct on all
        res = S.exact_mcnemar(t, a, b)
        assert res["b_correct_a_wrong"] == 1
        assert res["a_correct_b_wrong"] == 0
        assert res["discordant"] == 1
        assert 0.0 <= res["p_mcnemar"] <= 1.0

    def test_symmetric_discordant(self):
        t = np.array([0, 1, 0, 1, 0, 1])
        a = np.array([1, 0, 1, 0, 1, 1])  # correct only at idx 5
        b = np.array([0, 1, 0, 1, 0, 0])  # correct at idx 0..4, wrong at idx 5
        res = S.exact_mcnemar(t, a, b)
        assert res["a_correct_b_wrong"] == 1
        assert res["b_correct_a_wrong"] == 5
        assert res["discordant"] == 6
        assert 0.0 <= res["p_mcnemar"] <= 1.0

    def test_empty_arrays(self):
        t = np.array([])
        a = np.array([])
        b = np.array([])
        res = S.exact_mcnemar(t, a, b)
        assert res["discordant"] == 0
        assert res["p_mcnemar"] == 1.0

    def test_keys_present(self):
        res = S.exact_mcnemar(np.array([0, 1]), np.array([0, 0]), np.array([1, 1]))
        assert set(res.keys()) == {
            "a_correct_b_wrong",
            "b_correct_a_wrong",
            "discordant",
            "p_mcnemar",
        }

    def test_perfect_vs_imperfect(self):
        t = np.array([0, 0, 0, 0, 0])
        a = np.array([0, 0, 0, 0, 0])
        b = np.array([0, 0, 0, 0, 1])
        res = S.exact_mcnemar(t, a, b)
        assert res["a_correct_b_wrong"] == 1
        assert res["b_correct_a_wrong"] == 0
        assert res["discordant"] == 1


# ---------------------------------------------------------------------------
# holm_bonferroni
# ---------------------------------------------------------------------------

class TestHolmBonferroni:
    def test_empty(self):
        assert S.holm_bonferroni([]) == []

    def test_single_pvalue(self):
        assert S.holm_bonferroni([0.03]) == [0.03]
        assert S.holm_bonferroni([0.5]) == [0.5]
        assert S.holm_bonferroni([0.99]) == [0.99]

    def test_sorted_already(self):
        # p = [0.01, 0.02, 0.05, 0.10]  m = 4
        # rank0: min(1, 4*0.01)=0.04
        # rank1: min(1, 3*0.02)=0.06
        # rank2: min(1, 2*0.05)=0.10
        # rank3: min(1, 1*0.10)=0.10
        # running_max: 0.04, 0.06, 0.10, 0.10
        adj = S.holm_bonferroni([0.01, 0.02, 0.05, 0.10])
        assert adj == [0.04, 0.06, 0.10, 0.10]

    def test_unsorted_preserves_order(self):
        # p = [0.05, 0.01]  sorted -> [0.01(idx1), 0.05(idx0)]
        # rank0: min(1, 2*0.01)=0.02 -> adj[1]=0.02
        # rank1: min(1, 1*0.05)=0.05 -> running_max=max(0.02,0.05)=0.05 -> adj[0]=0.05
        adj = S.holm_bonferroni([0.05, 0.01])
        assert adj == [0.05, 0.02]

    def test_cap_at_one(self):
        # large p-values should not exceed 1.0
        adj = S.holm_bonferroni([0.9, 0.95])
        assert all(v <= 1.0 for v in adj)

    def test_non_decreasing(self):
        # Holm adjustments are monotone: later (larger) p-values get >= earlier
        rng = np.random.default_rng(4)
        pvals = list(rng.random(20))
        adj = S.holm_bonferroni(pvals)
        # The adjusted values, when sorted by original p-value, are non-decreasing
        order = np.argsort(pvals)
        sorted_adj = [adj[i] for i in order]
        for i in range(1, len(sorted_adj)):
            assert sorted_adj[i] >= sorted_adj[i - 1] - 1e-15

    def test_zero_pvalue(self):
        adj = S.holm_bonferroni([0.0, 0.05, 0.1])
        assert adj[0] == 0.0  # smallest gets running_max starting from 0
        # actually running_max starts at 0; rank0 val = 0, running_max = 0
        # rank1 val = min(1, 2*0.05)=0.10 -> running_max=0.10
        # rank2 val = min(1, 1*0.1)=0.10 -> running_max=0.10
        assert adj[1] == pytest.approx(0.10)
        assert adj[2] == pytest.approx(0.10)

    def test_m_one(self):
        adj = S.holm_bonferroni([0.123])
        assert adj == [0.123]


# ---------------------------------------------------------------------------
# bh_fdr
# ---------------------------------------------------------------------------

class TestBHFDR:
    def test_empty(self):
        assert S.bh_fdr([]) == []

    def test_single_pvalue(self):
        assert S.bh_fdr([0.03]) == [0.03]
        assert S.bh_fdr([0.7]) == [0.7]

    def test_sorted_input(self):
        # p = [0.01, 0.02, 0.05, 0.10]  m = 4
        # reverse iterate (from largest to smallest rank):
        # rank=4 (p=0.10): val = min(1, 4/4*0.10) = 0.10 -> running_min=0.10
        # rank=3 (p=0.05): val = min(1, 4/3*0.05) = 0.0667 -> running_min=0.0667
        # rank=2 (p=0.02): val = min(1, 4/2*0.02) = 0.04 -> running_min=0.04
        # rank=1 (p=0.01): val = min(1, 4/1*0.01) = 0.04 -> running_min=0.04
        adj = S.bh_fdr([0.01, 0.02, 0.05, 0.10])
        expected = [0.04, 0.04, 0.06666667, 0.10]
        for a, e in zip(adj, expected):
            assert a == pytest.approx(e, abs=1e-6)

    def test_unsorted_preserves_order(self):
        # p = [0.05, 0.01]  m=2  sorted: [(1,0.01),(0,0.05)]
        # reversed: first rank=2 (idx0, p=0.05): val=min(1,2/2*0.05)=0.05 -> running_min=0.05
        # then rank=1 (idx1, p=0.01): val=min(1,2/1*0.01)=0.02 -> running_min=0.02
        adj = S.bh_fdr([0.05, 0.01])
        assert adj[0] == pytest.approx(0.05)
        assert adj[1] == pytest.approx(0.02)

    def test_cap_at_one(self):
        adj = S.bh_fdr([0.9, 0.95, 0.99])
        assert all(v <= 1.0 for v in adj)

    def test_non_decreasing_sorted_by_original(self):
        rng = np.random.default_rng(5)
        pvals = list(rng.random(15))
        adj = S.bh_fdr(pvals)
        order = np.argsort(pvals)
        sorted_adj = [adj[i] for i in order]
        for i in range(1, len(sorted_adj)):
            assert sorted_adj[i] >= sorted_adj[i - 1] - 1e-15

    def test_zero_pvalue(self):
        adj = S.bh_fdr([0.0, 0.05, 0.1])
        assert adj[0] == 0.0

    def test_m_one(self):
        adj = S.bh_fdr([0.42])
        assert adj == [0.42]


# ---------------------------------------------------------------------------
# Cross-check with scipy / hand-computed values
# ---------------------------------------------------------------------------

class TestCrossCheck:
    def test_wilson_against_scipy(self):
        # Wilson interval via manual formula already matches; sanity check a known case
        lo, hi = S.wilson_ci(30, 100)
        # Compare with a scipy-based reference
        p = 0.3
        z = 1.959963984540054
        n = 100
        denom = 1.0 + z * z / n
        center = (p + z * z / (2.0 * n)) / denom
        half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
        assert lo == pytest.approx(max(0.0, center - half))
        assert hi == pytest.approx(min(1.0, center + half))

    def test_tci_known_two_values(self):
        arr = np.array([0.0, 2.0])
        lo, hi = S.t_ci_95(arr)
        # mean=1.0, ddof=1 std = 1.41421356, se = 1.41421356/sqrt(2)=1.0
        # t_crit for df=1, 0.975 -> ~12.706
        expected_tc = float(sps.t.ppf(0.975, df=1))
        assert lo == pytest.approx(1.0 - expected_tc * 1.0)
        assert hi == pytest.approx(1.0 + expected_tc * 1.0)

    def test_holm_matches_manual_small(self):
        # p = [0.001, 0.008, 0.039, 0.041, 0.200]  m=5
        pvals = [0.001, 0.008, 0.039, 0.041, 0.200]
        adj = S.holm_bonferroni(pvals)
        # already sorted
        # rank0: 5*0.001 = 0.005
        # rank1: 4*0.008 = 0.032
        # rank2: 3*0.039 = 0.117
        # rank3: 2*0.041 = 0.082
        # rank4: 1*0.200 = 0.200
        # running_max: 0.005, 0.032, 0.117, 0.117, 0.200
        expected = [0.005, 0.032, 0.117, 0.117, 0.200]
        for a, e in zip(adj, expected):
            assert a == pytest.approx(e, abs=1e-12)
