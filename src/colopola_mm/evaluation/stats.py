"""Statistical significance testing, confidence intervals, and multiple-testing correction."""

import math
from typing import List, Tuple

import numpy as np
from scipy import stats


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Wilson score 95% confidence interval for binomial proportion `k / n`."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def t_ci_95(values: np.ndarray) -> Tuple[float, float]:
    """95% Student-t confidence interval across seeds."""
    n = len(values)
    mean = float(np.mean(values))
    if n <= 1:
        return mean, mean
    sd = float(np.std(values, ddof=1))
    if sd == 0.0:
        return mean, mean
    se = sd / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    return mean - t_crit * se, mean + t_crit * se


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=np.float64)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    T2 = np.empty(N, dtype=np.float64)
    T2[J] = T
    return T2


def delong_roc_variance(ground_truth: np.ndarray, predictions: np.ndarray) -> Tuple[float, Tuple[np.ndarray, np.ndarray]]:
    """Fast DeLong AUC and structural components (Sun & Xu, 2014)."""
    order = (-ground_truth).argsort()
    label_1_count = int(ground_truth.sum())
    preds_sorted = predictions[order]
    pos = preds_sorted[:label_1_count]
    neg = preds_sorted[label_1_count:]
    m = len(pos)
    n = len(neg)
    tx = _compute_midrank(pos)
    ty = _compute_midrank(neg)
    tz = _compute_midrank(preds_sorted)
    auc = (tz[:m].sum() - tx.sum()) / (m * n)
    v01 = (tz[:m] - tx) / n
    v10 = 1.0 - (tz[m:] - ty) / m
    return float(auc), (v01, v10)


def delong_test(y_true: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> Tuple[float, float, float]:
    """Two-sided DeLong test comparing `ROC-AUC(p1)` vs `ROC-AUC(p2)`."""
    auc1, (v01_1, v10_1) = delong_roc_variance(y_true, p1)
    auc2, (v01_2, v10_2) = delong_roc_variance(y_true, p2)
    m = len(v01_1)
    n = len(v10_1)
    d01 = v01_1 - v01_2
    d10 = v10_1 - v10_2
    var_diff = np.var(d01, ddof=1) / m + np.var(d10, ddof=1) / n
    if var_diff <= 1e-15:
        return auc1, auc2, 1.0
    z = (auc1 - auc2) / math.sqrt(var_diff)
    p_val = float(2.0 * stats.norm.sf(abs(z)))
    return auc1, auc2, p_val


def exact_mcnemar(targets: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """Exact two-sided McNemar binomial test comparing paired predictions `pred_a` vs `pred_b`."""
    correct_a = pred_a == targets
    correct_b = pred_b == targets
    n_a_only = int(np.sum(correct_a & ~correct_b))
    n_b_only = int(np.sum(~correct_a & correct_b))
    n_disc = n_a_only + n_b_only
    if n_disc == 0:
        p_val = 1.0
    else:
        p_val = float(stats.binomtest(min(n_a_only, n_b_only), n_disc, 0.5, alternative="two-sided").pvalue)
    return {
        "a_correct_b_wrong": n_a_only,
        "b_correct_a_wrong": n_b_only,
        "discordant": n_disc,
        "p_mcnemar": p_val,
    }


def holm_bonferroni(pvals: List[float]) -> List[float]:
    """Exact Holm-Bonferroni step-down adjusted p-values."""
    m = len(pvals)
    if m == 0:
        return []
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return adj


def bh_fdr(pvals: List[float]) -> List[float]:
    """Benjamini-Hochberg FDR adjusted q-values."""
    m = len(pvals)
    if m == 0:
        return []
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [0.0] * m
    running_min = 1.0
    for rev_rank, (orig_idx, p) in enumerate(reversed(indexed)):
        rank = m - rev_rank
        val = min(1.0, (m / rank) * float(p))
        running_min = min(running_min, val)
        adj[orig_idx] = running_min
    return adj
