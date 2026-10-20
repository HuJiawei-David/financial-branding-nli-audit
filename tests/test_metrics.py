import numpy as np
from sklearn.metrics import roc_auc_score

from src.eval import metrics as M


def test_ece_perfect_and_bad():
    y = np.array([0, 0, 1, 1])
    assert M.ece(y, np.array([0.0, 0.0, 1.0, 1.0])) == 0.0
    assert abs(M.ece(y, np.array([1.0, 1.0, 0.0, 0.0])) - 1.0) < 1e-9


def test_delong_matches_sklearn_auc_and_identical_scores():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    s1 = y + rng.normal(0, 1, 300)
    s2 = y + rng.normal(0, 2, 300)
    r = M.delong_test(y, s1, s2)
    assert abs(r["auc1"] - roc_auc_score(y, s1)) < 1e-9
    assert abs(r["auc2"] - roc_auc_score(y, s2)) < 1e-9
    assert M.delong_test(y, s1, s1)["p"] == 1.0
    lo, hi = M.delong_ci(y, s1)
    assert lo < r["auc1"] < hi


def test_holm_monotone():
    adj = M.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert abs(adj["a"] - 0.03) < 1e-12
    assert abs(adj["c"] - 0.06) < 1e-12
    assert abs(adj["b"] - 0.06) < 1e-12


def test_mcnemar_and_permutation():
    y = np.array([1, 1, 0, 0, 1, 0])
    r = M.mcnemar_test(y, y, 1 - y)
    assert r["b_only1_correct"] == 6 and r["p"] < 0.05
    p = M.permutation_auc_test(np.array([0] * 20 + [1] * 20), np.arange(40), n_perm=500)
    assert p["auroc"] == 1.0 and p["p"] < 0.01


def test_bootstrap_ci_contains_point():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 200)
    s = y + rng.normal(0, 1, 200)
    lo, hi = M.bootstrap_ci(roc_auc_score, y, s, n_boot=300, stratify=y)
    assert lo < roc_auc_score(y, s) < hi
