"""Metrics and statistical tests: AUROC/AUPRC/F1/ECE/Brier, bootstrap CIs, DeLong, McNemar,
permutation tests and Holm correction."""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score)


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error for binary probabilities (equal-width bins)."""
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins[1:-1], right=True), 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def binary_metrics(y, score, threshold=None, prob=False) -> dict:
    y = np.asarray(y).astype(int)
    s = np.asarray(score, float)
    out = {"n": int(len(y)), "n_pos": int(y.sum()), "auroc": float(roc_auc_score(y, s)),
           "auprc": float(average_precision_score(y, s))}
    if threshold is not None:
        yhat = (s >= threshold).astype(int)
        out.update({"threshold": float(threshold), "f1": float(f1_score(y, yhat, zero_division=0)),
                    "precision": float(precision_score(y, yhat, zero_division=0)),
                    "recall": float(recall_score(y, yhat, zero_division=0)),
                    "accuracy": float(accuracy_score(y, yhat)),
                    "macro_f1": float(f1_score(y, yhat, average="macro", zero_division=0))})
    if prob:
        out.update({"brier": float(brier_score_loss(y, np.clip(s, 0, 1))), "ece": ece(y, np.clip(s, 0, 1))})
    return out


def best_f1_threshold(y, score) -> float:
    """Threshold maximising F1 on (training) data; used only on training folds / validation sets."""
    y = np.asarray(y).astype(int)
    s = np.asarray(score, float)
    cand = np.unique(s)
    if len(cand) > 400:
        cand = np.quantile(s, np.linspace(0, 1, 401))
    best, bt = -1, cand[0]
    for t in cand:
        f = f1_score(y, (s >= t).astype(int), zero_division=0)
        if f > best:
            best, bt = f, t
    return float(bt)


def bootstrap_ci(fn, *arrays, n_boot=2000, seed=0, stratify=None, alpha=0.05) -> tuple[float, float]:
    """Percentile bootstrap CI of fn(*arrays) resampling rows (optionally stratified by a label array)."""
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    vals = []
    if stratify is not None:
        strata = [np.where(stratify == v)[0] for v in np.unique(stratify)]
    for _ in range(n_boot):
        if stratify is None:
            idx = rng.integers(0, n, n)
        else:
            idx = np.concatenate([rng.choice(s, len(s), replace=True) for s in strata])
        try:
            vals.append(fn(*[np.asarray(a)[idx] for a in arrays]))
        except ValueError:
            continue
    vals = np.array(vals, float)
    return float(np.nanpercentile(vals, 100 * alpha / 2)), float(np.nanpercentile(vals, 100 * (1 - alpha / 2)))


# ------------------------------------------------------------------ DeLong (Sun & Xu 2014 fast version)
def _midrank(x):
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1
        i = k
    out = np.empty(n)
    out[j] = t
    return out


def _fast_delong(preds_sorted, m):
    n = preds_sorted.shape[1] - m
    pos, neg = preds_sorted[:, :m], preds_sorted[:, m:]
    k = preds_sorted.shape[0]
    tx = np.array([_midrank(pos[r]) for r in range(k)])
    ty = np.array([_midrank(neg[r]) for r in range(k)])
    tz = np.array([_midrank(preds_sorted[r]) for r in range(k)])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.atleast_2d(np.cov(v01))
    sy = np.atleast_2d(np.cov(v10))
    return aucs, sx / m + sy / n


def delong_test(y, s1, s2) -> dict:
    """Paired two-sided DeLong test for AUROC(s1) vs AUROC(s2)."""
    y = np.asarray(y).astype(int)
    order = np.argsort(-y, kind="stable")
    m = int(y.sum())
    preds = np.vstack([np.asarray(s1, float), np.asarray(s2, float)])[:, order]
    aucs, cov = _fast_delong(preds, m)
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    diff = aucs[0] - aucs[1]
    if var <= 0:
        return {"auc1": float(aucs[0]), "auc2": float(aucs[1]), "diff": float(diff), "z": 0.0, "p": 1.0}
    z = diff / np.sqrt(var)
    return {"auc1": float(aucs[0]), "auc2": float(aucs[1]), "diff": float(diff), "z": float(z),
            "p": float(2 * stats.norm.sf(abs(z)))}


def delong_ci(y, s, alpha=0.05) -> tuple[float, float]:
    y = np.asarray(y).astype(int)
    order = np.argsort(-y, kind="stable")
    aucs, cov = _fast_delong(np.asarray(s, float)[None, order], int(y.sum()))
    se = np.sqrt(cov[0, 0])
    zc = stats.norm.ppf(1 - alpha / 2)
    return float(max(0, aucs[0] - zc * se)), float(min(1, aucs[0] + zc * se))


def mcnemar_test(y, yhat1, yhat2) -> dict:
    """Exact (binomial) McNemar test on paired correct/incorrect decisions."""
    y = np.asarray(y)
    c1 = np.asarray(yhat1) == y
    c2 = np.asarray(yhat2) == y
    b = int(np.sum(c1 & ~c2))
    c = int(np.sum(~c1 & c2))
    p = 1.0 if b + c == 0 else float(stats.binomtest(b, b + c, 0.5).pvalue)
    return {"b_only1_correct": b, "c_only2_correct": c, "p": p}


def permutation_auc_test(y, s, n_perm=5000, seed=0, alternative="greater") -> dict:
    y = np.asarray(y).astype(int)
    s = np.asarray(s, float)
    obs = roc_auc_score(y, s)
    rng = np.random.default_rng(seed)
    null = np.array([roc_auc_score(rng.permutation(y), s) for _ in range(n_perm)])
    if alternative == "greater":
        p = (1 + np.sum(null >= obs)) / (n_perm + 1)
    else:
        p = (1 + np.sum(np.abs(null - 0.5) >= abs(obs - 0.5))) / (n_perm + 1)
    return {"auroc": float(obs), "p": float(p), "n_perm": n_perm}


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    return adj


def precision_recall_at(y, s, threshold) -> dict:
    y = np.asarray(y).astype(int)
    yhat = (np.asarray(s) >= threshold).astype(int)
    tp = int(((yhat == 1) & (y == 1)).sum())
    fp = int(((yhat == 1) & (y == 0)).sum())
    fn = int(((yhat == 0) & (y == 1)).sum())
    return {"threshold": float(threshold), "flagged": int(yhat.sum()), "tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else float("nan"), "recall": tp / (tp + fn) if tp + fn else float("nan")}
