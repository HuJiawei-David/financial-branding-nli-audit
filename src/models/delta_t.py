"""Trust Erosion Delta (ΔT-new): NLI claim–evidence divergence with relevance-aware aggregation and
a calibrated stacking layer, plus the previous sentiment-gap formulation (ΔT-v1) as a baseline.

Notation (paper Section 3): claim c, evidence set E_c = {x_1..x_k}; for each pair the NLI model
returns p_j = (e_j, n_j, k_j) = P(entail, neutral, contradict | premise=x_j, hypothesis=c) and a
relevance r_j = cos(φ(c), φ(x_j)). Aggregated features z(c) feed a logistic calibrator
D(c) = σ(wᵀz(c) + b) = P(claim contradicted | E_c). Entity score ΔT(i,t) = mean_c D(c).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_GROUPS = {
    "con": ["mean_con", "max_con"],
    "ent": ["mean_ent", "max_ent"],
    "neu": ["mean_neu"],
    "margin": ["mean_margin", "max_margin", "min_margin"],
    "frac": ["frac_con50", "frac_ent50", "both_con_ent"],
    "rel": ["rw_margin", "rw_con", "rw_ent", "sm_margin", "sm_con", "mean_rel", "max_rel", "rel_top_margin"],
}
ALL_FEATURES = [f for g in FEATURE_GROUPS.values() for f in g]


def _softmax(x, T):
    z = (x - x.max()) / T
    w = np.exp(z)
    return w / w.sum()


def aggregate_claim(ent, neu, con, rel, T: float = 0.1) -> dict:
    """Aggregate per-pair NLI probabilities for one claim into claim-level features."""
    ent, neu, con, rel = (np.asarray(a, float) for a in (ent, neu, con, rel))
    m = con - ent
    w_rel = np.clip(rel, 0, None)
    w_rel = w_rel / w_rel.sum() if w_rel.sum() > 0 else np.full(len(rel), 1 / len(rel))
    w_sm = _softmax(rel, T)
    top = int(np.argmax(rel))
    return {
        "mean_con": con.mean(), "max_con": con.max(), "mean_ent": ent.mean(), "max_ent": ent.max(),
        "mean_neu": neu.mean(), "mean_margin": m.mean(), "max_margin": m.max(), "min_margin": m.min(),
        "frac_con50": (con > 0.5).mean(), "frac_ent50": (ent > 0.5).mean(),
        "both_con_ent": float((con > 0.5).any() and (ent > 0.5).any()),
        "rw_margin": float(w_rel @ m), "rw_con": float(w_rel @ con), "rw_ent": float(w_rel @ ent),
        "sm_margin": float(w_sm @ m), "sm_con": float(w_sm @ con), "mean_rel": rel.mean(), "max_rel": rel.max(),
        "rel_top_margin": float(m[top]),
    }


def claim_features(pairs: pd.DataFrame, prefix: str, k: int | None = None, T: float = 0.1,
                   group: str = "claim_id") -> pd.DataFrame:
    """pairs must contain columns group, f'{prefix}_ent', f'{prefix}_neu', f'{prefix}_con', 'rel'.
    If k is given, only the k most relevant evidence items per claim are used."""
    rows = []
    for cid, g in pairs.groupby(group, sort=False):
        if k is not None:
            g = g.nlargest(k, "rel")
        f = aggregate_claim(g[f"{prefix}_ent"], g[f"{prefix}_neu"], g[f"{prefix}_con"], g["rel"], T=T)
        f[group] = cid
        rows.append(f)
    return pd.DataFrame(rows).set_index(group)


# Unsupervised candidate scores (higher = more contradicted)
def unsupervised_candidates(cf: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        "mean(con)": cf["mean_con"].to_numpy(), "max(con)": cf["max_con"].to_numpy(),
        "-mean(ent)": -cf["mean_ent"].to_numpy(), "-max(ent)": -cf["max_ent"].to_numpy(),
        "mean(con-ent)": cf["mean_margin"].to_numpy(), "max(con-ent)": cf["max_margin"].to_numpy(),
        "relw-mean(con-ent)": cf["rw_margin"].to_numpy(), "relw-mean(con)": cf["rw_con"].to_numpy(),
        "relsoftmax(con-ent)": cf["sm_margin"].to_numpy(), "relsoftmax(con)": cf["sm_con"].to_numpy(),
    }


class CalibratedDeltaT:
    """Logistic calibrator over aggregated claim features; C chosen by inner stratified CV (AUROC)."""

    def __init__(self, features: list[str] | None = None, C_grid=(0.01, 0.1, 1.0, 10.0), inner_folds: int = 3,
                 seed: int = 0):
        self.features = features or ALL_FEATURES
        self.C_grid = C_grid
        self.inner_folds = inner_folds
        self.seed = seed

    def _make(self, C):
        return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))

    def fit(self, cf: pd.DataFrame, y: np.ndarray):
        from sklearn.metrics import roc_auc_score

        X = cf[self.features].to_numpy()
        y = np.asarray(y).astype(int)
        best = None
        skf = StratifiedKFold(self.inner_folds, shuffle=True, random_state=self.seed)
        for C in self.C_grid:
            aucs = []
            for a, b in skf.split(X, y):
                m = self._make(C).fit(X[a], y[a])
                aucs.append(roc_auc_score(y[b], m.predict_proba(X[b])[:, 1]))
            if best is None or np.mean(aucs) > best[0] + 1e-9:
                best = (np.mean(aucs), C)
        self.C_ = best[1]
        self.model_ = self._make(self.C_).fit(X, y)
        return self

    def predict(self, cf: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(cf[self.features].to_numpy())[:, 1]

    def coefficients(self) -> dict:
        lr = self.model_[-1]
        return dict(zip(self.features, lr.coef_[0].tolist())) | {"intercept": float(lr.intercept_[0]), "C": self.C_}


def delta_t_v1(owned_polarity: np.ndarray, retrieved_polarity: np.ndarray) -> float:
    """Previous formulation (old paper Eq. 6–7): mean FinBERT polarity of owned text minus that of retrieved text."""
    return float(np.mean(owned_polarity) - np.mean(retrieved_polarity))
