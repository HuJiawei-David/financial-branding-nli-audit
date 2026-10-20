"""A2 supplementary analyses (descriptive; no selection is made here):
(1) ablations of the *selected* unsupervised form max(con - ent): NLI model size, k, score type, distractors,
    each reported as dev-pool CV mean ± SD and held-out test AUROC;
(2) calibration of the selected form after Platt scaling fitted on the dev pool;
(3) error analysis on the development pool (out-of-fold, pre-registered: 40 top-scoring false positives and 40
    lowest-scoring false negatives), with rule-based, reproducible failure categories.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from src.a2_verify import cf_for, load, run_cv, summarise
from src.eval import metrics as M
from src.utils import PROC, RESULTS, write_json

NUM = re.compile(r"\d")
NEG = re.compile(r"\b(not|no|never|none|cannot|can't|doesn't|isn't|aren't|won't|without|neither|nor)\b", re.I)


def unsup(series):
    return lambda tr, te: (series.loc[tr].to_numpy(), series.loc[te].to_numpy())


def main():
    pairs, claims, split = load()
    y = claims["y"]
    dev, test = split["dev"], split["test"]
    yte = y.loc[test].to_numpy()
    out = {"ablations_selected_form": {}}

    def both(name, ser):
        cv = summarise(run_cv(unsup(ser), claims, split), keys=("auroc", "auprc"))
        out["ablations_selected_form"][name] = {"cv": cv, "test_auroc": float(roc_auc_score(yte, ser.loc[test])),
                                                "test_auprc": float(average_precision_score(yte, ser.loc[test]))}

    base = cf_for(pairs, "base")
    both("selected: max(con−ent), DeBERTa-v3-base, k=5", base.max_margin)
    for key, lab in (("xsmall", "NLI DeBERTa-v3-xsmall (71M)"), ("large", "NLI DeBERTa-v3-large (435M)"),
                     ("bart", "NLI BART-large-MNLI (407M)")):
        both(lab, cf_for(pairs, key).max_margin)
    for k in (1, 2, 3, 4):
        both(f"k = {k} most relevant evidence passages", cf_for(pairs, "base", k=k).max_margin)
    both("score: contradiction only, max(con)", base.max_con)
    both("score: entailment only, −max(ent)", -base.max_ent)
    both("aggregation: mean(con−ent)", base.mean_margin)
    both("relevance-weighted mean(con−ent)", base.rw_margin)

    # distractor robustness of the selected form vs the strongest baseline (test claims)
    dist = pd.read_parquet(PROC / "a2_distractors.parquet")
    rob, rob_ci = {}, {}
    for m in (0, 1, 3, 5):
        p = pd.concat([pairs, dist[dist.distractor_rank < m]]) if m else pairs
        cfm = cf_for(p, "base")
        cfm_k5 = cf_for(p, "base", k=5)
        series = {"selected max(con−ent), top-5 by relevance": cfm_k5.loc[test, "max_margin"],
                  "selected max(con−ent), all passages": cfm.loc[test, "max_margin"],
                  "max-contradiction baseline": cfm.loc[test, "max_con"],
                  "max-contradiction baseline, top-5 by relevance": cfm_k5.loc[test, "max_con"]}
        rob[str(m)] = {k: float(roc_auc_score(yte, v)) for k, v in series.items()}
        rob_ci[str(m)] = {k: M.bootstrap_ci(roc_auc_score, yte, v.to_numpy(), n_boot=1000, stratify=yte) for k, v in series.items()}
    out["distractors_selected_form_ci"] = rob_ci
    out["distractors_selected_form"] = rob

    # Platt scaling of the selected form (fitted on dev pool)
    lr = LogisticRegression().fit(base.loc[dev, ["max_margin"]], y.loc[dev])
    p_te = lr.predict_proba(base.loc[test, ["max_margin"]])[:, 1]
    raw = (base.loc[test, "max_margin"].to_numpy() + 1) / 2  # min-max mapping of [-1,1] to [0,1] (uncalibrated)
    prev = float(y.loc[dev].mean())
    brier_ref = float(np.mean((prev - yte) ** 2))
    out["calibration_selected_form"] = {
        "platt": {"ece": M.ece(yte, p_te), "brier": float(np.mean((p_te - yte) ** 2)),
                  "auroc": float(roc_auc_score(yte, p_te)),
                  "ece_ci": M.bootstrap_ci(M.ece, yte, p_te, n_boot=1000, stratify=yte),
                  "brier_reference_prevalence": brier_ref,
                  "brier_skill": 1 - float(np.mean((p_te - yte) ** 2)) / brier_ref,
                  "slope_intercept": [float(lr.coef_[0][0]), float(lr.intercept_[0])], "max_prob": float(p_te.max())},
        "uncalibrated_rescaled": {"ece": M.ece(yte, raw), "brier": float(np.mean((raw - yte) ** 2))},
        "reliability_platt": reliability(yte, p_te), "reliability_raw": reliability(yte, raw)}
    pd.DataFrame({"y": yte, "p_platt": p_te, "raw": raw}, index=test).to_parquet(RESULTS / "a2_calibration_scores.parquet")

    # error analysis on the dev pool (out-of-fold scores are the unsupervised score itself)
    s = base.loc[dev, "max_margin"]
    thr = M.best_f1_threshold(y.loc[dev], s)
    d = claims.loc[dev].assign(score=s, pred=(s >= thr).astype(int))
    fp = d[(d.pred == 1) & (d.y == 0)].nlargest(40, "score")
    fn = d[(d.pred == 0) & (d.y == 1)].nsmallest(40, "score")
    agg = pairs.groupby("claim_id").agg(max_neu=("base_neu", "max"), max_con=("base_con", "max"), max_ent=("base_ent", "max"))

    def cat_fn(r):
        a = agg.loc[r.name]
        if r.claim_label == "DISPUTED":
            return "disputed claim: evidence mixed, entailment offsets contradiction"
        if a.max_con < 0.2 and a.max_neu > 0.8:
            return "no retrieved passage directly addresses the claim (all neutral)"
        if NUM.search(r.claim):
            return "quantitative claim: numeric mismatch not recognised"
        return "implicit or multi-hop refutation"

    def cat_fp(r):
        if r.claim_label == "NOT_ENOUGH_INFO":
            return "gold NEI: passage contradicts a sub-claim or a related statement"
        if NEG.search(r.claim):
            return "negation or hedging in the claim"
        if NUM.search(r.claim):
            return "quantitative claim: scope or unit mismatch"
        return "supported claim contradicted by an off-context passage"
    fn = fn.assign(category=[cat_fn(r) for _, r in fn.iterrows()])
    fp = fp.assign(category=[cat_fp(r) for _, r in fp.iterrows()])
    out["error_analysis_dev"] = {
        "threshold": thr, "n_fp_total": int(((d.pred == 1) & (d.y == 0)).sum()), "n_fn_total": int(((d.pred == 0) & (d.y == 1)).sum()),
        "fp_categories": fp.category.value_counts().to_dict(), "fn_categories": fn.category.value_counts().to_dict(),
        "fp_examples": [{"claim": c[:200], "gold": g, "score": float(sc), "category": k}
                        for c, g, sc, k in fp[["claim", "claim_label", "score", "category"]].head(4).values],
        "fn_examples": [{"claim": c[:200], "gold": g, "score": float(sc), "category": k}
                        for c, g, sc, k in fn[["claim", "claim_label", "score", "category"]].head(4).values]}
    write_json(out, RESULTS / "a2_extra.json")


def reliability(y, p, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins[1:-1], right=True), 0, n_bins - 1)
    return [{"bin": int(b), "mean_pred": float(p[idx == b].mean()), "frac_pos": float(y[idx == b].mean()), "n": int((idx == b).sum())}
            for b in range(n_bins) if (idx == b).any()]


if __name__ == "__main__":
    main()
