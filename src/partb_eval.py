"""Part B evaluation: entity-level discrimination (H3, H3b), operating points, results by case type, query-set and
claim-gate ablations, topic-confound decomposition (H4), cutoff/aggregation sensitivity (exploratory)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score

from src.eval import metrics as M
from src.partb_score import eval_scores, operating_points, repeated_cv_auc, stacking_loeo
from src.utils import PROC, RESULTS, get_logger, load_config, write_json

log = get_logger("partb_eval")
PRIMARY = "dt_new"
BASELINES = {
    "dt_v1": "ΔT-v1 (FinBERT-tone sentiment gap)",
    "dt_v1_prosus": "ΔT-v1 (ProsusAI FinBERT gap)",
    "pilot_trust_gap": "Pilot zero-shot trust-index gap (BART-MNLI)",
    "lm_neg_ev": "LM negativity of evidence",
    "vader_gap": "VADER polarity gap",
    "tfidf_dist": "TF-IDF cosine distance",
    "cos_dist_bge": "bge-small cosine distance (previous definition)",
    "cos_dist_minilm": "MiniLM cosine distance (previous definition)",
    "maxcon_uncal": "Zero-shot NLI max-contradiction (uncalibrated)",
    "adv_share": "Adversarial-news share",
    "log_volume": "Log evidence volume (all retrieved items)",
    "log_vol_evidence_primary": "Volume only: log number of retained evidence items (post hoc)",
    "log_vol_wiki_words": "Volume only: log Wikipedia article length before τ (post hoc)",
    "volume_stacking_loeo": "Volume only: stacking of volume measures, nested LOEO (post hoc)",
    "stacking_loeo": "Supervised stacking of baselines (nested LOEO)",
}
ABLATIONS = {"dt_new_with_gdelt": "+ GDELT entity-name items (sensitivity)", "dt_new_neutral_only": "neutral ESG queries only", "dt_new_adversarial_only": "adversarial queries only",
             "dt_new_topic_both": "neutral + adversarial queries", "dt_new_main_plus_topics": "main pool + topic queries",
             "dt_new": "main evidence pool (primary)", "dt_new_no_gate": "claim gate off (random owned sentences)",
             "dt_new_k1": "k = 1 evidence item", "dt_new_k3": "k = 3 evidence items"}
EXPLORATORY = {"dt_new_max": "max over claims", "dt_new_top5": "mean of top-5 claims"}


def variance_shares(cells: pd.DataFrame, col: str) -> dict:
    d = cells.dropna(subset=[col])
    fit = smf.ols(f"{col} ~ C(entity) + C(topic)", data=d).fit()
    import statsmodels.api as sm

    an = sm.stats.anova_lm(fit, typ=2)
    ss = an["sum_sq"]
    tot = ss.sum()
    df_ = an["df"]
    mse = ss["Residual"] / df_["Residual"]
    om = {k: float(max(0.0, (ss[f"C({k})"] - df_[f"C({k})"] * mse) / (tot + mse))) for k in ("entity", "topic")}
    return {"omega2_entity": om["entity"], "omega2_topic": om["topic"], "ss_type": 2,
            "df_entity": int(df_["C(entity)"]), "df_topic": int(df_["C(topic)"]),
            "eta2_entity": float(ss["C(entity)"] / tot), "eta2_topic": float(ss["C(topic)"] / tot),
            "eta2_residual": float(ss["Residual"] / tot), "p_entity": float(an.loc["C(entity)", "PR(>F)"]),
            "p_topic": float(an.loc["C(topic)", "PR(>F)"]), "n_cells": int(len(d)), "n_entities": int(d.entity.nunique())}


def boot_shares(cells, col, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    ents = cells.entity.unique()
    vals = []
    for _ in range(n):
        pick = rng.choice(ents, len(ents), replace=True)
        d = pd.concat([cells[cells.entity == e].assign(entity=f"{e}_{i}") for i, e in enumerate(pick)])
        try:
            v = variance_shares(d, col)
            vals.append((v["eta2_entity"], v["eta2_topic"]))
        except Exception:
            continue
    a = np.array(vals)
    return {"eta2_entity_ci": [float(np.percentile(a[:, 0], 2.5)), float(np.percentile(a[:, 0], 97.5))],
            "eta2_topic_ci": [float(np.percentile(a[:, 1], 2.5)), float(np.percentile(a[:, 1], 97.5))],
            "topic_minus_entity_ci": [float(np.percentile(a[:, 1] - a[:, 0], 2.5)), float(np.percentile(a[:, 1] - a[:, 0], 97.5))]}


def mixed_model(cells, col):
    d = cells.dropna(subset=[col]).copy()
    d["one"] = 1
    try:
        m = smf.mixedlm(f"{col} ~ 1", d, groups="one", vc_formula={"entity": "0 + C(entity)", "topic": "0 + C(topic)"}).fit(reml=True)
        vc = dict(zip(m.model.exog_vc.names, m.vcomp))
        tot = sum(vc.values()) + m.scale
        return {"var_entity": float(vc.get("entity", np.nan)), "var_topic": float(vc.get("topic", np.nan)),
                "var_residual": float(m.scale), "share_entity": float(vc.get("entity", 0) / tot),
                "share_topic": float(vc.get("topic", 0) / tot)}
    except Exception as ex:
        return {"error": repr(ex)[:200]}


def main():
    cfg = load_config("seeds")
    ent = pd.read_csv(RESULTS / "partb_entities.csv")
    tl_all = ent.copy()
    d = ent[(ent.role != "case_study") & ent.excluded.isna()].copy().reset_index(drop=True)
    d["y"] = (d.role == "positive").astype(int)
    # pilot_trust_gap is undefined for institutions without off-topic or adversarial items, so it is not stacked
    feats = [c for c in ("dt_v1", "lm_neg_ev", "vader_gap", "tfidf_dist", "cos_dist_bge", "cos_dist_minilm", "adv_share",
                         "log_volume") if c in d]
    d["stacking_loeo"], _ = stacking_loeo(d, feats)
    vfeats = ["log_vol_evidence_primary", "log_vol_wiki_words", "vol_ngo_items", "vol_owned_sentences"]
    d["volume_stacking_loeo"], _ = stacking_loeo(d, [f for f in vfeats if f in d])
    y = d.y.to_numpy()
    cols = [PRIMARY] + [c for c in BASELINES if c in d] + [c for c in ABLATIONS if c in d and c != PRIMARY] + \
        [c for c in EXPLORATORY if c in d]
    ev = eval_scores(y, {c: d[c].to_numpy() for c in cols}, n_boot=cfg["n_bootstrap"], n_perm=cfg["n_permutations"])
    # paired DeLong: ΔT-new vs each baseline (Holm across baselines)
    dl = {}
    for c in BASELINES:
        if c in d:
            ok = d[[PRIMARY, c]].notna().all(1).to_numpy()
            dl[c] = M.delong_test(y[ok], d.loc[ok, PRIMARY], d.loc[ok, c])
    hd = M.holm({k: v["p"] for k, v in dl.items()})
    for k in dl:
        dl[k]["p_holm"] = hd[k]
    rep_cv = {c: repeated_cv_auc(d, c) for c in [PRIMARY] + [c for c in BASELINES if c in d and c != "stacking_loeo"]}
    ops = {PRIMARY: operating_points(d, PRIMARY), "dt_v1": operating_points(d, "dt_v1")}
    by_type = {}
    for t, g in d.groupby("case_type"):
        if g.y.nunique() == 2:
            by_type[t] = {"n": int(len(g)), "n_pos": int(g.y.sum()),
                          **{c: float(roc_auc_score(g.y, g[c])) for c in (PRIMARY, "dt_v1", "maxcon_uncal") if g[c].notna().all()},
                          "dt_new_auroc_ci": M.bootstrap_ci(roc_auc_score, g.y.to_numpy(), g[PRIMARY].to_numpy(),
                                                           n_boot=cfg["n_bootstrap"], stratify=g.y.to_numpy())}
    by_region = {r: {"n": int(len(g)), "n_pos": int(g.y.sum()),
                     "dt_new_auroc": float(roc_auc_score(g.y, g[PRIMARY])) if g.y.nunique() == 2 else None}
                 for r, g in d.groupby("region")}
    # matched-set analysis: within each positive's matched set, rank of the positive among its controls
    ranks = []
    for case, g in d.groupby("matched_case"):
        if g.y.sum() == 1 and len(g) > 1:
            s = g[PRIMARY].to_numpy()
            pos = s[g.y.to_numpy() == 1][0]
            ranks.append({"case": case, "n_controls": int(len(g) - 1),
                          "frac_controls_below": float(np.mean(s[g.y.to_numpy() == 0] < pos))})
    rk = pd.DataFrame(ranks)
    matched = {"n_sets": int(len(rk)), "mean_frac_controls_below": float(rk.frac_controls_below.mean()) if len(rk) else None,
               "sets": ranks}
    if len(rk) >= 3:
        from scipy.stats import wilcoxon
        matched["wilcoxon_vs_0.5_p_one_sided"] = float(wilcoxon(rk.frac_controls_below - 0.5, alternative="greater").pvalue) \
            if (rk.frac_controls_below != 0.5).any() else None
    # confound diagnostic (H4)
    allcells = pd.read_csv(RESULTS / "partb_topic_cells.csv")
    conf = {}
    for design, cells in (("query", allcells[allcells.design == "query"]),
                          ("vocab", allcells[(allcells.design == "vocab") & (allcells.role != "case_study")])):
        conf[design] = {}
        for c in ("pilot_trust", "dt_v1", "dt_new"):
            if c in cells and cells[c].notna().sum() >= 6 and cells.entity.nunique() >= 3:
                conf[design][c] = {**variance_shares(cells, c), **boot_shares(cells, c, n=500), "mixed": mixed_model(cells, c),
                                   "topic_means": cells.groupby("topic")[c].mean().round(4).to_dict()}
    counts = {"timeline": {k: int(v) for k, v in tl_all.groupby("role").size().items()},
              "excluded": tl_all[tl_all.excluded.notna()].groupby(["role", "excluded"]).size().reset_index().values.tolist(),
              "analysed": {"positives": int(d.y.sum()), "controls": int((d.y == 0).sum())},
              "claims_per_entity": d.n_claims.describe().round(2).to_dict(),
              "evidence_per_entity": d.n_evidence.describe().round(2).to_dict()}
    # Addition A1: evidence coverage by role and the relation between ΔT and evidence volume
    from scipy.stats import mannwhitneyu, spearmanr
    cov_cols = ["vol_evidence_primary", "vol_wiki_words", "vol_wiki_present", "vol_ngo_items", "vol_owned_sentences",
                "n_claims", "n_evidence"]
    all_pc = ent[ent.role.isin(["positive", "control"])]
    coverage = {}
    for col in cov_cols:
        if col not in all_pc:
            continue
        a = all_pc.loc[all_pc.role == "positive", col].dropna()
        b = all_pc.loc[all_pc.role == "control", col].dropna()
        coverage[col] = {"positives_median": float(a.median()), "positives_mean": float(a.mean()),
                         "controls_median": float(b.median()), "controls_mean": float(b.mean()),
                         "mannwhitney_p": float(mannwhitneyu(a, b).pvalue) if len(a) and len(b) else None,
                         "n_pos": int(len(a)), "n_ctrl": int(len(b))}
    vol_rel = {}
    for col in ("log_vol_evidence_primary", "log_vol_wiki_words", "vol_ngo_items"):
        if col in d:
            rho, pv = spearmanr(d[PRIMARY], d[col])
            vol_rel[col] = {"spearman_rho": float(rho), "p": float(pv)}
    # ΔT residualised on log volume (regression of the score on volume; labels not used)
    import statsmodels.api as sm
    X = sm.add_constant(d[["log_vol_evidence_primary", "log_vol_wiki_words"]])
    resid = d[PRIMARY] - sm.OLS(d[PRIMARY], X).fit().fittedvalues
    resid_eval = eval_scores(y, {"dt_new_resid_volume": resid.to_numpy()}, n_boot=cfg["n_bootstrap"], n_perm=cfg["n_permutations"])
    # does ΔT add to volume? nested LOEO stacking of volume measures + ΔT vs volume measures alone
    d["volume_plus_dt_loeo"], _ = stacking_loeo(d, [f for f in vfeats if f in d] + [PRIMARY])
    add_eval = eval_scores(y, {"volume_plus_dt_loeo": d.volume_plus_dt_loeo.to_numpy()}, n_boot=cfg["n_bootstrap"], n_perm=cfg["n_permutations"])
    addition_volume = {"coverage_by_role": coverage, "dt_vs_volume_spearman": vol_rel,
                       "dt_new_residualised_on_volume": resid_eval.get("dt_new_resid_volume"),
                       "volume_plus_dt_loeo": add_eval.get("volume_plus_dt_loeo"),
                       "delong_volume_plus_dt_vs_volume": M.delong_test(y, d.volume_plus_dt_loeo, d.volume_stacking_loeo)}
    h3 = {"auroc": ev[PRIMARY]["auroc"], "auroc_ci": ev[PRIMARY]["auroc_ci"], "p_one_sided": ev[PRIMARY]["perm_p_one_sided"],
          "p_two_sided": M.permutation_auc_test(y, d[PRIMARY].to_numpy(), n_perm=cfg["n_permutations"], alternative="two-sided")["p"],
          "supported": bool(ev[PRIMARY]["perm_p_one_sided"] < 0.05),
          "h3b_delong_vs_v1": dl.get("dt_v1")}
    evt = pd.read_csv(PROC / "event_table.csv")
    analysed_ids = set(d.entity)
    ents_tl = ent[ent.role == "positive"].set_index("case")
    sample = []
    for _, c in evt.iterrows():
        e_id = ents_tl.loc[c.case, "entity"]
        ctrl = ent[(ent.role == "control") & (ent.matched_to == e_id)]
        sample.append({"case": c.case, "entity": c.entity, "regulator": c.regulator, "case_type": c.case_type,
                       "event_date_e": c.event_date_e, "event_source_type": c.event_source_type,
                       "final_order_date": c.final_order_date, "amount": c.amount, "included": e_id in analysed_ids,
                       "exclusion": None if e_id in analysed_ids else ents_tl.loc[c.case, "excluded"],
                       "controls_matched": int(len(ctrl)), "controls_analysed": int(ctrl.entity.isin(analysed_ids).sum())})
    lk = pd.read_csv(RESULTS / "partb_leakage_removed.csv") if (RESULTS / "partb_leakage_removed.csv").exists() else pd.DataFrame()
    leakage = {"n_removed": int(len(lk)), "by_reason": lk.leak_reason.str.replace(r": .*", "", regex=True).value_counts().to_dict() if len(lk) else {}}
    out = {"counts": counts, "addition_volume": addition_volume, "h3": h3, "sample": sample, "leakage": leakage, "metrics": ev, "delong_vs_primary": dl, "repeated_cv": rep_cv, "operating_points": ops,
           "by_case_type": by_type, "by_region": by_region, "matched_sets": matched, "confound": conf,
           "labels": {**BASELINES, **{k: f"ΔT-new ablation: {v}" for k, v in ABLATIONS.items()},
                      **{k: f"ΔT-new exploratory: {v}" for k, v in EXPLORATORY.items()}, PRIMARY: "ΔT-new (proposed)"}}
    from src.utils import read_json
    asrun = read_json(RESULTS / "asrun_v1" / "partb.json")
    if asrun:  # DEVIATIONS V5: first collection, reported as sensitivity analysis
        out["sensitivity_asrun_v1"] = {"counts": asrun["counts"]["analysed"],
                                       "metrics": {k: asrun["metrics"][k] for k in (PRIMARY, "dt_v1", "cos_dist_minilm",
                                                                                    "cos_dist_bge", "maxcon_uncal") if k in asrun["metrics"]},
                                       "confound_vocab": {c: {k: v[k] for k in ("eta2_entity", "eta2_topic", "eta2_residual")}
                                                          for c, v in asrun["confound"].get("vocab", {}).items()}}
    write_json(out, RESULTS / "partb.json")
    d.to_csv(RESULTS / "partb_eval_table.csv", index=False)
    log.info(f"H3: AUROC={ev[PRIMARY]['auroc']:.3f} CI={ev[PRIMARY]['auroc_ci']} p={ev[PRIMARY]['perm_p_one_sided']}")


if __name__ == "__main__":
    main()
