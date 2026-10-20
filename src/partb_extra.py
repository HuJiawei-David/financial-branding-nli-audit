"""Part B post-review analyses (DEVIATIONS V6; reported as post hoc):
(a) leakage-filter ablation: ΔT-new with only the date filter (rule-based removals restored);
(b) matched-set restriction: positives with >= 1 analysed control and those controls;
(c) outcome-window restriction: institutions whose 36-month window after tau ends before the data date;
(d) standardised mean differences of coverage measures (positives vs controls);
(e) rank correlation between ΔT-new and ΔT-v1.
"""
from __future__ import annotations

import pickle
from datetime import date

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from src.data import evidence as EV
from src.eval import metrics as M
from src.models.encoders import Embedder
from src.models.nli import NLIScorer
from src.partb_score import MAIN_SETS, claim_gate, entity_scores, load_entity_data
from src.utils import PROC, RESULTS, load_config, write_json

DATA_DATE = date(2026, 10, 19)


def auc_block(y, s, seed=0):
    y, s = np.asarray(y), np.asarray(s, float)
    if len(np.unique(y)) < 2:
        return None
    return {"n": int(len(y)), "n_pos": int(y.sum()), "auroc": float(roc_auc_score(y, s)),
            "auroc_ci": M.bootstrap_ci(roc_auc_score, y, s, n_boot=2000, stratify=y, seed=seed),
            "perm_p_two_sided": M.permutation_auc_test(y, s, n_perm=5000, alternative="two-sided")["p"]}


def main():
    d = pd.read_csv(RESULTS / "partb_eval_table.csv")
    ent = pd.read_csv(RESULTS / "partb_entities.csv")
    out = {}
    # (b) matched sets with an analysed positive and >= 1 analysed control
    pos_ok = [p for p in d[d.y == 1].entity if ((d.y == 0) & (d.matched_to == p)).any()]
    sub = d[d.entity.isin(pos_ok) | ((d.y == 0) & d.matched_to.isin(pos_ok))]
    out["matched_restricted"] = auc_block(sub.y, sub.dt_new) | {"positives": pos_ok}
    out["matched_restricted_v1"] = auc_block(sub.y, sub.dt_v1)
    # (c) fully observed outcome window
    full = d[pd.to_datetime(d.tau) + pd.DateOffset(months=36) <= pd.Timestamp(DATA_DATE)]
    out["window_observed"] = auc_block(full.y, full.dt_new)
    out["window_observed_v1"] = auc_block(full.y, full.dt_v1)
    # (d) standardised mean differences on all positives/controls (log scale for counts)
    pc = ent[ent.role.isin(["positive", "control"])]
    smd = {}
    for c in ("vol_evidence_primary", "vol_wiki_words", "vol_ngo_items", "vol_owned_sentences"):
        a = np.log1p(pc.loc[pc.role == "positive", c].astype(float))
        b = np.log1p(pc.loc[pc.role == "control", c].astype(float))
        sp = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        smd[c] = float((a.mean() - b.mean()) / sp) if sp > 0 else 0.0
    a, b = pc.loc[pc.role == "positive", "vol_wiki_present"], pc.loc[pc.role == "control", "vol_wiki_present"]
    smd["share_with_wikipedia"] = {"positives": float(a.mean()), "controls": float(b.mean())}
    out["smd_log_scale"] = smd
    # (e) agreement between ΔT-new and ΔT-v1
    rho, p = spearmanr(d.dt_new, d.dt_v1)
    out["spearman_dtnew_dtv1"] = {"rho": float(rho), "p": float(p)}
    # (a) leakage-filter ablation: date filter only
    tl = pd.read_csv(PROC / "partb_timeline.csv")
    tl["key"] = tl.entity + np.where(tl.role == "case_study", "@now", "")
    tl = tl[tl.key.isin(d.entity)]
    rules = EV.load_rules()
    no_rules = {"regulator_terms": {k: [] for k in rules["regulator_terms"]}, "global_subject_terms": [], "cases": {}}
    orig = EV.load_rules
    EV.load_rules = lambda: no_rules
    owned, evid, _, _ = load_entity_data(tl)
    EV.load_rules = orig
    models = load_config("models")
    cal = pickle.load(open(RESULTS / "models" / "deltat_calibrator.pkl", "rb"))
    nli, emb = NLIScorer(models["nli"]["base"]), Embedder(models["embed"]["bge"])
    vals, restored = {}, {}
    for _, r in tl.iterrows():
        gp, gthr = claim_gate(owned[r.key].sentence.tolist())
        res, _ = entity_scores(r.key, owned[r.key], evid[r.key], gp, gthr, nli, emb, cal, models)
        vals[r.key] = res["dt_new"]
        restored[r.key] = int(evid[r.key].query_set.isin(MAIN_SETS).sum())
    d["dt_new_date_filter_only"] = d.entity.map(vals)
    out["leakage_ablation"] = {"date_filter_only": auc_block(d.y, d.dt_new_date_filter_only),
                               "full_filter": auc_block(d.y, d.dt_new),
                               "n_items_primary_pool_date_only": int(sum(restored.values())),
                               "n_items_primary_pool_full": int(d.n_evidence.sum()),
                               "max_abs_score_change": float((d.dt_new_date_filter_only - d.dt_new).abs().max())}
    write_json(out, RESULTS / "partb_extra.json")
    print({k: (v.get("auroc") if isinstance(v, dict) and "auroc" in v else v) for k, v in out.items() if k != "leakage_ablation"})
    print(out["leakage_ablation"])


if __name__ == "__main__":
    main()
