"""A2: claim-level contradiction detection on Climate-FEVER.

Stage `cv`   : repeated 5x5 claim-grouped CV on the development pool -> selection of the ΔT-new form,
               identification of the strongest baseline, ablations (CV). Writes results/a2_selection.json.
Stage `test` : refuses to run unless a2_selection.json exists; fits every method on the full development
               pool and evaluates once on the frozen held-out test claims. Writes results/a2.json.
"""
from __future__ import annotations

import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.eval import metrics as M
from src.models.delta_t import ALL_FEATURES, FEATURE_GROUPS, CalibratedDeltaT, claim_features, unsupervised_candidates
from src.models.encoders import Embedder
from src.utils import PROC, RESULTS, get_logger, load_config, read_json, write_json

warnings.filterwarnings("ignore", category=UserWarning)
log = get_logger("a2")
POS = {"REFUTES", "DISPUTED"}
SEL_PATH = RESULTS / "a2_selection.json"
TEMPS = (0.05, 0.1, 0.2)


# ----------------------------------------------------------------------------- data
def load():
    pairs = pd.read_parquet(PROC / "a2_pairs.parquet")
    claims = pd.read_parquet(PROC / "a2_claims.parquet").set_index("claim_id")
    split = read_json(PROC / "a2_split.json")
    claims["y"] = claims.claim_label.isin(POS).astype(int)
    claims["y_ref"] = (claims.claim_label == "REFUTES").astype(int)
    return pairs, claims, split


def claim_level_baseline_inputs(pairs: pd.DataFrame) -> pd.DataFrame:
    g = pairs.groupby("claim_id", sort=False)
    out = pd.DataFrame({
        "lm_neg_ev": g.lm_neg_ev.mean(),
        "lm_gap": g.lm_pol_claim.first() - g.lm_pol_ev.mean(),
        "vader_gap": g.vader_claim.first() - g.vader_ev.mean(),
        "v1_tone": g.ft_pol_claim.first() - g.ft_pol_ev.mean(),
        "v1_prosus": g.fp_pol_claim.first() - g.fp_pol_ev.mean(),
        "maxcon_bart": g.bart_con.max(), "maxcon_base": g.base_con.max(),
        "summac_zs_base": -(pairs.base_ent - pairs.base_con).groupby(pairs.claim_id, sort=False).max(),
    })
    return out


def embedding_distance(pairs: pd.DataFrame, claims: pd.DataFrame, name: str) -> pd.Series:
    """Old Eq. 3: 1 - cos(S_p, S_r) with S_p = claim embedding, S_r = mean evidence embedding."""
    models = load_config("models")
    emb = Embedder(models["embed"][name])
    ids = claims.index.tolist()
    ec = emb.encode(claims.loc[ids, "claim"].tolist())
    res = []
    for i, cid in enumerate(ids):
        ev = pairs.loc[pairs.claim_id == cid, "evidence"].tolist()
        s = emb.encode(ev).mean(0)
        s /= np.linalg.norm(s)
        res.append(1 - float(ec[i] @ s))
    return pd.Series(res, index=ids)


def supervised_matrix(pairs: pd.DataFrame, claims: pd.DataFrame) -> pd.DataFrame:
    models = load_config("models")
    emb = Embedder(models["embed"]["bge"])
    ids = claims.index.tolist()
    ec = emb.encode(claims.loc[ids, "claim"].tolist())
    ee = np.stack([emb.encode(pairs.loc[pairs.claim_id == c, "evidence"].tolist()).mean(0) for c in ids])
    X = np.hstack([ec, ee, np.abs(ec - ee), ec * ee])
    return pd.DataFrame(X, index=ids)


# ----------------------------------------------------------------------------- method registry
def make_claim_features(pairs, prefix="base", k=None, T=0.1):
    return claim_features(pairs, prefix, k=k, T=T)


class Method:
    """name, family, kind ('unsup' fixed score; 'fit' learner). score(train_ids, test_ids) -> test scores."""

    def __init__(self, name, family, fn, kind):
        self.name, self.family, self.fn, self.kind = name, family, fn, kind


def build_methods(pairs, claims, cf_by_key, base_inputs, emb_dist, Xsup, seed=0):
    y = claims["y"]
    methods = []

    def unsup(series):
        return lambda tr, te: (series.loc[tr].to_numpy(), series.loc[te].to_numpy())

    methods += [
        Method("LM negativity of evidence", "a: lexicon", unsup(base_inputs.lm_neg_ev), "unsup"),
        Method("LM polarity gap", "a: lexicon", unsup(base_inputs.lm_gap), "unsup"),
        Method("VADER polarity gap", "a: lexicon", unsup(base_inputs.vader_gap), "unsup"),
        Method("ΔT-v1 (FinBERT-tone sentiment gap)", "b: previous method", unsup(base_inputs.v1_tone), "unsup"),
        Method("ΔT-v1 (ProsusAI FinBERT gap, pilot)", "b: previous method", unsup(base_inputs.v1_prosus), "unsup"),
        Method("bge-small cosine distance (old Eq. 3)", "d: embedding cosine", unsup(emb_dist["bge"]), "unsup"),
        Method("MiniLM cosine distance (old Eq. 3)", "d: embedding cosine", unsup(emb_dist["minilm"]), "unsup"),
        Method("Zero-shot NLI max-contradiction (BART-MNLI)", "e: zero-shot NLI", unsup(base_inputs.maxcon_bart), "unsup"),
        Method("Zero-shot NLI max-contradiction (DeBERTa-v3-base)", "e: zero-shot NLI", unsup(base_inputs.maxcon_base), "unsup"),
        Method("SummaC-ZS-style (DeBERTa-v3-base)", "e: zero-shot NLI", unsup(base_inputs.summac_zs_base), "unsup"),
    ]

    def tfidf(tr, te):
        docs_c = claims.claim
        docs_e = pairs.groupby("claim_id").evidence.apply(" ".join)
        vec = TfidfVectorizer(sublinear_tf=True, min_df=2).fit(pd.concat([docs_c.loc[tr], docs_e.loc[tr]]))

        def dist(ids):
            a = vec.transform(docs_c.loc[ids])
            b = vec.transform(docs_e.loc[ids])
            num = np.asarray(a.multiply(b).sum(1)).ravel()
            den = np.sqrt(np.asarray(a.multiply(a).sum(1)).ravel() * np.asarray(b.multiply(b).sum(1)).ravel()) + 1e-12
            return 1 - num / den
        return dist(tr), dist(te)
    methods.append(Method("TF-IDF cosine distance", "c: TF-IDF", tfidf, "fit"))

    def lr_sup(tr, te):
        best, skf = None, StratifiedKFold(3, shuffle=True, random_state=seed)
        Xtr, ytr = Xsup.loc[tr].to_numpy(), y.loc[tr].to_numpy()
        for C in (0.01, 0.1, 1.0):
            aucs = [roc_auc_score(ytr[b], make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
                                  .fit(Xtr[a], ytr[a]).predict_proba(Xtr[b])[:, 1]) for a, b in skf.split(Xtr, ytr)]
            if best is None or np.mean(aucs) > best[0]:
                best = (np.mean(aucs), C)
        m = make_pipeline(StandardScaler(), LogisticRegression(C=best[1], max_iter=3000)).fit(Xtr, ytr)
        return m.predict_proba(Xtr)[:, 1], m.predict_proba(Xsup.loc[te].to_numpy())[:, 1]
    methods.append(Method("Logistic regression (bge pair features)", "f: supervised", lr_sup, "fit"))

    def gbm_sup(tr, te):
        Xtr, ytr = Xsup.loc[tr].to_numpy(), y.loc[tr].to_numpy()
        m = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_depth=3, random_state=seed,
                                           early_stopping=False).fit(Xtr, ytr)
        return m.predict_proba(Xtr)[:, 1], m.predict_proba(Xsup.loc[te].to_numpy())[:, 1]
    methods.append(Method("Gradient boosting (bge pair features)", "f: supervised", gbm_sup, "fit"))

    nonnli = pd.concat([base_inputs[["lm_neg_ev", "lm_gap", "vader_gap", "v1_tone", "v1_prosus"]],
                        emb_dist.rename(columns=lambda c: "dist_" + c)], axis=1)

    def stack_nonnli(tr, te):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)).fit(nonnli.loc[tr], y.loc[tr])
        return m.predict_proba(nonnli.loc[tr])[:, 1], m.predict_proba(nonnli.loc[te])[:, 1]
    methods.append(Method("Stacked sentiment+similarity features (LR)", "f: supervised", stack_nonnli, "fit"))
    return methods


def deltat_new_fn(cf: pd.DataFrame, y: pd.Series, features=None, seed=0):
    def fn(tr, te):
        m = CalibratedDeltaT(features=features, seed=seed).fit(cf.loc[tr], y.loc[tr].to_numpy())
        return m.predict(cf.loc[tr]), m.predict(cf.loc[te])
    return fn


def cf_for(pairs, prefix, k=None, T=0.1):
    return make_claim_features(pairs, prefix, k=k, T=T)


# ----------------------------------------------------------------------------- CV machinery
def run_cv(fn, claims, split, ycol="y", oof=False):
    """Repeated 5-fold CV on the dev pool. Returns per-(seed, fold) metrics (+ OOF scores per seed)."""
    dev = split["dev"]
    yv = claims.loc[dev, ycol]
    rows, oofs = [], {}
    for seed, assign in split["folds"].items():
        f_of = pd.Series(assign).loc[dev]
        o = pd.Series(np.nan, index=dev)
        for f in sorted(f_of.unique()):
            te = f_of.index[f_of == f].tolist()
            tr = f_of.index[f_of != f].tolist()
            s_tr, s_te = fn(tr, te)
            thr = M.best_f1_threshold(yv.loc[tr], s_tr)
            mt = M.binary_metrics(yv.loc[te], s_te, thr, prob=False)
            mt.update({"seed": int(seed), "fold": int(f)})
            if np.all((s_te >= 0) & (s_te <= 1)):
                mt["brier"] = float(np.mean((s_te - yv.loc[te].to_numpy()) ** 2))
                mt["ece"] = M.ece(yv.loc[te].to_numpy(), s_te)
            rows.append(mt)
            o.loc[te] = s_te
        oofs[seed] = o
    return (rows, oofs) if oof else rows


def summarise(rows, keys=("auroc", "auprc", "f1", "brier", "ece")):
    out = {}
    for k in keys:
        v = [r[k] for r in rows if k in r]
        if v:
            out[k] = [float(np.mean(v)), float(np.std(v, ddof=1))]
    return out


# ----------------------------------------------------------------------------- stage: cv
def stage_cv():
    pairs, claims, split = load()
    y = claims["y"]
    log.info("building claim features")
    cf = {key: cf_for(pairs, key) for key in ("base", "xsmall", "large", "bart")}
    cf_T = {T: cf_for(pairs, "base", T=T) for T in TEMPS}
    base_inputs = claim_level_baseline_inputs(pairs)
    emb_dist = pd.DataFrame({n: embedding_distance(pairs, claims, n) for n in ("bge", "minilm")})
    Xsup = supervised_matrix(pairs, claims)

    sel = {"candidates": {}, "baselines": {}, "ablations": {}}
    # --- ΔT-new candidates (base NLI)
    for T in TEMPS:
        for name, s in unsupervised_candidates(cf_T[T]).items():
            if not name.startswith("relsoftmax") and T != 0.1:
                continue
            tag = f"{name} [T={T}]" if name.startswith("relsoftmax") else name
            ser = pd.Series(s, index=cf_T[T].index)
            sel["candidates"][tag] = summarise(run_cv(lambda tr, te, ser=ser: (ser.loc[tr].to_numpy(), ser.loc[te].to_numpy()),
                                                      claims, split))
    sel["candidates"]["calibrated stacking (all features)"] = summarise(run_cv(deltat_new_fn(cf["base"], y), claims, split))
    # choose: best mean AUROC; tie (<0.005) -> simpler (unsupervised before stacking, fewer params)
    ranked = sorted(sel["candidates"].items(), key=lambda kv: -kv[1]["auroc"][0])
    best_name, best_auc = ranked[0][0], ranked[0][1]["auroc"][0]
    simple_ok = [n for n, v in ranked if v["auroc"][0] >= best_auc - 0.005 and not n.startswith("calibrated")]
    chosen = simple_ok[0] if (best_name.startswith("calibrated") and simple_ok) else best_name
    sel["chosen_form"] = chosen
    log.info(f"chosen ΔT-new form: {chosen} (best={best_name} {best_auc:.4f})")

    # --- baselines
    methods = build_methods(pairs, claims, cf, base_inputs, emb_dist, Xsup)
    for m in methods:
        sel["baselines"][m.name] = {"family": m.family, **summarise(run_cv(m.fn, claims, split))}
        log.info(f"baseline {m.name}: {sel['baselines'][m.name]['auroc']}")
    strongest = max(sel["baselines"].items(), key=lambda kv: kv[1]["auroc"][0])[0]
    sel["strongest_baseline"] = strongest

    # --- ablations (CV on dev pool)
    ab = {}
    ab["full (calibrated stacking, base NLI, k=5, relevance)"] = sel["candidates"]["calibrated stacking (all features)"]
    no_rel = [f for f in ALL_FEATURES if f not in FEATURE_GROUPS["rel"]]
    ab["no relevance weighting"] = summarise(run_cv(deltat_new_fn(cf["base"], y, features=no_rel), claims, split))
    ab["no calibration (best unsupervised form)"] = sel["candidates"][
        max([k for k in sel["candidates"] if not k.startswith("calibrated")], key=lambda k: sel["candidates"][k]["auroc"][0])]
    ab["contradiction-only features"] = summarise(run_cv(deltat_new_fn(cf["base"], y, features=["mean_con", "max_con", "rw_con", "sm_con", "frac_con50"]), claims, split))
    ab["entailment-only features"] = summarise(run_cv(deltat_new_fn(cf["base"], y, features=["mean_ent", "max_ent", "rw_ent", "frac_ent50"]), claims, split))
    ab["margin-only features"] = summarise(run_cv(deltat_new_fn(cf["base"], y, features=["mean_margin", "max_margin", "min_margin", "rw_margin", "sm_margin"]), claims, split))
    for agg, feats in {"mean aggregation only": ["mean_con", "mean_ent", "mean_neu", "mean_margin"],
                       "max aggregation only": ["max_con", "max_ent", "max_margin", "min_margin"],
                       "relevance-weighted only": ["rw_con", "rw_ent", "rw_margin"],
                       "relevance-softmax only": ["sm_con", "sm_margin", "rel_top_margin"]}.items():
        ab[f"aggregation: {agg}"] = summarise(run_cv(deltat_new_fn(cf["base"], y, features=feats), claims, split))
    for k in (1, 2, 3, 4):
        ab[f"k = {k} evidence passages"] = summarise(run_cv(deltat_new_fn(cf_for(pairs, "base", k=k), y), claims, split))
    for key, label in (("xsmall", "NLI DeBERTa-v3-xsmall (22M)"), ("large", "NLI DeBERTa-v3-large (435M)"),
                       ("bart", "NLI BART-large-MNLI (407M)")):
        ab[label] = summarise(run_cv(deltat_new_fn(cf[key], y), claims, split))
    sel["ablations_cv"] = ab
    sel["sensitivity_refutes_only"] = {
        "ΔT-new (calibrated)": summarise(run_cv(deltat_new_fn(cf["base"], claims["y_ref"]), claims, split, ycol="y_ref"))}
    write_json(sel, SEL_PATH)
    log.info("CV stage complete; selection frozen")


# ----------------------------------------------------------------------------- stage: test
def stage_test():
    sel = read_json(SEL_PATH)
    if sel is None:
        sys.exit("a2_selection.json missing: run the CV stage first")
    pairs, claims, split = load()
    cfgs = load_config("seeds")
    y = claims["y"]
    dev, test = split["dev"], split["test"]
    assert not set(dev) & set(test)
    cf = {key: cf_for(pairs, key) for key in ("base", "xsmall", "large", "bart")}
    base_inputs = claim_level_baseline_inputs(pairs)
    emb_dist = pd.DataFrame({n: embedding_distance(pairs, claims, n) for n in ("bge", "minilm")})
    Xsup = supervised_matrix(pairs, claims)
    yte = y.loc[test].to_numpy()

    # ΔT-new as selected
    chosen = sel["chosen_form"]
    if chosen.startswith("calibrated"):
        dt_fn = deltat_new_fn(cf["base"], y)
    else:
        name = chosen.split(" [T=")[0]
        T = float(chosen.split("[T=")[1].rstrip("]")) if "[T=" in chosen else 0.1
        ser = pd.Series(unsupervised_candidates(cf_for(pairs, "base", T=T))[name], index=cf["base"].index)
        dt_fn = lambda tr, te: (ser.loc[tr].to_numpy(), ser.loc[te].to_numpy())
    methods = [Method("ΔT-new (proposed)", "proposed", dt_fn, "fit")] + \
        build_methods(pairs, claims, cf, base_inputs, emb_dist, Xsup)

    results, scores, preds = {}, {}, {}
    for m in methods:
        s_tr, s_te = m.fn(dev, test)
        # threshold from out-of-fold dev scores for learners (avoids in-sample optimism), else dev scores
        if m.kind == "fit":
            _, oofs = run_cv(m.fn, claims, split, oof=True)
            thr = M.best_f1_threshold(y.loc[dev], oofs["0"].loc[dev])
        else:
            thr = M.best_f1_threshold(y.loc[dev], s_tr)
        is_prob = bool(np.all((s_te >= 0) & (s_te <= 1)))
        mt = M.binary_metrics(yte, s_te, thr, prob=is_prob)
        mt["auroc_ci"] = M.bootstrap_ci(roc_auc_score, yte, s_te, n_boot=cfgs["n_bootstrap"], stratify=yte)
        mt["auprc_ci"] = M.bootstrap_ci(M.average_precision_score, yte, s_te, n_boot=cfgs["n_bootstrap"], stratify=yte)
        mt["f1_ci"] = M.bootstrap_ci(lambda a, b: f1_score(a, (b >= thr).astype(int)), yte, s_te,
                                     n_boot=cfgs["n_bootstrap"], stratify=yte)
        results[m.name] = {"family": m.family, "test": mt, "cv": sel["baselines"].get(m.name)
                           or sel["candidates"].get(chosen)}
        scores[m.name], preds[m.name] = s_te, (s_te >= thr).astype(int)
        log.info(f"TEST {m.name}: AUROC={mt['auroc']:.3f} AUPRC={mt['auprc']:.3f} F1={mt['f1']:.3f}")
    prop = "ΔT-new (proposed)"
    dl = {n: M.delong_test(yte, scores[prop], scores[n]) for n in results if n != prop}
    mc = {n: M.mcnemar_test(yte, preds[prop], preds[n]) for n in results if n != prop}
    hdl, hmc = M.holm({k: v["p"] for k, v in dl.items()}), M.holm({k: v["p"] for k, v in mc.items()})
    for n in dl:
        results[n]["vs_proposed"] = {"delong": {**dl[n], "p_holm": hdl[n]}, "mcnemar": {**mc[n], "p_holm": hmc[n]}}
    sb = sel["strongest_baseline"]
    h1 = {"strongest_baseline_cv": sb, "delta_auroc": dl[sb]["diff"], "p_delong": dl[sb]["p"], "p_holm": hdl[sb],
          "beats_all_baselines": bool(all(dl[n]["diff"] > 0 and hdl[n] < 0.05 for n in dl)),
          "beats_strongest": bool(dl[sb]["diff"] > 0 and hdl[sb] < 0.05),
          "higher_point_estimate_than_all": bool(all(dl[n]["diff"] > 0 for n in dl))}

    # calibrator coefficients (fit on full dev pool)
    cal = CalibratedDeltaT(seed=0).fit(cf["base"].loc[dev], y.loc[dev].to_numpy())
    import pickle
    (RESULTS / "models").mkdir(exist_ok=True)
    pickle.dump(cal, open(RESULTS / "models" / "deltat_calibrator.pkl", "wb"))
    # ablations on test (each fitted on dev pool only)
    ab_test = {}
    no_rel = [f for f in ALL_FEATURES if f not in FEATURE_GROUPS["rel"]]
    ab_specs = {
        "full (calibrated stacking, base NLI, k=5, relevance)": (cf["base"], None),
        "no relevance weighting": (cf["base"], no_rel),
        "contradiction-only features": (cf["base"], ["mean_con", "max_con", "rw_con", "sm_con", "frac_con50"]),
        "entailment-only features": (cf["base"], ["mean_ent", "max_ent", "rw_ent", "frac_ent50"]),
        "margin-only features": (cf["base"], ["mean_margin", "max_margin", "min_margin", "rw_margin", "sm_margin"]),
        "aggregation: mean aggregation only": (cf["base"], ["mean_con", "mean_ent", "mean_neu", "mean_margin"]),
        "aggregation: max aggregation only": (cf["base"], ["max_con", "max_ent", "max_margin", "min_margin"]),
        "aggregation: relevance-weighted only": (cf["base"], ["rw_con", "rw_ent", "rw_margin"]),
        "aggregation: relevance-softmax only": (cf["base"], ["sm_con", "sm_margin", "rel_top_margin"]),
        "NLI DeBERTa-v3-xsmall (22M)": (cf["xsmall"], None), "NLI DeBERTa-v3-large (435M)": (cf["large"], None),
        "NLI BART-large-MNLI (407M)": (cf["bart"], None),
    }
    for k in (1, 2, 3, 4):
        ab_specs[f"k = {k} evidence passages"] = (cf_for(pairs, "base", k=k), None)
    for name, (cfx, feats) in ab_specs.items():
        mdl = CalibratedDeltaT(features=feats, seed=0).fit(cfx.loc[dev], y.loc[dev].to_numpy())
        s = mdl.predict(cfx.loc[test])
        ab_test[name] = {"auroc": float(roc_auc_score(yte, s)), "auprc": float(M.average_precision_score(yte, s)),
                         "brier": float(np.mean((s - yte) ** 2)), "ece": M.ece(yte, s)}
    raw = cf["base"].loc[test, "max_con"].to_numpy()
    ab_test["no calibration: raw max contradiction prob."] = {"auroc": float(roc_auc_score(yte, raw)),
                                                             "auprc": float(M.average_precision_score(yte, raw)),
                                                             "brier": float(np.mean((raw - yte) ** 2)), "ece": M.ece(yte, raw)}

    # distractor robustness (models fitted on clean dev pool, evaluated on test claims with m added distractors)
    dist = pd.read_parquet(PROC / "a2_distractors.parquet")
    rob = {}
    for mcount in (0, 1, 3, 5):
        p = pd.concat([pairs, dist[dist.distractor_rank < mcount]]) if mcount else pairs
        cfm = cf_for(p, "base")
        mdl = CalibratedDeltaT(seed=0).fit(cf["base"].loc[dev], y.loc[dev].to_numpy())
        mdl_norel = CalibratedDeltaT(features=no_rel, seed=0).fit(cf["base"].loc[dev], y.loc[dev].to_numpy())
        g = p.groupby("claim_id")
        v1 = (g.ft_pol_claim.first() - g.ft_pol_ev.mean())
        rob[str(mcount)] = {
            "ΔT-new (calibrated, relevance)": float(roc_auc_score(yte, mdl.predict(cfm.loc[test]))),
            "ΔT-new without relevance features": float(roc_auc_score(yte, mdl_norel.predict(cfm.loc[test]))),
            "max-contradiction (DeBERTa-v3-base)": float(roc_auc_score(yte, cfm.loc[test, "max_con"])),
            "ΔT-v1 (FinBERT-tone gap)": float(roc_auc_score(yte, v1.loc[test])),
        }

    # secondary: 3-class claim-level (DISPUTED excluded) and evidence-level macro-F1
    lab3 = ["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"]
    d3 = [c for c in dev if claims.loc[c, "claim_label"] in lab3]
    t3 = [c for c in test if claims.loc[c, "claim_label"] in lab3]
    feats = cf["base"]
    m3 = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(feats.loc[d3], claims.loc[d3, "claim_label"])
    p3 = m3.predict(feats.loc[t3])
    sup3 = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)).fit(Xsup.loc[d3], claims.loc[d3, "claim_label"])
    ps3 = sup3.predict(Xsup.loc[t3])
    ev_dev = pairs[pairs.claim_id.isin(dev)]
    ev_te = pairs[pairs.claim_id.isin(test)]
    zs_map = np.array(["SUPPORTS", "NOT_ENOUGH_INFO", "REFUTES"])
    ev_zs = zs_map[ev_te[["base_ent", "base_neu", "base_con"]].to_numpy().argmax(1)]
    evm = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(
        ev_dev[["base_ent", "base_neu", "base_con", "rel"]], ev_dev.evidence_label)
    ev_cal = evm.predict(ev_te[["base_ent", "base_neu", "base_con", "rel"]])
    secondary = {
        "claim_3class_macro_f1": {
            "ΔT features + multinomial LR": float(f1_score(claims.loc[t3, "claim_label"], p3, average="macro")),
            "LR (bge pair features)": float(f1_score(claims.loc[t3, "claim_label"], ps3, average="macro")),
            "n_test": len(t3),
            "confusion_ΔT": confusion_matrix(claims.loc[t3, "claim_label"], p3, labels=lab3).tolist(), "labels": lab3},
        "evidence_3class_macro_f1": {
            "zero-shot NLI argmax (DeBERTa-v3-base)": float(f1_score(ev_te.evidence_label, ev_zs, average="macro")),
            "NLI + relevance, multinomial LR": float(f1_score(ev_te.evidence_label, ev_cal, average="macro")),
            "n_test_pairs": len(ev_te),
            "confusion_zero_shot": confusion_matrix(ev_te.evidence_label, ev_zs, labels=lab3).tolist(), "labels": lab3},
    }
    # sensitivity: REFUTES-only positives
    yref = claims["y_ref"]
    mref = CalibratedDeltaT(seed=0).fit(cf["base"].loc[dev], yref.loc[dev].to_numpy())
    sens = {"ΔT-new (calibrated)": float(roc_auc_score(yref.loc[test], mref.predict(cf["base"].loc[test]))),
            "ΔT-v1 (FinBERT-tone gap)": float(roc_auc_score(yref.loc[test], base_inputs.loc[test, "v1_tone"])),
            "max-contradiction (DeBERTa-v3-base)": float(roc_auc_score(yref.loc[test], base_inputs.loc[test, "maxcon_base"]))}

    out = {"n": {"claims": len(claims), "pairs": len(pairs), "dev_claims": len(dev), "test_claims": len(test),
                 "test_pos": int(yte.sum()), "dev_pos": int(y.loc[dev].sum()),
                 "label_counts": claims.claim_label.value_counts().to_dict()},
           "chosen_form": chosen, "methods": results, "h1": h1, "calibrator": cal.coefficients(),
           "ablations_test": ab_test, "ablations_cv": sel["ablations_cv"], "distractor_robustness": rob,
           "secondary": secondary, "sensitivity_refutes_only_test": sens, "candidates_cv": sel["candidates"]}
    write_json(out, RESULTS / "a2.json")
    sc = pd.DataFrame(scores, index=test)
    sc["y"] = yte
    sc["claim_label"] = claims.loc[test, "claim_label"].values
    sc.to_parquet(RESULTS / "a2_test_scores.parquet")
    log.info(f"H1: {h1}")


if __name__ == "__main__":
    {"cv": stage_cv, "test": stage_test}[sys.argv[1]]()
