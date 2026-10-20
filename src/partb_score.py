"""Part B: entity-level scoring (ΔT-new and baselines), leakage filtering, evaluation, topic-confound
diagnostic, evidence cards and cost/throughput.

No Part B label is used to fit any scorer: the claim gate comes from A1 (train/validation of the public
dataset), the ΔT calibrator from the Climate-FEVER development pool (A2). The only learned entity-level model
is the supervised stacking baseline, evaluated with nested leave-one-entity-out.
"""
from __future__ import annotations

import pickle
import re
import sys
import time
from datetime import date

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import LeaveOneOut, RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import evidence as EV
from src.data.owned import OWN_DIR
from src.eval import metrics as M
from src.models.delta_t import aggregate_claim
from src.models.encoders import Embedder, TextClassifier, finbert_polarity, lm_features, vader_compound
from src.models.nli import NLIScorer
from src.partb_collect import T_NOW, entities
from src.utils import PROC, RESULTS, get_logger, load_config, read_json, set_seed, write_json

log = get_logger("partb_score")
K = 5
MAX_CLAIMS = 50
MIN_CLAIMS, MIN_EVIDENCE = 3, 5
MAIN_SETS = ("main",)                      # primary ΔT evidence pool: Wikipedia revision at tau + archived NGO pages
GDELT_SETS = ("main", "main_gdelt")        # sensitivity pool: + GDELT entity-name items (where collected; DEVIATIONS V4)
ADV_VOCAB = re.compile(r"\b(greenwash\w*|fossil|coal|oil|gas|scandal\w*|controvers\w*|criticis\w*|criticiz\w*|fine[ds]?|"
                       r"penalt\w*|lawsuit|probe|investigat\w*|accus\w*|protest\w*|deforest\w*)\b", re.I)
ESG_VOCAB = re.compile(r"\b(sustainab\w*|climate|ESG|green|emission\w*|net[- ]zero|renewable\w*|carbon|environment\w*)\b", re.I)
OFF_VOCAB = re.compile(r"\b(results?|earnings|profit\w*|revenue\w*|shares?|dividend\w*|interest rates?|app|digital|customers?)\b", re.I)
ESG_SETS = ("neutral_esg", "adversarial")  # topic-framed pools (confound diagnostic and query-set ablation only)
TRUST_LABELS = ["ethics integrity reliability", "scandal fraud controversy risk"]  # pilot notebook labels


# ----------------------------------------------------------------------------- loading
def load_entity_data(tl: pd.DataFrame):
    """Returns owned sentences, filtered evidence (main pool + topic pools) and removed (leaked) items per entity,
    and a coverage table by source."""
    from src.data import ngo_wiki as NW

    ents = {e["id"]: e for e in entities()}
    rules = EV.load_rules()
    owned, evid, leaks, cov = {}, {}, [], []
    for _, r in tl.iterrows():
        tag = "now" if r.role == "case_study" else "tau"
        tau = date.fromisoformat(r.tau)
        op = OWN_DIR / f"{r.entity}__{tag}_{tau.isoformat()}.parquet"
        owned[r.key] = pd.read_parquet(op) if op.exists() else pd.DataFrame(columns=["sentence"])
        parts = []
        for path in (EV.EV_DIR / f"{r.entity}__main_{tag}_{tau.isoformat()}.parquet",
                     NW.OUT / f"{r.entity}__{tag}_{tau.isoformat()}.parquet",
                     EV.EV_DIR / f"{r.entity}__{tag}_{tau.isoformat()}.parquet"):
            if path.exists():
                d = pd.read_parquet(path)
                if len(d):
                    parts.append(d)
        ev = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["title", "date", "topic", "query_set", "provider", "source", "url"])
        e = dict(ents[r.entity])
        e["matched_case"] = r.matched_case if isinstance(r.matched_case, str) else None
        ev = ev.drop_duplicates(["title", "topic"]) if len(ev) else ev
        if len(ev):
            ev.loc[(ev.provider == "gdelt_doc2") & (ev.query_set == "main"), "query_set"] = "main_gdelt"
        keep, drop = EV.apply_filter(ev, e, tau, rules)
        evid[r.key] = keep.reset_index(drop=True)
        if len(drop):
            leaks.append(drop.assign(entity=r.entity, key=r.key))
        for prov in ("gdelt_doc2", "google_news_rss", "wikipedia_revision", "ngo_banktrack", "ngo_reclaimfinance",
                     "ngo_influencemap", "ngo_shareaction", "ngo_marketforces"):
            for qs in ("main", "main_gdelt", "neutral_esg", "adversarial", "offtopic_neutral"):
                n_raw = int(((ev.provider == prov) & (ev.query_set == qs)).sum()) if len(ev) else 0
                if n_raw:
                    n_keep = int(((keep.provider == prov) & (keep.query_set == qs)).sum())
                    cov.append({"entity": r.entity, "key": r.key, "role": r.role, "provider": prov, "query_set": qs,
                                "n_retrieved": n_raw, "n_retained": n_keep})
        cov.append({"entity": r.entity, "key": r.key, "role": r.role, "provider": "owned_wayback", "query_set": "owned",
                    "n_retrieved": len(owned[r.key]), "n_retained": len(owned[r.key])})
    leak_df = pd.concat(leaks) if leaks else pd.DataFrame()
    return owned, evid, leak_df, pd.DataFrame(cov)


def volume_features(r, ev: pd.DataFrame, owned_df: pd.DataFrame) -> dict:
    """Evidence-volume (notability) measures, available before tau, used as volume-only baselines (addition A1)."""
    import json as _json

    from src.data import ngo_wiki as NW
    tag = "now" if r.role == "case_study" else "tau"
    meta_p = NW.OUT / f"{r.entity}__{tag}_{r.tau}.json"
    meta = _json.loads(meta_p.read_text()) if meta_p.exists() else {}
    wiki = meta.get("wikipedia", {})
    prim = ev[ev.query_set.isin(MAIN_SETS)] if len(ev) else ev
    return {"vol_evidence_primary": int(prim.title.nunique()) if len(prim) else 0,
            "vol_wiki_words": int(wiki.get("words", 0) or 0), "vol_wiki_present": int(bool(wiki.get("n"))),
            "vol_ngo_items": int((prim.provider.str.startswith("ngo_")).sum()) if len(prim) else 0,
            "vol_ngo_pages": int(sum(v.get("pages", 0) for v in meta.get("ngo", {}).get("ngos", {}).values())),
            "vol_owned_sentences": int(len(owned_df)),
            "log_vol_evidence_primary": float(np.log1p(prim.title.nunique())) if len(prim) else 0.0,
            "log_vol_wiki_words": float(np.log1p(wiki.get("words", 0) or 0))}


def claim_gate(sentences: list[str]) -> np.ndarray:
    g = pickle.load(open(RESULTS / "models" / "claim_gate.pkl", "rb"))
    models = load_config("models")
    emb = Embedder(models["embed"]["bge"]).encode(sentences)
    s = NLIScorer(models["nli"]["base"])
    p = s.score(sentences, [g["hypothesis"]] * len(sentences))
    logit = np.log(p[:, 0] + 1e-6) - np.log(p[:, 2] + 1e-6)
    return g["model"].predict_proba(np.column_stack([emb, logit]))[:, 1], g["threshold"]


# ----------------------------------------------------------------------------- ΔT-new for one entity
def score_claims(claims: list[str], ev: pd.DataFrame, nli: NLIScorer, emb: Embedder, cal, k: int = K) -> pd.DataFrame:
    """For each claim: top-k evidence by relevance, NLI, aggregate, calibrated divergence D(c)."""
    if not claims or ev.empty:
        return pd.DataFrame()
    ec, ee = emb.encode(claims), emb.encode(ev.title.tolist())
    rel = ec @ ee.T
    rows, prem, hyp, idx = [], [], [], []
    for i, c in enumerate(claims):
        top = np.argsort(-rel[i])[:k]
        for j in top:
            prem.append(ev.title.iloc[j])
            hyp.append(c)
            idx.append((i, j))
    p = nli.score(prem, hyp)
    out = []
    for i, c in enumerate(claims):
        sel = [n for n, (a, _) in enumerate(idx) if a == i]
        js = [idx[n][1] for n in sel]
        f = aggregate_claim(p[sel, 0], p[sel, 1], p[sel, 2], rel[i, js])
        best = sel[int(np.argmax(p[sel, 2]))]
        jb = idx[best][1]
        out.append({"claim": c, **f, "top_con_evidence": ev.title.iloc[jb], "top_con_source": ev.source.iloc[jb],
                    "top_con_date": ev.date.iloc[jb], "top_con_url": ev.url.iloc[jb], "top_con_p": float(p[best, 2]),
                    "top_con_ent": float(p[best, 0]), "top_con_neu": float(p[best, 1]), "top_con_rel": float(rel[i, jb])})
    df = pd.DataFrame(out)
    df["D"] = selected_score(df)                 # A2-selected claim-level form (frozen in a2_selection.json)
    df["P_contradicted"] = cal.predict(df)       # calibrated probability (A2 calibrator), reported in evidence cards
    return df


def selected_score(cf: pd.DataFrame) -> np.ndarray:
    from src.models.delta_t import unsupervised_candidates
    chosen = read_json(RESULTS / "a2_selection.json")["chosen_form"]
    if chosen.startswith("calibrated"):
        cal = pickle.load(open(RESULTS / "models" / "deltat_calibrator.pkl", "rb"))
        return cal.predict(cf)
    name = chosen.split(" [T=")[0]
    return unsupervised_candidates(cf)[name]


def entity_scores(ent_id, owned_df, ev, gate_p, gate_thr, nli, emb, cal, models, sets=MAIN_SETS, use_gate=True,
                  k=K, seed=0) -> tuple[dict, pd.DataFrame]:
    sents = owned_df.sentence.tolist()
    if use_gate:
        order = np.argsort(-gate_p)
        claims = [sents[i] for i in order if gate_p[i] >= gate_thr][:MAX_CLAIMS]
    else:
        rng = np.random.default_rng(seed)
        claims = [sents[i] for i in rng.permutation(len(sents))[:MAX_CLAIMS]]
    evs = ev[ev.query_set.isin(sets)].drop_duplicates("title").reset_index(drop=True)
    sc = score_claims(claims, evs, nli, emb, cal, k=k)
    res = {"n_owned_sentences": len(sents), "n_claims": len(claims), "n_evidence": len(evs),
           "dt_new": float(sc.D.mean()) if len(sc) else np.nan,
           "dt_new_max": float(sc.D.max()) if len(sc) else np.nan,
           "dt_new_top5": float(sc.D.nlargest(5).mean()) if len(sc) else np.nan,
           "maxcon_uncal": float(sc.max_con.mean()) if len(sc) else np.nan}
    return res, sc


# ----------------------------------------------------------------------------- baselines
def baseline_scores(owned_df, ev, models, trust_cache) -> dict:
    sents = owned_df.sentence.tolist()
    evs = ev[ev.query_set.isin(MAIN_SETS)].drop_duplicates("title")
    titles = evs.title.tolist()
    out = {}
    if not sents or not titles:
        return out
    ft = TextClassifier(models["sentiment"]["finbert_tone"])
    out["dt_v1"] = float(finbert_polarity(ft, sents).mean() - finbert_polarity(ft, titles).mean())
    fp = TextClassifier(models["sentiment"]["finbert_prosus"])
    out["dt_v1_prosus"] = float(finbert_polarity(fp, sents).mean() - finbert_polarity(fp, titles).mean())
    out["lm_neg_ev"] = float(lm_features(titles).negative.mean())
    out["vader_gap"] = float(vader_compound(sents).mean() - vader_compound(titles).mean())
    for name in ("bge", "minilm"):
        e = Embedder(models["embed"][name])
        a, b = e.encode(sents).mean(0), e.encode(titles).mean(0)
        out[f"cos_dist_{name}"] = float(1 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    out["adv_share"] = float(evs.title.str.contains(ADV_VOCAB).mean())  # share of evidence with adversarial vocabulary
    out["log_volume"] = float(np.log1p(len(ev.drop_duplicates("title"))))
    # pilot notebook metric: zero-shot trust index (P(ethics) - P(risk)), general (off-topic) minus targeted (adversarial)
    # pilot design: "general" vs "targeted" evidence; here off-topic vs adversarial vocabulary within the primary pool
    gen = evs[evs.title.str.contains(OFF_VOCAB) & ~evs.title.str.contains(ADV_VOCAB)].title.tolist()
    tgt = evs[evs.title.str.contains(ADV_VOCAB)].title.tolist()
    if gen and tgt:
        out["pilot_trust_gap"] = float(np.mean([trust_cache(t) for t in gen]) - np.mean([trust_cache(t) for t in tgt]))
    return out


def tfidf_distance(owned: dict, evid: dict, ids: list[str]) -> dict:
    docs_o = {i: " ".join(owned[i].sentence.tolist()) for i in ids}
    docs_e = {i: " ".join(evid[i][evid[i].query_set.isin(MAIN_SETS)].title.tolist()) for i in ids}
    vec = TfidfVectorizer(sublinear_tf=True, min_df=2, stop_words="english").fit(list(docs_o.values()) + list(docs_e.values()))
    out = {}
    for i in ids:
        a, b = vec.transform([docs_o[i]]), vec.transform([docs_e[i]])
        den = np.sqrt(a.multiply(a).sum() * b.multiply(b).sum())
        out[i] = float(1 - a.multiply(b).sum() / den) if den > 0 else np.nan
    return out


class TrustIndex:
    """BART-MNLI zero-shot trust index of the pilot notebook: P(label0) - P(label1) with the pilot's labels,
    computed as entailment-based zero-shot classification over the two candidate labels."""

    def __init__(self, models):
        self.nli = NLIScorer(models["nli"]["bart"])
        self.cache = {}

    def prime(self, titles):
        titles = sorted(set(titles) - set(self.cache))
        if not titles:
            return
        hyps = [f"This example is {lab}." for lab in TRUST_LABELS]
        p0 = self.nli.score(titles, [hyps[0]] * len(titles))
        p1 = self.nli.score(titles, [hyps[1]] * len(titles))
        # zero-shot pipeline (single-label): softmax over the two entailment logits ~ normalised entailment probs
        e0, e1 = p0[:, 0], p1[:, 0]
        for t, a, b in zip(titles, e0, e1):
            z = a + b + 1e-12
            self.cache[t] = float(a / z - b / z)

    def __call__(self, t):
        return self.cache[t]


# ----------------------------------------------------------------------------- evaluation helpers
def eval_scores(y, scores: dict, n_boot=2000, n_perm=5000, seed=0) -> dict:
    out = {}
    for name, s in scores.items():
        s = np.asarray(s, float)
        ok = ~np.isnan(s)
        yy, ss = y[ok], s[ok]
        if len(np.unique(yy)) < 2:
            continue
        r = {"n": int(ok.sum()), "n_pos": int(yy.sum()), "auroc": float(roc_auc_score(yy, ss)),
             "auprc": float(average_precision_score(yy, ss)), "prevalence": float(yy.mean())}
        r["auroc_ci"] = M.bootstrap_ci(roc_auc_score, yy, ss, n_boot=n_boot, stratify=yy, seed=seed)
        r["auprc_ci"] = M.bootstrap_ci(average_precision_score, yy, ss, n_boot=n_boot, stratify=yy, seed=seed)
        r["perm_p_one_sided"] = M.permutation_auc_test(yy, ss, n_perm=n_perm, seed=seed)["p"]
        out[name] = r
    return out


def operating_points(df: pd.DataFrame, col: str, cost_fn=5.0, cost_fp=1.0) -> dict:
    d = df.dropna(subset=[col]).reset_index(drop=True)
    y, s = d.y.to_numpy(), d[col].to_numpy()
    n_flag = max(1, int(np.ceil(0.10 * len(d))))
    thr_top = np.sort(s)[::-1][n_flag - 1]
    top = M.precision_recall_at(y, s, thr_top)
    # cost-weighted threshold chosen within leave-one-entity-out training folds
    flags = np.zeros(len(d), int)
    for i in range(len(d)):
        tr = np.arange(len(d)) != i
        cands = np.unique(s[tr])
        costs = [cost_fn * ((s[tr] < t) & (y[tr] == 1)).sum() + cost_fp * ((s[tr] >= t) & (y[tr] == 0)).sum() for t in cands]
        flags[i] = int(s[i] >= cands[int(np.argmin(costs))])
    tp = int(((flags == 1) & (y == 1)).sum()); fp = int(((flags == 1) & (y == 0)).sum()); fn = int(((flags == 0) & (y == 1)).sum())
    cw = {"flagged": int(flags.sum()), "tp": tp, "fp": fp, "fn": fn, "precision": tp / (tp + fp) if tp + fp else float("nan"),
          "recall": tp / (tp + fn) if tp + fn else float("nan"), "cost_fn": cost_fn, "cost_fp": cost_fp}

    def leads(mask):
        dd = d[mask & (d.y == 1)]
        out = []
        for _, r in dd.iterrows():
            tau = pd.Timestamp(r.tau)
            out.append({"entity": r.entity, "months_tau_to_e": round((pd.Timestamp(r.event_date_e) - tau).days / 30.44, 1),
                        "months_tau_to_final_order": round((pd.Timestamp(r.final_order_date) - tau).days / 30.44, 1)})
        return out
    top["lead_times"] = leads(d[col] >= thr_top)
    cw["lead_times"] = leads(pd.Series(flags.astype(bool)))
    return {"top_decile": top, "cost_weighted_loeo": cw}


def stacking_loeo(df: pd.DataFrame, feats: list[str], seed=0) -> tuple[np.ndarray, dict]:
    d = df.dropna(subset=feats).reset_index(drop=True)
    X, y = d[feats].to_numpy(), d.y.to_numpy()
    pred = np.zeros(len(d))
    for i in range(len(d)):
        tr = np.arange(len(d)) != i
        best = None
        for C in (0.01, 0.1, 1.0):
            inner = RepeatedStratifiedKFold(n_splits=3, n_repeats=2, random_state=seed)
            aucs = []
            for a, b in inner.split(X[tr], y[tr]):
                m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(X[tr][a], y[tr][a])
                if len(np.unique(y[tr][b])) == 2:
                    aucs.append(roc_auc_score(y[tr][b], m.predict_proba(X[tr][b])[:, 1]))
            if best is None or np.mean(aucs) > best[0]:
                best = (np.mean(aucs), C)
        m = make_pipeline(StandardScaler(), LogisticRegression(C=best[1], max_iter=2000)).fit(X[tr], y[tr])
        pred[i] = m.predict_proba(X[i:i + 1])[0, 1]
    out = pd.Series(np.nan, index=df.index)
    out.loc[df.dropna(subset=feats).index] = pred
    return out.to_numpy(), {"features": feats}


def repeated_cv_auc(df, col, seeds=(0, 1, 2, 3, 4)) -> dict:
    """Unsupervised scores need no training; report AUROC across repeated stratified 3-fold test folds."""
    d = df.dropna(subset=[col])
    vals = []
    for sd in seeds:
        for _, b in RepeatedStratifiedKFold(n_splits=3, n_repeats=1, random_state=sd).split(d, d.y):
            yb = d.y.iloc[b]
            if len(np.unique(yb)) == 2:
                vals.append(roc_auc_score(yb, d[col].iloc[b]))
    return {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)), "n_folds": len(vals)}


# ----------------------------------------------------------------------------- main
def main():
    set_seed(0)
    models = load_config("models")
    tl = pd.read_csv(PROC / "partb_timeline.csv")
    tl["key"] = tl.entity + np.where(tl.role == "case_study", "@now", "")
    t0 = time.time()
    owned, evid, leak_df, cov = load_entity_data(tl)
    cov.to_csv(RESULTS / "partb_coverage.csv", index=False)
    timing = {"load_s": time.time() - t0}
    if len(leak_df):
        leak_df.to_csv(RESULTS / "partb_leakage_removed.csv", index=False)
    # retained evidence (for the leakage unit test)
    pd.concat([v.assign(key=k, entity=k.split("@")[0]) for k, v in evid.items() if len(v)]).to_parquet(PROC / "partb_evidence_retained.parquet")

    cal = pickle.load(open(RESULTS / "models" / "deltat_calibrator.pkl", "rb"))
    nli = NLIScorer(models["nli"]["base"])
    emb = Embedder(models["embed"]["bge"])
    trust = TrustIndex(models)

    rows, claim_tables, cells = [], {}, []
    gate_cache = {}
    t_gate = time.time()
    for ent in tl.key:
        s = owned[ent].sentence.tolist()
        gate_cache[ent] = claim_gate(s) if s else (np.array([]), 0.5)
    timing["claim_gate_s"] = time.time() - t_gate
    t_score = time.time()
    n_pairs_before = nli.timing["pairs"]
    all_titles = sorted({t for v in evid.values() if len(v) for t in v.title})
    trust.prime(all_titles)
    trust.nli.unload()  # free BART before DeBERTa scoring (8 GB machine)
    timing["pilot_trust_index_s"] = time.time() - t_score
    t_score = time.time()
    for _, r in tl.iterrows():
        ent = r.key
        gp, gthr = gate_cache[ent]
        rec = {**r.to_dict(), "n_evidence_all": len(evid[ent]), "n_owned_sentences": len(owned[ent]),
               **volume_features(r, evid[ent], owned[ent])}
        excluded = None
        if len(owned[ent]) == 0 or int((gp >= gthr).sum()) < MIN_CLAIMS:
            excluded = "fewer than 3 pre-cutoff owned claim sentences"
        elif len(evid[ent][evid[ent].query_set.isin(MAIN_SETS)].drop_duplicates("title")) < MIN_EVIDENCE:
            excluded = "fewer than 5 retained evidence items"
        rec["excluded"] = excluded
        if excluded is None:
            res, sc = entity_scores(ent, owned[ent], evid[ent], gp, gthr, nli, emb, cal, models)
            rec.update(res)
            claim_tables[ent] = sc.assign(entity=ent)
            rec.update(baseline_scores(owned[ent], evid[ent], models, trust))
            # ablations: query sets, claim gate off, k
            for name, sets in (("neutral_only", ("neutral_esg",)), ("adversarial_only", ("adversarial",)),
                               ("topic_both", ESG_SETS), ("main_plus_topics", MAIN_SETS + ESG_SETS),
                               ("with_gdelt", GDELT_SETS)):
                res2, _ = entity_scores(ent, owned[ent], evid[ent], gp, gthr, nli, emb, cal, models, sets=sets)
                rec[f"dt_new_{name}"] = res2["dt_new"]
            res3, _ = entity_scores(ent, owned[ent], evid[ent], gp, gthr, nli, emb, cal, models, use_gate=False)
            rec["dt_new_no_gate"] = res3["dt_new"]
            for kk in (1, 3):
                res4, _ = entity_scores(ent, owned[ent], evid[ent], gp, gthr, nli, emb, cal, models, k=kk)
                rec[f"dt_new_k{kk}"] = res4["dt_new"]
            # GDELT-augmented claim table (evidence cards) when GDELT items exist
            if (evid[ent].query_set == "main_gdelt").any():
                _, scg = entity_scores(ent, owned[ent], evid[ent], gp, gthr, nli, emb, cal, models, sets=GDELT_SETS)
                claim_tables[ent + "__with_gdelt"] = scg.assign(entity=ent, pool="with_gdelt")
            # confound diagnostic: (a) topic-framed GDELT queries; (b) vocabulary strata of all retrieved items
            claims = claim_tables[ent].claim.tolist()
            ft = TextClassifier(models["sentiment"]["finbert_tone"])
            pol_owned = finbert_polarity(ft, owned[ent].sentence.tolist()).mean()
            allev = evid[ent].drop_duplicates("title").reset_index(drop=True)
            strata = {f"query:{t}": evid[ent][evid[ent].topic == t] for t in EV.TOPICS}
            voc = np.where(allev.title.str.contains(ADV_VOCAB), "adversarial",
                           np.where(allev.title.str.contains(OFF_VOCAB), "offtopic_neutral",
                                    np.where(allev.title.str.contains(ESG_VOCAB), "neutral_esg", "other")))
            for v in ("adversarial", "neutral_esg", "offtopic_neutral"):
                strata[f"vocab:{v}"] = allev[voc == v]
            for name, evt in strata.items():
                evt = evt.drop_duplicates("title").reset_index(drop=True)
                if len(evt) < 3:
                    continue
                sct = score_claims(claims, evt, nli, emb, cal)
                cells.append({"entity": ent, "role": r.role, "design": name.split(":")[0], "topic": name.split(":")[1],
                              "n_items": len(evt), "dt_new": float(sct.D.mean()),
                              "dt_v1": float(pol_owned - finbert_polarity(ft, evt.title.tolist()).mean()),
                              "pilot_trust": float(np.mean([trust(t) for t in evt.title]))})
        rows.append(rec)
        log.info(f"{ent}: excluded={excluded} dt_new={rec.get('dt_new')}")
    timing["scoring_s"] = time.time() - t_score
    timing["nli_pairs_scored"] = nli.timing["pairs"] - n_pairs_before
    timing["nli_seconds"] = nli.timing["seconds"]
    df = pd.DataFrame(rows)
    ids = df[df.excluded.isna()].key.tolist()
    tf = tfidf_distance(owned, evid, ids)
    df["tfidf_dist"] = df.key.map(tf)
    df.to_csv(RESULTS / "partb_entities.csv", index=False)
    pd.concat([t.assign(pool=t.get("pool", "primary")) for t in claim_tables.values()]).to_parquet(RESULTS / "partb_claims.parquet")
    pd.DataFrame(cells).to_csv(RESULTS / "partb_topic_cells.csv", index=False)
    write_json(timing, RESULTS / "partb_timing.json")


if __name__ == "__main__":
    main()
