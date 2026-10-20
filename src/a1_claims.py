"""A1: environmental-claim detection on climatebert/environmental_claims (official train/validation/test).

All hyperparameters and thresholds are tuned on the validation split only; the test split is
scored once per method. Also reports repeated stratified 5-fold CV on train+validation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data.public import load_environmental_claims
from src.eval import metrics as M
from src.models.encoders import Embedder, TextClassifier, lm_features, vader_compound
from src.models.nli import NLIScorer
from src.utils import RESULTS, get_logger, load_config, write_json

log = get_logger("a1")
HYP = "This text makes a claim about environmental or climate performance."
C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]


def featurise(texts: list[str], models: dict) -> dict[str, np.ndarray]:
    F = {}
    lm = lm_features(texts)
    F["lexicon"] = np.column_stack([lm.values, vader_compound(texts)])
    ft = TextClassifier(models["sentiment"]["finbert_tone"]).predict_proba(texts)
    F["finbert_tone"] = ft[["positive", "negative", "neutral"]].to_numpy()
    esg = TextClassifier(models["esg"]["finbert_esg"]).predict_proba(texts)
    F["finbert_esg_score"] = 1.0 - esg["none"].to_numpy()
    cb = TextClassifier(models["claims"]["climatebert_claims"]).predict_proba(texts)
    F["climatebert_score"] = cb["yes"].to_numpy()
    F["bge"] = Embedder(models["embed"]["bge"]).encode(texts)
    F["minilm"] = Embedder(models["embed"]["minilm"]).encode(texts)
    for key in ("base", "bart"):
        s = NLIScorer(models["nli"][key], batch_size=16)
        p = s.score(texts, [HYP] * len(texts))
        s.unload()
        F[f"zs_{key}"] = p[:, 0]
        F[f"zs_{key}_logit"] = np.log(p[:, 0] + 1e-6) - np.log(p[:, 2] + 1e-6)
    return F


def tune_lr(Xtr, ytr, Xva, yva, scale=True):
    best = None
    for C in C_GRID:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000)) if scale else \
            LogisticRegression(C=C, max_iter=5000)
        clf.fit(Xtr, ytr)
        auc = roc_auc_score(yva, clf.predict_proba(Xva)[:, 1])
        if best is None or auc > best[0] + 1e-9:
            best = (auc, C, clf)
    return best[2], best[1]


def methods_spec(F_tr, F_va, F_te, ytr, yva, texts_tr, texts_va, texts_te, seed=0):
    """Yields (name, family, val_scores, test_scores, info)."""
    # (a) lexicon features -> LR
    for name, key, fam in [("LM+VADER lexicon (LR)", "lexicon", "a: lexicon"),
                           ("FinBERT-tone polarity (LR) [ΔT-v1 scorer]", "finbert_tone", "b: previous method")]:
        clf, C = tune_lr(F_tr[key], ytr, F_va[key], yva)
        yield name, fam, clf.predict_proba(F_va[key])[:, 1], clf.predict_proba(F_te[key])[:, 1], {"C": C}
    # FinBERT-ESG zero-training score
    yield "FinBERT-ESG (published, P(ESG))", "published ESG classifier", F_va["finbert_esg_score"], F_te["finbert_esg_score"], {}
    # (c) TF-IDF + LR
    best = None
    for C in C_GRID:
        pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                             LogisticRegression(C=C, max_iter=5000))
        pipe.fit(texts_tr, ytr)
        auc = roc_auc_score(yva, pipe.predict_proba(texts_va)[:, 1])
        if best is None or auc > best[0]:
            best = (auc, C, pipe)
    yield "TF-IDF (LR)", "c: TF-IDF", best[2].predict_proba(texts_va)[:, 1], best[2].predict_proba(texts_te)[:, 1], {"C": best[1]}
    # (d) embeddings: centroid cosine and LR
    for emb in ("bge", "minilm"):
        cen = F_tr[emb][ytr == 1].mean(0)
        cen /= np.linalg.norm(cen)
        yield f"{emb} centroid cosine", "d: embedding cosine", F_va[emb] @ cen, F_te[emb] @ cen, {}
        clf, C = tune_lr(F_tr[emb], ytr, F_va[emb], yva, scale=False)
        yield f"{emb} embedding (LR)", "f: supervised", clf.predict_proba(F_va[emb])[:, 1], clf.predict_proba(F_te[emb])[:, 1], {"C": C}
    # (e) zero-shot NLI
    yield "Zero-shot NLI (BART-large-MNLI)", "e: zero-shot NLI", F_va["zs_bart"], F_te["zs_bart"], {}
    yield "Zero-shot NLI (DeBERTa-v3-base)", "e: zero-shot NLI", F_va["zs_base"], F_te["zs_base"], {}
    # (f) gradient boosting on embeddings
    best = None
    for lr in (0.05, 0.1):
        for depth in (3, None):
            g = HistGradientBoostingClassifier(learning_rate=lr, max_depth=depth, max_iter=300, random_state=seed,
                                               early_stopping=False)
            g.fit(F_tr["bge"], ytr)
            auc = roc_auc_score(yva, g.predict_proba(F_va["bge"])[:, 1])
            if best is None or auc > best[0]:
                best = (auc, (lr, depth), g)
    yield "Gradient boosting (bge)", "f: supervised", best[2].predict_proba(F_va["bge"])[:, 1], \
        best[2].predict_proba(F_te["bge"])[:, 1], {"params": best[1], "seed": seed}
    # published fine-tuned detector
    yield "ClimateBERT env-claims (published fine-tuned)", "published fine-tuned transformer", \
        F_va["climatebert_score"], F_te["climatebert_score"], {}
    # proposed claim gate: embedding + zero-shot NLI logit
    Xtr = np.column_stack([F_tr["bge"], F_tr["zs_base_logit"]])
    Xva = np.column_stack([F_va["bge"], F_va["zs_base_logit"]])
    Xte = np.column_stack([F_te["bge"], F_te["zs_base_logit"]])
    clf, C = tune_lr(Xtr, ytr, Xva, yva, scale=True)
    yield "Claim gate (proposed: bge + NLI-ZS, LR)", "proposed", clf.predict_proba(Xva)[:, 1], clf.predict_proba(Xte)[:, 1], {"C": C}


def main():
    models = load_config("models")
    cfg = load_config("seeds")
    d = load_environmental_claims()
    tr, va, te = d["train"], d["validation"], d["test"]
    ytr, yva, yte = tr.label.to_numpy(), va.label.to_numpy(), te.label.to_numpy()
    F_all = featurise(pd.concat([tr, va, te]).text.tolist(), models)
    ntr, nva = len(tr), len(va)
    F_tr = {k: v[:ntr] for k, v in F_all.items()}
    F_va = {k: v[ntr:ntr + nva] for k, v in F_all.items()}
    F_te = {k: v[ntr + nva:] for k, v in F_all.items()}

    res, test_scores, test_preds = {}, {}, {}
    gbm_seed_runs = []
    for seed in cfg["seeds"]:
        for name, fam, sva, ste, info in methods_spec(F_tr, F_va, F_te, ytr, yva, tr.text.tolist(), va.text.tolist(),
                                                      te.text.tolist(), seed=seed):
            if seed != cfg["seeds"][0]:
                if name.startswith("Gradient boosting"):
                    gbm_seed_runs.append(M.binary_metrics(yte, ste, M.best_f1_threshold(yva, sva)))
                continue
            thr = M.best_f1_threshold(yva, sva)
            mt = M.binary_metrics(yte, ste, thr)
            mt["auroc_ci"] = M.bootstrap_ci(roc_auc_score, yte, ste, n_boot=cfg["n_bootstrap"], stratify=yte)
            mt["f1_ci"] = M.bootstrap_ci(lambda y, s: M.f1_score(y, (s >= thr).astype(int)), yte, ste,
                                         n_boot=cfg["n_bootstrap"], stratify=yte)
            mt["val"] = M.binary_metrics(yva, sva, thr)
            res[name] = {"family": fam, "test": mt, "info": info}
            test_scores[name] = ste
            test_preds[name] = (ste >= thr).astype(int)
            if name.startswith("Gradient boosting"):
                gbm_seed_runs.append(mt)
            log.info(f"{name}: test F1={mt['f1']:.3f} AUROC={mt['auroc']:.3f}")
    gb = [r["f1"] for r in gbm_seed_runs]
    res["Gradient boosting (bge)"]["seed_f1_mean"] = float(np.mean(gb))
    res["Gradient boosting (bge)"]["seed_f1_sd"] = float(np.std(gb, ddof=1))

    # paired tests: proposed vs each other method (DeLong + McNemar, Holm)
    prop = "Claim gate (proposed: bge + NLI-ZS, LR)"
    pd_, pm_ = {}, {}
    for name in res:
        if name == prop:
            continue
        pd_[name] = M.delong_test(yte, test_scores[prop], test_scores[name])
        pm_[name] = M.mcnemar_test(yte, test_preds[prop], test_preds[name])
    hd = M.holm({k: v["p"] for k, v in pd_.items()})
    hm = M.holm({k: v["p"] for k, v in pm_.items()})
    for k in pd_:
        res[k]["vs_proposed"] = {"delong": {**pd_[k], "p_holm": hd[k]}, "mcnemar": {**pm_[k], "p_holm": hm[k]}}

    # repeated stratified 5-fold CV on train+validation (embedding/lexicon/zero-shot methods; thresholds in-fold)
    X_all = {k: np.concatenate([F_tr[k], F_va[k]]) for k in F_tr}
    y_all = np.concatenate([ytr, yva])
    cv = {}
    for seed in cfg["seeds"]:
        skf = StratifiedKFold(cfg["n_folds"], shuffle=True, random_state=seed)
        for f, (a, b) in enumerate(skf.split(y_all, y_all)):
            for name, Xf in [("bge embedding (LR)", X_all["bge"]), ("LM+VADER lexicon (LR)", X_all["lexicon"]),
                             ("FinBERT-tone polarity (LR) [ΔT-v1 scorer]", X_all["finbert_tone"]),
                             ("Claim gate (proposed: bge + NLI-ZS, LR)",
                              np.column_stack([X_all["bge"], X_all["zs_base_logit"]]))]:
                lr_ = LogisticRegression(C=res[name]["info"]["C"], max_iter=5000)
                clf = lr_ if name.startswith("bge") else make_pipeline(StandardScaler(), lr_)
                clf.fit(Xf[a], y_all[a])
                s = clf.predict_proba(Xf[b])[:, 1]
                thr = M.best_f1_threshold(y_all[a], clf.predict_proba(Xf[a])[:, 1])
                cv.setdefault(name, []).append(M.binary_metrics(y_all[b], s, thr))
            for name, key in [("ClimateBERT env-claims (published fine-tuned)", "climatebert_score"),
                              ("Zero-shot NLI (DeBERTa-v3-base)", "zs_base"), ("FinBERT-ESG (published, P(ESG))", "finbert_esg_score")]:
                thr = M.best_f1_threshold(y_all[a], X_all[key][a])
                cv.setdefault(name, []).append(M.binary_metrics(y_all[b], X_all[key][b], thr))
    cv_sum = {k: {m: [float(np.mean([r[m] for r in v])), float(np.std([r[m] for r in v], ddof=1))]
                  for m in ("auroc", "auprc", "f1")} for k, v in cv.items()}
    out = {"n": {"train": len(tr), "validation": len(va), "test": len(te), "test_pos": int(yte.sum()),
                 "train_pos": int(ytr.sum())},
           "methods": res, "cv_trainval_5x5": cv_sum, "proposed": prop, "hypothesis": HYP}
    # persist the proposed claim gate (fit on train, C and threshold from validation) for Part B
    import pickle
    Xtr = np.column_stack([F_tr["bge"], F_tr["zs_base_logit"]])
    Xva = np.column_stack([F_va["bge"], F_va["zs_base_logit"]])
    gate, C = tune_lr(Xtr, ytr, Xva, yva, scale=True)
    thr = M.best_f1_threshold(yva, gate.predict_proba(Xva)[:, 1])
    (RESULTS / "models").mkdir(exist_ok=True)
    pickle.dump({"model": gate, "C": C, "threshold": thr, "hypothesis": HYP}, open(RESULTS / "models" / "claim_gate.pkl", "wb"))
    out["claim_gate"] = {"C": C, "threshold": thr}
    write_json(out, RESULTS / "a1.json")
    pd.DataFrame({**test_scores, "label": yte, "text": te.text}).to_parquet(RESULTS / "a1_test_scores.parquet")


if __name__ == "__main__":
    main()
