"""A2 step 1: frozen claim-grouped split and model outputs for every Climate-FEVER claim–evidence pair.

Model outputs (NLI probabilities, embeddings, sentiment) involve no fitting, so computing them for
all pairs does not use labels. All label-dependent choices happen in src/a2_verify.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.data.public import load_climate_fever
from src.models.encoders import Embedder, TextClassifier, finbert_polarity, lm_features, vader_compound
from src.models.nli import NLIScorer
from src.utils import PROC, get_logger, load_config, read_json, write_json

log = get_logger("a2_features")
SPLIT_PATH = PROC / "a2_split.json"
PAIRS_PATH = PROC / "a2_pairs.parquet"
NLI_KEYS = ("base", "xsmall", "large", "bart")


def make_split(claims: pd.DataFrame) -> dict:
    if SPLIT_PATH.exists():
        return read_json(SPLIT_PATH)
    cfg = load_config("seeds")
    dev, test = train_test_split(claims.claim_id, test_size=0.2, stratify=claims.claim_label,
                                 random_state=cfg["holdout_seed"])
    dev_claims = claims.set_index("claim_id").loc[dev]
    folds = {}
    for seed in cfg["seeds"]:
        skf = StratifiedKFold(cfg["n_folds"], shuffle=True, random_state=seed)
        assign = {}
        for f, (_, b) in enumerate(skf.split(dev_claims, dev_claims.claim_label)):
            for cid in dev_claims.index[b]:
                assign[cid] = f
        folds[str(seed)] = assign
    split = {"test": sorted(test.tolist()), "dev": sorted(dev.tolist()), "folds": folds,
             "holdout_seed": cfg["holdout_seed"]}
    write_json(split, SPLIT_PATH)
    return split


def distractor_pairs(claims: pd.DataFrame, pairs: pd.DataFrame, split: dict, m_max: int = 5, seed: int = 7) -> pd.DataFrame:
    """For every claim sample m_max evidence sentences from *other* claims in the same partition
    (dev pool or test), to test robustness to irrelevant retrieved evidence."""
    rng = np.random.default_rng(seed)
    rows = []
    for part in ("dev", "test"):
        ids = set(split[part])
        pool = pairs[pairs.claim_id.isin(ids)].reset_index(drop=True)
        for cid in sorted(ids):
            cand = pool[pool.claim_id != cid]
            pick = cand.iloc[rng.choice(len(cand), m_max, replace=False)]
            claim = claims.loc[claims.claim_id == cid, "claim"].iloc[0]
            for j, (_, r) in enumerate(pick.iterrows()):
                rows.append({"claim_id": cid, "claim": claim, "ev_idx": 100 + j, "evidence_id": r.evidence_id,
                             "evidence": r.evidence, "evidence_label": "DISTRACTOR", "article": r.article,
                             "entropy": np.nan, "distractor_rank": j})
    return pd.DataFrame(rows)


def add_model_outputs(df: pd.DataFrame, nli_keys=NLI_KEYS, sentiment=True) -> pd.DataFrame:
    models = load_config("models")
    df = df.copy()
    for key in nli_keys:
        s = NLIScorer(models["nli"][key], batch_size=16 if key != "large" else 8)
        p = s.score(df.evidence.tolist(), df.claim.tolist())
        s.unload()
        df[f"{key}_ent"], df[f"{key}_neu"], df[f"{key}_con"] = p[:, 0], p[:, 1], p[:, 2]
        log.info(f"NLI {key} done; timing {s.timing}")
    for name in ("bge", "minilm"):
        emb = Embedder(models["embed"][name])
        ec, ee = emb.encode(df.claim.tolist()), emb.encode(df.evidence.tolist())
        df[f"cos_{name}"] = (ec * ee).sum(1)
    df["rel"] = df["cos_bge"]
    if sentiment:
        for name, key in (("ft", "finbert_tone"), ("fp", "finbert_prosus")):
            clf = TextClassifier(models["sentiment"][key])
            df[f"{name}_pol_claim"] = finbert_polarity(clf, df.claim.tolist())
            df[f"{name}_pol_ev"] = finbert_polarity(clf, df.evidence.tolist())
        lc, le = lm_features(df.claim.tolist()), lm_features(df.evidence.tolist())
        df["lm_pol_claim"], df["lm_pol_ev"] = lc.lm_polarity.values, le.lm_polarity.values
        df["lm_neg_ev"] = le.negative.values
        df["vader_claim"], df["vader_ev"] = vader_compound(df.claim.tolist()), vader_compound(df.evidence.tolist())
    return df


def main():
    claims, pairs = load_climate_fever()
    split = make_split(claims)
    log.info(f"split: dev={len(split['dev'])} test={len(split['test'])}")
    pairs = add_model_outputs(pairs)
    pairs.to_parquet(PAIRS_PATH)
    claims.to_parquet(PROC / "a2_claims.parquet")
    d = distractor_pairs(claims, pairs, split)
    d = add_model_outputs(d, nli_keys=("base",), sentiment=True)
    d.to_parquet(PROC / "a2_distractors.parquet")
    log.info("A2 features complete")


if __name__ == "__main__":
    main()
