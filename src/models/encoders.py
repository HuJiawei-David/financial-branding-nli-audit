"""Cached sentence embeddings, single-text classifiers (FinBERT, FinBERT-ESG, ClimateBERT) and lexicon scorers."""
from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import PROC, RAW, device, get_logger, http_get

log = get_logger("encoders")
EMB_DIR = PROC / "emb_cache"
CLS_DIR = PROC / "cls_cache"
EMB_DIR.mkdir(parents=True, exist_ok=True)
CLS_DIR.mkdir(parents=True, exist_ok=True)


def _k(t: str) -> str:
    return hashlib.sha1(t.encode()).hexdigest()


class Embedder:
    """Normalised sentence embeddings with a per-model cache (npz of keys + matrix)."""

    def __init__(self, model_name: str, batch_size: int = 64):
        self.model_name = model_name
        self.batch_size = batch_size
        self.path = EMB_DIR / (model_name.replace("/", "__") + ".npz")
        self._m = None
        self._cache: dict[str, np.ndarray] = {}
        if self.path.exists():
            z = np.load(self.path, allow_pickle=False)
            self._cache = dict(zip(z["keys"].tolist(), z["emb"]))

    def encode(self, texts: list[str]) -> np.ndarray:
        keys = [_k(t) for t in texts]
        todo = list({k: t for k, t in zip(keys, texts) if k not in self._cache}.items())
        if todo:
            if self._m is None:
                from sentence_transformers import SentenceTransformer

                self._m = SentenceTransformer(self.model_name, device=device())
            emb = self._m.encode([t for _, t in todo], batch_size=self.batch_size, normalize_embeddings=True,
                                 show_progress_bar=False, convert_to_numpy=True)
            for (k, _), e in zip(todo, emb):
                self._cache[k] = e.astype(np.float32)
            ks = list(self._cache)
            np.savez(self.path, keys=np.array(ks), emb=np.stack([self._cache[k] for k in ks]))
        return np.stack([self._cache[k] for k in keys])


class TextClassifier:
    """Single-text HF sequence classifier returning softmax probabilities in config label order."""

    def __init__(self, model_name: str, batch_size: int = 32, max_length: int = 256):
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self.path = CLS_DIR / (model_name.replace("/", "__") + ".parquet")
        self._m = None
        self._cache: dict[str, list[float]] = {}
        self.labels: list[str] | None = None
        if self.path.exists():
            df = pd.read_parquet(self.path)
            self.labels = [c for c in df.columns if c != "key"]
            self._cache = {k: row for k, row in zip(df.key, df[self.labels].values.tolist())}

    def _load(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.dev = device()
        try:
            self.tok = AutoTokenizer.from_pretrained(self.model_name)
        except ValueError:  # e.g. yiyanghkust/finbert-tone ships only vocab.txt
            from transformers import BertTokenizerFast

            self.tok = BertTokenizerFast.from_pretrained(self.model_name)
        try:
            self._m = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        except ValueError:  # config without model_type (yiyanghkust/finbert-tone): architecture is BERT
            from transformers import BertForSequenceClassification

            self._m = BertForSequenceClassification.from_pretrained(self.model_name)
        self._m = self._m.to(self.dev).eval()
        id2 = {int(k): v for k, v in self._m.config.id2label.items()}
        self.labels = [id2[i].lower() for i in range(len(id2))]
        self.torch = torch

    def predict_proba(self, texts: list[str]) -> pd.DataFrame:
        keys = [_k(t) for t in texts]
        todo = list({k: t for k, t in zip(keys, texts) if k not in self._cache}.items())
        if todo:
            if self._m is None:
                self._load()
            for i in range(0, len(todo), self.batch_size):
                chunk = todo[i:i + self.batch_size]
                enc = self.tok([t for _, t in chunk], truncation=True, max_length=self.max_length, padding=True,
                               return_tensors="pt").to(self.dev)
                with self.torch.no_grad():
                    p = self.torch.softmax(self._m(**enc).logits.float(), -1).cpu().numpy()
                for (k, _), row in zip(chunk, p):
                    self._cache[k] = row.tolist()
            ks = list(self._cache)
            df = pd.DataFrame([self._cache[k] for k in ks], columns=self.labels)
            df.insert(0, "key", ks)
            df.to_parquet(self.path)
        return pd.DataFrame([self._cache[k] for k in keys], columns=self.labels)


def finbert_polarity(clf: TextClassifier, texts: list[str]) -> np.ndarray:
    """P(positive) - P(negative), the scalar sentiment used by the original Delta-T (Eq. 6 of the old paper)."""
    p = clf.predict_proba(texts)
    return (p["positive"] - p["negative"]).to_numpy()


# ---------------------------------------------------------------- lexicons
@lru_cache(maxsize=1)
def _vader():
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    return SentimentIntensityAnalyzer()


def vader_compound(texts: list[str]) -> np.ndarray:
    a = _vader()
    return np.array([a.polarity_scores(t)["compound"] for t in texts])


LM_DIR = RAW / "lexicons"


@lru_cache(maxsize=1)
def lm_lexicon() -> dict[str, set[str]]:
    """Loughran-McDonald word lists. Loaded from the cached master dictionary CSV if available,
    otherwise from the copy bundled with pysentiment2 (documented in DECISIONS.md)."""
    csvs = sorted(LM_DIR.glob("Loughran-McDonald_MasterDictionary*.csv"))
    if csvs:
        df = pd.read_csv(csvs[-1])
        cats = {}
        for c in ["Negative", "Positive", "Uncertainty", "Litigious", "Strong_Modal", "Weak_Modal", "Constraining"]:
            if c in df.columns:
                cats[c.lower()] = set(df.loc[df[c] > 0, "Word"].astype(str).str.lower())
        cats["_source"] = {csvs[-1].name}
        return cats
    import logging

    import pysentiment2 as ps

    logging.getLogger("encoders").warning(
        "Loughran-McDonald master dictionary CSV not found in %s; falling back to the smaller pysentiment2 lists "
        "(lexicon baselines will differ from the paper; see README)", LM_DIR)
    lm = ps.LM()
    return {"positive": set(lm._posset), "negative": set(lm._negset), "_source": {"pysentiment2"}}


_tok_re = re.compile(r"[A-Za-z][A-Za-z\-']+")


def lm_features(texts: list[str]) -> pd.DataFrame:
    lex = lm_lexicon()
    cats = [c for c in lex if not c.startswith("_")]
    rows = []
    for t in texts:
        toks = [w.lower() for w in _tok_re.findall(t)]
        n = max(len(toks), 1)
        row = {c: sum(w in lex[c] for w in toks) / n for c in cats}
        row["lm_polarity"] = (row.get("positive", 0) - row.get("negative", 0))
        rows.append(row)
    return pd.DataFrame(rows)
