"""Cross-encoder NLI scoring of (premise=evidence, hypothesis=claim) pairs with an on-disk cache.

Every model's label order is read from its config (id2label), so probabilities are always
returned in the fixed order [entailment, neutral, contradiction].
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import PROC, device, get_logger

log = get_logger("nli")
CACHE_DIR = PROC / "nli_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _pair_key(premise: str, hypothesis: str) -> str:
    return hashlib.sha1((premise + "\x1f" + hypothesis).encode()).hexdigest()


class NLIScorer:
    def __init__(self, model_name: str, batch_size: int = 16, max_length: int = 256):
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self._model = None
        self.cache_path = CACHE_DIR / (model_name.replace("/", "__") + ".parquet")
        self._cache: dict[str, tuple[float, float, float]] = {}
        if self.cache_path.exists():
            df = pd.read_parquet(self.cache_path)
            self._cache = dict(zip(df.key, zip(df.ent, df.neu, df.con)))
        self.timing = {"pairs": 0, "seconds": 0.0}

    def _load(self):
        if self._model is None:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self.dev = device()
            self.tok = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name).to(self.dev).eval()
            id2label = {int(k): v.lower() for k, v in self._model.config.id2label.items()}
            order = []
            for want in ("entail", "neutral", "contradict"):
                idx = [i for i, l in id2label.items() if l.startswith(want)]
                if not idx:
                    raise ValueError(f"{self.model_name}: cannot find label {want} in {id2label}")
                order.append(idx[0])
            self.order = order
            self.torch = torch
            log.info(f"loaded {self.model_name} on {self.dev}; label order {id2label}")

    def _save(self):
        if not self._cache:
            return
        keys = list(self._cache)
        arr = np.array([self._cache[k] for k in keys])
        pd.DataFrame({"key": keys, "ent": arr[:, 0], "neu": arr[:, 1], "con": arr[:, 2]}).to_parquet(self.cache_path)

    def score(self, premises: list[str], hypotheses: list[str], save_every: int = 2000) -> np.ndarray:
        """Return array (n, 3) of [P(entail), P(neutral), P(contradict)]."""
        assert len(premises) == len(hypotheses)
        keys = [_pair_key(p, h) for p, h in zip(premises, hypotheses)]
        todo = sorted({k: (p, h) for k, p, h in zip(keys, premises, hypotheses) if k not in self._cache}.items())
        if todo:
            self._load()
            # sort by length for efficient batching
            todo.sort(key=lambda kv: len(kv[1][0]) + len(kv[1][1]))
            t0 = time.time()
            done_since_save = 0
            for i in range(0, len(todo), self.batch_size):
                chunk = todo[i:i + self.batch_size]
                enc = self.tok([c[1][0] for c in chunk], [c[1][1] for c in chunk], truncation=True,
                               max_length=self.max_length, padding=True, return_tensors="pt").to(self.dev)
                with self.torch.no_grad():
                    logits = self._model(**enc).logits.float()
                probs = self.torch.softmax(logits, dim=-1).cpu().numpy()[:, self.order]
                for (k, _), p in zip(chunk, probs):
                    self._cache[k] = tuple(float(x) for x in p)
                done_since_save += len(chunk)
                if done_since_save >= save_every:
                    self._save()
                    done_since_save = 0
                    log.info(f"{self.model_name}: {i + len(chunk)}/{len(todo)} pairs")
            if self.dev == "mps":
                self.torch.mps.synchronize()
            dt = time.time() - t0
            self.timing["pairs"] += len(todo)
            self.timing["seconds"] += dt
            self._save()
            log.info(f"{self.model_name}: scored {len(todo)} new pairs in {dt:.1f}s ({len(todo) / max(dt, 1e-9):.1f} pairs/s)")
        return np.array([self._cache[k] for k in keys], dtype=float)

    def unload(self):
        self._model = None
        try:
            import gc

            import torch

            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except Exception:
            pass
