"""Additional strong baselines for A2, added after the independent review (DEVIATIONS V6). Same frozen splits; every
model is trained/tuned on the development pool only and the held-out test claims are scored once.

1. Fine-tuned NLI cross-encoder: DeBERTa-v3-base-mnli-fever-anli (embeddings and bottom 6 of 12 layers frozen to fit
   8 GB of memory; max 160 tokens) fine-tuned on development-pool claim-evidence pairs
   (SUPPORTS -> entailment, REFUTES -> contradiction, NOT_ENOUGH_INFO -> neutral), 2 epochs, 5 seeds; claim score =
   max over evidence of P(contradiction) - P(entailment). Decision thresholds: out-of-fold scores are unavailable,
   so F1 thresholds come from the development-pool predictions of the fitted model (optimistic; stated).
2. MiniCheck-RoBERTa-Large (Tang et al., 2024), zero-shot factual-consistency checker: claim score = 1 - max over
   evidence of P(supported).
3. Qwen2.5-0.5B-Instruct, zero-shot LLM verifier: P("Yes") for "Does the evidence contradict the claim?" with all
   evidence sentences in the prompt.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from src.a2_verify import load
from src.eval import metrics as M
from src.utils import PROC, RESULTS, device, get_logger, load_config, read_json, set_seed, write_json

log = get_logger("a2_more")
LAB = {"SUPPORTS": 0, "NOT_ENOUGH_INFO": 1, "REFUTES": 2}  # model order: entailment, neutral, contradiction


def finetune(seed: int, pairs: pd.DataFrame, dev: list[str], epochs=2, lr=1e-5, bs=8):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    set_seed(seed)
    name = load_config("models")["nli"]["base"]
    tok = AutoTokenizer.from_pretrained(name)
    # the checkpoint is stored in float16; AdamW needs float32 weights (eps underflows to 0 in float16 -> NaN)
    model = AutoModelForSequenceClassification.from_pretrained(name, dtype=torch.float32)
    id2 = {int(k): v.lower() for k, v in model.config.id2label.items()}
    order = [next(i for i, l in id2.items() if l.startswith(w)) for w in ("entail", "neutral", "contradict")]
    dev_pairs = pairs[pairs.claim_id.isin(dev)].reset_index(drop=True)
    y = torch.tensor([order[LAB[l]] for l in dev_pairs.evidence_label])
    dv = device()
    # 8 GB machine: freeze the embeddings and the bottom half of the encoder; fine-tune the top layers and the head
    for p_ in model.deberta.embeddings.parameters():
        p_.requires_grad = False
    n_layers = len(model.deberta.encoder.layer)
    for layer in model.deberta.encoder.layer[: n_layers // 2]:
        for p_ in layer.parameters():
            p_.requires_grad = False
    model.to(dv).train()
    opt = torch.optim.AdamW([p_ for p_ in model.parameters() if p_.requires_grad], lr=lr, weight_decay=0.01)
    n = len(dev_pairs)
    steps = epochs * ((n + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / (0.1 * steps)) * max(0.0, (steps - s) / steps))
    g = torch.Generator().manual_seed(seed)
    t0 = time.time()
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, bs):
            idx = perm[i:i + bs].tolist()
            enc = tok(dev_pairs.evidence.iloc[idx].tolist(), dev_pairs.claim.iloc[idx].tolist(), truncation=True,
                      max_length=160, padding=True, return_tensors="pt").to(dv)
            out = model(**enc, labels=y[idx].to(dv))
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
        log.info(f"seed {seed} epoch {ep + 1} done ({time.time() - t0:.0f}s)")
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(pairs), 32):
            enc = tok(pairs.evidence.iloc[i:i + 32].tolist(), pairs.claim.iloc[i:i + 32].tolist(), truncation=True,
                      max_length=256, padding=True, return_tensors="pt").to(dv)
            probs.append(torch.softmax(model(**enc).logits.float(), -1).cpu().numpy()[:, order])
    p = np.concatenate(probs)
    if not np.isfinite(p).all():
        raise FloatingPointError(f"non-finite fine-tuned probabilities (seed {seed})")
    del model
    if dv == "mps":
        torch.mps.empty_cache()
    return p, time.time() - t0


def minicheck(pairs: pd.DataFrame):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    name = "lytang/MiniCheck-RoBERTa-Large"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).to(device()).eval()
    ps = []
    with torch.no_grad():
        for i in range(0, len(pairs), 16):
            enc = tok(pairs.evidence.iloc[i:i + 16].tolist(), pairs.claim.iloc[i:i + 16].tolist(), truncation=True,
                      max_length=512, padding=True, return_tensors="pt").to(device())
            ps.append(torch.softmax(model(**enc).logits.float(), -1)[:, 1].cpu().numpy())  # label 1 = supported
    del model
    return np.concatenate(ps)


def qwen(claims: pd.DataFrame, pairs: pd.DataFrame):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name = "Qwen/Qwen2.5-0.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16).to(device()).eval()
    yes = tok.encode("Yes", add_special_tokens=False)[0]
    no = tok.encode("No", add_special_tokens=False)[0]
    out = {}
    with torch.no_grad():
        for cid, g in pairs.groupby("claim_id"):
            ev = "\n".join(f"- {e}" for e in g.evidence)
            msgs = [{"role": "system", "content": "You are a careful fact-checker."},
                    {"role": "user", "content": f"Claim: {g.claim.iloc[0]}\nEvidence:\n{ev}\n\nDoes the evidence contradict "
                                                f"the claim (fully or in part)? Answer Yes or No."}]
            ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"].to(device())
            logits = model(ids).logits[0, -1].float()
            out[cid] = float(torch.softmax(logits[[yes, no]], -1)[0])
    del model
    return pd.Series(out)


def evaluate(name, s: pd.Series, claims, dev, test, thr_src=None):
    y = claims["y"]
    yte = y.loc[test].to_numpy()
    st = s.loc[test].to_numpy()
    thr = M.best_f1_threshold(y.loc[dev], s.loc[dev] if thr_src is None else thr_src)
    mt = M.binary_metrics(yte, st, thr)
    mt["auroc_ci"] = M.bootstrap_ci(roc_auc_score, yte, st, n_boot=2000, stratify=yte)
    mt["auprc_ci"] = M.bootstrap_ci(average_precision_score, yte, st, n_boot=2000, stratify=yte)
    mt["cv_dev_auroc"] = float(roc_auc_score(y.loc[dev], s.loc[dev]))
    return mt


CACHE = PROC / "more_baselines_cache"  # model outputs (expensive); metrics are recomputed from them on every run


def _cached(path, fn):
    if path.exists():
        return np.load(path)
    v = np.asarray(fn(), dtype=float)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(path, v)
    return v


def main(which: str = "all"):
    pairs, claims, split = load()
    dev, test = split["dev"], split["test"]
    out = read_json(RESULTS / "a2_more_baselines.json", {}) or {}
    yte = claims.loc[test, "y"].to_numpy()
    prop = pd.read_parquet(RESULTS / "a2_test_scores.parquet")["ΔT-new (proposed)"].to_numpy()
    cids = sorted(pairs.claim_id.unique())
    if which in ("all", "minicheck"):
        p = _cached(CACHE / "minicheck_pair_p_supported.npy", lambda: minicheck(pairs))
        s = 1 - pd.Series(p, index=pairs.index).groupby(pairs.claim_id).max()  # 1 - max support over the evidence
        out["minicheck"] = {"label": "MiniCheck-RoBERTa-Large (zero-shot factual consistency)",
                            "test": evaluate("minicheck", s, claims, dev, test),
                            "delong_vs_proposed": M.delong_test(yte, prop, s.loc[test].to_numpy())}
        write_json(out, RESULTS / "a2_more_baselines.json")
    if which in ("all", "qwen"):
        t0 = time.time()
        v = _cached(CACHE / "qwen_claim_p_yes.npy", lambda: qwen(claims, pairs).loc[cids].to_numpy())
        secs = read_json(CACHE / "qwen_seconds.json", None)
        if secs is None:  # measured scoring time of the run that produced the cached scores
            secs = time.time() - t0
            write_json(secs, CACHE / "qwen_seconds.json")
        s = pd.Series(v, index=cids)
        out["qwen"] = {"label": "Qwen2.5-0.5B-Instruct (zero-shot LLM verifier)",
                       "seconds": secs,
                       "test": evaluate("qwen", s, claims, dev, test),
                       "delong_vs_proposed": M.delong_test(yte, prop, s.loc[test].to_numpy())}
        write_json(out, RESULTS / "a2_more_baselines.json")
    if which in ("all", "finetune"):
        runs = {}
        secs_log = read_json(CACHE / "finetune_seconds.json", {}) or {}
        for seed in load_config("seeds")["seeds"]:
            path = CACHE / f"finetune_seed{seed}_pair_probs.npy"
            if not path.exists():
                if os.environ.get("NO_TRAIN"):
                    continue
                p, secs = finetune(seed, pairs, dev)
                CACHE.mkdir(parents=True, exist_ok=True)
                np.save(path, p)
                secs_log[str(seed)] = secs
                write_json(secs_log, CACHE / "finetune_seconds.json")
                trained = True
            else:
                trained = False
            p = np.load(path)
            m = pd.Series(p[:, 2] - p[:, 0], index=pairs.index).groupby(pairs.claim_id).max()
            runs[str(seed)] = {"test": evaluate("ft", m, claims, dev, test), "seconds": secs_log.get(str(seed)),
                               "delong_vs_proposed": M.delong_test(yte, prop, m.loc[test].to_numpy())}
            log.info(f"fine-tune seed {seed}: test AUROC {runs[str(seed)]['test']['auroc']:.3f}")
            if trained and os.environ.get("ONE_SEED"):
                break
        if runs:
            out["finetune_runs"] = runs
            au = [r["test"]["auroc"] for r in runs.values()]
            out["finetune"] = {"label": f"DeBERTa-v3-base NLI fine-tuned on development pairs ({len(runs)} seeds)",
                               "test_auroc_mean": float(np.mean(au)),
                               "test_auroc_sd": float(np.std(au, ddof=1)) if len(au) > 1 else float("nan"),
                               "test_auprc_mean": float(np.mean([r["test"]["auprc"] for r in runs.values()])),
                               "delong_p_vs_proposed": [r["delong_vs_proposed"]["p"] for r in runs.values()],
                               "diff_vs_proposed_mean": float(np.mean([-r["delong_vs_proposed"]["diff"] for r in runs.values()]))}
            # wording rule used by the manuscript: a direction is claimed only if every seed differs at p < 0.05
            d = [-r["delong_vs_proposed"]["diff"] for r in runs.values()]
            ps = [r["delong_vs_proposed"]["p"] for r in runs.values()]
            out["finetune"]["comparison_vs_proposed"] = (
                "better" if all(x > 0 for x in d) and max(ps) < 0.05 else
                "worse" if all(x < 0 for x in d) and max(ps) < 0.05 else "comparable")
        write_json(out, RESULTS / "a2_more_baselines.json")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
