"""Cost and throughput of the pipeline components on the study hardware (fixed workload, caches bypassed).

Workload: 512 Climate-FEVER claim-evidence pairs (NLI), 1,024 sentences (embedding, claim gate). Each component
is timed after one warm-up batch; peak resident memory is read from the OS. Per-institution cost is projected for
the median Part B institution (claims x k NLI pairs + embeddings), and energy is estimated from a nominal laptop
package power (stated as an assumption).
"""
from __future__ import annotations

import resource
import time

import numpy as np
import pandas as pd
import torch

from src.utils import PROC, RESULTS, device, load_config, read_json, write_json

NOMINAL_WATTS = 20.0  # assumption: Apple M1 package power under sustained ML load (order of magnitude)


def peak_rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e6 if r > 1e7 else r / 1e3  # macOS reports bytes, Linux kilobytes


def time_nli(model_name, prem, hyp, dev, batch=16):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    m = AutoModelForSequenceClassification.from_pretrained(model_name).to(dev).eval()

    def run(P, H):
        for i in range(0, len(P), batch):
            enc = tok(P[i:i + batch], H[i:i + batch], truncation=True, max_length=256, padding=True, return_tensors="pt").to(dev)
            with torch.no_grad():
                m(**enc).logits.float().cpu()
        if dev == "mps":
            torch.mps.synchronize()
    run(prem[:batch], hyp[:batch])
    t0 = time.time()
    run(prem, hyp)
    dt = time.time() - t0
    del m
    return {"pairs": len(prem), "seconds": dt, "pairs_per_s": len(prem) / dt}


def main():
    models = load_config("models")
    pairs = pd.read_parquet(PROC / "a2_pairs.parquet").sample(512, random_state=0)
    prem, hyp = pairs.evidence.tolist(), pairs.claim.tolist()
    dev = device()
    out = {"device": dev, "workload_pairs": len(prem), "nominal_watts_assumption": NOMINAL_WATTS, "components": {}}
    for key in ("xsmall", "base", "large"):
        out["components"][f"nli_{key}_{dev}"] = time_nli(models["nli"][key], prem, hyp, dev)
    out["components"]["nli_base_cpu"] = time_nli(models["nli"]["base"], prem[:128], hyp[:128], "cpu")
    from sentence_transformers import SentenceTransformer
    sents = (prem + hyp) * 1
    st = SentenceTransformer(models["embed"]["bge"], device=dev)
    st.encode(sents[:64])
    t0 = time.time()
    st.encode(sents, batch_size=64)
    dt = time.time() - t0
    out["components"]["embed_bge"] = {"sentences": len(sents), "seconds": dt, "sent_per_s": len(sents) / dt}
    out["peak_rss_mb"] = peak_rss_mb()
    # projection for a median Part B institution
    pb = read_json(RESULTS / "partb.json")
    k = read_json(RESULTS / "design.json")["k"]
    med_claims = pb["counts"]["claims_per_entity"]["50%"] if pb else 50
    med_ev = pb["counts"]["evidence_per_entity"]["50%"] if pb else 250
    pps = out["components"][f"nli_base_{dev}"]["pairs_per_s"]
    gate_s = med_claims * 4 / pps  # gate: one NLI pass per owned sentence (approx. 4 sentences per retained claim)
    nli_s = med_claims * k / pps
    emb_s = (med_claims * 4 + med_ev) / out["components"]["embed_bge"]["sent_per_s"]
    total = gate_s + nli_s + emb_s
    out["per_institution"] = {"median_claims": med_claims, "median_evidence": med_ev, "seconds": total,
                              "energy_wh": total * NOMINAL_WATTS / 3600, "institutions_per_hour": 3600 / total}
    write_json(out, RESULTS / "cost.json")
    print(out)


if __name__ == "__main__":
    main()
