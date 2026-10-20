"""Download (with provenance) and load the public labelled datasets used in Part A."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd

from src.utils import RAW, load_config, now_iso, read_json, sha256_bytes, write_json

DS_DIR = RAW / "datasets"
DS_DIR.mkdir(parents=True, exist_ok=True)
PROV = DS_DIR / "provenance.json"


def _fetch(repo: str, filename: str) -> Path:
    from huggingface_hub import HfApi, hf_hub_download

    local = DS_DIR / repo.replace("/", "__") / filename
    prov = read_json(PROV, {})
    key = f"{repo}/{filename}"
    if local.exists() and key in prov:
        return local
    p = hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset")
    local.parent.mkdir(parents=True, exist_ok=True)
    data = Path(p).read_bytes()
    local.write_bytes(data)
    try:
        sha = HfApi().dataset_info(repo).sha
    except Exception:
        sha = None
    prov[key] = {"source_url": f"https://huggingface.co/datasets/{repo}/blob/{sha or 'main'}/{filename}",
                 "commit": sha, "sha256": sha256_bytes(data), "fetched_at": now_iso(), "bytes": len(data)}
    write_json(prov, PROV)
    return local


def load_environmental_claims() -> dict[str, pd.DataFrame]:
    cfg = load_config("datasets")["environmental_claims"]
    out = {}
    for split, fn in cfg["files"].items():
        df = pd.read_parquet(_fetch(cfg["repo"], fn))
        out[split] = df.rename(columns={"text": "text", "label": "label"})[["text", "label"]].reset_index(drop=True)
    return out


CF_LABELS = {0: "SUPPORTS", 1: "REFUTES", 2: "NOT_ENOUGH_INFO", 3: "DISPUTED"}
EV_LABELS = {0: "SUPPORTS", 1: "REFUTES", 2: "NOT_ENOUGH_INFO"}


def load_climate_fever() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (claims, pairs). claims: one row per claim; pairs: one row per claim-evidence pair."""
    cfg = load_config("datasets")["climate_fever"]
    df = pd.read_parquet(_fetch(cfg["repo"], cfg["files"]["test"]))
    claims = pd.DataFrame({"claim_id": df["claim_id"].astype(str), "claim": df["claim"],
                           "claim_label": df["claim_label"].map(CF_LABELS)})
    rows = []
    for _, r in df.iterrows():
        for j, ev in enumerate(r["evidences"]):
            rows.append({"claim_id": str(r["claim_id"]), "claim": r["claim"], "ev_idx": j,
                         "evidence_id": ev["evidence_id"], "evidence": ev["evidence"],
                         "evidence_label": EV_LABELS[int(ev["evidence_label"])], "article": ev["article"],
                         "entropy": float(ev["entropy"])})
    pairs = pd.DataFrame(rows)
    return claims, pairs


def load_financial_phrasebank(agreement: str = "AllAgree") -> pd.DataFrame:
    cfg = load_config("datasets")["financial_phrasebank"]
    z = zipfile.ZipFile(_fetch(cfg["repo"], cfg["files"]["zip"]))
    name = [n for n in z.namelist() if n.endswith(f"Sentences_{agreement}.txt")][0]
    lines = z.read(name).decode("latin-1").splitlines()
    rows = []
    for ln in lines:
        if "@" not in ln:
            continue
        text, lab = ln.rsplit("@", 1)
        rows.append({"text": text.strip(), "label": lab.strip()})
    return pd.DataFrame(rows)
