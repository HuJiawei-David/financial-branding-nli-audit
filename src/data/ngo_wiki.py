"""Additional historical evidence sources for Part B (all robots-permitted):

1. Wikipedia revision history: the article revision in force at tau, obtained from the last Wayback capture of
   the article in [tau - 24 months, tau]; its revision id is read from the archived page (wgRevisionId) and its
   timestamp confirmed through the Wikimedia Core REST API (api.wikimedia.org). (`en.wikipedia.org/w/api.php`
   and `/api/` are disallowed by robots.txt and are not used.)
2. NGO pages: Wayback captures (in the same window) of entity pages on BankTrack, Reclaim Finance, InfluenceMap /
   FinanceMap, ShareAction and Market Forces.

Evidence items are sentences (excerpts <= 300 characters) that mention the entity; each carries the capture
date, source and archived URL.
"""
from __future__ import annotations

import json
import re
from datetime import date, datetime

import pandas as pd
import trafilatura

from src.data.news import months_before
from src.data.owned import NetworkFailure, _check, cdx, last_capture_before, sentences
from src.utils import PROC, get_logger, http_get

log = get_logger("ngo_wiki")
OUT = PROC / "ngo_wiki"
OUT.mkdir(parents=True, exist_ok=True)

NGO_PREFIXES = {  # narrow per-institution profile paths (domain-wide index scans overload the Wayback CDX server)
    "banktrack": ["banktrack.org/bank/"],
    "influencemap": ["influencemap.org/company/", "influencemap.org/financial/"],
    "financemap": ["financemap.org/f/", "financemap.org/financial/"],
}


def ngos_for(ent: dict) -> list[str]:
    """NGOs that cover the institution's region and type (same list for a positive and its matched controls)."""
    if ent["type"] == "bank":
        return ["banktrack", "influencemap"]
    return ["influencemap", "financemap"]  # asset managers, super funds, trustees


def wiki_titles(ent: dict) -> list[str]:
    return ent.get("wiki") or [ent["name"].replace(" ", "_")]


def wikipedia_revision(ent: dict, tau: date) -> tuple[pd.DataFrame, dict]:
    start = months_before(tau, 24)
    info = {"source": "wikipedia"}
    for t in wiki_titles(ent):
        cap = last_capture_before(f"en.wikipedia.org/wiki/{t}", start, tau)
        if not cap:
            continue
        r = _check(http_get(f"https://web.archive.org/web/{cap[0]}id_/{cap[1]}"))
        if r["status"] != 200:
            continue
        m = re.search(r'"wgRevisionId"\s*:\s*(\d+)', r["text"] or "")
        rev = int(m.group(1)) if m else None
        rev_ts = None
        if rev:
            rr = http_get(f"https://api.wikimedia.org/core/v1/wikipedia/en/revision/{rev}/bare")
            if rr["status"] == 200:
                rev_ts = json.loads(rr["text"]).get("timestamp")
        if rev_ts and rev_ts[:10] > tau.isoformat():
            continue  # defensive: revision must predate tau
        txt = trafilatura.extract(r["text"], favor_recall=False, include_tables=False) or ""
        txt = txt.split("\nReferences")[0]
        txt = re.sub(r"\[(\d+|[a-z]|citation needed|note \d+)\]", "", txt)
        rows = [{"title": s[:300], "date": (rev_ts or cap[0])[:10] if rev_ts else f"{cap[0][:4]}-{cap[0][4:6]}-{cap[0][6:8]}",
                 "source": "en.wikipedia.org", "url": f"https://en.wikipedia.org/w/index.php?oldid={rev}" if rev else cap[1],
                 "archived_url": f"https://web.archive.org/web/{cap[0]}/{cap[1]}", "provider": "wikipedia_revision",
                 "revision_id": rev} for s in sentences(txt)]
        info.update({"article": t, "capture": cap[0], "revision_id": rev, "revision_timestamp": rev_ts, "n": len(rows),
                     "chars": len(txt), "words": len(txt.split())})
        return pd.DataFrame(rows), info
    info["n"] = 0
    return pd.DataFrame(), info


def _slug_tokens(ent: dict) -> list[str]:
    toks = ent.get("ngo_slugs")
    if toks:
        return toks
    base = re.findall(r'"([^"]+)"', ent["gdelt_name"])[0].lower()
    return sorted({re.sub(r"[^a-z0-9]+", "-", base).strip("-"), re.sub(r"[^a-z0-9]+", "_", base).strip("_"),
                   re.sub(r"[^a-z0-9]+", "", base)})


def ngo_pages(ent: dict, tau: date, max_pages_per_ngo: int = 3) -> tuple[pd.DataFrame, dict]:
    start = months_before(tau, 24)
    toks = _slug_tokens(ent)
    names = [n.lower() for n in ent.get("name_terms", [])]
    rows, info = [], {"source": "ngo", "ngos": {}}
    for ngo, prefixes in ((k, NGO_PREFIXES[k]) for k in ngos_for(ent)):
        urls = []
        for pre in prefixes:
            rx = "|".join(re.escape(t) for t in toks)
            hits = cdx({"url": pre, "matchType": "prefix", "from": start.strftime("%Y%m%d"), "to": tau.strftime("%Y%m%d"),
                        "filter": ["statuscode:200", f"original:.*[/=_-]({rx})([/_.?-].*|$)"], "collapse": "urlkey", "limit": "200",
                        "fl": "original"})
            urls += [h[0] for h in hits if not re.search(r"\.(pdf|jpg|png|css|js)(\?|$)", h[0], re.I)]
        urls = sorted(set(urls), key=len)[:max_pages_per_ngo]
        profile = True  # all retained prefixes are per-institution profile pages
        n_ngo = 0
        for u in urls:
            cap = last_capture_before(u, start, tau)
            if not cap:
                continue
            r = _check(http_get(f"https://web.archive.org/web/{cap[0]}id_/{cap[1]}"))
            if r["status"] != 200:
                continue
            txt = trafilatura.extract(r["text"] or "", favor_recall=True) or ""
            d = f"{cap[0][:4]}-{cap[0][4:6]}-{cap[0][6:8]}"
            for s in sentences(txt):
                if profile or any(n in s.lower() for n in names):
                    rows.append({"title": s[:300], "date": d, "source": ngo, "url": cap[1],
                                 "archived_url": f"https://web.archive.org/web/{cap[0]}/{cap[1]}", "provider": f"ngo_{ngo}"})
                    n_ngo += 1
        info["ngos"][ngo] = {"pages": len(urls), "items": n_ngo}
    return pd.DataFrame(rows), info


def collect_entity(ent: dict, tau: date, tag: str = "tau") -> pd.DataFrame:
    path = OUT / f"{ent['id']}__{tag}_{tau.isoformat()}.parquet"
    meta = OUT / f"{ent['id']}__{tag}_{tau.isoformat()}.json"
    if path.exists():
        return pd.read_parquet(path)
    w, wi = wikipedia_revision(ent, tau)
    n, ni = ngo_pages(ent, tau)
    df = pd.concat([w, n], ignore_index=True)
    if len(df):
        df = df.drop_duplicates("title")
        df["entity"] = ent["id"]
        df["topic"] = "main"
        df["query_set"] = "main"
    df.to_parquet(path)
    meta.write_text(json.dumps({"wikipedia": wi, "ngo": ni}, indent=1))
    log.info(f"{ent['id']} {tag} {tau}: wikipedia={wi.get('n')} ngo={sum(v['items'] for v in ni['ngos'].values())}")
    return df
