"""Verify candidate ESG-misstatement enforcement cases from regulators' own documents.

For each candidate in configs/enforcement_candidates.yaml the regulator page(s) are fetched (cached),
their text extracted, and the following are derived *from the fetched text* (never typed by hand):
  - a verbatim quote (<= 25 words) from a sentence that contains both an ESG term and a misstatement term;
  - the order/publication date, when the configured `date_evidence` string occurs in the text;
  - the amount, when the configured `amount_evidence` string occurs in the text.
A case is `verified` only if the ESG-misstatement quote is found and the date evidence matches.
Output: data/processed/enforcement_verified.json and a CSV in results/.
"""
from __future__ import annotations

import json
import re

import pandas as pd
import trafilatura
import yaml

from src.utils import CONFIGS, PROC, RAW, RESULTS, get_logger, http_get, now_iso, write_json

log = get_logger("enforcement")
REG_DIR = RAW / "regulators"
REG_DIR.mkdir(parents=True, exist_ok=True)
ESG = re.compile(r"\b(ESG|greenwash\w*|sustainab\w*|environmental|climate|carbon|fossil|tobacco|ethical\w*|"
                 r"green|weapon\w*|net[- ]zero|emissions?|duurza\w*|klimaat\w*|fossiele)\b", re.I)
MIS = re.compile(r"\b(misstatement\w*|misleading|mislead\w*|false|misrepresent\w*|failed|failing|failure\w*|"
                 r"omitted|omissions?|misleidend\w*|in strijd|did not|not always|overstated|breach\w*|"
                 r"contraven\w*|greenwash\w*)\b", re.I)


def resolve(u: str) -> list[str]:
    if u.startswith("wayback:"):
        r = http_get("https://archive.org/wayback/available", {"url": u.split(":", 1)[1]})
        snap = json.loads(r["text"] or "{}").get("archived_snapshots", {}).get("closest")
        if not snap:
            return []
        return [snap["url"].replace("http://web.archive.org", "https://web.archive.org").replace("/http", "id_/http", 1)]
    if u.startswith("search:"):
        return []
    return [u]


def doc_text(url: str) -> tuple[int, str, str]:
    r = http_get(url)
    if r["status"] != 200 or not r["text"]:
        return r["status"], "", ""
    raw = r["text"] + " " + re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", r["text"]))
    t = trafilatura.extract(r["text"], include_tables=False, favor_recall=True) or ""
    fn = REG_DIR / (re.sub(r"[^A-Za-z0-9]+", "_", url)[-150:] + ".txt")
    fn.write_text(f"SOURCE: {url}\nFETCHED: {r['fetched_at']}\nSHA256: {r.get('sha256')}\n\n{t}")
    return r["status"], t, raw


def best_quote(text: str, entity_terms: list[str], must: str | None = None) -> str | None:
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
    scored = []
    for s in sents:
        if must is not None:
            if must in s:
                scored.append((1, s))
            continue
        if not any(t.lower() in s.lower() for t in entity_terms) or "did not engage" in s:
            continue
        if ESG.search(s) and MIS.search(s):
            score = 2 * any(t.lower() in s.lower() for t in entity_terms) + len(MIS.findall(s)) + len(ESG.findall(s))
            scored.append((score, s))
    if not scored:
        return None
    s = max(scored, key=lambda x: x[0])[1]
    words = s.split()
    return " ".join(words[:25]) + (" […]" if len(words) > 25 else "")


def main():
    cands = yaml.safe_load(open(CONFIGS / "enforcement_candidates.yaml"))
    out = []
    for c in cands:
        urls = [x for u in c["urls"] for x in resolve(u)]
        texts = []
        for u in urls:
            st, t, raw = doc_text(u)
            texts.append({"url": u, "status": st, "chars": len(t)})
            c["_text"] = c.get("_text", "") + "\n" + t
            c["_raw"] = c.get("_raw", "") + "\n" + raw
        full = c.pop("_text", "")
        raw_all = c.pop("_raw", "")
        terms = c.get("entity_terms", [c["entity"].split()[0]])
        q = best_quote(full, terms, c.get("quote_must_contain"))
        date_ok = bool(c.get("date_evidence")) and c["date_evidence"] in raw_all
        amount_ok = (not c.get("amount_evidence")) or c["amount_evidence"] in raw_all
        rec = {k: v for k, v in c.items() if not k.startswith("_")}
        rec.update({"docs": texts, "quote": q, "date_evidence_found": date_ok, "amount_evidence_found": amount_ok,
                    "verified": bool(q) and date_ok and amount_ok and not c.get("exclude_reason"),
                    "checked_at": now_iso()})
        out.append(rec)
        log.info(f"{c['id']}: verified={rec['verified']} quote={q!r}")
    write_json(out, PROC / "enforcement_verified.json")
    pd.DataFrame(out).drop(columns=["docs"]).to_csv(RESULTS / "enforcement_cases.csv", index=False)


if __name__ == "__main__":
    main()
