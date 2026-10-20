"""Search for the earliest public report of each verified enforcement matter (logged, reproducible).

Writes data/processed/event_date_candidates.csv: news items dated before the first regulator action whose
title names the entity and a matter term. The chosen earliest report per case is recorded in
configs/event_dates.yaml (manual screening of the candidate list, with reasons) and validated by
`validate()` against the cached search results.
"""
from __future__ import annotations

import json
import re
from datetime import date, timedelta

import pandas as pd
import yaml

import time

from src.data.news import GdeltFailure, gdelt
from src.utils import CONFIGS, PROC, get_logger

log = get_logger("event_dates")
MATTER = re.compile(r"(greenwash|ESG|sustainab|climate|green|ethical|investigat|probe|whistleblow|SEC|ASIC|"
                    r"regulator|watchdog|complain|sue[sd]?\b|lawsuit|raid|allegation|mislead|fine|penalt|ad\b|ads\b|advert|"
                    r"Fossielvrij|reclame|banned?)", re.I)

# GDELT DOC 2.0 query syntax: quoted phrases, OR-groups in parentheses
QUERY_SUFFIXES = ["(greenwashing OR greenwash OR ESG OR sustainable OR ethical OR climate) "
                  "(investigation OR probe OR regulator OR whistleblower OR misleading OR complaint OR lawsuit OR fined OR penalty)"]


def search_terms(case: dict) -> list[str]:
    return case.get("search_names") or case["entity_terms"]


def run():
    cases = [c for c in json.load(open(PROC / "enforcement_verified.json")) if c["verified"]]
    rows = []
    for c in cases:
        first = date.fromisoformat(c["first_regulator_action_date"])
        for name in search_terms(c):
            for suf in QUERY_SUFFIXES:
                q = f'"{name}" {suf}'
                for attempt in range(4):
                    try:
                        items = gdelt(q, first - timedelta(days=4 * 365), first + timedelta(days=1),
                                      purpose=f"event_date:{c['id']}", sort="dateasc")
                        break
                    except GdeltFailure:
                        time.sleep(600)
                else:
                    raise RuntimeError(f"GDELT unavailable for {q}; rerun later (completed queries are cached)")
                for it in items:
                    if not it["date"] or it["date"] >= c["first_regulator_action_date"]:
                        continue
                    if name.lower() in it["title"].lower() and MATTER.search(it["title"]):
                        rows.append({"case": c["id"], **it})
    df = pd.DataFrame(rows).drop_duplicates(["case", "url"]).sort_values(["case", "date"])
    df.to_csv(PROC / "event_date_candidates.csv", index=False)
    log.info(f"{len(df)} candidate earlier reports")
    return df


def validate() -> pd.DataFrame:
    """Per-case event table. e is the verified earliest public report in configs/event_dates.yaml (regulator
    document or dated press report): its page is fetched and the date (and title) evidence must occur in it."""
    from src.utils import http_get

    cases = {c["id"]: c for c in json.load(open(PROC / "enforcement_verified.json")) if c["verified"]}
    chosen = yaml.safe_load(open(CONFIGS / "event_dates.yaml"))
    out = []
    for cid, c in cases.items():
        ch = chosen[cid]
        r = http_get(ch["url"])
        page = r["text"] or ""
        assert r["status"] == 200, f"{cid}: source page not retrievable ({r['status']})"
        assert ch["date_evidence"] in page, f"{cid}: date evidence not found in source page"
        if ch.get("title_evidence"):
            import html as _h
            assert ch["title_evidence"] in _h.unescape(page), f"{cid}: title evidence not found"
        e = min(ch["date"], c["first_regulator_action_date"])
        out.append({"case": cid, "entity": c["entity"], "regulator": c["regulator"], "case_type": c["case_type"],
                    "first_regulator_action_date": c["first_regulator_action_date"],
                    "final_order_date": c["final_order_date"], "event_date_e": e,
                    "event_source_type": ch["source_type"] if ch["date"] <= c["first_regulator_action_date"] else "regulator_document",
                    "event_source_url": ch["url"], "event_note": ch.get("note", ""),
                    "amount": c.get("amount"), "regulator_url": c["docs"][0]["url"], "quote": c["quote"]})
    df = pd.DataFrame(out)
    df.to_csv(PROC / "event_table.csv", index=False)
    return df


if __name__ == "__main__":
    run()
