"""Historical third-party evidence retrieval: Google News RSS (with after:/before: operators) and GDELT DOC 2.0.

Only titles, source names, URLs and publication dates are stored (no article bodies). Every query, the
number of items retrieved and kept, and failures are logged to logs/queries.jsonl.
"""
from __future__ import annotations

import html
import json
import re
from datetime import date, datetime, timedelta
from email.utils import parsedate_to_datetime

import feedparser

from src.utils import LOGS, get_logger, http_get, now_iso

log = get_logger("news")
QLOG = LOGS / "queries.jsonl"


def _qlog(rec: dict) -> None:
    with open(QLOG, "a") as f:
        f.write(json.dumps({**rec, "logged_at": now_iso()}) + "\n")


def _clean(t: str) -> str:
    t = html.unescape(re.sub(r"<[^>]+>", " ", t or ""))
    return re.sub(r"\s+", " ", t).strip()[:300]


def google_news(query: str, after: date, before: date, hl: str = "en-US", gl: str = "US", ceid: str = "US:en",
                purpose: str = "") -> list[dict]:
    q = f"{query} after:{after.isoformat()} before:{before.isoformat()}"
    import os
    # news.google.com/robots.txt disallows /rss for all agents; only used when the user explicitly opts in.
    r = http_get("https://news.google.com/rss/search", {"q": q, "hl": hl, "gl": gl, "ceid": ceid},
                 check_robots=os.environ.get("ALLOW_GNEWS_RSS") != "1")
    items = []
    if r["status"] == 200 and r["text"]:
        feed = feedparser.parse(r["text"])
        for e in feed.entries:
            try:
                dt = parsedate_to_datetime(e.get("published")).date()
            except Exception:
                dt = None
            src = e.get("source", {}).get("title") if isinstance(e.get("source"), dict) else None
            title = _clean(e.get("title", ""))
            if src and title.endswith(" - " + src):
                title = title[: -len(src) - 3]
            items.append({"title": title, "source": src, "url": e.get("link"), "date": dt.isoformat() if dt else None,
                          "snippet": _clean(e.get("summary", ""))[:300], "provider": "google_news_rss", "query": query})
    _qlog({"provider": "google_news_rss", "query": q, "status": r["status"], "n_items": len(items),
           "from_cache": r.get("from_cache"), "purpose": purpose, "error": r.get("error")})
    return items


class GdeltFailure(RuntimeError):
    """Raised when a GDELT request ultimately fails (throttling, network); results are then not cached."""


class GdeltQueryError(ValueError):
    """GDELT rejected the query syntax (not retryable)."""


def gdelt_terms(name: str) -> str:
    """GDELT rejects single-word quoted phrases; unquote them."""
    return re.sub(r'"([^" ]+)"', r"\1", name)


def gdelt(query: str, start: date, end: date, maxrecords: int = 250, purpose: str = "", sort: str = "datedesc") -> list[dict]:
    """GDELT DOC 2.0 artlist (English sources). Coverage starts 2017-01-01."""
    if end < date(2017, 1, 1):
        return []
    start = max(start, date(2017, 1, 1))
    params = {"query": f"{query} sourcelang:english", "mode": "artlist", "format": "json", "maxrecords": maxrecords,
              "startdatetime": start.strftime("%Y%m%d000000"), "enddatetime": end.strftime("%Y%m%d235959"),
              "sort": sort}
    r = http_get("https://api.gdeltproject.org/api/v2/doc/doc", params)
    if r["status"] != 200:
        _qlog({"provider": "gdelt_doc2", "query": query, "start": str(start), "end": str(end), "status": r["status"],
               "n_items": None, "purpose": purpose, "error": r.get("error") or "non-200"})
        raise GdeltFailure(f"{r['status']} {query}")
    if not (r["text"] or "").strip().startswith("{"):
        # GDELT returns plain-text errors with HTTP 200 (e.g. "The specified phrase is too short."): never cache
        from src.utils import HTTP_CACHE, cache_key
        for ext in (".json", ".body"):
            (HTTP_CACHE / f"{cache_key('https://api.gdeltproject.org/api/v2/doc/doc', params)}{ext}").unlink(missing_ok=True)
        _qlog({"provider": "gdelt_doc2", "query": query, "start": str(start), "end": str(end), "status": 200,
               "n_items": None, "purpose": purpose, "error": (r["text"] or "")[:200]})
        raise GdeltQueryError((r["text"] or "")[:200] + " | " + query)
    items = []
    if r["status"] == 200 and (r["text"] or "").strip().startswith("{"):
        try:
            arts = json.loads(r["text"]).get("articles", [])
        except json.JSONDecodeError:
            arts = []
        for a in arts:
            try:
                dt = datetime.strptime(a["seendate"][:8], "%Y%m%d").date().isoformat()
            except Exception:
                dt = None
            items.append({"title": _clean(a.get("title", "")), "source": a.get("domain"), "url": a.get("url"),
                          "date": dt, "snippet": "", "provider": "gdelt_doc2", "query": query})
    _qlog({"provider": "gdelt_doc2", "query": query, "start": str(start), "end": str(end), "status": r["status"],
           "n_items": len(items), "from_cache": r.get("from_cache"), "purpose": purpose,
           "error": r.get("error") or (None if items or r["status"] == 200 else (r["text"] or "")[:200])})
    return items


def months_before(d: date, m: int) -> date:
    y, mo = d.year, d.month - m
    while mo <= 0:
        mo += 12
        y -= 1
    day = min(d.day, 28)
    return date(y, mo, day)
