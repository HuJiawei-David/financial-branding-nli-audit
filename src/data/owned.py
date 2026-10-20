"""Owned sustainability content from Wayback Machine snapshots dated in [tau - 24 months, tau].

For each entity domain, the CDX index is searched for HTML pages whose URL contains a sustainability term;
up to MAX_PAGES pages are selected by a fixed URL score, and for each page the last capture at or before tau
is fetched in raw (`id_`) mode. Text is extracted with trafilatura and split into sentences. Snapshot URL and
timestamp are stored with every sentence (owned content of the institution itself).
"""
from __future__ import annotations

import json
import re
from datetime import date

import pandas as pd
import trafilatura

from src.data.news import months_before
from src.utils import PROC, get_logger, http_get

log = get_logger("owned")
OWN_DIR = PROC / "owned"
OWN_DIR.mkdir(parents=True, exist_ok=True)
KEY = re.compile(r"(sustainab|esg|responsib|climate|environment|net-?zero|ethic|impact|green|duurza|nachhaltig|"
                 r"carbon|stewardship|purpose)", re.I)
BAD = re.compile(r"\.(pdf|jpg|jpeg|png|gif|css|js|xml|json|svg|ico|zip|docx?|xlsx?)($|\?)|/(search|login|tag|tags|"
                 r"author|feed|print|careers?|jobs?)/", re.I)
MAX_PAGES = 8


class NetworkFailure(RuntimeError):
    """Raised when Wayback is unreachable, so that an incomplete crawl is never cached as 'no pages'."""


def _check(r: dict) -> dict:
    if r["status"] == -2 and "TooManyRedirects" in str(r.get("error")):
        return {**r, "status": -3, "text": None}  # archived redirect loop: skip this capture, not the institution
    if r["status"] == -2 or (isinstance(r["status"], int) and r["status"] >= 500):
        raise NetworkFailure(f"{r['status']} {r.get('error')} {r['url'][:120]}")
    return r


def cdx(params: dict) -> list[list[str]]:
    r = _check(http_get("https://web.archive.org/cdx/search/cdx", {**params, "output": "json"}))
    if r["status"] != 200 or not (r["text"] or "").strip():
        return []
    try:
        rows = json.loads(r["text"])
    except json.JSONDecodeError:
        return []
    return rows[1:] if rows else []


def url_score(u: str) -> float:
    path = re.sub(r"^https?://[^/]+", "", u.split("?")[0]).lower()
    depth = path.strip("/").count("/") + 1
    hits = len(KEY.findall(path))
    lang_pen = 1.0 if re.search(r"/(de|fr|es|it|nl|pt|zh|ja|ko)(/|$|-)", path) and "/en" not in path else 0.0
    return hits * 2.0 - 0.6 * depth - 3.0 * ("?" in u) - 2.0 * lang_pen - 0.5 * bool(re.search(r"/(news|press|media|blog|insights?)/", path))


def _links(html: str, base: str) -> list[tuple[str, str]]:
    from urllib.parse import urljoin
    out = []
    for m in re.finditer(r'<a\s[^>]*href=["\']([^"\'#]+)["\'][^>]*>(.*?)</a>', html or "", re.I | re.S):
        href, text = m.group(1).strip(), re.sub(r"<[^>]+>|\s+", " ", m.group(2)).strip()
        if href.startswith(("mailto:", "javascript:", "tel:")):
            continue
        href = re.sub(r"^https?://web\.archive\.org/web/\d+(id_)?/", "", urljoin(base, href))
        out.append((href, text[:120]))
    return out


def _same_site(u: str, domain: str) -> bool:
    host = re.sub(r"^https?://", "", u).split("/")[0].split(":")[0].lower()
    return host == domain or host.endswith("." + domain)


ESG_PATHS = ["sustainability/", "esg/", "responsibility/", "corporate-responsibility/", "responsible-investment/",
             "responsible-investing/", "sustainable-investing/", "climate/", "about-us/sustainability/",
             "about/sustainability/", "en/sustainability/", "en-us/sustainability/", "en-gb/sustainability/",
             "en-au/sustainability/", "en/about-us/sustainability/", "solutions/esg/", "our-company/sustainability/"]
LANDING = ("en/", "en-us/", "en-gb/", "en-au/", "en-int/", "us/en/", "uk/en/", "au/en/", "about-us/", "home/")


def _esg_links(html: str, base: str, domain: str) -> dict:
    cand = {}
    for u, t in _links(html or "", base):
        if _same_site(u, domain) and not BAD.search(u) and (KEY.search(u) or KEY.search(t)):
            cand.setdefault(u.split("#")[0], t)
    return cand


def select_pages(domain: str, start: date, end: date) -> list[tuple[str, str]]:
    """Archived pages before `end`: home-page capture -> links whose URL or anchor text contains a sustainability
    term -> their links. If the home capture is an interstitial without such links (V5 correction), alternative
    home captures, English landing paths and common sustainability paths are tried. Returns up to MAX_PAGES
    (original_url, timestamp) pairs, each the last capture in [start, end]."""
    homes = []
    for h in (domain + "/", "www." + domain + "/"):
        for any_status in (True, False):
            c = last_capture_before(h, start, end, any_status=any_status)
            if c and c not in homes:
                homes.append(c)
    cand = {}
    for home in homes:
        r = _check(http_get(f"https://web.archive.org/web/{home[0]}id_/{home[1]}"))
        base = re.sub(r"^https?://web\.archive\.org/web/\d+(id_)?/", "", r.get("final_url") or home[1])
        cand = _esg_links(r["text"], base, domain) if r["status"] == 200 else {}
        if cand:
            break
    if not cand:
        for path in LANDING:
            cap = last_capture_before(f"www.{domain}/{path}", start, end) or last_capture_before(f"{domain}/{path}", start, end)
            if cap:
                r = _check(http_get(f"https://web.archive.org/web/{cap[0]}id_/{cap[1]}"))
                cand = _esg_links(r["text"], cap[1], domain) if r["status"] == 200 else {}
                if cand:
                    break
    ranked = sorted(cand, key=lambda u: (-(url_score(u) + 1.5 * bool(KEY.search(cand[u]))), len(u)))[:4]
    if not ranked:  # direct probes of common sustainability paths
        ranked = [f"www.{domain}/{p}" for p in ESG_PATHS]
    picked, seen = [], set()

    def add(u):
        k = re.sub(r"^https?://(www\.)?", "", u.split("?")[0]).rstrip("/").lower()
        if k in seen or len(picked) >= MAX_PAGES:
            return None
        cap = last_capture_before(u, start, end)
        if cap:
            seen.add(k)
            picked.append(cap[::-1])
        return cap

    for u in ranked:
        cap = add(u)
        if not cap:
            continue
        rr = _check(http_get(f"https://web.archive.org/web/{cap[0]}id_/{cap[1]}"))
        if rr["status"] != 200:
            continue
        sub = _esg_links(rr["text"], cap[1], domain)
        for v in sorted(sub, key=lambda v: (-url_score(v), len(v)))[:3]:
            add(v)
    return picked


def last_capture_before(url: str, start: date, end: date, any_status: bool = False) -> tuple[str, str] | None:
    rows = cdx({"url": url, "from": start.strftime("%Y%m%d"), "to": end.strftime("%Y%m%d"),
                "filter": [] if any_status else ["statuscode:200"], "limit": "-1", "fl": "timestamp,original"})
    if not rows:
        return None
    ts, orig = rows[-1][0], rows[-1][1]
    return ts, orig


SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9“\"'])|\n+")


def sentences(text: str) -> list[str]:
    out = []
    for s in SENT_SPLIT.split(text or ""):
        s = re.sub(r"\s+", " ", s).strip()
        n = len(s.split())
        if 6 <= n <= 70 and not re.search(r"(cookie|javascript|browser|©|copyright|all rights reserved|privacy policy)", s, re.I):
            out.append(s)
    return out


def collect_entity(ent: dict, tau: date, window_months: int = 24, tag: str = "tau") -> pd.DataFrame:
    path = OWN_DIR / f"{ent['id']}__{tag}_{tau.isoformat()}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    start = months_before(tau, window_months)
    rows = []
    for dom in ent["domains"]:
        for orig, ts in select_pages(dom, start, tau):
            snap = f"https://web.archive.org/web/{ts}id_/{orig}"
            r = _check(http_get(snap))
            if r["status"] != 200 or not r["text"]:
                continue
            txt = trafilatura.extract(r["text"], favor_recall=True) or ""
            for i, s in enumerate(sentences(txt)):
                rows.append({"entity": ent["id"], "sentence": s, "page_url": orig, "snapshot_ts": ts,
                             "snapshot_url": f"https://web.archive.org/web/{ts}/{orig}", "sent_idx": i})
    df = pd.DataFrame(rows, columns=["entity", "sentence", "page_url", "snapshot_ts", "snapshot_url", "sent_idx"])
    df = df.drop_duplicates("sentence")
    df.to_parquet(path)
    log.info(f"{ent['id']} tau={tau}: {df.page_url.nunique() if len(df) else 0} pages, {len(df)} sentences")
    return df
