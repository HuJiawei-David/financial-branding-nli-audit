"""Verify every reference against Crossref / DataCite / OpenAlex and build APA-style entries from fetched metadata.

Output: REFERENCES_VERIFICATION.csv (one row per candidate, with match scores and status) and
results/references.json (verified metadata used by build_paper.py). A reference is `verified` if the fetched
title matches the expected title (token-set similarity >= 0.85), the first author's surname matches, and the
year differs by at most one (preprint vs. proceedings year).
"""
from __future__ import annotations

import json
import re
import unicodedata
from difflib import SequenceMatcher

import pandas as pd
import yaml

from src.utils import CONFIGS, RESULTS, ROOT, get_logger, http_get, now_iso, write_json

log = get_logger("refs")


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode()
    s = re.sub(r"<[^>]+>", " ", s)
    return re.sub(r"[^a-z0-9 ]", " ", s.lower()).split().__str__()


def tokens(s):
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    s = re.sub(r"<[^>]+>", " ", s)
    return set(re.findall(r"[a-z0-9]+", s))


def title_sim(a, b):
    ta, tb = tokens(a), tokens(b)
    if not ta or not tb:
        return 0.0
    jac = len(ta & tb) / len(ta | tb)
    seq = SequenceMatcher(None, " ".join(sorted(ta)), " ".join(sorted(tb))).ratio()
    return max(jac, seq if jac > 0.5 else 0)


def surname_ok(expected, authors):
    if not authors:
        return False
    e = unicodedata.normalize("NFKD", expected).encode("ascii", "ignore").decode().lower()
    f = unicodedata.normalize("NFKD", authors[0].get("family", "")).encode("ascii", "ignore").decode().lower()
    return e == f or e in f or f in e


def crossref(doi):
    r = http_get(f"https://api.crossref.org/works/{doi}")
    if r["status"] != 200:
        return None
    m = json.loads(r["text"])["message"]
    year = ((m.get("journal-issue") or {}).get("published-print") or m.get("published-print") or m.get("issued")
            or m.get("published-online") or {}).get("date-parts", [[None]])[0][0]
    return {"source": "crossref", "title": (m.get("title") or [""])[0],
            "authors": [{"family": a.get("family", a.get("name", "")), "given": a.get("given", "")} for a in m.get("author", [])],
            "year": year, "venue": (m.get("container-title") or [""])[0], "volume": m.get("volume"),
            "issue": m.get("issue"), "pages": m.get("page"), "doi": m.get("DOI"), "type": m.get("type"),
            "publisher": m.get("publisher")}


def datacite(doi):
    r = http_get(f"https://api.datacite.org/dois/{doi.lower()}")
    if r["status"] != 200:
        return None
    a = json.loads(r["text"])["data"]["attributes"]
    return {"source": "datacite", "title": a["titles"][0]["title"],
            "authors": [{"family": c.get("familyName", c.get("name", "")), "given": c.get("givenName", "")} for c in a.get("creators", [])],
            "year": a.get("publicationYear"), "venue": "arXiv", "doi": a.get("doi"), "type": "preprint",
            "volume": None, "issue": None, "pages": None, "publisher": a.get("publisher")}


def _split_name(display, raw=None):
    """Split an OpenAlex display name into family/given; handles 'Family, Given' and run-together names."""
    name = (raw or display or "").strip()
    if "," in name:
        fam, giv = [x.strip() for x in name.split(",", 1)]
        return {"family": fam, "given": giv}
    parts = (display or name).split()
    return {"family": parts[-1] if parts else "", "given": " ".join(parts[:-1])}


def _case(n):
    return n.title() if n.isupper() and len(n) > 3 else n


def openalex_search(title):
    r = http_get("https://api.openalex.org/works", {"search": title, "per-page": "5"})
    if r["status"] != 200:
        return []
    out = []
    for w in json.loads(r["text"]).get("results", []):
        src = ((w.get("primary_location") or {}).get("source") or {})
        b = w.get("biblio") or {}
        out.append({"source": "openalex", "title": w.get("title") or "",
                    "authors": [_split_name(a["author"]["display_name"] or "", a.get("raw_author_name")) for a in w.get("authorships", [])],
                    "year": w.get("publication_year"), "venue": src.get("display_name") or "", "doi": (w.get("doi") or "").replace("https://doi.org/", ""),
                    "volume": b.get("volume"), "issue": b.get("issue"),
                    "pages": f"{b.get('first_page')}–{b.get('last_page')}" if b.get("first_page") and b.get("last_page") else None,
                    "type": w.get("type"), "openalex_id": w.get("id")})
    return out


def verify(ref):
    cands = []
    if ref.get("doi"):
        m = crossref(ref["doi"])
        if m:
            cands.append(m)
    if ref.get("arxiv"):
        m = datacite(f"10.48550/arXiv.{ref['arxiv']}")
        if m:
            cands.append(m)
    if not cands or title_sim(cands[0]["title"], ref["title"]) < 0.85:
        cands += openalex_search(ref["title"])
    best = None
    for c in cands:
        s = title_sim(c["title"], ref["title"])
        ok_a = surname_ok(ref["first_author"], c["authors"])
        ok_y = c.get("year") is not None and abs(int(c["year"]) - int(ref["year"])) <= 1
        same_doi = bool(ref.get("doi")) and (c.get("doi") or "").lower() == str(ref["doi"]).lower()
        score = s + 0.5 * ok_a + 0.25 * ok_y + 0.3 * same_doi
        if best is None or score > best[0]:
            best = (score, c, s, ok_a, ok_y)
    if best is None:
        return {"status": "not_found"}, None
    _, c, s, ok_a, ok_y = best
    status = "verified" if (s >= 0.85 and ok_a and ok_y) else "mismatch"
    return {"status": status, "title_similarity": round(s, 3), "author_match": ok_a, "year_match": ok_y,
            "matched_source": c["source"], "matched_title": c["title"], "matched_year": c.get("year"),
            "matched_first_author": c["authors"][0]["family"] if c["authors"] else "", "matched_doi": c.get("doi")}, c


def apa(meta, key):
    au = [{"family": _case(a.get("family", "")), "given": a.get("given", "")} for a in meta["authors"]
          if re.search(r"[A-Za-z]", a.get("family", ""))]

    def nm(a):
        ini = " ".join(p[0] + "." for p in re.split(r"[\s\-]+", a.get("given", "")) if p)
        return f"{a['family']}, {ini}".strip().rstrip(",")
    if len(au) == 0:
        names = ""
    elif len(au) == 1:
        names = nm(au[0])
    elif len(au) <= 20:
        names = ", ".join(nm(a) for a in au[:-1]) + ", & " + nm(au[-1])
    else:
        names = ", ".join(nm(a) for a in au[:19]) + ", … " + nm(au[-1])
    title = re.sub(r"<[^>]+>", "", meta["title"]).strip().rstrip(".")
    s = f"{names} ({meta['year']}). {title}."
    if meta.get("venue"):
        s += f" *{meta['venue']}*"
        if meta.get("volume"):
            s += f", *{meta['volume']}*"
            if meta.get("issue"):
                s += f"({meta['issue']})"
        if meta.get("pages"):
            s += f", {meta['pages']}"
        s += "."
    if meta.get("doi"):
        s += f" https://doi.org/{meta['doi']}"
    return s


def main():
    refs = yaml.safe_load(open(CONFIGS / "references.yaml"))
    rows, verified = [], {}
    for ref in refs:
        res, meta = verify(ref)
        row = {"key": ref["key"], "expected_title": ref["title"], "expected_first_author": ref["first_author"],
               "expected_year": ref["year"], "input_doi": ref.get("doi"), "input_arxiv": ref.get("arxiv"),
               "self_citation": bool(ref.get("self_citation")), **res, "checked_at": now_iso()}
        rows.append(row)
        if res["status"] == "verified":
            verified[ref["key"]] = {"apa": apa(meta, ref["key"]), "meta": meta, "self_citation": bool(ref.get("self_citation")),
                                    "first_author": _case(meta["authors"][0]["family"]) if meta["authors"] else ref["first_author"],
                                    "n_authors": len(meta["authors"]), "year": meta["year"]}
        log.info(f"{ref['key']}: {res['status']} {res.get('title_similarity')}")
    # APA disambiguation of identical author-year labels (e.g. two "Lewis et al., 2020")
    from collections import defaultdict
    groups = defaultdict(list)
    for k, v in verified.items():
        lab = (v["first_author"], v["n_authors"] > 2 or v["n_authors"], v["year"])
        groups[lab].append(k)
    for keys in groups.values():
        if len(keys) > 1:
            for i, k in enumerate(sorted(keys, key=lambda k: verified[k]["meta"]["title"].lower())):
                verified[k]["year_suffix"] = "abcdefgh"[i]
                verified[k]["apa"] = verified[k]["apa"].replace(f"({verified[k]['year']}).", f"({verified[k]['year']}{'abcdefgh'[i]}).", 1)
    pd.DataFrame(rows).to_csv(ROOT / "REFERENCES_VERIFICATION.csv", index=False)
    write_json(verified, RESULTS / "references.json")


if __name__ == "__main__":
    main()
