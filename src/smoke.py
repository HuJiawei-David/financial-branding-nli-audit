"""Smoke test: confirm every data source and model loads on a tiny subset. Writes results/smoke.json."""
from __future__ import annotations

import time
import traceback

from src.utils import RESULTS, get_logger, http_get, load_config, now_iso, write_json

log = get_logger("smoke")
report: dict[str, dict] = {}


def check(name):
    def deco(fn):
        t0 = time.time()
        try:
            info = fn()
            if isinstance(info, dict) and "status" in info and info["status"] != 200:
                raise RuntimeError(f"HTTP status {info['status']} (-1 = disallowed by robots.txt; -2 = network error)")
            report[name] = {"ok": True, "info": info, "seconds": round(time.time() - t0, 1)}
            log.info(f"OK   {name}: {info}")
        except Exception as e:
            report[name] = {"ok": False, "error": repr(e)[:400], "seconds": round(time.time() - t0, 1)}
            log.error(f"FAIL {name}: {e}\n{traceback.format_exc()[-800:]}")
        return fn
    return deco


def main():
    from src.data import public

    @check("dataset:environmental_claims")
    def _():
        d = public.load_environmental_claims()
        return {k: [len(v), int(v.label.sum())] for k, v in d.items()}

    @check("dataset:climate_fever")
    def _():
        c, p = public.load_climate_fever()
        return {"claims": len(c), "pairs": len(p), "labels": c.claim_label.value_counts().to_dict()}

    @check("dataset:financial_phrasebank")
    def _():
        d = public.load_financial_phrasebank()
        return {"n": len(d), "labels": d.label.value_counts().to_dict()}

    from src.models.encoders import Embedder, TextClassifier, finbert_polarity, lm_features, lm_lexicon, vader_compound
    from src.models.nli import NLIScorer

    models = load_config("models")
    prem = ["The bank financed three new coal power plants in 2021."]
    hyp = ["The bank has stopped financing coal."]

    for key, name in models["nli"].items():
        @check(f"model:nli:{key}")
        def _(name=name):
            s = NLIScorer(name, batch_size=2)
            p = s.score(prem, hyp)
            s.unload()
            return {"ent_neu_con": [round(x, 3) for x in p[0]]}

    for key, name in models["embed"].items():
        @check(f"model:embed:{key}")
        def _(name=name):
            e = Embedder(name).encode(prem + hyp)
            return {"dim": int(e.shape[1]), "cos": float(e[0] @ e[1])}

    for grp in ("sentiment", "esg", "claims"):
        for key, name in models[grp].items():
            @check(f"model:{grp}:{key}")
            def _(name=name):
                c = TextClassifier(name)
                p = c.predict_proba(prem + hyp)
                return {"labels": c.labels, "row0": [round(x, 3) for x in p.iloc[0].tolist()]}

    @check("lexicon:vader")
    def _():
        return {"compound": vader_compound(hyp).tolist()}

    @check("lexicon:loughran_mcdonald")
    def _():
        lex = lm_lexicon()
        return {"source": list(lex["_source"]), "n_neg": len(lex["negative"]), "n_pos": len(lex["positive"]),
                "feat": lm_features(["Losses and litigation increased despite strong gains"]).round(3).iloc[0].to_dict()}

    # ---------------------------------------------------------------- web sources
    @check("web:gdelt_doc_api")
    def _():
        r = http_get("https://api.gdeltproject.org/api/v2/doc/doc",
                     {"query": '"Deutsche Bank" sustainability', "mode": "artlist", "format": "json",
                      "maxrecords": 10, "startdatetime": "20180101000000", "enddatetime": "20181231000000"})
        import json
        n = len(json.loads(r["text"]).get("articles", [])) if r["status"] == 200 and r["text"].strip().startswith("{") else None
        return {"status": r["status"], "n_articles": n, "head": (r["text"] or "")[:120]}

    @check("web:google_news_rss")
    def _():
        import feedparser
        r = http_get("https://news.google.com/rss/search",
                     {"q": '"Deutsche Bank" sustainability after:2018-01-01 before:2018-12-31', "hl": "en-US", "gl": "US",
                      "ceid": "US:en"})
        f = feedparser.parse(r["text"] or "")
        return {"status": r["status"], "n_items": len(f.entries),
                "first": [(e.get("title", "")[:80], e.get("published", "")) for e in f.entries[:2]]}

    @check("web:wayback_cdx")
    def _():
        r = http_get("https://web.archive.org/cdx/search/cdx",
                     {"url": "dws.com/en-us/our-company/sustainability", "output": "json", "limit": "3",
                      "from": "2019", "to": "2020"})
        return {"status": r["status"], "head": (r["text"] or "")[:200]}

    @check("web:wikipedia_api")
    def _():
        r = http_get("https://en.wikipedia.org/w/api.php",
                     {"action": "query", "prop": "revisions", "titles": "DWS Group", "rvlimit": 2, "format": "json"})
        return {"status": r["status"], "head": (r["text"] or "")[:150]}

    @check("web:sec_press_release")
    def _():
        r = http_get("https://www.sec.gov/newsroom/press-releases/2023-194",
                     headers={"User-Agent": "academic research esg-audit (anonymous review) research@example.org"})
        return {"status": r["status"], "len": len(r["text"] or "")}

    @check("web:asic_media_release")
    def _():
        r = http_get("https://asic.gov.au/newsroom/media-releases/", check_robots=True)
        return {"status": r["status"], "len": len(r["text"] or "")}

    @check("web:crossref")
    def _():
        r = http_get("https://api.crossref.org/works/10.2307/1884513")
        return {"status": r["status"], "len": len(r["text"] or "")}

    @check("web:arxiv_export_api")
    def _():
        r = http_get("http://export.arxiv.org/api/query", {"id_list": "1908.10063"})
        return {"status": r["status"], "len": len(r["text"] or "")}

    @check("web:datacite_api (arXiv DOIs)")
    def _():
        r = http_get("https://api.datacite.org/dois/10.48550/arxiv.1908.10063")
        return {"status": r["status"], "len": len(r["text"] or "")}

    @check("web:wikipedia_article_html")
    def _():
        r = http_get("https://en.wikipedia.org/wiki/DWS_Group")
        return {"status": r["status"], "len": len(r["text"] or "")}

    @check("web:openalex")
    def _():
        r = http_get("https://api.openalex.org/works/doi:10.2307/1884513")
        return {"status": r["status"], "len": len(r["text"] or "")}

    write_json({"run_at": now_iso(), "checks": report}, RESULTS / "smoke.json")
    ok = sum(v["ok"] for v in report.values())
    log.info(f"smoke: {ok}/{len(report)} checks passed")


if __name__ == "__main__":
    main()
