"""Render the manuscript and companion documents from Jinja2 templates and results/results.json.

Every number in the manuscript is produced by a filter (`f`, `pct`, `ci`, `n`, `p`) that formats a value taken
from results.json and records the formatted string in paper/build/number_registry.json; `src/verify_paper.py`
checks that every number in the generated text comes from that registry. Citations use cite()/citet() over the
API-verified references in results/references.json; self-citations are anonymised in the manuscript.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import jinja2

from src.utils import FIGS, RESULTS, ROOT, read_json, write_json

PAPER = ROOT / "paper"
TPL = PAPER / "templates"
BUILD = PAPER / "build"
BUILD.mkdir(parents=True, exist_ok=True)


def aggregate_results() -> dict:
    R = {}
    for name in ("a1", "a2", "a2_extra", "a2_more_baselines", "partb_extra", "a3", "design", "models_meta", "evidence_cards", "partb", "partb_timing", "smoke", "cost", "exploratory", "event_study", "finetune",
                 "continuous"):
        v = read_json(RESULTS / f"{name}.json")
        if v is not None:
            R[name] = v
    R["references"] = read_json(RESULTS / "references.json", {})
    import yaml
    meta = yaml.safe_load(open(TPL / "meta.yaml"))
    R["title"], R["ai_declaration"] = meta["title"], meta["ai_declaration"]
    (BUILD / "title.txt").write_text(meta["title"])
    (BUILD / "ai_declaration.txt").write_text(meta["ai_declaration"])
    write_json(R, RESULTS / "results.json")
    return R


def _case(n):
    return n.title() if n.isupper() and len(n) > 3 else n


class Registry:
    def __init__(self):
        self.values: list[str] = []

    def add(self, s: str) -> str:
        self.values.append(s)
        return s


def make_env(R: dict, reg: Registry, anonymise: bool = True):
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(TPL)), undefined=jinja2.StrictUndefined,
                             keep_trailing_newline=True)

    def f(x, d=3):
        if x is None:
            raise ValueError("missing value")
        return reg.add(f"{float(x):.{d}f}")

    def n(x):
        return reg.add(f"{int(round(float(x))):,}")

    def pct(x, d=1):
        return reg.add(f"{100 * float(x):.{d}f}") + "%"

    def ci(pair, d=3):
        return "[" + reg.add(f"{float(pair[0]):.{d}f}") + ", " + reg.add(f"{float(pair[1]):.{d}f}") + "]"

    def p(x):
        x = float(x)
        if x < 0.001:
            return "< " + reg.add("0.001")
        return "= " + reg.add(f"{x:.3f}")

    def pv(x):
        x = float(x)
        return "< " + reg.add("0.001") if x < 0.001 else reg.add(f"{x:.3f}")

    def txt(x):
        """Quoted text from result files (evidence excerpts): register every number it contains."""
        x = str(x).replace("|", "/")
        for num in re.findall(r"\d[\d,]*(?:\.\d+)?", x):
            reg.add(num)
        return x

    def mparams(x):
        return reg.add(f"{float(x) / 1e6:.0f}") + "M"

    def pm(pair, d=3):
        return reg.add(f"{float(pair[0]):.{d}f}") + " ± " + reg.add(f"{float(pair[1]):.{d}f}")

    refs = R["references"]
    cited: list[str] = []
    self_keys = [k for k, v in refs.items() if v.get("self_citation")]

    def label(k):
        if k not in refs:
            raise KeyError(f"unverified reference {k}")
        if k not in cited:
            cited.append(k)
        v = refs[k]
        if anonymise and v.get("self_citation"):
            letter = "abcdefgh"[self_keys.index(k)] if len(self_keys) > 1 else ""
            return "Anonymized", f"2025{letter}"
        na = v["n_authors"]
        a = v["first_author"] if na == 1 else (f"{v['first_author']} & {_case(v['meta']['authors'][1]['family'])}" if na == 2
                                              else f"{v['first_author']} et al.")
        return a, str(v["year"]) + v.get("year_suffix", "")

    def cite(*keys):
        return "(" + "; ".join(f"{a}, {y}" for a, y in (label(k) for k in keys)) + ")"

    def citet(k):
        a, y = label(k)
        return f"{a} ({y})"

    def bibliography():
        out = []
        for k in cited:
            v = refs[k]
            if anonymise and v.get("self_citation"):
                a, y = label(k)
                out.append((a + y, f"{a} ({y}). Details omitted for anonymised review."))
            else:
                out.append((v["apa"], v["apa"]))
        out += [(x["sort"], x["text"]) for x in R.get("institutional_refs", [])]
        text = "\n\n".join(t for _, t in sorted(out, key=lambda z: z[0].lower()))
        for num in re.findall(r"\d[\d,]*(?:\.\d+)?", text):  # metadata from Crossref/DataCite/OpenAlex
            reg.add(num)
        return text

    env.filters.update({"f": f, "n": n, "pct": pct, "ci": ci, "p": p, "pm": pm, "pv": pv, "mparams": mparams, "txt": txt})
    env.globals.update({"R": R, "cite": cite, "citet": citet, "bibliography": bibliography, "fig": lambda name: str(FIGS / name),
                        "reg": reg.add})
    return env, cited


REGULATOR_NAMES = {"US SEC": "U.S. Securities and Exchange Commission", "AU ASIC": "Australian Securities and Investments Commission",
                   "UK ASA": "Advertising Standards Authority", "NL Reclame Code Commissie": "Stichting Reclame Code"}


def institutional_refs() -> tuple[list[dict], dict]:
    """Regulator documents (fetched and verified in src/data/enforcement.py) as reference-list entries, with
    APA-style author-year labels (a/b suffixes for the same authority and year) used to cite them in Table 4."""
    import html as _html

    from src.utils import http_get
    cases = read_json(ROOT / "data" / "processed" / "enforcement_verified.json", [])
    titles_path = ROOT / "data" / "processed" / "regulator_doc_titles.json"
    titles = read_json(titles_path, {}) or {}
    entries = []
    for c in cases:
        if not c.get("verified"):
            continue
        d = [x for x in c["docs"] if x["status"] == 200][-1]  # the latest regulator document of the case
        if d["url"] in titles:  # titles extracted earlier (kept so that the manuscript builds offline)
            title = titles[d["url"]]
        else:
            page = http_get(d["url"])["text"] or ""
            m = re.search(r"<title>(.*?)</title>", page, re.S | re.I)
            title = _html.unescape(re.sub(r"\s+", " ", m.group(1)).strip()) if m else f"Enforcement document concerning {c['entity']}"
            title = re.sub(r"\s*[|–-]\s*(ASIC|ASA|SEC\.gov|Stichting Reclame Code|Reclame Code).*$", "", title).strip()
            title = re.sub(r"^(SEC\.gov|ASIC|ASA)\s*[|–-]\s*", "", title).strip()
            if "reclamecode.nl" in d["url"]:
                dm = re.search(r"Dossienr\.\s*([0-9/]+)", re.sub(r"<[^>]+>", " ", page))
                title = f"Uitspraak, dossier {dm.group(1)}" if dm else title
            if "asa.org.uk/rulings" in d["url"]:
                title = f"Ruling on {title}"
            titles[d["url"]] = title
        author = REGULATOR_NAMES.get(c["regulator"], c["regulator"])
        prev = [e for e in entries if e["url"] == d["url"]]
        if prev:  # one regulator document can verify two cases (e.g. ASIC 25-266MR)
            prev[0]["also"] = prev[0].get("also", []) + [c["id"]]
            continue
        entries.append({"key": c["id"], "author": author, "year": c["final_order_date"][:4], "title": title, "url": d["url"]})
    write_json(titles, titles_path)
    from collections import defaultdict
    groups = defaultdict(list)
    for e in entries:
        groups[(e["author"], e["year"])].append(e)
    for g in groups.values():
        g.sort(key=lambda e: e["title"].lower())
        for i, e in enumerate(g):
            e["suffix"] = "abcdefghijklmnop"[i] if len(g) > 1 else ""
    out, labels = [], {}
    for e in entries:
        y = e["year"] + e["suffix"]
        out.append({"key": e["key"], "sort": f"{e['author']} {y}", "text": f"{e['author']}. ({y}). *{e['title']}*. {e['url']}"})
        for k in [e["key"]] + e.get("also", []):
            labels[k] = f"{e['author']}, {y}"
    return out, labels


def render(template: str, out_md: Path, R: dict, anonymise=True) -> tuple[str, list[str], list[str]]:
    reg = Registry()
    env, cited = make_env(R, reg, anonymise)
    text = env.get_template(template).render()
    out_md.write_text(text)
    return text, reg.values, cited


def to_docx(md: Path, docx: Path, reference_doc: Path | None = None):
    import pypandoc

    args = ["--resource-path", str(ROOT), "--number-sections" if False else "--standalone"]
    if reference_doc and reference_doc.exists():
        args += ["--reference-doc", str(reference_doc)]
    filters = []
    try:
        import shutil
        if shutil.which("pandoc-crossref"):
            filters.append("pandoc-crossref")
    except Exception:
        pass
    pypandoc.convert_file(str(md), "docx", outputfile=str(docx), extra_args=args, filters=filters)
    style_tables(docx)


def style_tables(docx_path: Path):
    """Horizontal rules only (top, header, bottom), 9-pt table text; ESWA asks for no vertical rules or shading."""
    from docx import Document
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt

    d = Document(str(docx_path))
    for t in d.tables:
        tblPr = t._tbl.tblPr
        for old in tblPr.findall(qn("w:tblBorders")):
            tblPr.remove(old)
        b = OxmlElement("w:tblBorders")
        for edge, val in (("top", "single"), ("bottom", "single"), ("left", "nil"), ("right", "nil"),
                          ("insideH", "nil"), ("insideV", "nil")):
            e = OxmlElement(f"w:{edge}")
            e.set(qn("w:val"), val)
            e.set(qn("w:sz"), "6")
            e.set(qn("w:color"), "000000")
            b.append(e)
        tblPr.append(b)
        if t.rows:
            for cell in t.rows[0].cells:
                tcPr = cell._tc.get_or_add_tcPr()
                tb = OxmlElement("w:tcBorders")
                bot = OxmlElement("w:bottom")
                bot.set(qn("w:val"), "single"); bot.set(qn("w:sz"), "4"); bot.set(qn("w:color"), "000000")
                tb.append(bot)
                tcPr.append(tb)
        for row in t.rows:
            for cell in row.cells:
                for par in cell.paragraphs:
                    par.paragraph_format.line_spacing = 1.0
                    for run in par.runs:
                        run.font.size = Pt(9)
    if "manuscript" in docx_path.name:  # line numbers for review (ESWA convention)
        for sec in d.sections:
            ln = OxmlElement("w:lnNumType")
            ln.set(qn("w:countBy"), "1")
            ln.set(qn("w:restart"), "continuous")
            sec._sectPr.append(ln)
    d.save(str(docx_path))


def main():
    R = aggregate_results()
    R["institutional_refs"], R["case_cites"] = institutional_refs()
    built = {}
    for tpl, stem in (("manuscript.md.j2", "manuscript_anonymized"),):
        if not (TPL / tpl).exists():
            continue
        text, numbers, cited = render(tpl, PAPER / f"{stem}.md", R)
        write_json({"numbers": numbers, "cited": cited}, BUILD / f"{stem}_registry.json")
        to_docx(PAPER / f"{stem}.md", PAPER / f"{stem}.docx", PAPER / "templates" / "reference.docx")
        built[stem] = {"words": len(re.findall(r"\b\w+\b", text)), "numbers": len(numbers), "references": len(cited)}
    for tpl, stem in (("highlights.md.j2", "highlights"), ("glossary.md.j2", "glossary"),
                      ("cover_letter.md.j2", "cover_letter")):
        if (TPL / tpl).exists():
            text, numbers, _ = render(tpl, PAPER / f"{stem}.md", R)
            write_json({"numbers": numbers}, BUILD / f"{stem}_registry.json")
            to_docx(PAPER / f"{stem}.md", PAPER / f"{stem}.docx", PAPER / "templates" / "reference.docx")
    write_json(built, BUILD / "build_summary.json")
    print(json.dumps(built, indent=1))


if __name__ == "__main__":
    main()
