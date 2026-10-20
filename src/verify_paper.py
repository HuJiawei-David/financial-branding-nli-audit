"""`make verify`: fail if the generated manuscript has unresolved placeholders, numbers not produced from
results.json, stale content (re-rendering from results.json differs), missing figures, or violates ESWA limits."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from src.build_paper import BUILD, PAPER, aggregate_results, institutional_refs, render
from src.utils import ROOT

ALLOWED_INT = set(range(0, 13))  # small structural integers (section/table/figure/equation numbers, k, months)
YEAR = re.compile(r"^(19[4-9]\d|20[0-3]\d)$")


def numbers_in(text: str) -> list[str]:
    t = re.sub(r"(?m)^#+ .*$", " ", text)                       # headings (section numbers)
    t = re.sub(r"\b(Sections?|Tables?|Fig\.|Figs\.|Figures?|Eq\.|Appendix|RQ)\s*[A-Z]?\.?\d+(\.\d+)*[a-z]?(\s*(and|–|-|,)\s*\d+(\.\d+)*)*", " ", t)
    t = re.sub(r"95% CI|95% bootstrap|95% confidence", " ", t)  # conventional confidence level
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", t)            # image paths
    t = re.sub(r"https?://\S+", " ", t)                          # URLs / DOIs
    t = re.sub(r"\$[^$]+\$", " ", t)                             # inline math (symbols, constants of the definition)
    t = re.sub(r"\$\$.*?\$\$", " ", t, flags=re.S)
    t = re.sub(r"\b(?:10\.\d{4,9}/\S+)", " ", t)
    t = re.sub(r"\b[A-Za-z]+[-_][A-Za-z0-9]*\d[A-Za-z0-9\-_.]*", " ", t)  # model names like DeBERTa-v3-base, bge-small-en-v1.5
    t = re.sub(r"\b\d{2}-\d{3}MR\b", " ", t)
    return re.findall(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?=[MkK%]?(?![\w]))", t)


def check(stem: str, R: dict) -> list[str]:
    errs = []
    md = PAPER / f"{stem}.md"
    text = md.read_text()
    if "{{" in text or "{%" in text or "}}" in text:
        errs.append(f"{stem}: unresolved template placeholder")
    reg = json.load(open(BUILD / f"{stem}_registry.json"))
    allowed = set(reg["numbers"])
    allowed |= {s.replace(",", "") for s in allowed}
    for num in numbers_in(text):
        raw = num.rstrip(".,")
        plain = raw.replace(",", "")
        if raw in allowed or plain in allowed or "-" + raw in allowed or "−" + raw in allowed or YEAR.match(plain):
            continue
        if "." not in plain and plain.isdigit() and int(plain) in ALLOWED_INT:
            continue
        errs.append(f"{stem}: number '{raw}' not produced from results.json")
    # stale check: re-render and compare
    text2, _, _ = render(f"{'manuscript' if stem == 'manuscript_anonymized' else stem}.md.j2", BUILD / f"{stem}.rerender.md", R)
    if text2 != text:
        errs.append(f"{stem}: generated file differs from a fresh render of results.json (stale)")
    for img in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text):
        if not (ROOT / img).exists() and not Path(img).exists():
            errs.append(f"{stem}: missing figure {img}")
    return errs


def main():
    R = aggregate_results()
    R["institutional_refs"], R["case_cites"] = institutional_refs()
    errs = []
    for stem in ("manuscript_anonymized", "highlights", "glossary", "cover_letter"):
        if (PAPER / f"{stem}.md").exists():
            errs += check(stem, R)
    ms = (PAPER / "manuscript_anonymized.md").read_text() if (PAPER / "manuscript_anonymized.md").exists() else ""
    if ms:
        m = re.search(r"\*\*Abstract\*\*[:.]?\s*(.+?)\n\s*\n\*\*Keywords", ms, re.S)
        if not m:
            errs.append("abstract block not found")
        elif len(m.group(1).split()) > 250:
            errs.append(f"abstract has {len(m.group(1).split())} words (> 250)")
        kw = re.search(r"\*\*Keywords\*\*[:.]?\s*(.+)", ms)
        if kw and len([k for k in re.split(r"[;,]", kw.group(1)) if k.strip()]) > 6:
            errs.append("more than 6 keywords")
        if "we propose" not in ms.lower():
            errs.append("abstract/introduction lacks an explicit 'we propose' sentence")
        for rq in ("RQ1", "RQ2", "RQ3", "RQ4"):
            if rq not in ms:
                errs.append(f"{rq} missing")
        if "Declaration of generative AI and AI-assisted technologies in the writing process" not in ms:
            errs.append("AI declaration section missing")
        if re.search(r"preregister|pre-register", ms, re.I):
            errs.append("manuscript must not call the study preregistered")
        for forbidden in ("Hu Jiawei", "Gupta", "Sayal", "Alsekait", "kaggle.com", "jiawei"):
            if forbidden.lower() in ms.lower():
                errs.append(f"anonymity: '{forbidden}' found in manuscript")
    hl = PAPER / "highlights.md"
    if hl.exists():
        bullets = [l.strip()[2:].strip() for l in hl.read_text().splitlines() if l.strip().startswith(("- ", "* "))]
        if not 3 <= len(bullets) <= 5:
            errs.append(f"highlights: {len(bullets)} bullets (need 3-5)")
        for b in bullets:
            if len(b) > 85:
                errs.append(f"highlight > 85 chars ({len(b)}): {b}")
    if errs:
        print("VERIFY FAILED:\n  " + "\n  ".join(errs))
        sys.exit(1)
    print("VERIFY OK")


if __name__ == "__main__":
    main()
