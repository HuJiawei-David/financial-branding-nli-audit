"""Build paper/title_page.docx from inputs/Title Page.docx, keeping everything unchanged except:
(1) the title as required by the supervisor (the original title, with standardised capitalisation); (2) the data-and-code availability statement (repository URL and
licences; the old Kaggle link is removed); and adding (3) CRediT contribution placeholders flagged for the authors and (4) a copy of the
generative-AI declaration. The original paragraphs (authors, affiliations, other statements) are not edited."""
from __future__ import annotations

import copy
import re

from docx import Document
from docx.enum.text import WD_COLOR_INDEX

from src.utils import ROOT

PAPER = ROOT / "paper"
REPO_URL = "https://github.com/HuJiawei-David/financial-branding-nli-audit"


def set_text_keep_first_run(p, text):
    runs = p.runs
    if not runs:
        p.add_run(text)
        return
    runs[0].text = text
    for r in runs[1:]:
        r._element.getparent().remove(r._element)


def insert_paragraph_after(par, text="", style=None, bold_prefix=None, highlight=False):
    new_p = copy.deepcopy(par._p)
    for r in list(new_p):
        if r.tag.endswith("}r") or r.tag.endswith("}hyperlink"):
            new_p.remove(r)
    par._p.addnext(new_p)
    from docx.text.paragraph import Paragraph

    np_ = Paragraph(new_p, par._parent)
    if style:
        np_.style = style
    if bold_prefix:
        b = np_.add_run(bold_prefix)
        b.bold = True
    run = np_.add_run(text)
    if highlight:
        run.font.highlight_color = WD_COLOR_INDEX.YELLOW
    return np_


def main():
    if not (ROOT / "inputs" / "Title Page.docx").exists():
        print("inputs/Title Page.docx not available (not part of the public release); title page not built")
        return
    title = (PAPER / "build" / "title.txt").read_text().strip()
    ai_decl = (PAPER / "build" / "ai_declaration.txt").read_text().strip()
    d = Document(ROOT / "inputs" / "Title Page.docx")
    set_text_keep_first_run(d.paragraphs[0], title)
    avail = [p for p in d.paragraphs if p.text.startswith("Availability of data and code")][0]
    for el in list(avail._p):  # clear runs AND hyperlinks (the old Kaggle link is a hyperlink element)
        if not el.tag.endswith("}pPr"):
            avail._p.remove(el)
    b = avail.add_run("Availability of data and code: ")
    b.bold = True
    avail.add_run(
        "All code, configuration files, collection logs, derived data (claim and evidence excerpts of at most 300 "
        "characters with source links and dates, regulator-case records, claim- and institution-level scores) and the "
        "scripts that generate every number, table and figure of the article are available at "
        f"{REPO_URL} (private during review; to be made public upon acceptance). Public datasets are used under their licences (environmental claims: CC BY-NC-SA 4.0; Climate-FEVER: research "
        "use; Loughran–McDonald dictionary: academic use); third-party news text, Wikipedia text (CC BY-SA 4.0) and NGO "
        "pages are not redistributed beyond short excerpts with links. Models are open checkpoints (MIT, Apache-2.0 or "
        "CC BY-NC-SA 4.0 licences, listed in the repository).")
    last = [p for p in d.paragraphs if p.text.startswith("ACKNOWLEDGMENT")][0]
    p1 = insert_paragraph_after(last, "", bold_prefix="CRediT authorship contribution statement: ")
    r = p1.add_run("[TO BE COMPLETED BY THE AUTHORS — assign CRediT roles (Conceptualization; Data curation; Formal "
                   "analysis; Funding acquisition; Investigation; Methodology; Project administration; Resources; "
                   "Software; Supervision; Validation; Visualization; Writing – original draft; Writing – review & "
                   "editing) to each author.]")
    r.font.highlight_color = WD_COLOR_INDEX.YELLOW
    p2 = insert_paragraph_after(p1, "", bold_prefix="Declaration of generative AI and AI-assisted technologies in the writing process: ")
    p2.add_run(ai_decl)
    r = p2.add_run(" [AUTHORS: review and confirm this statement and the extent of human oversight before submission.]")
    r.font.highlight_color = WD_COLOR_INDEX.YELLOW
    # drop hyperlink relationships no longer referenced by the text (e.g. the removed Kaggle link)
    used = set(re.findall(r'r:id="(rId\d+)"', d.part._element.xml))
    for rid, rel in list(d.part.rels.items()):
        if rel.reltype.endswith("/hyperlink") and rid not in used:
            del d.part.rels[rid]
    d.save(PAPER / "title_page.docx")


if __name__ == "__main__":
    main()
