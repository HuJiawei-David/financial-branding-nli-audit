"""PDF rendering without LibreOffice/LaTeX: pandoc Markdown -> standalone HTML (MathML, embedded figures, print CSS)
-> headless Chrome print-to-PDF with a temporary profile. Page images for inspection are rendered with PyMuPDF."""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from src.utils import ROOT

PAPER = ROOT / "paper"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
CSS = """
@page { size: A4; margin: 22mm 20mm 22mm 20mm; @bottom-center { content: counter(page); } }
body { font-family: 'Times New Roman', Times, serif; font-size: 10.5pt; line-height: 1.45; color: #000; max-width: none; }
h1.title { font-size: 15pt; text-align: center; margin-bottom: 14pt; }
h2 { font-size: 12.5pt; margin-top: 16pt; break-after: avoid; } h3 { font-size: 11pt; margin-top: 12pt; break-after: avoid; }
table { border-collapse: collapse; font-size: 8.3pt; margin: 6pt 0 10pt 0; width: 100%; page-break-inside: auto; }
thead tr { border-top: 1px solid #000; border-bottom: 0.6px solid #000; } tbody tr:last-child { border-bottom: 1px solid #000; }
th, td { padding: 2pt 4pt; vertical-align: top; text-align: left; }
figure { margin: 8pt 0; text-align: center; page-break-inside: avoid; } img { max-width: 100%; }
figcaption { font-size: 9pt; text-align: left; } math { font-size: 105%; }
p { text-align: justify; margin: 0 0 5pt 0; }
p:has(+ table) { break-after: avoid; page-break-after: avoid; }  /* keep table captions with their table */
thead { display: table-header-group; } tr { break-inside: avoid; }
"""


def md_to_pdf(stem: str) -> Path:
    import pypandoc

    md = PAPER / f"{stem}.md"
    css = PAPER / "build" / "print.css"
    css.write_text(CSS)
    html = PAPER / "build" / f"{stem}.html"
    pypandoc.convert_file(str(md), "html5", outputfile=str(html),
                          extra_args=["--standalone", "--mathml", "--embed-resources", f"--css={css}",
                                      "--resource-path", str(ROOT), "--metadata", f"pagetitle={stem}"])
    out = PAPER / "pdf"
    out.mkdir(exist_ok=True)
    pdf = out / f"{stem}.pdf"
    with tempfile.TemporaryDirectory() as prof:
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
                        f"--user-data-dir={prof}", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", html.as_uri()],
                       check=True, capture_output=True, timeout=300)
    return pdf


def render_pages(pdf: Path, dpi: int = 70) -> int:
    import pymupdf

    outdir = PAPER / "build" / "pages"
    outdir.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(str(pdf))
    for i, p in enumerate(doc):
        p.get_pixmap(dpi=dpi).save(str(outdir / f"{pdf.stem}_p{i + 1:02d}.png"))
    return doc.page_count


def main():
    for stem in ("manuscript_anonymized", "highlights", "glossary", "cover_letter"):
        if not (PAPER / f"{stem}.md").exists():
            continue
        pdf = md_to_pdf(stem)
        print(stem, render_pages(pdf) if stem == "manuscript_anonymized" else pdf.name)


if __name__ == "__main__":
    main()
