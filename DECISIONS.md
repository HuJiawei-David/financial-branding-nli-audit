# DECISIONS (engineering and data-source decisions, with reasons)

D2. **Pilot notebook.** The authors' earlier pilot notebook was used only to reproduce the previous metric definitions (ΔT-v1, the zero-shot trust index); it is not part of this release.

D3. **Machine.** Apple M1, 8 GB RAM, MPS available. Models are limited to ≤ ~435M parameters and run one at a time with explicit unloading; all inference outputs are cached in `data/processed/*_cache`.

D4. **ESWA Guide for Authors.** The live ScienceDirect/Elsevier pages return HTTP 403 (Cloudflare) to curl and to the in-app browser. The latest Wayback copy (2024-02-10) was used; see `paper/ESWA_REQUIREMENTS.md`. The Elsevier generative-AI page named in the brief now covers books; the journal policy page (updated June 2026) was used instead.

D5. **Google News RSS not used.** `news.google.com/robots.txt` disallows `/rss` (and everything except a few landing pages) for all user agents. The project rule (respect robots.txt) takes precedence over the brief's list of sources, so historical evidence and earliest-report searches use the **GDELT DOC 2.0 API** (no key, robots-permitted, coverage from 2017-01-01; titles, URLs, domains, dates only). Bing News RSS is robots-permitted but its terms restrict automated querying and it has no historical date filter, so it was not used.

D6. **Wikipedia revision history and arXiv export API not used.** `en.wikipedia.org/robots.txt` disallows `/w/` (which contains `api.php`) and `export.arxiv.org/robots.txt` disallows `/`. Wikipedia article pages (`/wiki/...`, permitted) are used only for institution size information. arXiv references are verified through DataCite (`api.datacite.org`, DOI prefix 10.48550) and OpenAlex instead of the arXiv API. Wikidata SPARQL (`/sparql` disallowed) is not used.

D7. **SEC documents via the Wayback Machine.** SEC.gov requires a declared contact e-mail in the User-Agent for automated access. To avoid sending the user's e-mail address to a third party (and to avoid inventing one), SEC press releases were retrieved from Wayback Machine copies of the sec.gov pages (archived URL and timestamp stored with each case).

D8. **Loughran–McDonald dictionary.** The 1993–2025 master dictionary CSV was downloaded from the Google Drive link published on the SRAF (Notre Dame) page; checksum in `data/raw/lexicons/SOURCES.txt`. pysentiment2 is only a fallback.

D9. **FinBERT-tone loading.** `yiyanghkust/finbert-tone` ships a config without `model_type` and only `vocab.txt`; it is loaded explicitly as `BertForSequenceClassification` with `BertTokenizerFast` (labels from its config: Neutral, Positive, Negative).

D10. **Positive cases.** 19 candidate cases were checked against regulator documents (SEC, ASIC, UK ASA, Dutch Reclame Code Commissie). 18 were verified (quote, date and amount found in the fetched regulator text); ASIC 26-212MR was excluded because its text contains no ESG/sustainability misstatement. For Fiducian the proceedings release (25-225MR) could not be retrieved; the case is verified through ASIC 25-266MR, which names the greenwashing proceeding. Vanguard Investments Australia has two matters (2022 infringement notices; 2023–2024 civil penalty proceeding); the entity's event date is the earliest.

D11. **Earliest public reports (event dates).** Determined from regulator documents and dated press reports found by web search and verified by fetching each page and matching its date (and headline) (`configs/event_dates.yaml`). Earlier press reports than the first regulator action were found for GSAM (Bloomberg Law, 10 Jun 2022, SEC probe), DWS (FXEmpire, 26 Aug 2021, US probes; a Wall Street Journal report of the allegations around 1 Aug 2021 is cited by secondary sources but could not be retrieved), WisdomTree (Bloomberg Law, 6 Aug 2024, Wells notice), ING (nieuws.nl, 23 Feb 2023, complaint filed) and Fiducian (ESG Post, 3 Oct 2025, proceedings). For the other 13 cases no earlier public report was found and e is the date of the first regulator document.

D12. **Wikipedia revision history** is obtained without the disallowed `/w/api.php`: the article capture in force at τ is fetched from the Wayback Machine, its revision id is read from the page, and the revision timestamp is confirmed via the Wikimedia Core REST API (`api.wikimedia.org`, robots-permitted).

D13. **Google News RSS** is implemented but disabled by default because news.google.com/robots.txt disallows `/rss`; it is used only if the environment variable `ALLOW_GNEWS_RSS=1` is set (a decision left to the authors). All results reported were produced without it unless stated otherwise in PROGRESS.md.

D14. **Internet Archive rate limits.** Running two Wayback crawlers at ~40 requests/min each caused the Internet Archive to refuse connections; the client now waits 4.5 s between Wayback requests and only one Wayback job runs at a time.

D15. **NGO sources.** Domain-wide Wayback index scans of NGO sites (ShareAction, Reclaim Finance, Market Forces) overloaded the CDX server (connection errors), so NGO evidence is limited to per-institution profile pages with stable URL patterns: BankTrack bank profiles (banks), InfluenceMap company/financial profiles (all) and FinanceMap profiles (asset managers, funds, trustees). The rule depends only on institution type, so a positive and its matched controls are searched identically.

D16. **PDF route.** The `soffice` command on this machine is a stale Homebrew wrapper (LibreOffice.app is not installed) and no LaTeX engine exists. PDFs are therefore rendered from the same Markdown via pandoc → standalone HTML (MathML equations, embedded figures, print CSS) → headless Google Chrome print-to-PDF with a temporary profile (`src/make_pdf.py`); no GUI dialogs are involved and the user's Chrome profile is untouched. The `.docx` files remain the submission files; page images rendered with PyMuPDF from the PDF were inspected for layout problems.

D17. **Self-citations.** Of the authors' earlier works in the old reference list, four were verified via Crossref; three that are genuinely related (AI in banking audit ×2, green-finance framework) are cited in §2 as "Anonymized (2025a–c)" with details withheld for review. The authors should decide whether to keep them.

D18. **Precision of model weights.** Under transformers 5 the DeBERTa-v3-base NLI checkpoint loads in its stored float16 precision. This is harmless for inference (all zero-shot NLI scores), but AdamW in float16 underflows its ε and produced NaN weights after the first step, so the first fine-tuning run (seed 0, 2026-10-20 03:50–04:18) returned NaN scores and no result. The fine-tuned baseline now loads float32 weights for training and asserts finite outputs; it was re-run from scratch for all five seeds. No other result is affected.

D19. **Title (authors' decision, 2026-10-20).** The authors kept the original title, "Sustainable and Ethical Financial Branding in the Age of AI: Using Data Intelligence to Shape Customer Perception", in all documents. The computational contribution remains explicit in the abstract ("We propose …") and introduction (RQ1–RQ4, contributions). Because the study neither measures nor shapes customer perception, §1 now states this scope explicitly; no other sentence claims a perception measurement (checked by search for perception/customer/consumer/trust/image wording).
