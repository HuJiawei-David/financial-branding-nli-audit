# Data, model and source licences

Revisions (commit hashes) of every dataset and model are recorded in `results/models_meta.json` and
`data/raw/datasets/provenance.json` (with SHA-256 checksums of the downloaded files).

## Labelled datasets (Part A)

| Dataset | Use | Licence (as stated on the source) | Redistribution in this repository |
|---|---|---|---|
| `climatebert/environmental_claims` (Stammbach et al.) | A1 claim detection; train/validation/test | CC BY-NC-SA 4.0 | Not redistributed; downloaded by `make` |
| Climate-FEVER (`tdiggelm/climate_fever`, Diggelmann et al.) | A2 claim–evidence verification | Hub card: "unknown"; the original release is distributed for research use | Not redistributed; downloaded by `make` |
| Financial PhraseBank (`takala/financial_phrasebank`, Malo et al.) | A3 sanity check (Tier 2) | CC BY-NC-SA 3.0 | Not redistributed |
| Loughran–McDonald Master Dictionary 1993–2025 (SRAF, Notre Dame) | Lexicon baseline | Free for academic research; commercial use requires a licence from the authors | Not redistributed; fetched from the SRAF link |
| VADER lexicon (`vaderSentiment`) | Lexicon baseline | MIT | Installed as a package |

## Models (run locally, no API)

| Model | Licence |
|---|---|
| MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli | MIT |
| MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli | MIT |
| cross-encoder/nli-deberta-v3-xsmall | Apache-2.0 |
| facebook/bart-large-mnli | MIT |
| BAAI/bge-small-en-v1.5 | MIT |
| sentence-transformers/all-MiniLM-L6-v2 | Apache-2.0 |
| ProsusAI/finbert | CC BY-NC-SA 4.0 |
| yiyanghkust/finbert-tone, yiyanghkust/finbert-esg | No licence stated on the model card (used for research only) |
| climatebert/environmental-claims | Apache-2.0 |
| lytang/MiniCheck-RoBERTa-Large (post hoc baseline) | MIT |
| Qwen/Qwen2.5-0.5B-Instruct (post hoc baseline) | Apache-2.0 |

Where a model's main revision has only PyTorch `.bin` weights, Transformers loads the hub's safetensors conversion (`refs/pr/N`); both hashes are recorded in `results/models_meta.json` (`revision`, `weights_revision`). The fine-tuned DeBERTa baseline is trained locally from the MIT-licensed checkpoint and is not redistributed.

## Part B sources (public; only titles, short excerpts ≤ 300 characters, URLs and dates are stored)

| Source | Access | Terms / notes |
|---|---|---|
| Regulator documents (US SEC via Wayback copies, ASIC, UK ASA, Reclame Code Commissie) | Fetched pages; verbatim quotes ≤ 25 words | Public government / self-regulatory publications |
| Dated press reports used only to date the earliest public report | Fetched pages | Only URL, headline and date stored |
| Institutions' own web pages | Internet Archive Wayback Machine (CDX API + `id_` captures), ≤ 13 requests/min | Owned content of the institutions; sentences stored for claim extraction |
| GDELT DOC 2.0 API | No key; robots-permitted | GDELT data are open for research use with attribution; titles/URLs/dates only |
| Wikipedia article revisions | Wayback captures; revision timestamps from api.wikimedia.org | CC BY-SA 4.0 (excerpts ≤ 300 characters with revision link) |
| NGO pages (BankTrack, Reclaim Finance, InfluenceMap/FinanceMap, ShareAction, Market Forces) | Wayback captures | Excerpts ≤ 300 characters with archived URL |
| Not used: Google News RSS, Wikipedia `/w/api.php`, arXiv export API, Wikidata SPARQL | — | Disallowed by robots.txt (DECISIONS D5–D6, D13) |

The raw HTTP cache (`data/raw/http/`, which contains full fetched pages) is excluded from the repository by
`.gitignore` and must not be redistributed; the processed files keep only the excerpts listed above.
