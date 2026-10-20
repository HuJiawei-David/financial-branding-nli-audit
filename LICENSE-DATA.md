# Data licence note

The MIT licence in `LICENSE` covers the **code** only (`src/`, `tests/`, `configs/`, `Makefile`, `paper/templates/`).

**Our own derived data** — result tables and JSON files in `results/`, the frozen A2 split (`data/processed/a2_split.json`,
claim identifiers only), the entity panel and timeline, scores, figures and the generated manuscript files — are
released under the Creative Commons Attribution 4.0 International licence (CC BY 4.0).

**Third-party excerpts** included in this release remain under their owners' terms and are included only as short
quotations (at most 300 characters each, with source URL and date or archive timestamp) for research verification:

| Files | Content | Terms |
|---|---|---|
| `data/processed/ngo_wiki/*.parquet`, `data/processed/partb_evidence_retained.parquet`, `results/partb_leakage_removed.csv`, `results/partb_claims.parquet` (`top_con_evidence`) | Sentences from Wikipedia article revisions (archived URL and revision date) | CC BY-SA 4.0 (Wikipedia contributors); attribution via the linked revision |
| same files | Sentences from NGO profile pages (BankTrack, InfluenceMap/FinanceMap), with archived URL | Copyright of the respective organisations; short quotations |
| `data/processed/evidence/*.parquet` | News headlines, URLs and dates returned by the GDELT DOC 2.0 API | GDELT terms (open for research with attribution) |
| `results/partb_claims.parquet` (`claim`), `results/evidence_cards.json` | Sentences from the institutions' own web pages, cut to 300 characters, with the Wayback capture URL and timestamp | Copyright of the respective institutions; short quotations |
| `data/processed/enforcement_verified.json`, `data/processed/event_table.csv`, `results/enforcement_cases.csv` | Quotations of at most 25 words from regulator documents, with URLs | Public regulator / self-regulatory publications |

**Not redistributed** (re-downloaded by the code; see README): the labelled datasets (environmental_claims,
CC BY-NC-SA 4.0; Climate-FEVER), the Loughran–McDonald Master Dictionary, model checkpoints, full web pages and the
full text of owned pages. Source-by-source details: `DATA_LICENSES.md`.

Mentioning an institution in these data is not an allegation of wrongdoing: the scores measure detected textual
contradiction, not conduct.
