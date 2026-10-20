# Analysis plan (fixed and version-controlled before any test-set evaluation)

Status: written 2026-10-19, after the smoke test (which loads data and runs models on two toy sentences only) and **before** any model is evaluated on any test split, held-out split, or Part B entity outcome. Committed to git; the commit hash is recorded in `PROGRESS.md`. Any later change is logged in `DEVIATIONS.md` with its reason. This plan is not registered with an external registry; the paper will say "the analysis plan was fixed and version-controlled before any test-set evaluation".

## 1. Research questions and hypotheses

- **RQ1 (verification accuracy).** Does NLI-based claim–evidence scoring with relevance-aware aggregation and a calibration layer (ΔT-new) identify sustainability claims contradicted by their evidence better than sentiment-gap (ΔT-v1), lexicon, similarity, off-the-shelf zero-shot NLI and supervised baselines?
  - **H1 (primary, confirmatory).** On the Climate-FEVER held-out test claims, the claim-level ΔT-new score has a higher AUROC for the primary task (§2.2) than every baseline. Test: paired DeLong test against each baseline, Holm correction across baselines, α = 0.05. The "strongest baseline" is defined *before* the test evaluation as the baseline with the highest mean AUROC in repeated cross-validation on the development pool.
- **RQ2 (design components).** Which components of the scorer matter? Ablations in §2.4 (reported with CV mean ± SD and held-out test values; descriptive, no confirmatory claim).
- **RQ3 (external validity).** Does an entity-level ΔT computed from pre-cutoff owned sustainability claims and pre-cutoff third-party evidence rank financial institutions that later receive an ESG-misstatement enforcement action above matched institutions with no such case found?
  - **H3 (confirmatory, Part B).** Entity-level ΔT-new has AUROC > 0.5 (one-sided label-permutation test, 5,000 permutations, α = 0.05) for y = 1{verified ESG-misstatement enforcement within 36 months after τ}.
  - **H3b (secondary).** Entity-level ΔT-new has a higher AUROC than ΔT-v1 (paired DeLong, two-sided; reported with bootstrap CI of the difference).
- **RQ4 (measurement validity).** Did the previous design measure query vocabulary rather than institutions?
  - **H4 (confirmatory).** In a two-way decomposition of cell-level scores (entity × query topic), the share of variance explained by query topic is larger than the share explained by entity for the pilot's metric and for ΔT-v1; for ΔT-new, the entity share relative to the topic share is larger than for ΔT-v1 (reported with bootstrap CIs over entities).

## 2. Part A: public labelled data

### 2.1 A1 — claim detection (`climatebert/environmental_claims`)
- Official train / validation / test splits. All tuning (hyperparameters, thresholds) on validation only; the test split is evaluated once per method.
- Primary metric: F1 of the positive class on test. Secondary: AUROC, AUPRC, accuracy, macro-F1. 95% CIs by bootstrap over test sentences (2,000 resamples); paired comparisons with McNemar (thresholded predictions) and DeLong (scores), Holm-corrected.
- Methods: (a) Loughran–McDonald category proportions + VADER → logistic regression; (b) FinBERT-tone polarity (the scorer of ΔT-v1) → logistic regression; FinBERT-ESG (published ESG classifier, P(not "None")) as a zero-training score; (c) TF-IDF (1–2-grams) + logistic regression; (d) bge-small and MiniLM embeddings + logistic regression, and embedding cosine to the mean positive-class training embedding; (e) zero-shot NLI (BART-MNLI and DeBERTa-v3-base-mnli-fever-anli, hypothesis "This text makes a claim about environmental or climate performance."); (f) gradient boosting on bge-small embeddings; published ClimateBERT environmental-claims detector (`climatebert/environmental-claims`, trained on this dataset's train split by its authors). **Proposed detector (claim gate):** logistic regression on [bge-small embedding ⊕ zero-shot NLI entailment logit], C chosen on validation. Tier 2: fine-tuned small transformer.

### 2.2 A2 — claim–evidence verification (Climate-FEVER)
- Units: 1,535 claims, each with 5 evidence sentences (7,675 pairs). Claim labels: SUPPORTS, REFUTES, NOT_ENOUGH_INFO, DISPUTED.
- **Primary task (binary, claim level):** positive = claim is contradicted by at least part of its evidence = claim_label ∈ {REFUTES, DISPUTED}; negative = {SUPPORTS, NOT_ENOUGH_INFO}. Primary metric: **AUROC**. Secondary: AUPRC, F1 (positive class) at a threshold chosen on training folds, Brier score and ECE (15 equal-width bins).
- Sensitivity task: positive = REFUTES only (DISPUTED excluded).
- **Secondary task:** 3-class claim-level classification over {SUPPORTS, REFUTES, NOT_ENOUGH_INFO} (DISPUTED excluded), macro-F1; and 3-class evidence-level (pair-level) macro-F1.
- **Splits (grouped by claim):** a held-out test set of 20% of claims, stratified by claim_label, drawn once with seed 20261019 and frozen in `data/processed/a2_split.json`. The remaining 80% (development pool) is used for 5-fold stratified cross-validation repeated with seeds {0,1,2,3,4}. All pairs of a claim stay in the same fold (no claim overlap; enforced by a unit test). Every functional-form choice, hyperparameter and threshold is made on the development pool by CV (nested where a learner is tuned). The held-out test is evaluated **once**, after the choices are frozen in `results/a2_selection.json`.
- **ΔT-new claim-level candidates** (selection by mean CV AUROC on the development pool; ties within 0.005 broken towards the simpler form): per-pair NLI probabilities (entailment e, neutral n, contradiction c) from DeBERTa-v3-base-mnli-fever-anli with premise = evidence, hypothesis = claim; relevance r = bge-small cosine(claim, evidence); pair score ∈ {c, e, c − e}; aggregation over the k evidence passages ∈ {mean, max, relevance-weighted mean, relevance-softmax-weighted mean with temperature T ∈ {0.05, 0.1, 0.2}}; and calibrated stacking: L2 logistic regression on the aggregated features (C tuned by inner CV). The selected form is ΔT-new.
- **Baselines (identical splits):** (a) LM negativity of evidence and LM polarity gap (claim − mean evidence); VADER compound gap; (b) ΔT-v1 = FinBERT-tone polarity(claim) − mean FinBERT-tone polarity(evidence) (old Eq. 6–7), plus the ProsusAI/finbert variant used in the pilot notebook; (c) TF-IDF cosine distance 1 − cos(claim, mean evidence) (TF-IDF fit on training folds); (d) embedding cosine distance (old Eq. 3) with bge-small and MiniLM; (e) off-the-shelf zero-shot NLI: BART-MNLI and DeBERTa-v3-base max-contradiction, and SummaC-ZS-style aggregation (max over evidence of e − c, sign-flipped); (f) supervised: logistic regression and gradient boosting on [claim emb, mean evidence emb, |diff|, product] (bge-small) trained on training folds; Tier 2: fine-tuned small cross-encoder (time-capped). Unsupervised scores are oriented so that higher = more contradicted; thresholds for F1 are chosen on training folds.
- Significance: paired DeLong (AUROC) of ΔT-new vs each baseline on the held-out test, Holm-corrected; McNemar for thresholded decisions; 95% bootstrap CIs (2,000 resamples of test claims).

### 2.3 A3 (Tier 2) — Financial PhraseBank sanity check
Sentences_AllAgree; FinBERT-tone, ProsusAI FinBERT, LM polarity, VADER; 3-class macro-F1 and accuracy (no training; note that FinBERT models may have seen this data during their own training, which is stated as a caveat).

### 2.4 Ablations (development-pool CV, then held-out test, descriptive)
No relevance weighting; no calibration; entailment-only vs contradiction-only vs margin; aggregation function; number of evidence passages k ∈ {1,…,5} (top-k by relevance); NLI model size (xsmall, base, large; BART-large-MNLI as alternative family); distractor robustness: add m ∈ {1, 3, 5} evidence sentences sampled from other claims (same fold) and re-score; in Part B: neutral-only vs adversarial-only vs both query sets; claim detector on vs off.

### 2.5 Error analysis
Confusion matrices for the secondary 3-class task; categorisation of the 40 highest-scoring false positives and 40 lowest-scoring false negatives on the development pool (not the test set) into failure categories; short excerpts only.

## 3. Part B: external validation on financial institutions

### 3.1 Positives
Financial institutions (banks, asset managers, fund groups, superannuation trustees, insurers) with a formal regulatory enforcement action, penalty, infringement notice, court finding or advertising-regulator ruling concerning ESG / sustainability / greenwashing misstatements, verified from the regulator's own document fetched during the run. Stored per case: entity, regulator, final-order date, earliest-public-report date *e*, amount if any, regulator URL, verbatim ≤ 25-word quote, case type ∈ {`marketing_claim`, `fund_disclosure/compliance`}. Cases that cannot be verified are dropped. When an entity has several cases, the earliest *e* defines the entity's event.

### 3.2 Controls
≥ 3 matched negatives per positive where available: same institution type, same region (regulator jurisdiction), comparable size tier (from Wikidata/filings/Wikipedia; documented). A documented search of the same regulator's databases/newsrooms for ESG/greenwashing actions against the control must return no case. Negatives are "no case found" (label noise acknowledged). Controls receive cutoffs drawn (seeded) from the positives' cutoff distribution within their matched set (control τ = the τ of the positive they are matched to).

### 3.3 Temporal design and leakage control
- *e* = earliest public report of the specific matter (allegation, investigation report, raid, Wells notice, filing of proceedings, or final order, whichever is earliest), found by a logged search; both *e* and the order date are recorded.
- Cutoff τ = *e* − 12 months (sensitivity: 6, 18, 24 months).
- Owned claims: Wayback Machine snapshots of the institution's sustainability/ESG/responsibility web pages with timestamps in [τ − 24 months, τ]; snapshot URL and timestamp stored. Claim sentences selected by the A1 claim gate.
- Evidence: third-party items dated in [τ − 24 months, τ] from (in order) GDELT DOC 2.0, Google News RSS with `after:`/`before:`, Wayback snapshots of NGO pages, Wikipedia revision history; titles/snippets ≤ 300 characters, URL, date, source. Query sets: neutral ESG ("sustainability", "climate", "ESG"), adversarial ("greenwashing", "fossil fuel", "controversy"); off-topic neutral ("mobile app", "interest rates", "quarterly results") are collected for the confound diagnostic only.
- Leakage filter: drop any evidence item dated after τ; drop any item mentioning the case regulator (name or abbreviation) together with the entity, or any of the event's subject terms (case-specific list logged in `configs/leakage_rules.yaml`); a unit test fails if a retained item violates these rules.
- Exclusion: an entity is excluded if it has < 3 pre-τ owned claim sentences or < 5 retained evidence items; the number excluded is reported.

### 3.4 Entity-level score and evaluation
- **Primary ΔT-new(i, τ):** for each owned claim, take the top-k (k = 5) evidence items by relevance from the entity's retained evidence pool, score with the A2-selected claim-level ΔT-new (calibrator trained on the full Climate-FEVER development pool; no Part B labels are used), and average over claims. Sensitivity (exploratory): max over claims, mean of top-5 claims, detector-probability weighting.
- Baselines as entity-level scores: ΔT-v1 (mean FinBERT-tone polarity of owned claims − mean polarity of evidence), the pilot notebook's metric (BART-MNLI zero-shot "trust index" difference between neutral and adversarial query results), LM negativity of evidence, VADER gap, TF-IDF cosine distance, bge/MiniLM embedding cosine distance (old Eq. 3), uncalibrated max-contradiction NLI, adversarial-news share (fraction of evidence items retrieved by adversarial queries), log evidence volume (size/coverage proxy), and a supervised stacking baseline (logistic regression on all baseline scores; nested leave-one-entity-out).
- Metrics: AUROC and AUPRC with 95% bootstrap CIs (2,000 stratified resamples), one-sided permutation p-value for AUROC (5,000), paired DeLong vs ΔT-v1. Unsupervised scores need no training; any learned combination is evaluated by leave-one-entity-out and 5 × repeated stratified 3-fold CV with nested tuning.
- Operating points (fixed now): (i) top-decile flag (top 10% of entities by score; at least one entity), (ii) cost-weighted threshold minimising 5·FN + 1·FP, chosen within training folds (leave-one-entity-out). Report precision, recall, and lead time (months from τ to the final order and to *e*) for flagged positives.
- Results reported by case type (`marketing_claim` vs `fund_disclosure/compliance`).
- **Feasibility gate:** target ≥ 12 verified positives and ≥ 36 controls. If not reached, Part B is labelled a pilot-scale external validation; claims are toned down accordingly. No unverified cases are added.

### 3.5 Topic-confound diagnostic (H4)
For every retained entity, cell-level scores per (entity, query topic) for the six ESG topics and three off-topic neutral topics: pilot metric, ΔT-v1, ΔT-new. Two-way additive ANOVA (entity + topic) with variance shares (η²) and a linear mixed model (random entity and topic intercepts) as a check; bootstrap over entities for CIs.

### 3.6 Case-study evidence cards
DWS, Deutsche Bank, JPMorgan Chase, Nubank, Revolut, Triodos Bank, Amalgamated Bank: current ΔT-new (owned pages: latest snapshot; evidence: last 24 months), top contradicted claims with strongest contradicting evidence (excerpt ≤ 300 characters, source, date, NLI scores). Descriptive only.

### 3.7 Event study (Tier 2, secondary)
Monthly ΔT-new for positives in [e − 24, e + 12] months relative to matched controls; mean trajectories with bootstrap CIs.

## 4. Pre-specified fallback story
If ΔT-new does not beat the strongest baseline on the A2 primary metric (H1 not supported), the computational contribution of the paper becomes the leakage-safe, confound-controlled claim–evidence auditing framework and benchmark protocol; the scorer is reported honestly as competitive or non-competitive, and the paper's title, abstract and contributions are written accordingly. If H3 is not supported, Part B is reported as a null/inconclusive external validation with the CIs, and no predictive claim about enforcement is made.

## 5. Stopping rules and integrity
- No additional entities, evidence sources or query terms are added after Part B outcome-linked scores have been computed; collection stops when the documented searches are complete.
- No seed, fold, entity or threshold is chosen by looking at test or outcome data. All seeds are reported.
- Exploratory analyses (claim-type fragility, institution type/region, dimension decomposition, source-type effects, cutoff robustness, alternative aggregations) are labelled exploratory; the number of exploratory tests is reported and p-values are presented with Holm correction within each family.
- Old pilot numbers are not used as evidence.
