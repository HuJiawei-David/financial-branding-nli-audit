
---
title: "Sustainable and Ethical Financial Branding in the Age of AI: Using Data Intelligence to Shape Customer Perception"
---

**Abstract**: Financial institutions publish sustainability claims that search and generative-AI systems increasingly place next to third-party text. We propose a leakage-safe claim–evidence auditing framework that extracts an institution's own sustainability claims, gathers third-party evidence dated before an audit cutoff, scores each claim against its most relevant evidence with natural language inference (NLI), and aggregates the result into an entity-level Trust Erosion Delta (ΔT) with evidence cards for human review. On held-out Climate-FEVER claims, ΔT detects contradicted claims with AUROC 0.740 (95% CI [0.677, 0.801]), against 0.487 for the previous sentiment-gap formulation, but it is in effect zero-shot NLI (0.730) and is outperformed by an NLI model fine-tuned on development data (mean AUROC 0.824). Calibration reduces expected calibration error from 0.447 to 0.081, and restricting scoring to the most relevant evidence reduces the influence of irrelevant passages (exploratory). A variance decomposition indicates that the zero-shot "trust" delta of an earlier pilot design varied mainly with the topic vocabulary of the retrieved text. In a pilot-scale external validation with 10 financial institutions later subject to ESG-misstatement enforcement or advertising rulings and 26 matched controls, ΔT did not anticipate enforcement (AUROC 0.300, [0.135, 0.485]; two-sided permutation p = 0.064), and its highest-scoring evidence cards were mostly spurious. ΔT is therefore a transparent screening aid whose precision on financial web text is still low, not a predictor of regulatory action.

**Keywords**: Greenwashing detection; Natural language inference; Claim verification; Financial institutions; Data leakage; ESG disclosure

## 1. Introduction

Banks, asset managers and pension funds market sustainability: net-zero targets, "ESG-integrated" assets, exclusion screens and green-finance pledges. These statements are hard for customers and investors to verify, which is the classic setting of information asymmetry (Akerlof, 1970), and they work as signals only when they are costly to fake or easy to check (Spence, 1973; Connelly et al., 2011). Organisations can also adopt sustainability language ceremonially, decoupled from practice (Meyer & Rowan, 1977), and regulators have begun to act against misleading sustainability claims by financial institutions: the cases studied here include orders of the US Securities and Exchange Commission, civil-penalty proceedings and infringement notices of the Australian Securities and Investments Commission, and advertising rulings in the United Kingdom and the Netherlands. At the same time, information about institutions is increasingly synthesised by retrieval-augmented and generative search systems (Lewis et al., 2020b; Aggarwal et al., 2023), which place an institution's own statements next to whatever third-party text they retrieve. A system that performs this comparison explicitly — claim by claim, with evidence dated and traceable — would let institutions and their auditors review the consistency of sustainability messaging; expert systems for fact verification (Saquete et al., 2020) and for financial misconduct detection (Hilal et al., 2022) provide the methodological backdrop.

Earlier work in this line, including an unpublished pilot study, operationalised the gap between "projected" and "retrieved" image as a difference in sentiment, or as a distance between text embeddings, between an institution's marketing text and text retrieved with general versus adversarial queries. That design has three problems. It compares tone or topic rather than propositions; it was never evaluated against labelled data or real outcomes; and when adversarial queries contain words such as "greenwashing" or "fossil fuel", the measured gap can reflect the query vocabulary rather than the institution. More generally, studies that relate text-based indicators to later regulatory events risk leakage: evidence collected without a cutoff may already report the investigation it is supposed to anticipate (Kaufman et al., 2012).

We propose a leakage-safe claim–evidence auditing framework and formalise the **Trust Erosion Delta (ΔT)** — a name kept from the earlier work for a measure of detected contradiction, not of trust itself — as an NLI-based divergence between an institution's own sustainability claims and third-party evidence dated before an audit cutoff. The framework combines a claim gate, relevance-gated NLI scoring (Yin et al., 2019; Laban et al., 2022), calibration, a temporal leakage filter and evidence cards. Part A benchmarks it on public labelled data — environmental-claim detection (Stammbach et al., 2023) and claim–evidence verification on Climate-FEVER (Diggelmann et al., 2020) — against six families of baselines on identical splits and, after an independent review, against fine-tuned, factual-consistency and LLM-based verifiers. Part B applies it to financial institutions with verified ESG-misstatement enforcement and matched controls, using only claims and evidence that predate the earliest public report of the matter by 12 months. The analysis plan was fixed and version-controlled before any test-set evaluation. The scope is narrower than the title's reference to customer perception: we do not measure or attempt to shape how customers perceive institutions, but audit the consistency between institutions' own sustainability claims and the third-party text that customers, investors and AI-based search systems may encounter, and leave any effect on perception to future work. We ask four research questions:

- **RQ1.** Does NLI-based claim–evidence scoring identify contradicted sustainability claims better than sentiment-gap, lexicon, similarity, zero-shot and supervised baselines?
- **RQ2.** Which components — relevance gating, aggregation, calibration, evidence depth, model size — drive performance and robustness?
- **RQ3.** Does an entity-level ΔT computed only from pre-cutoff information anticipate later ESG-misstatement enforcement against financial institutions?
- **RQ4.** Did the previous design measure query vocabulary rather than institutions?

The contributions are:

1. **A computational auditing framework.** We formalise ΔT as a relevance-gated, calibrated NLI divergence between owned claims and dated third-party evidence, specify a leakage-safe temporal protocol with an automated and tested leakage filter, and implement it so that it runs on a laptop and produces evidence cards for human review.
2. **A benchmark with strong baselines.** On identical splits with cross-validated model selection and a single held-out evaluation, NLI-based scoring far outperforms the previous sentiment-gap ΔT and lexicon, TF-IDF and embedding-distance measures. The proposed scorer is, however, equivalent to zero-shot NLI and is outperformed by a verifier fine-tuned on development data; calibration and relevance gating are what the framework adds, and their benefits are modest.
3. **A measurement-validity diagnostic.** An institution × topic variance decomposition indicates that the earlier zero-shot "trust" delta varied mainly with the vocabulary of the retrieved text rather than with institutions.
4. **A transparent external validation with a negative result.** Of 18 enforcement cases verified from regulators' own documents, 10 could be analysed against matched controls. ΔT computed from pre-cutoff public evidence did not anticipate enforcement, and the evidence cards suggest why: contradiction in public text is not the same as the conduct–communication gaps that regulators act on, and off-the-shelf NLI produces spurious contradictions on financial web text.

Section 2 reviews related work, Section 3 formalises ΔT, Section 4 describes the method and Section 5 the experimental setup. Sections 6 and 7 report the benchmark and the external validation. Section 8 discusses implications, limitations and ethics, and Section 9 concludes.

## 2. Related work

### 2.1 Greenwashing, signalling and decoupling

Financial services are credence goods: customers and investors cannot directly observe how a bank lends or how a fund selects securities, which creates the information asymmetry analysed by Akerlof (1970). Firms respond with signals whose credibility depends on their cost (Spence, 1973; Connelly et al., 2011), and brands themselves act as signals of product quality (Erdem & Swait, 1998). Sustainability messaging is a low-cost signal unless it can be checked. Organisational research describes the gap between adopted policies and actual practice as decoupling (Meyer & Rowan, 1977), and greenwashing as selective or misleading disclosure about environmental performance (Delmas & Burbano, 2011; Lyon & Montgomery, 2015; Marquis et al., 2016). Disclosure can err in both directions (Kim & Lyon, 2015), ESG ratings of the same firm diverge widely (Berg et al., 2022), and greenwashing in ESG disclosure has been documented empirically (Yu et al., 2020). On the consumer side, perceived greenwashing lowers green trust and product evaluations (Chen & Chang, 2013; Szabo & Webster, 2021), and reputation-damaging events have measurable financial consequences (Gatzert, 2015). Sustainable-finance products and green-finance frameworks form the market context of these claims (Anonymized, 2025c). These strands motivate a text-based indicator of the distance between what an institution claims and what independent sources report, but they do not supply one.

### 2.2 NLP for sustainability and financial text

Domain-adapted language models support climate and ESG text analysis: ClimateBERT (Webersinke et al., 2021) has been used to detect cheap talk in climate disclosures (Bingler et al., 2022), and BERT-type models quantify climate-risk disclosure (Kölbel et al., 2024) and ESG communication (Schimanski et al., 2024). Environmental-claim detection has a dedicated benchmark (Stammbach et al., 2023), sustainability reports have been mined with NLP (Luccioni et al., 2020), and LLM-based tools analyse disclosures against reporting frameworks (Ni et al., 2023). A systematic review links greenwashing, sustainability reporting and AI (Moodaley & Telukdarie, 2023). In finance, sentiment is usually measured with the Loughran–McDonald dictionary (Loughran & Mcdonald, 2011) or FinBERT models (Araci, 2019; Yang et al., 2020; Huang et al., 2023), evaluated on Financial PhraseBank (Malo et al., 2014); general-purpose rule-based sentiment such as VADER (Hutto & Gilbert, 2014) is a common baseline. Machine-learning studies in this journal have examined how sustainability information enters fund choice (Vilas et al., 2024) and how the credibility of financial text can be assessed automatically (Evans et al., 2021). Sentiment, however, measures tone, not whether a claim is consistent with evidence. AI tools are also entering audit work in banking and financial services (Anonymized, 2025a; Anonymized, 2025b), which is the organisational setting in which a claim-auditing system would be used.

### 2.3 Claim verification and NLI-based factual consistency

Automated fact-checking pairs claims with retrieved evidence and predicts a verdict (Guo et al., 2022). FEVER (Thorne et al., 2018), SciFact (Wadden et al., 2020) and Climate-FEVER (Diggelmann et al., 2020) provide labelled claim–evidence data, and LLM-based pipelines have been proposed for climate claims (Leippold et al., 2024). Natural language inference (NLI) models trained on SNLI, MultiNLI and adversarial NLI (Bowman et al., 2015; Williams et al., 2018; Nie et al., 2020) with DeBERTa or BART backbones (He et al., 2020; He et al., 2021; Lewis et al., 2020a) can be used zero-shot for classification (Yin et al., 2019) and for factual-consistency checking of generated text, where sentence-level NLI scores are aggregated over a document (Kryscinski et al., 2020; Laban et al., 2022; Honovich et al., 2022; Manakul et al., 2023); hallucination in generated text is a related concern (Ji et al., 2023), and compact fact-checkers trained for grounding detection now rival large language models on that task (Tang et al., 2024). Retrieval-augmented generation (Lewis et al., 2020b) and generative search engines (Aggarwal et al., 2023) make such claim–evidence comparisons part of how information about firms reaches users. Dense sentence embeddings (Reimers & Gurevych, 2019; Wang et al., 2020; Xiao et al., 2023) supply the relevance scores used for retrieval.

### 2.4 Gap

Existing work either detects sustainability claims, verifies claims against curated evidence, or measures tone. We are not aware of a method that links an institution's own sustainability claims to time-stamped third-party evidence, scores their consistency at claim level, aggregates the result to the institution, and validates it against later regulatory outcomes under a design that prevents information about those outcomes from entering the score. Leakage of future information is a known source of over-optimistic evaluation (Kaufman et al., 2012); in this setting it arises when evidence already reports the enforcement being predicted.


## 3. Problem formulation and the Trust Erosion Delta

### 3.1 Setting and notation

Let $i$ index financial institutions and let $\tau$ be an audit date (the cutoff). The institution's owned content dated before $\tau$ — its sustainability, responsibility and climate web pages — is a set of sentences $O_i(\tau)$. Third-party evidence is a set of dated text items $X_i(\tau)$ (encyclopaedia sentences, NGO statements or news headlines) with publication dates in $[\tau - W, \tau]$, where $W$ is a look-back window ($W = 24$ months). An item is admissible only if it passes a leakage filter $\Lambda$ that removes items dated after $\tau$ and items reporting the enforcement matter itself (Section 4(ii) and Appendix B).

A claim gate $g: s \mapsto [0,1]$ estimates whether sentence $s$ is a sustainability claim. The claim set is

$$C_i(\tau) = \operatorname{top}_M \{ s \in O_i(\tau) : g(s) \geq \theta \}, \qquad (1)$$

the $M$ sentences with the highest gate scores above the threshold $\theta$ chosen on validation data. For a claim $c$ and an evidence item $x$, a sentence encoder $\phi$ gives the relevance $r(c,x) = \cos(\phi(c), \phi(x))$, and $E_k(c) \subseteq \Lambda(X_i(\tau))$ denotes the $k$ most relevant admissible items. An NLI cross-encoder with premise $x$ and hypothesis $c$ returns

$$\big(e(x,c),\, n(x,c),\, \kappa(x,c)\big) = P(\text{entailment}, \text{neutral}, \text{contradiction} \mid x, c). \qquad (2)$$

### 3.2 Claim-level divergence and the entity-level Trust Erosion Delta

The claim-level divergence is the strongest net contradiction among the claim's most relevant evidence items,

$$D(c) = \max_{x \in E_k(c)} \big[\kappa(x,c) - e(x,c)\big] \in [-1, 1], \qquad (3)$$

and the Trust Erosion Delta of institution $i$ at $\tau$ is the mean divergence over its claims,

$$\Delta T(i,\tau) = \frac{1}{|C_i(\tau)|} \sum_{c \in C_i(\tau)} D(c). \qquad (4)$$

The functional form of $D$ was not fixed in advance: 15 candidates (mean, maximum, relevance-weighted and relevance-softmax aggregation of contradiction, entailment and their margin, and a logistic stacking of all aggregates) were compared by cross-validation on development data only (Section 5.2), and the rule "highest mean cross-validated AUROC; ties within 0.005 resolved towards the simpler form" selected the maximum margin (Eq. 3). Two caveats apply. First, the implemented tie-break compared only the stacking variant with the unsupervised forms; it did not prefer the simpler max(contradiction) (cross-validated AUROC within the tolerance; all candidates in the supplementary material), which is exactly the zero-shot baseline, so under a strict reading of the rule that form would have been selected. Second, the selected form has no learned component. The claim-level scorer of ΔT is therefore, in effect, zero-shot NLI with an entailment correction, and the framework — not the scoring function — is the object of evaluation. A calibrated probability $\pi(c) = P(\text{claim contradicted} \mid E_k(c))$ is obtained by a logistic layer fitted on labelled claim–evidence data and is reported alongside $D(c)$ in evidence cards; it does not change the ranking used for $\Delta T$. In the main experiments the margin is placed on a probability scale by two-parameter Platt scaling (slope and intercept) fitted on development data, which is monotone in $D$; the evidence cards in Part B report the probability of the logistic stacking variant, which uses all aggregate features and is therefore not monotone in $D$.

We keep the terms of the earlier conceptual work but give them operational meanings. An institution is **semantically fragile** at $\tau$ when a large share of its claims meet contradicting third-party evidence (high $\Delta T$), and **semantically robust** when its claims are entailed by, or merely unaddressed by, the evidence (low or negative $\Delta T$). The **Algorithmic Transparency Paradox** — that sustainability claims become liabilities once retrieval systems place them next to contradicting evidence — is used only as motivation; this study does not test how generative search engines or users respond to such contradictions.

### 3.3 The previous formulation (ΔT-v1)

The earlier version of this line of work defined the delta as a sentiment gap,

$$\Delta T_{v1}(i) = \frac{1}{|O_i|}\sum_{s \in O_i} \rho(s) - \frac{1}{|X_i|}\sum_{x \in X_i} \rho(x), \qquad \rho(\cdot) = P(\text{positive}) - P(\text{negative}). \qquad (5)$$

with FinBERT sentiment $\rho$, or alternatively as the cosine distance between mean embeddings of owned and retrieved text (the "previous definition" in the result tables). Both compare tone or topic, not propositions: a positive claim and a neutral, unrelated headline produce a large gap, and a claim that is contradicted in neutral language produces none. ΔT-v1 (and the zero-shot "trust index" gap used in the pilot notebook) is therefore treated as a baseline.

### 3.4 Assumptions and complexity

The construction assumes that (i) gated sentences are checkable propositions; (ii) evidence dates are reliable to within days; (iii) an NLI model trained on general-domain and encyclopaedic data transfers to claims about financial institutions; and (iv) absence of contradicting evidence is not evidence of truth — $\Delta T$ measures detected contradiction, not compliance. $\Delta T$ is a text-based risk indicator for review, not a finding of misconduct. For $|C|$ claims and $|X|$ evidence items, relevance scoring costs $O(|C|\,|X|\,d)$ for embedding dimension $d$ after $O(|C| + |X|)$ encoder passes, and NLI costs $O(|C|\,k)$ cross-encoder passes, which dominate run time (Section 7.7). The procedure is linear in the number of claims and embarrassingly parallel across institutions.


## 4. Method: a leakage-safe claim–evidence auditing pipeline

Fig. 1 shows the pipeline. It has five components; the first three are benchmarked on public labelled data (Part A), and the whole pipeline is applied to financial institutions under a temporal design (Part B).

![Fig. 1. Leakage-safe claim–evidence auditing pipeline. Owned content and third-party evidence are restricted to items dated before the audit cutoff τ; claims are matched to their most relevant admissible evidence and scored with NLI; claim divergences are averaged into the Trust Erosion Delta ΔT and exposed as evidence cards.](figures/fig1_pipeline.png){width=16cm}

**(i) Claim gate.** Owned sentences are scored by a logistic regression on a normalised sentence embedding (bge-small-en-v1.5) and the zero-shot NLI log-odds that the sentence entails "This text makes a claim about environmental or climate performance."; the regularisation strength and threshold are chosen on the validation split of the environmental-claims dataset, and the embedding is reused for relevance scoring.

**(ii) Evidence retrieval and leakage control.** Evidence items with reliable dates (Section 5.4) are restricted to $[\tau - W, \tau]$ and passed through the leakage filter $\Lambda$, which removes items dated after $\tau$, items naming the institution together with a regulator of its jurisdiction, and items containing a subject term of the specific enforcement matter (e.g. the fund or complainant). The same rules apply to a positive and its matched controls, and a unit test re-checks every retained item.

**(iii) Relevance-gated NLI scoring.** Each claim is compared only with its $k$ most relevant admissible items by cosine similarity of bge-small embeddings, and each pair is scored by an NLI cross-encoder (DeBERTa-v3-base fine-tuned on MNLI, FEVER-NLI and ANLI). Relevance gating serves two purposes: it bounds the cost to $k$ cross-encoder passes per claim, and it reduces the influence of unrelated evidence — the normal output of broad retrieval — which can dilute or spuriously trigger contradiction (exploratory evidence in Section 6.4).

**(iv) Aggregation and calibration.** Pair scores are aggregated to the claim-level divergence $D(c)$ and to the entity-level $\Delta T$ (Section 3.2). A logistic calibration layer fitted on labelled claim–evidence data converts the divergence (Platt scaling) or all claim-level aggregates (stacking variant) into a probability that the claim is contradicted by its evidence, which is shown to analysts next to $D(c)$.

**(v) Evidence cards and operating points.** For each institution the pipeline lists the claims with the highest divergence, each with its strongest contradicting evidence (excerpt, source, date, NLI probabilities, relevance), and flags institutions at fixed operating points (Section 7.5). This is the sensing and quantification layer of a monitoring loop (sense → quantify → act); the action layer is organisational and was not tested.


## 5. Experimental setup

### 5.1 Datasets

Table 1 lists the data. Part A uses two public labelled benchmarks; Part B uses regulator records, institutions' archived web pages and dated third-party text. No survey data are used.

**Table 1.** Data used in this study.

| Data | Role | Size | Split / design | Licence |
|---|---|---|---|---|
| Environmental claims (sentences from corporate reports) (Stammbach et al., 2023) | A1 claim detection | 2,117 / 265 / 265 sentences (67 test positives) | Official train / validation / test | CC BY-NC-SA 4.0 |
| Climate-FEVER (Diggelmann et al., 2020) | A2 claim–evidence verification | 1,535 claims, 7,675 claim–evidence pairs | 1,228 development / 307 held-out test claims (grouped by claim); 5 × 5-fold CV in development | No licence stated by the providers; research use |
| Regulator documents (SEC, ASIC, UK ASA, Dutch RCC) | Part B outcomes | 18 verified ESG-misstatement cases | Event dates from regulator documents and dated press reports | Public records |
| Owned web pages (Wayback Machine) | Part B claims | 18 positives, 55 controls, 7 case-study audits; 36 institutions analysed | Captures in $[\tau - W, \tau]$ | Owned content; sentences stored |
| Wikipedia revisions and NGO profile pages (Wayback Machine); news index (sensitivity only) | Part B evidence | median 39.0 items per analysed institution | Items dated in $[\tau - W, \tau]$, leakage-filtered | Titles/excerpts ≤ 300 characters |

### 5.2 Part A tasks, splits and selection protocol

**A1 (claim detection).** Binary classification of environmental claims. All hyperparameters and decision thresholds are tuned on the validation split, and each method is scored once on the test split. Primary metric: F1 of the positive class; secondary: AUROC and AUPRC. As a robustness check, the same methods are evaluated by 5 × 5-fold stratified cross-validation on the union of the training and validation splits.

**A2 (contradicted-claim detection).** The unit is a claim with its five evidence sentences. A claim is *contradicted* (positive) if its gold label is REFUTES or DISPUTED, that is, if at least part of its evidence contradicts it (407 of 1,535 claims). Twenty per cent of claims, stratified by label, form a held-out test set drawn once with a fixed seed; the remaining 1,228 claims form the development pool, in which 5-fold stratified cross-validation is repeated with 5 seeds. All pairs of a claim stay in the same fold. The 15 candidate forms of $D(c)$, every baseline's hyperparameters and every decision threshold are chosen in the development pool only; the chosen form and the strongest baseline (highest mean cross-validated AUROC) were written to a version-controlled file before the held-out test set was scored once. Primary metric: AUROC; secondary: AUPRC, F1 at the development-pool threshold, Brier score and expected calibration error (ECE, 15 bins) (Pakdaman Naeini et al., 2015; Guo et al., 2017). A secondary three-class task (SUPPORTS / REFUTES / NOT ENOUGH INFO, claim level and pair level) is reported with macro-F1, and a sensitivity analysis treats only REFUTES claims as positive.

The analysis plan — hypotheses, primary metrics, baselines, splits and stopping rules — was fixed and version-controlled before any test-set evaluation; its commit history and all departures from it, with their timing relative to the results, are in the supplementary material. The confirmatory hypotheses were: **H1**, ΔT-new has a higher held-out AUROC on the primary A2 task than every baseline (paired DeLong tests, Holm correction); **H3**, the entity-level ΔT-new has AUROC above 0.5 for later enforcement (one-sided permutation test); **H3b**, it outperforms ΔT-v1 on that task; and **H4**, in an institution × topic decomposition the topic share exceeds the institution share for the earlier design, and the institution-to-topic ratio is larger for ΔT-new than for ΔT-v1. RQ2 was descriptive, so no hypothesis H2 was specified.

### 5.3 Baselines

Baselines cover six families and run on identical splits: **(a) lexicons** — Loughran–McDonald category proportions (Loughran & Mcdonald, 2011) and VADER polarity (Hutto & Gilbert, 2014); **(b) the previous method** — ΔT-v1, the FinBERT sentiment gap of owned versus retrieved text (FinBERT-tone, and the ProsusAI FinBERT variant of the pilot notebook) (Araci, 2019; Huang et al., 2023); **(c) TF-IDF** cosine distance; **(d) sentence-embedding** cosine distance (bge-small and MiniLM) (Reimers & Gurevych, 2019; Xiao et al., 2023), the earlier vector-distance definition; **(e) zero-shot NLI** — maximum contradiction probability with BART-large-MNLI and DeBERTa-v3-base, and a SummaC-ZS-style aggregation (Yin et al., 2019; Laban et al., 2022); **(f) supervised learners** trained on the training folds — logistic regression and gradient boosting on embedding pair features, and a logistic stacking of all sentiment and similarity features. For A1, the published ClimateBERT environmental-claim detector (Webersinke et al., 2021; Stammbach et al., 2023) and the FinBERT-ESG classifier (Huang et al., 2023) are added as stronger domain-specific baselines. Unsupervised scores are oriented a priori so that larger values indicate more contradiction. After the independent review we added three stronger verifiers, scored once on the same held-out claims and reported as post hoc: (g) the DeBERTa-v3-base NLI model fine-tuned on the development-pool claim–evidence pairs (5 seeds, two epochs; to fit 8 GB of memory, the embeddings and the lower half of the encoder were frozen); (h) MiniCheck-RoBERTa-Large, a compact grounding-detection model (Tang et al., 2024); and (i) Qwen2.5-0.5B-Instruct (Qwen et al., 2024) prompted as a zero-shot verifier with all evidence sentences in context.

### 5.4 Part B design: external validation on financial institutions

**Positives.** We searched regulators' databases and newsrooms for enforcement actions, penalties, infringement notices, court findings and advertising rulings concerning ESG or sustainability misstatements by financial institutions, and kept a case only if its date, amount (if any) and a verbatim quote of at most 25 words could be extracted from the regulator's own document. Cases are tagged as *marketing claim* (advertising, websites, social media) or *fund disclosure / compliance*.

**Event date and cutoff.** The event date $e$ is the earliest public report of the specific matter (press report of an investigation, Wells notice, complaint, proceedings or regulator announcement), verified by fetching the source. The cutoff is $\tau = e - 12$ months, and $y = 1$ if a verified ESG-misstatement enforcement follows within 36 months after $\tau$.

**Controls.** Each positive is matched to at least three institutions of the same type and jurisdiction and, where possible, similar size, for which a documented search of the same regulator's releases found no ESG-misstatement action ("no case found", not "verified compliant"); controls inherit their positive's cutoff.

**Evidence.** Evidence items dated in $[\tau - W, \tau]$, $W = 24$ months, are the sentences of the institution's English Wikipedia article in the revision in force at $\tau$ (archived capture, revision timestamp checked) and archived NGO profile pages (BankTrack for banks; InfluenceMap and FinanceMap). This topic-neutral pool is the primary evidence. Planned news headlines from the GDELT index could not be collected at scale because the service throttled our requests, so news enters only a sensitivity analysis; sources whose robots exclusion rules forbid automated access were not used. For the confound diagnostic, items are grouped by vocabulary into neutral-sustainability, adversarial and off-topic topics (Section 7.4). Only excerpts of at most 300 characters are stored. Owned claims come from at most 8 sustainability pages per domain captured before $\tau$. Institutions with fewer than 3 gated claims or 5 admissible evidence items are excluded.

**Case-study audit.** DWS and the six institutions of the pilot study (Deutsche Bank, JPMorgan Chase, Nubank, Revolut, Triodos Bank, Amalgamated Bank) are also audited at the present date (τ = 2026-10-01) to demonstrate the evidence cards; this audit plays no role in any test. A Wikipedia item is dated by its revision timestamp and an NGO item by its capture date, so its content may be older than its date but never newer.

**Parameters.** The claim gate keeps at most $M = 50$ claims per institution (threshold θ = 0.310, regularisation C = 0.01, both chosen on the A1 validation split), and each claim is compared with its $k = 5$ most relevant evidence items.

**Scoring and evaluation.** The claim gate, the selected form of $D(c)$ and the calibrator are taken unchanged from Part A, so no Part B label is used to fit the proposed score. Discrimination is measured by AUROC and AUPRC with stratified bootstrap CIs (2,000 resamples) and label-permutation p-values (5,000 permutations); paired comparisons use DeLong's test (DeLong et al., 1988; Sun & Xu, 2014) with Holm correction (Holm, 1979). The only learned entity-level model, a stacking of baseline scores, is evaluated by nested leave-one-out. Operating points were fixed in advance: the top decile, and a cost-weighted threshold minimising $5\,\mathrm{FN} + 1\,\mathrm{FP}$ chosen within leave-one-out folds.

### 5.5 Statistical procedures

CIs are percentile bootstrap intervals (Efron, 1979) (stratified by label). For paired comparisons of AUROC we use DeLong's test, for thresholded decisions McNemar's exact test (McNemar, 1947; Dietterich, 1998), and Holm's step-down correction across all baselines of a task. Tuning inside cross-validation folds is nested (Varma & Simon, 2006). Because positives are rare in Part B, AUPRC is reported with its prevalence baseline (Saito & Rehmsmeier, 2015). Analyses labelled exploratory were not specified in the analysis plan; their p-values are Holm-adjusted within each family and they are not used for the paper's conclusions.

### 5.6 Implementation, hardware and use of AI tools in the research process

All models are open checkpoints run locally with PyTorch and Hugging Face Transformers (Wolf et al., 2020); classical learners use scikit-learn (Pedregosa et al., 2012). Model revisions, parameter counts, package versions, seeds (5 for every stochastic component) and data checksums are recorded in the repository; inference uses the numerical precision stored in each checkpoint, and fine-tuning uses 32-bit weights. Experiments ran on a laptop with an Apple M1 processor (8-core CPU, integrated GPU via Metal Performance Shaders) and 8 GB of memory; no paid API or GPU server was used. The authors supplied a written research brief specifying the research questions, candidate data sources, baselines and evaluation protocol. A generative-AI coding agent (Claude Code with the Claude Opus 5.5 model, Anthropic) turned the brief into the detailed analysis plan before any test-set evaluation, and then implemented and executed the data collection, case verification (regulator documents fetched and quotes matched programmatically), experiments and statistical analysis on the authors' computer; an independent instance of the same tool, given only the manuscript, acted as a critical reviewer, and its report and the responses are part of the supplementary material. All numbers in this article are inserted from result files by a build script, and every reference was verified against Crossref, DataCite or OpenAlex. Because the plan and the analyses were produced by the same tool, the version history of the plan, rather than the plan itself, is the safeguard against analytic flexibility. [AUTHORS: describe here the human verification you performed — e.g. checks of the enforcement cases, event-date sources, evidence dating and code — before submission.]





## 6. Results A: benchmarks on public labelled data

### 6.1 Claim detection (A1)

Table 2 reports the test-set results. The claim gate reaches F1 = 0.764 (95% CI [0.702, 0.827]) and AUROC = 0.956. Its differences from the published, fine-tuned ClimateBERT detector (F1 = 0.746; DeLong Holm-adjusted p = 0.328; McNemar on the thresholded decisions, Holm-adjusted p = 1.000) and from a logistic regression on bge embeddings alone (F1 = 0.777) are not significant; non-significance does not establish equivalence, but the overlapping intervals show that the gate is a competitive component rather than a contribution in its own right, and the NLI feature it adds to the embedding classifier brings no measurable benefit on this task. Sentiment-based features — the scorer underlying ΔT-v1 — carry little information about whether a sentence is an environmental claim (FinBERT-tone: F1 = 0.450, AUROC = 0.594). Cross-validation on the union of the training and validation splits gives F1 = 0.794 ± 0.031 for the gate and 0.785 ± 0.026 for the embedding classifier (mean ± SD over 25 folds); the corresponding ClimateBERT figure (0.795 ± 0.022) is optimistic because that model was fine-tuned on the training split.

**Table 2.** A1 environmental-claim detection, official test split (n = 265, 67 positives). Thresholds tuned on the validation split. p: DeLong test of AUROC against the claim gate, Holm-adjusted across methods.

| Method | Family | F1 [95% CI] | AUROC | AUPRC | p |
|---|---|---|---|---|---|
| bge embedding (LR) | f: supervised | 0.777 [0.713, 0.836] | 0.955 | 0.862 | 0.639 |
| Claim gate (proposed: bge + NLI-ZS, LR) | proposed | 0.764 [0.702, 0.827] | 0.956 | 0.866 | — |
| ClimateBERT env-claims (published fine-tuned) | published fine-tuned transformer | 0.746 [0.661, 0.827] | 0.933 | 0.840 | 0.328 |
| Gradient boosting (bge) | f: supervised | 0.741 [0.679, 0.800] | 0.942 | 0.828 | 0.328 |
| TF-IDF (LR) | c: TF-IDF | 0.740 [0.671, 0.808] | 0.930 | 0.804 | 0.243 |
| FinBERT-ESG (published, P(ESG)) | published ESG classifier | 0.711 [0.639, 0.779] | 0.879 | 0.587 | < 0.001 |
| minilm embedding (LR) | f: supervised | 0.682 [0.587, 0.763] | 0.919 | 0.778 | 0.002 |
| Zero-shot NLI (BART-large-MNLI) | e: zero-shot NLI | 0.610 [0.529, 0.689] | 0.865 | 0.622 | < 0.001 |
| bge centroid cosine | d: embedding cosine | 0.579 [0.500, 0.655] | 0.836 | 0.684 | < 0.001 |
| Zero-shot NLI (DeBERTa-v3-base) | e: zero-shot NLI | 0.571 [0.479, 0.654] | 0.848 | 0.600 | < 0.001 |
| minilm centroid cosine | d: embedding cosine | 0.529 [0.450, 0.602] | 0.779 | 0.594 | < 0.001 |
| FinBERT-tone polarity (LR) [ΔT-v1 scorer] | b: previous method | 0.450 [0.385, 0.516] | 0.594 | 0.311 | < 0.001 |
| LM+VADER lexicon (LR) | a: lexicon | 0.393 [0.327, 0.453] | 0.609 | 0.369 | < 0.001 |


### 6.2 Contradicted-claim detection (A2)

Fig. 2 and Table 3 summarise the held-out test results (307 claims, 81 contradicted). The NLI-based scorer ΔT-new reaches AUROC = 0.740 (95% CI [0.677, 0.801]) and AUPRC = 0.537 against a prevalence of 0.264. The previous sentiment-gap formulation performs at chance (ΔT-v1: AUROC = 0.487, [0.407, 0.563]; DeLong difference 0.253, Holm-adjusted p < 0.001), as do lexicon, TF-IDF and embedding-distance scores, which by construction measure tone or topical similarity rather than contradiction and are included because they define the earlier approach; supervised learners on embedding pair features reach AUROC ≤ 0.687. After Holm correction, ΔT-new is significantly better than 9 of the 14 pre-specified baselines; the differences are not significant for Zero-shot NLI max-contradiction (BART-MNLI); Zero-shot NLI max-contradiction (DeBERTa-v3-base); Logistic regression (bge pair features); Gradient boosting (bge pair features); Stacked sentiment+similarity features (LR).

**H1 is not supported.** The strongest baseline identified in development-pool cross-validation, Zero-shot NLI max-contradiction (DeBERTa-v3-base), reaches AUROC = 0.730 ([0.664, 0.793]). ΔT-new is higher by 0.009 (unrounded difference), which is not significant (DeLong p = 0.125; Holm-adjusted p = 0.499); in cross-validation the two were tied (0.752 ± 0.022 versus 0.750 ± 0.023). As explained in Section 3.2, the strongest baseline is the maximum-contradiction form itself, so this comparison shows that subtracting the entailment probability changes little. The post hoc verifiers (Table 3, lower block) qualify this picture: the NLI model fine-tuned on the development pool reaches mean AUROC = 0.824 ± 0.003 over 5 seeds, above ΔT-new in every seed (largest DeLong p < 0.001), so supervision on in-domain claim–evidence pairs, not the choice of aggregation, is what improves detection; MiniCheck 0.501 — it detects missing support, which NOT ENOUGH INFO claims share with contradicted ones — and the zero-shot LLM verifier 0.384, below chance in the development pool as well (AUROC 0.377): the 0.5B-parameter model's answers do not track contradiction, and its orientation, fixed a priori, was not reversed after seeing the data. Under the pre-specified fallback, the computational contribution of the paper is therefore the auditing framework — leakage control, relevance gating, calibration and the external-validation protocol — rather than a new scoring function.

![Fig. 2. A2 held-out test AUROC with 95% bootstrap CIs for the pre-specified methods. ΔT-new (blue diamond) and the strongest baseline chosen in development-pool cross-validation (orange square); the dashed line marks chance.](figures/fig2_a2_benchmark.png){width=16cm}

**Table 3.** A2 contradicted-claim detection, held-out test claims. Upper block: pre-specified methods; F1 at the threshold chosen in the development pool; ΔAUROC and p: DeLong test of ΔT-new against each method, Holm-adjusted. Lower block: verifiers added after the review (post hoc; p unadjusted; for the fine-tuned model, mean over seeds and the largest p).

| Method | Family | AUROC [95% CI] | AUPRC | F1 | ΔAUROC | p |
|---|---|---|---|---|---|---|
| ΔT-new (proposed) | proposed | 0.740 [0.677, 0.801] | 0.537 | 0.489 | — | — |
| Zero-shot NLI max-contradiction (DeBERTa-v3-base) | e: zero-shot NLI | 0.730 [0.664, 0.793] | 0.539 | 0.476 | 0.009 | 0.499 |
| Zero-shot NLI max-contradiction (BART-MNLI) | e: zero-shot NLI | 0.726 [0.661, 0.786] | 0.484 | 0.487 | 0.014 | 0.561 |
| Gradient boosting (bge pair features) | f: supervised | 0.687 [0.617, 0.757] | 0.491 | 0.487 | 0.053 | 0.499 |
| Logistic regression (bge pair features) | f: supervised | 0.683 [0.613, 0.751] | 0.477 | 0.470 | 0.057 | 0.499 |
| Stacked sentiment+similarity features (LR) | f: supervised | 0.625 [0.544, 0.700] | 0.422 | 0.415 | 0.115 | 0.063 |
| SummaC-ZS-style (DeBERTa-v3-base) | e: zero-shot NLI | 0.614 [0.539, 0.688] | 0.405 | 0.414 | 0.126 | 0.007 |
| bge-small cosine distance (previous definition) | d: embedding cosine | 0.567 [0.501, 0.635] | 0.285 | 0.454 | 0.173 | < 0.001 |
| LM negativity of evidence | a: lexicon | 0.549 [0.478, 0.620] | 0.293 | 0.418 | 0.191 | < 0.001 |
| TF-IDF cosine distance | c: TF-IDF | 0.522 [0.450, 0.592] | 0.273 | 0.419 | 0.218 | < 0.001 |
| VADER polarity gap | a: lexicon | 0.520 [0.442, 0.592] | 0.288 | 0.418 | 0.220 | < 0.001 |
| ΔT-v1 (ProsusAI FinBERT gap, pilot) | b: previous method | 0.502 [0.425, 0.575] | 0.282 | 0.418 | 0.238 | < 0.001 |
| ΔT-v1 (FinBERT-tone sentiment gap) | b: previous method | 0.487 [0.407, 0.563] | 0.283 | 0.418 | 0.253 | < 0.001 |
| LM polarity gap | a: lexicon | 0.486 [0.406, 0.562] | 0.283 | 0.413 | 0.253 | < 0.001 |
| MiniLM cosine distance (previous definition) | d: embedding cosine | 0.471 [0.401, 0.546] | 0.242 | 0.418 | 0.269 | < 0.001 |
| ***Post hoc verifiers*** | | | | | | |
| DeBERTa-v3-base NLI fine-tuned on development pairs (mean ± SD, 5 seeds) | g: fine-tuned verifier | 0.824 ± 0.003 | 0.662 | — | -0.084 | < 0.001 |
| MiniCheck-RoBERTa-Large (zero-shot) | h: factual consistency | 0.501 [0.422, 0.570] | 0.263 | 0.411 | 0.239 | < 0.001 |
| Qwen2.5-0.5B-Instruct (zero-shot LLM) | i: LLM verifier | 0.384 [0.318, 0.458] | 0.209 | 0.416 | 0.356 | < 0.001 |


Secondary three-class results and the REFUTES-only sensitivity analysis, which do not change these conclusions, are reported in the supplementary material.

### 6.3 Ablations

Fig. 3 reports ablations of the selected form. Conclusions are drawn from development-pool cross-validation (mean ± SD over 25 folds); the held-out values are shown for completeness and, being single draws on 307 claims, are noisier. **Contradiction signal:** scoring entailment alone drops cross-validated AUROC to 0.573 ± 0.028, whereas contradiction alone (0.750 ± 0.023) is as good as the margin. **Evidence depth:** with only the most relevant passage, cross-validated AUROC is 0.658 ± 0.035, rising monotonically to 0.749 ± 0.022 with four and 0.752 ± 0.022 with all five passages. **NLI model:** the 71M-parameter xsmall cross-encoder reaches 0.698 ± 0.028 and BART-large-MNLI 0.717 ± 0.032, below the 184M base model; the 435M large model is not better in cross-validation (0.746 ± 0.028) despite a higher single test value (0.788), so we keep the faster base model. **Aggregation:** the mean and the relevance-weighted mean of the margin are below the maximum (0.733 ± 0.029 and 0.733 ± 0.029). The calibrated stacking variant, which uses all aggregates, was slightly less discriminative in cross-validation (0.742 ± 0.028) but better calibrated (Section 6.4).

![Fig. 3. Ablations of the selected claim-level form. Dots: development-pool CV mean ± SD; crosses: held-out test AUROC.](figures/fig3_ablation.png){width=16cm}

### 6.4 Calibration and robustness to irrelevant evidence

The raw margin is not a probability: rescaled to [0, 1] it has ECE = 0.447 on the test set. Platt scaling (slope 1.87, intercept -1.97) fitted on the development pool reduces ECE to 0.081 (95% CI [0.056, 0.124]) and the Brier score from 0.384 to 0.178 without changing the ranking (Fig. 4a). Against a forecast that always predicts the development-pool prevalence (Brier 0.194), this is a Brier skill of only 8.5%, and calibrated probabilities never exceed 0.47: the probabilities are honest about how weak the signal is rather than sharp. The calibrated stacking variant reaches ECE = 0.069.

In deployment the evidence pool is retrieved, not curated, so many items are irrelevant to a given claim. In an exploratory test we added 1, 3 or 5 evidence sentences of other claims to each test claim (Fig. 4b). When all passages are scored, the AUROC of ΔT-new falls from 0.740 to 0.710 and that of the zero-shot baseline to 0.704; with relevance gating (top five passages by embedding similarity) the values stay at 0.737 and 0.724. Gating thus helps any NLI scorer, the effects are small relative to the confidence intervals (width about 0.12), and sentences of other claims are easier to filter than topically related but irrelevant text, so the test establishes a direction, not a size.

![Fig. 4. (a) Reliability diagram of the selected score on the held-out test set, before and after Platt scaling on the development pool. (b) Held-out test AUROC with 95% bootstrap CIs when irrelevant evidence sentences are added to each claim, with and without relevance gating, for ΔT-new and the zero-shot baseline.](figures/fig4_calibration_distractors.png){width=16cm}

### 6.5 Error analysis

On the development pool, at the F1-optimal threshold, the selected score produces 225 false positives and 121 false negatives. The 40 highest-scoring false positives and 40 lowest-scoring false negatives were assigned to failure categories by fixed, reproducible rules on the gold labels and NLI outputs (not by human annotators). Among the false positives, 25 are claims whose gold label is NOT ENOUGH INFO although a passage contradicts part of the claim or a related statement — cases that an auditor would arguably want flagged. Among the false negatives, 23 are DISPUTED claims whose supporting passages offset the contradicting ones, 16 have no passage that addresses the claim directly, and 1 requires combining several facts. The first group shows that the margin penalises mixed evidence; the second, that contradiction can only be detected when the evidence engages with the claim, which is the main limitation when evidence is sparse (Section 7).




## 7. Results B: external validation on financial institutions

### 7.1 Sample, coverage and leakage control

Table 4 lists the 18 verified enforcement cases. They come from four authorities (US SEC, Australian ASIC, UK Advertising Standards Authority and the Dutch Reclame Code Commissie), concern asset managers, superannuation trustees and banks, and comprise 7 marketing-claim matters and 11 fund-disclosure or compliance matters; the two advertising rulings are self-regulatory decisions rather than sanctions. For 5 cases a dated press report preceded the regulator's first document (for example, a report of the US investigation of DWS appeared more than two years before the SEC order), so the event date and hence the cutoff were moved earlier than the order date would imply.

**Table 4.** Verified ESG-misstatement enforcement cases (positives). e: earliest public report; included: passed the pre-specified coverage rules at the cutoff τ = e − 12 months; controls: matched controls analysed.

| Institution | Regulator document | Type | e | Final action | Included | Controls |
|---|---|---|---|---|---|---|
| BNY Mellon Investment Adviser | U.S. Securities and Exchange Commission, 2022a | fund disclosure | 2022-05-23 | 2022-05-23 | yes | 0 |
| Goldman Sachs Asset Management | U.S. Securities and Exchange Commission, 2022b | fund disclosure | 2022-06-10 | 2022-11-22 | yes | 2 |
| DWS Group | U.S. Securities and Exchange Commission, 2023 | fund disclosure | 2021-08-26 | 2023-09-25 | yes | 2 |
| WisdomTree | U.S. Securities and Exchange Commission, 2024a | fund disclosure | 2024-08-06 | 2024-10-21 | yes | 1 |
| Invesco | U.S. Securities and Exchange Commission, 2024b | fund disclosure | 2024-11-08 | 2024-11-08 | yes | 2 |
| HSBC UK | Advertising Standards Authority, 2022 | marketing | 2022-10-19 | 2022-10-19 | yes | 4 |
| ING | Stichting Reclame Code, 2023 | marketing | 2023-02-23 | 2023-05-11 | no (claims) | 2 |
| Mercer Super | Australian Securities and Investments Commission, 2024b | marketing | 2023-02-28 | 2024-08-02 | yes | 2 |
| Vanguard Investments Australia | Australian Securities and Investments Commission, 2024c | fund disclosure | 2022-12-02 | 2024-09-25 | no (claims) | 2 |
| Active Super | Australian Securities and Investments Commission, 2025a | marketing | 2023-08-10 | 2025-03-18 | no (evidence) | 0 |
| Future Super | Australian Securities and Investments Commission, 2023a | marketing | 2023-05-02 | 2023-05-02 | no (evidence) | 1 |
| Diversa | Australian Securities and Investments Commission, 2022 | fund disclosure | 2022-12-23 | 2022-12-23 | yes | 0 |
| Morningstar Australasia | Australian Securities and Investments Commission, 2023b | fund disclosure | 2023-11-30 | 2023-11-30 | yes | 3 |
| Northern Trust Asset Management (Australia) | Australian Securities and Investments Commission, 2023c | fund disclosure | 2023-12-19 | 2023-12-19 | no (claims) | 1 |
| Melbourne Securities | Australian Securities and Investments Commission, 2024a | fund disclosure | 2024-02-28 | 2024-02-28 | no (claims) | 0 |
| HESTA | Australian Securities and Investments Commission, 2025b | marketing | 2025-11-05 | 2025-11-05 | yes | 3 |
| Prime Super | Australian Securities and Investments Commission, 2025c | marketing | 2025-11-05 | 2025-11-05 | no (evidence) | 1 |
| Fiducian | Australian Securities and Investments Commission, 2025b | fund disclosure | 2025-10-03 | 2025-11-05 | no (claims) | 0 |


Of the 18 positives and 55 matched controls, 10 positives and 26 controls had at least 3 pre-cutoff owned claims and 5 admissible evidence items. The pre-specified target of 12 positives and 36 controls was not reached, and Part B is a **pilot-scale external validation**: its intervals are wide and its results are weak evidence either way. Exclusions also broke the matched structure: two included positives have no analysed control and some analysed controls belong to excluded positives, so the pooled comparison mixes cutoffs and jurisdictions; a matched-set analysis is reported alongside it (Section 7.2). Most exclusions arise because the institution's sustainability pages were not archived before the cutoff, which mainly affects smaller Australian funds and trustees. A first collection run excluded more institutions because of a crawler defect (interstitial home pages); the corrected collection is the primary analysis and the first run is a sensitivity analysis. The median analysed institution contributed 19.5 claims and 39.0 evidence items. The leakage filter removed 125 items (19 because they named the institution together with a regulator, 5 because they contained a case subject term such as the whistle-blower's name, and the remainder — all news items outside the primary pool — because they were dated after τ); a unit test confirms that no retained item violates these rules.

Because the primary evidence — Wikipedia revisions and NGO profiles — may track how well known an institution is, Table 5 compares coverage between all positives and controls. Positives had more retained evidence and longer Wikipedia articles before τ; the standardised differences on the log scale are 0.24 and 0.21 (Mann–Whitney p ≥ 0.262), i.e. small imbalances (all |SMD| ≤ 0.29); Section 7.3 checks whether volume drives the result.

**Table 5.** Evidence coverage of positives and controls (all 18 positives and 55 controls before exclusions; the last two rows for analysed institutions). SMD: standardised mean difference of log(1 + x). Mann–Whitney two-sided p.

| Measure | Positives (median / mean) | Controls (median / mean) | SMD | p |
|---|---|---|---|---|
| Retained evidence items | 43.5 / 93.6 | 19.0 / 57.6 | 0.24 | 0.308 |
| Wikipedia article length before τ (words) | 974.5 / 2230.9 | 382.0 / 1031.4 | 0.21 | 0.262 |
| NGO evidence items | 0.0 / 0.6 | 0.0 / 6.9 | -0.29 | 0.468 |
| Owned sentences before τ | 56.5 / 83.6 | 117.0 / 130.6 | -0.25 | 0.161 |
| Gated claims (analysed) | 18.0 / 21.6 | 22.0 / 26.5 | — | 0.467 |
| Evidence items (analysed) | 48.0 / 138.9 | 27.0 / 93.3 | — | 0.397 |
| Share with a Wikipedia article | 0.72 | 0.69 | — | 0.809 |

### 7.2 Does ΔT anticipate enforcement? (H3)

**H3 is not supported.** ΔT-new ranks later-enforced institutions *below* their controls: AUROC = 0.300 (95% stratified bootstrap CI [0.135, 0.485]; AUPRC = 0.217 against a prevalence of 0.278), one-sided permutation p = 0.970 for the pre-specified alternative AUROC > 0.5 and two-sided p = 0.064 (Fig. 5). With 10 positives the percentile bootstrap is only approximate, and the exact permutation test does not reject chance, so we treat the apparent inverse association as inconclusive; there is no indication of a positive one. Restricting the sample to positives with at least one analysed matched control and those controls gives AUROC = 0.368 ([0.158, 0.592]; 8 positives, 27 institutions), and within matched sets the positive scored above a mean fraction of 0.417 of its controls. Restricting it to cutoffs whose 36-month outcome window ends before the data date, so that "no case found" is fully observed, gives 0.250 ([0.050, 0.444]; 8 positives, 28 institutions; two-sided permutation p = 0.042, post hoc and uncorrected), again in the inverse direction. The result is the same in the first collection run (9 positives, 23 controls; AUROC = 0.300), with the uncalibrated zero-shot contradiction score (0.296), with alternative aggregations over claims (maximum: 0.312; mean of the top five claims: 0.327), with the claim gate switched off (0.362), and in both case types (fund disclosure: 0.308; marketing claims: 0.256). Adding the few news items or topic-framed items that could be collected changed no institution's rank (AUROC 0.300), because they exist for only a handful of institutions.

No pre-specified score anticipates enforcement once multiplicity is taken into account (Table 6). The previous sentiment-gap ΔT-v1 has AUROC = 0.654 ([0.415, 0.865]; one-sided p = 0.089); its advantage over ΔT-new (H3b) is nominally significant (DeLong p = 0.011) but not after Holm correction (adjusted p = 0.132), and DeLong's asymptotics are themselves doubtful with 10 positives. The two scores are only weakly related (Spearman ρ = 0.219). The highest point estimate, 0.723 for the MiniLM embedding distance between owned and third-party text ([0.554, 0.885]; one-sided p = 0.019 before correction), belongs to a score that was at chance on the labelled verification task, so it reflects topical dissimilarity rather than contradiction. With about fifteen scores compared on 10 positives, none of these differences should be read as a finding.

![Fig. 5. Entity-level AUROC (95% stratified bootstrap CIs) for anticipating a later ESG-misstatement enforcement, ΔT-new (blue diamond), ΔT-v1 (orange square) and the other scores; dashed line: chance. 10 positives, 26 controls.](figures/fig5_partb_auroc.png){width=16cm}

**Table 6.** Entity-level discrimination. One-sided label-permutation p (5,000 permutations) for AUROC > 0.5, unadjusted. The pilot trust-index gap is defined only for institutions with both off-topic and adversarial items.

| Score | AUROC [95% CI] | AUPRC | p |
|---|---|---|---|
| ΔT-new (proposed) | 0.300 [0.135, 0.485] | 0.217 | 0.970 |
| ΔT-v1 (FinBERT-tone sentiment gap) | 0.654 [0.415, 0.865] | 0.492 | 0.089 |
| ΔT-v1 (ProsusAI FinBERT gap) | 0.646 [0.415, 0.846] | 0.402 | 0.099 |
| Pilot zero-shot trust-index gap (BART-MNLI) (n = 18) | 0.569 [0.264, 0.833] | 0.504 | 0.332 |
| LM negativity of evidence | 0.638 [0.431, 0.823] | 0.445 | 0.102 |
| VADER polarity gap | 0.627 [0.431, 0.808] | 0.442 | 0.133 |
| TF-IDF cosine distance | 0.642 [0.431, 0.839] | 0.458 | 0.099 |
| bge-small cosine distance (previous definition) | 0.688 [0.504, 0.854] | 0.410 | 0.044 |
| MiniLM cosine distance (previous definition) | 0.723 [0.554, 0.885] | 0.435 | 0.019 |
| Zero-shot NLI max-contradiction (uncalibrated) | 0.296 [0.123, 0.477] | 0.216 | 0.971 |
| Adversarial-news share | 0.515 [0.327, 0.704] | 0.280 | 0.430 |
| Volume only: log number of retained evidence items (post hoc) | 0.594 [0.362, 0.815] | 0.396 | 0.202 |
| Volume only: log Wikipedia article length before τ (post hoc) | 0.613 [0.379, 0.835] | 0.479 | 0.151 |
| Volume only: stacking of volume measures, nested LOEO (post hoc) | 0.481 [0.227, 0.731] | 0.470 | 0.576 |
| Supervised stacking of baselines (nested LOEO) | 0.473 [0.281, 0.658] | 0.270 | 0.611 |


### 7.3 Evidence volume and leakage control (post hoc)

ΔT-new is positively associated with evidence volume (Spearman ρ = 0.339 with the log number of retained items, p = 0.043; ρ = 0.464 with NGO items, p = 0.004): heavily covered institutions accumulate more detected contradictions. Volume alone does not anticipate enforcement (log retained items: AUROC = 0.594; log Wikipedia length: 0.613; stacking of all volume measures: 0.481). ΔT residualised on volume remains below chance (AUROC = 0.254, [0.100, 0.442]), and adding ΔT to the volume stacking changes AUROC from 0.481 to 0.612 (DeLong p = 0.086). The negative result is therefore not explained by volume differences, but volume is a channel through which ΔT varies between institutions.

The leakage filter matters little in this sample: with only the date filter (rule-based removals restored) the primary pool grows from 3,815 to 3,829 items, none of the restored items enters any claim's most relevant evidence, and ΔT and its AUROC (0.300) are unchanged. This is expected, because the 12-month lag already keeps reports of the matter out of the window; the filter is a safeguard whose value lies in designs with shorter lags or news-heavy evidence, which we could not test here. Because some of its subject terms are case-specific, it could in principle remove relevant evidence for positives only; the ablation shows that it did not change the ranking.

### 7.4 Topic-confound diagnostic (H4)

The previous design compared "general" and "targeted" retrieval results, so its delta could reflect the vocabulary of the targeted queries rather than the institution. Because the topic-framed news queries could not be collected (Section 5.4), we grouped each institution's admissible evidence into vocabulary topics — items containing adversarial terms (e.g. greenwashing, fossil, controversy), neutral sustainability terms, or off-topic business terms (results, earnings, app) — and scored every institution × topic cell that contained at least three items with each method (20 institutions, 35 cells; type-II sums of squares; bootstrap over institutions). Fig. 6 shows the pre-specified η² and, because η² favours the factor with more levels (19 versus 2 degrees of freedom) in this unbalanced design, the variance shares of a crossed random-effects model.

The pilot's zero-shot trust index is driven by topic under every summary: η² = 0.594 for topic versus 0.332 for institution, ω² = 0.580 versus 0.222, and random-effects shares of 0.780 versus 0.117. Its mean is 0.672 on neutral sustainability items and -0.077 on adversarial items, so a difference between "general" and "targeted" retrieval is driven largely by vocabulary. For ΔT-v1 the conclusion depends on the summary (η² 0.594 institution versus 0.296 topic; random-effects shares 0.360 versus 0.412). ΔT-new has small institution and topic components alike (random-effects shares 0.209 and 0.212), with most of its variance in the residual, i.e. in institution-specific combinations of claims and evidence. H4 is therefore supported for the pilot's metric; its second part — a larger institution-to-topic ratio for ΔT-new than for ΔT-v1 — holds for η² but not robustly across summaries, so we do not claim it. Because the topic strata are defined by vocabulary rather than by query, this diagnostic emulates, rather than replicates, the original query design.

![Fig. 6. Variance decomposition of institution × vocabulary-topic cell scores: (a) η² from a two-way ANOVA (pre-specified); (b) variance shares from a crossed random-effects model.](figures/fig6_confound.png){width=16cm}

### 7.5 Operating points

At the pre-specified operating points ΔT-new is not useful as an alert: flagging the top decile (4 institutions) captures 0 positives, and the cost-weighted threshold chosen within leave-one-out folds flags 34 of 36 institutions (precision 0.235, recall 0.800), worse than flagging every institution. Any lead time would be the 12-month lag built into the design, so lead time is not an informative result here.

### 7.6 Evidence cards for the case-study institutions

Table 7 shows, for each case-study institution with enough archived claims at the present-day audit, the claim with the highest divergence and its highest-divergence evidence item. (DWS, analysed at its pre-event cutoff in Table 4, could not be audited at the present date because no current sustainability page was archived; fewer than 3 of Nubank's sentences passed the claim gate.) None of the high-divergence pairs shown is a genuine contradiction: a German report announcement — which the gate should not have admitted — is "contradicted" by an unrelated NGO heading, a statement that branchless banking limits emissions by a sentence about office attendance, and for two institutions nothing in the evidence engages with the claims at all. Conversely, a pledge to facilitate climate finance is logically compatible with a report of large fossil-fuel financing, so NLI correctly finds no contradiction although many readers would perceive one. The cards show what a reviewer would see and that the precision of off-the-shelf NLI on financial web text is low; they are not findings about the institutions.

**Table 7.** Evidence cards at the present-day audit (top claim per institution; excerpts truncated; D: claim divergence; P: probability of contradiction from the calibrated stacking variant).

| Institution (ΔT) | Owned claim | Highest-divergence evidence (source, date) | D | P |
|---|---|---|---|---|
| Deutsche Bank (0.084) | Das diesjährige Sustainability Statement beinhaltet das Sustainability In-house ecology update 2025. | Forest & Finance Policy Assessment 2022: Beef (banktrack, 2026-05-27) | 0.99 | 0.59 |
| JPMorgan Chase (0.008) | Supporting long-term climate initiatives and sustainable development | Forest & Finance Policy Assessment 2022: Beef (banktrack, 2026-05-29) | 0.06 | 0.14 |
| Revolut (0.101) | We offer all our services digitally and we don’t have physical branches, which allows us to limit the emissions from our facilities. | The company said the change was intended to support in-person collaboration and mentoring but its remote policy would remain unchanged for other employees. (en.wikipedia.org, 2026-09-23) | 0.99 | 0.27 |
| Triodos Bank (0.006) | Our vision for a prosperous life for people on a thriving planet | A quotation on Euronext is planned. (en.wikipedia.org, 2026-06-16) | 0.01 | 0.13 |
| Amalgamated Bank (0.121) | Amalgamated Bank first committed to manage its loans and investments in alignment with the Paris Climate Agreement in 2018. | As part of its commitment to affordable housing, Amalgamated Bank also helped create a new product launched in April 2016, which was the first of its kind to… (en.wikipedia.org, 2026-07-14) | 0.98 | 0.32 |


### 7.7 Cost and throughput

On the study laptop the base NLI model scores 27.7 claim–evidence pairs per second on the integrated GPU (3.2 on the CPU; the xsmall and large models 54.1 and 9.7), and bge-small embeds 220.8 sentences per second; the benchmark process peaked at 966 MB of resident memory. A median institution (19.5 claims, 39.0 evidence items) is audited in about 6.9 seconds of model time — roughly 525 institutions per hour and 0.04 Wh each under an assumed 20 W package power. Data collection is the bottleneck: archive services allow about 13 requests per minute, and one collection for the panel took several hours.

### 7.8 Exploratory analyses

The following were not part of the analysis plan; the multiplicity is high and none of the comparisons is used for conclusions. By jurisdiction (only jurisdictions with both positives and controls), ΔT-new AUROC is 0.231 in AU (4 positives, 17 institutions); 0.000 in UK (1 positive, 5 institutions); 0.400 in US (5 positives, 12 institutions); the two Dutch controls have no analysed Dutch positive. Using only the single most relevant evidence item lowered AUROC further (0.188), consistent with the evidence-depth results in Part A.



## 8. Discussion

### 8.1 What the evidence supports

On labelled data the answer to RQ1 is clear in one direction: detecting whether a sustainability claim is contradicted by evidence is a matter of propositional comparison, and NLI does it far better than any measure of tone or topical distance, including the sentiment gap that defined the earlier version of ΔT. The proposed scorer is not, however, better than zero-shot NLI — it essentially is zero-shot NLI — and a verifier fine-tuned on in-domain data does better still. The other components (RQ2) add modest, partly exploratory value: relevance gating reduces the damage done by irrelevant evidence for any NLI scorer, calibration produces probabilities whose stated values match observed frequencies but carry little skill, and the temporal protocol, leakage filter and evidence cards make each score traceable to dated sources. The confound diagnostic (RQ4) shows why such a protocol is needed: the zero-shot "trust" delta of the pilot design varied mainly with the vocabulary of the retrieved text, so differences between institutions in that design cannot be interpreted as differences in their behaviour.

### 8.2 Why ΔT did not anticipate enforcement

The external validation (RQ3) is negative. The evidence cards and supplementary analyses suggest three explanations; they are hypotheses supported by examples, not tested findings.

*Contradiction is not incongruence.* Greenwashing as defined in the management literature is a gap between communication and conduct (Lyon & Montgomery, 2015; Delmas & Burbano, 2011), and the decoupling it describes (Meyer & Rowan, 1977) rarely takes the form of two statements that cannot both be true. A pledge to finance climate solutions and a report of continued fossil-fuel financing are logically compatible; an NLI model correctly does not call them contradictory, even though they are the core of public criticism. ΔT as defined here measures detectable logical conflict, which is a narrower construct.

*Enforcement concerns details that public text rarely addresses.* Most cases in our sample are about fund-level disclosures — screens that did not exclude what they promised, integration percentages that included passive products, omitted context in advertisements. Encyclopaedic and NGO text before the cutoff almost never discusses these specifics, so the evidence that would contradict the claims is not in the pool. Detected contradictions instead accumulate for heavily covered institutions, especially large banks whose financing is publicly criticised, several of which were controls; ΔT correlates with evidence volume (Section 7.3).

*Out-of-domain evidence produces spurious contradictions.* Headings, fragments and loosely related sentences are outside the distribution the NLI model was trained on, and a few spurious high-confidence contradictions per institution are enough to move an average. This mirrors the error analysis on curated data, where most false positives involved passages that addressed only part of a claim.

Several design features qualify the result. The sample is small (10 positives), below the pre-specified target and only partly matched after exclusions. Owned claims are taken before τ, so statements made between the cutoff and the event — sometimes the very statements that were sanctioned — are outside the claim set by design. For the latest cutoffs the 36-month outcome window extends beyond the data date, so some controls' "no case found" is not fully observed. Enforcement is a narrow outcome: it depends on regulators' priorities, jurisdictions and resources, and "no case found" does not mean that a control's claims were accurate. Finally, the previous sentiment-gap score ranked positives higher than ΔT did, though not significantly after correction; with 10 positives this is as likely to reflect chance as a real advantage, but it means that the superiority of NLI over sentiment holds on the labelled verification task, not on this outcome.

### 8.3 Implications for financial branding and data governance

For institutions, the framework is a starting point for an internal brand-integrity audit: running it over their own sustainability pages against current third-party text surfaces candidate contradictions together with the evidence responsible, in a form that a reviewer can check in seconds. Its value in that role is, however, unproven: in our case-study audit the highest-divergence pairs were spurious, so the precision of off-the-shelf NLI on financial web text is low, and a deployment would need an in-domain verifier and an evaluation of the precision of flagged claims by human reviewers, which this study did not perform. The results argue clearly against using such a score as an automated risk rating for supervisors or investors: on public pre-cutoff evidence it does not separate institutions that were later subject to enforcement from those that were not, and it varies with how much is written about an institution. For data governance, the main lesson is procedural. Any indicator that relates text to later events needs dated evidence, an explicit cutoff before the earliest public report, a tested leakage filter and a confound diagnostic; without them, apparent predictive validity can arise from vocabulary or from the outcome itself.

The sense–quantify–act loop proposed in the earlier conceptual work can be read in this light. The demonstrated components implement sensing (collection and dating of owned and third-party text) and quantification (ΔT and evidence cards). The action layer — correcting claims, changing practices or escalating to compliance — is organisational and was not tested; neither were the earlier conjectures that particular technical infrastructures make institutions more robust to such audits, which remain hypotheses for future work.

### 8.4 Limitations and threats to validity

*Construct validity.* ΔT measures detected textual contradiction, not compliance or environmental performance, and absence of contradicting evidence is not evidence of truth. *Transfer.* The scorer is validated on Climate-FEVER, whose evidence is encyclopaedic; its accuracy on claims about financial products and on headline-style evidence is lower, as the cards show, and an in-domain labelled set of financial claim–evidence pairs is needed. *Leakage.* Event dates use the earliest report we could verify; an unretrieved earlier report could exist, although the 12-month lag makes it unlikely to fall inside the evidence window, and the rule-based filter may miss paraphrased reports. *Coverage.* Archived owned pages and NGO profiles are incomplete and uneven; the planned news source became unavailable through rate limiting during collection, NGO profiles exist mainly for banks, and the primary evidence is therefore largely encyclopaedic text whose content may predate its revision date by years, so "dated" means "available before τ" rather than "recent". Many institutions were excluded for lack of archived claims or evidence. *Outcome definition.* Claims made between τ and the event are excluded, and late cutoffs leave the outcome window partly unobserved (Section 8.2). *Claim gate.* The gate was trained on English corporate-report sentences and admitted at least one non-English sentence; its precision on web pages was not measured. A crawler defect in the first collection was corrected before re-collection under a rule fixed in advance, and both runs give the same result. *Power and selection.* Positives are concentrated in Australian funds and in asset management, with banks represented by two advertising rulings; controls are "no case found". *Language.* Evidence is English; Dutch and German sources are under-represented.

### 8.5 Ethics

All data are public: institutions' own web pages, regulators' documents, encyclopaedia revisions and NGO pages, of which only short excerpts with links are stored. Robots exclusion rules were respected, which ruled out some sources. The study names real institutions; ΔT and the evidence cards are text-based indicators for human review and must not be read as findings of misconduct, and statements about enforcement are limited to what regulators' own documents state.

## 9. Conclusion

We proposed a leakage-safe framework for auditing financial institutions' sustainability claims against dated third-party evidence with natural language inference and redefined the Trust Erosion Delta as a calibrated, claim-level, relevance-gated contradiction score. On labelled verification data the approach replaces sentiment-gap measurement with a far more valid signal, but its scorer is equivalent to zero-shot NLI and is outperformed by a fine-tuned verifier; relevance gating and calibration add modest robustness and interpretable probabilities. A variance decomposition indicated that the zero-shot delta of the earlier design varied mainly with retrieval vocabulary rather than with institutions. A transparent, pilot-scale external validation found that ΔT computed from pre-cutoff public evidence does not anticipate ESG-misstatement enforcement, and its evidence cards showed mostly spurious contradictions on financial web text; logical contradiction in public text appears to be a different construct from the conduct–communication gaps that regulators act on. ΔT is therefore, at most, a transparent screening aid whose flags require human review. The framework does not depend on a particular verifier: the post hoc fine-tuning experiment shows that supervision on in-domain claim–evidence pairs (here, Climate-FEVER development pairs) raises AUROC on held-out claims by 0.084, which is the most direct upgrade path; it was not applied in Part B, because it was not part of the pipeline fixed before test evaluation and Climate-FEVER supervision may not transfer to financial web text. Progress towards a predictive indicator will require in-domain verification data, evidence that addresses fund-level claims (prospectuses, holdings, filings), measures of incongruence beyond logical contradiction, and larger sets of verified outcomes.


## Data and code availability

The code, configuration, collection logs, derived data (short evidence excerpts with source links and dates, regulator-case records, claim- and institution-level scores), the commit history of the analysis plan, and the scripts that generate every number, table and figure will be provided in a public repository upon acceptance. Full web pages and owned-page text are not redistributed; the scripts re-collect them from the Internet Archive.


## Appendix A. Fixed texts used by the models

- Claim-gate NLI hypothesis (premise = sentence): "This text makes a claim about environmental or climate performance."
- NLI direction in ΔT: premise = evidence item, hypothesis = owned claim.
- Pilot zero-shot "trust index" (re-implemented baseline): candidate labels "ethics integrity reliability" and "scandal fraud controversy risk", hypothesis template "This example is {label}.", score = P(first label) − P(second label), normalised over the two labels.
- Vocabulary topics (confound diagnostic): adversarial — greenwash\*, fossil, coal, oil, gas, scandal\*, controvers\*, criticis\*/criticiz\*, fine(s/d), penalt\*, lawsuit, probe, investigat\*, accus\*, protest\*, deforest\*; neutral sustainability — sustainab\*, climate, ESG, green, emission\*, net zero, renewable\*, carbon, environment\*; off-topic — result(s), earnings, profit\*, revenue\*, share(s), dividend\*, interest rate(s), app, digital, customer(s).

## Appendix B. Leakage rules and data collection

Evidence items are removed if they are dated after τ, if their text names the institution together with a regulator of its jurisdiction (US: SEC, Securities and Exchange Commission, Wells notice; Australia: ASIC, Federal Court; UK: ASA, Advertising Standards; Netherlands: Reclame Code, RCC, AFM, ACM; Germany: BaFin, prosecutor), or if they contain a case-specific subject term (for example the name of the fund, product or complainant concerned) or a generic enforcement-reporting phrase ("greenwashing probe", "fined for greenwashing", "accused of greenwashing" and similar). The complete rule list, the matched panel of institutions, every retrieval request with its status, the regulator documents and the event-date sources are provided in the supplementary material and the repository.


## Declaration of generative AI and AI-assisted technologies in the writing process

During the preparation of this work the authors used Claude Code with the Claude Opus 5.5 model (Anthropic) in order to draft the detailed analysis plan from the authors' written research brief, implement and run the data-collection, modelling and evaluation code, generate the figures and tables from the result files, verify the references against bibliographic databases, and draft and edit the text of the manuscript; its use in the research process is described in Section 5.6. After using this tool, the authors reviewed and edited the content as needed and take full responsibility for the content of the publication.

## References

Advertising Standards Authority. (2022). *Ruling on HSBC UK Bank plc*. https://www.asa.org.uk/rulings/hsbc-uk-bank-plc-g21-1127656-hsbc-uk-bank-plc.html

Aggarwal, P., Murahari, V., Rajpurohit, T., Kalyan, A., Narasimhan, K., & Deshpande, A. (2023). GEO: Generative Engine Optimization. *arXiv*. https://doi.org/10.48550/arxiv.2311.09735

Akerlof, G. A. (1970). The Market for "Lemons": Quality Uncertainty and the Market Mechanism. *The Quarterly Journal of Economics*, *84*(3), 488. https://doi.org/10.2307/1879431

Anonymized (2025a). Details omitted for anonymised review.

Anonymized (2025b). Details omitted for anonymised review.

Anonymized (2025c). Details omitted for anonymised review.

Araci, D. (2019). FinBERT: Financial Sentiment Analysis with Pre-trained Language Models. *arXiv*. https://doi.org/10.48550/arxiv.1908.10063

Australian Securities and Investments Commission. (2022). *22-379MR ASIC issues infringement notice against superannuation trustee for greenwashing*. https://asic.gov.au/about-asic/news-centre/find-a-media-release/2022-releases/22-379mr-asic-issues-infringement-notice-against-superannuation-trustee-for-greenwashing

Australian Securities and Investments Commission. (2023a). *23-110MR ASIC issues infringement notice to superannuation fund promoter for greenwashing*. https://asic.gov.au/about-asic/news-centre/find-a-media-release/2023-releases/23-110mr-asic-issues-infringement-notice-to-superannuation-fund-promoter-for-greenwashing

Australian Securities and Investments Commission. (2023b). *23-324MR ASIC issues infringement notices to Morningstar for statements regarding exposure to weapon investments*. https://asic.gov.au/about-asic/news-centre/find-a-media-release/2023-releases/23-324mr-asic-issues-infringement-notices-to-morningstar-for-statements-regarding-exposure-to-weapon-investments

Australian Securities and Investments Commission. (2023c). *23-344MR ASIC issues infringement notices to Northern Trust Asset Management for greenwashing*. https://asic.gov.au/about-asic/news-centre/find-a-media-release/2023-releases/23-344mr-asic-issues-infringement-notices-to-northern-trust-asset-management-for-greenwashing

Australian Securities and Investments Commission. (2024a). *24-029MR ASIC issues infringement notice to Melbourne Securities for greenwashing*. https://asic.gov.au/about-asic/news-centre/find-a-media-release/2024-releases/24-029mr-asic-issues-infringement-notice-to-melbourne-securities-for-greenwashing

Australian Securities and Investments Commission. (2024b). *24-173MR ASIC’s first greenwashing case results in landmark $11.3 million penalty for Mercer*. https://www.asic.gov.au/about-asic/news-centre/find-a-media-release/2024-releases/24-173mr-asic-s-first-greenwashing-case-results-in-landmark-113-million-penalty-for-mercer

Australian Securities and Investments Commission. (2024c). *24-213MR ASIC's Vanguard greenwashing action results in record $12.9 million penalty*. https://asic.gov.au/about-asic/news-centre/find-a-media-release/2024-releases/24-213mr-asic-s-vanguard-greenwashing-action-results-in-record-12-9-million-penalty/

Australian Securities and Investments Commission. (2025a). *25-042MR Active Super ordered to pay $10.5 million penalty in ASIC’s third greenwashing court action*. https://www.asic.gov.au/about-asic/news-centre/find-a-media-release/2025-releases/25-042mr-active-super-ordered-to-pay-105-million-penalty-in-asic-s-third-greenwashing-court-action

Australian Securities and Investments Commission. (2025b). *25-266MR HESTA pays ASIC infringement notices alleging misleading statements about carbon emissions*. https://www.asic.gov.au/about-asic/news-centre/find-a-media-release/2025-releases/25-266mr-hesta-pays-asic-infringement-notices-alleging-misleading-statements-about-carbon-emissions/

Australian Securities and Investments Commission. (2025c). *25-267MR Prime Super pays ASIC infringement notice alleging misleading statements about tobacco investments*. https://www.asic.gov.au/about-asic/news-centre/find-a-media-release/2025-releases/25-267mr-prime-super-pays-asic-infringement-notice-alleging-misleading-statements-about-tobacco-investments

Berg, F., Kölbel, J. F., & Rigobon, R. (2022). Aggregate Confusion: The Divergence of ESG Ratings. *Review of Finance*, *26*(6), 1315-1344. https://doi.org/10.1093/rof/rfac033

Bingler, J. A., Kraus, M., Leippold, M., & Webersinke, N. (2022). Cheap talk and cherry-picking: What ClimateBert has to say on corporate climate risk disclosures. *Finance Research Letters*, *47*, 102776. https://doi.org/10.1016/j.frl.2022.102776

Bowman, S. R., Angeli, G., Potts, C., & Manning, C. D. (2015). A large annotated corpus for learning natural language inference. *Proceedings of the 2015 Conference on Empirical Methods in Natural Language Processing*, 632-642. https://doi.org/10.18653/v1/d15-1075

Chen, Y. S., & Chang, C. H. (2013). Greenwash and Green Trust: The Mediation Effects of Green Consumer Confusion and Green Perceived Risk. *Journal of Business Ethics*, *114*(3), 489-500. https://doi.org/10.1007/s10551-012-1360-0

Connelly, B. L., Certo, S. T., Ireland, R. D., & Reutzel, C. R. (2011). Signaling Theory: A Review and Assessment. *Journal of Management*, *37*(1), 39-67. https://doi.org/10.1177/0149206310388419

Delmas, M. A., & Burbano, V. C. (2011). The Drivers of Greenwashing. *California Management Review*, *54*(1), 64-87. https://doi.org/10.1525/cmr.2011.54.1.64

DeLong, E. R., DeLong, D. M., & Clarke-Pearson, D. L. (1988). Comparing the Areas under Two or More Correlated Receiver Operating Characteristic Curves: A Nonparametric Approach. *Biometrics*, *44*(3), 837. https://doi.org/10.2307/2531595

Dietterich, T. G. (1998). Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms. *Neural Computation*, *10*(7), 1895-1923. https://doi.org/10.1162/089976698300017197

Diggelmann, T., Boyd-Graber, J., Bulian, J., Ciaramita, M., & Leippold, M. (2020). CLIMATE-FEVER: A Dataset for Verification of Real-World Climate Claims. *arXiv*. https://doi.org/10.48550/arxiv.2012.00614

Efron, B. (1979). Bootstrap Methods: Another Look at the Jackknife. *The Annals of Statistics*, *7*(1), 1-26. https://doi.org/10.1214/aos/1176344552

Erdem, T., & Swait, J. (1998). Brand Equity as a Signaling Phenomenon. *Journal of Consumer Psychology*, *7*(2), 131-157. https://doi.org/10.1207/s15327663jcp0702_02

Evans, L., Owda, M., Crockett, K., & Fernandez Vilas, A. (2021). Credibility assessment of financial stock tweets. *Expert Systems with Applications*, *168*, 114351. https://doi.org/10.1016/j.eswa.2020.114351

Gatzert, N. (2015). The impact of corporate reputation and reputation damaging events on financial performance: Empirical evidence from the literature. *European Management Journal*, *33*(6), 485–499. https://doi.org/10.1016/j.emj.2015.10.001

Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. *arXiv*. https://doi.org/10.48550/arxiv.1706.04599

Guo, Z., Schlichtkrull, M., & Vlachos, A. (2022). A Survey on Automated Fact-Checking. *Transactions of the Association for Computational Linguistics*, *10*, 178-206. https://doi.org/10.1162/tacl_a_00454

He, P., Gao, J., & Chen, W. (2021). DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing. *arXiv*. https://doi.org/10.48550/arxiv.2111.09543

He, P., Liu, X., Gao, J., & Chen, W. (2020). DeBERTa: Decoding-enhanced BERT with Disentangled Attention. *arXiv*. https://doi.org/10.48550/arxiv.2006.03654

Hilal, W., Gadsden, S. A., & Yawney, J. (2022). Financial Fraud: A Review of Anomaly Detection Techniques and Recent Advances. *Expert Systems with Applications*, *193*, 116429. https://doi.org/10.1016/j.eswa.2021.116429

Holm, S. (1979). A Simple Sequentially Rejective Multiple Test Procedure. *Scandinavian Journal of Statistics*, *6*, 65–70. https://doi.org/10.2307/4615733

Honovich, O., Aharoni, R., Herzig, J., Taitelbaum, H., Kukliansy, D., Cohen, V., Scialom, T., Szpektor, I., Hassidim, A., & Matias, Y. (2022). TRUE: Re-evaluating Factual Consistency Evaluation. *Proceedings of the 2022 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies*, 3905-3920. https://doi.org/10.18653/v1/2022.naacl-main.287

Huang, A. H., Wang, H., & Yang, Y. (2023). FinBERT
                    : A Large Language Model for Extracting Information from Financial Text*. *Contemporary Accounting Research*, *40*(2), 806-841. https://doi.org/10.1111/1911-3846.12832

Hutto, C., & Gilbert, E. (2014). VADER: A Parsimonious Rule-Based Model for Sentiment Analysis of Social Media Text. *Proceedings of the International AAAI Conference on Web and Social Media*, *8*(1), 216-225. https://doi.org/10.1609/icwsm.v8i1.14550

Ji, Z., Lee, N., Frieske, R., Yu, T., Su, D., Xu, Y., Ishii, E., Bang, Y. J., Madotto, A., & Fung, P. (2023). Survey of Hallucination in Natural Language Generation. *ACM Computing Surveys*, *55*(12), 1-38. https://doi.org/10.1145/3571730

Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining. *ACM Transactions on Knowledge Discovery from Data*, *6*(4), 1-21. https://doi.org/10.1145/2382577.2382579

Kim, E. H., & Lyon, T. P. (2015). Greenwash vs. Brownwash: Exaggeration and Undue Modesty in Corporate Sustainability Disclosure. *Organization Science*, *26*(3), 705-723. https://doi.org/10.1287/orsc.2014.0949

Kryscinski, W., McCann, B., Xiong, C., & Socher, R. (2020). Evaluating the Factual Consistency of Abstractive Text Summarization. *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, 9332-9346. https://doi.org/10.18653/v1/2020.emnlp-main.750

Kölbel, J. F., Leippold, M., Rillaerts, J., & Wang, Q. (2024). Ask BERT: How Regulatory Disclosure of Transition and Physical Climate Risks Affects the CDS Term Structure. *Journal of Financial Econometrics*, *22*(1), 30-69. https://doi.org/10.1093/jjfinec/nbac027

Laban, P., Schnabel, T., Bennett, P. N., & Hearst, M. A. (2022). SummaC: Re-Visiting NLI-based Models for Inconsistency Detection in Summarization. *Transactions of the Association for Computational Linguistics*, *10*, 163-177. https://doi.org/10.1162/tacl_a_00453

Leippold, M., Vaghefi, S. A., Stammbach, D., Muccione, V., Bingler, J., Ni, J., Colesanti-Senni, C., Wekhof, T., Schimanski, T., Gostlow, G., Yu, T., Luterbacher, J., & Huggel, C. (2024). Automated Fact-Checking of Climate Change Claims with Large Language Models. *arXiv*. https://doi.org/10.48550/arxiv.2401.12566

Lewis, M., Liu, Y., Goyal, N., Ghazvininejad, M., Mohamed, A., Levy, O., Stoyanov, V., & Zettlemoyer, L. (2020a). BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension. *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics*, 7871-7880. https://doi.org/10.18653/v1/2020.acl-main.703

Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W. t., Rocktäschel, T., Riedel, S., & Kiela, D. (2020b). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. *arXiv*. https://doi.org/10.48550/arxiv.2005.11401

Loughran, T., & Mcdonald, B. (2011). When Is a Liability Not a Liability? Textual Analysis, Dictionaries, and 10‐Ks. *The Journal of Finance*, *66*(1), 35-65. https://doi.org/10.1111/j.1540-6261.2010.01625.x

Luccioni, A., Baylor, E., & Duchene, N. (2020). Analyzing Sustainability Reports Using Natural Language Processing. *arXiv*. https://doi.org/10.48550/arxiv.2011.08073

Lyon, T. P., & Montgomery, A. W. (2015). The Means and End of Greenwash. *Organization &amp; Environment*, *28*(2), 223-249. https://doi.org/10.1177/1086026615575332

Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014). Good debt or bad debt: Detecting semantic orientations in economic texts. *Journal of the Association for Information Science and Technology*, *65*(4), 782-796. https://doi.org/10.1002/asi.23062

Manakul, P., Liusie, A., & Gales, M. (2023). SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection for Generative Large Language Models. *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing*, 9004-9017. https://doi.org/10.18653/v1/2023.emnlp-main.557

Marquis, C., Toffel, M. W., & Zhou, Y. (2016). Scrutiny, Norms, and Selective Disclosure: A Global Study of Greenwashing. *Organization Science*, *27*(2), 483-504. https://doi.org/10.1287/orsc.2015.1039

McNemar, Q. (1947). Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages. *Psychometrika*, *12*(2), 153-157. https://doi.org/10.1007/bf02295996

Meyer, J. W., & Rowan, B. (1977). Institutionalized Organizations: Formal Structure as Myth and Ceremony. *American Journal of Sociology*, *83*(2), 340-363. https://doi.org/10.1086/226550

Moodaley, W., & Telukdarie, A. (2023). Greenwashing, Sustainability Reporting, and Artificial Intelligence: A Systematic Literature Review. *Sustainability*, *15*(2), 1481. https://doi.org/10.3390/su15021481

Ni, J., Bingler, J., Colesanti-Senni, C., Kraus, M., Gostlow, G., Schimanski, T., Stammbach, D., Vaghefi, S. A., Wang, Q., Webersinke, N., Wekhof, T., Yu, T., & Leippold, M. (2023). CHATREPORT: Democratizing Sustainability Disclosure Analysis through LLM-based Tools. *arXiv*. https://doi.org/10.48550/arxiv.2307.15770

Nie, Y., Williams, A., Dinan, E., Bansal, M., Weston, J., & Kiela, D. (2020). Adversarial NLI: A New Benchmark for Natural Language Understanding. *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics*, 4885-4901. https://doi.org/10.18653/v1/2020.acl-main.441

Pakdaman Naeini, M., Cooper, G., & Hauskrecht, M. (2015). Obtaining Well Calibrated Probabilities Using Bayesian Binning. *Proceedings of the AAAI Conference on Artificial Intelligence*, *29*(1). https://doi.org/10.1609/aaai.v29i1.9602

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Müller, A., Nothman, J., Louppe, G., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2012). Scikit-learn: Machine Learning in Python. *arXiv*. https://doi.org/10.48550/arxiv.1201.0490

Qwen, Yang, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., Li, C., Liu, D., Huang, F., Wei, H., Lin, H., Yang, J., Tu, J., Zhang, J., Yang, J., Yang, J., Zhou, J., Lin, J., … Qiu, Z. (2024). Qwen2.5 Technical Report. *arXiv*. https://doi.org/10.48550/arxiv.2412.15115

Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP)*, 3980-3990. https://doi.org/10.18653/v1/d19-1410

Saito, T., & Rehmsmeier, M. (2015). The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. *PLOS ONE*, *10*(3), e0118432. https://doi.org/10.1371/journal.pone.0118432

Saquete, E., Tomás, D., Moreda, P., Martínez-Barco, P., & Palomar, M. (2020). Fighting post-truth using natural language processing: A review and open challenges. *Expert Systems with Applications*, *141*, 112943. https://doi.org/10.1016/j.eswa.2019.112943

Schimanski, T., Reding, A., Reding, N., Bingler, J., Kraus, M., & Leippold, M. (2024). Bridging the gap in ESG measurement: Using NLP to quantify environmental, social, and governance communication. *Finance Research Letters*, *61*, 104979. https://doi.org/10.1016/j.frl.2024.104979

Spence, M. (1973). Job Market Signaling. *The Quarterly Journal of Economics*, *87*(3), 355. https://doi.org/10.2307/1882010

Stammbach, D., Webersinke, N., Bingler, J., Kraus, M., & Leippold, M. (2023). Environmental Claim Detection. *Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 2: Short Papers)*, 1051-1066. https://doi.org/10.18653/v1/2023.acl-short.91

Stichting Reclame Code. (2023). *Uitspraak, dossier 2023/00116*. https://www.reclamecode.nl/uitspraak/?uitspraakId=433506

Sun, X., & Xu, W. (2014). Fast Implementation of DeLong’s Algorithm for Comparing the Areas Under Correlated Receiver Operating Characteristic Curves. *IEEE Signal Processing Letters*, *21*(11), 1389-1393. https://doi.org/10.1109/lsp.2014.2337313

Szabo, S., & Webster, J. (2021). Perceived Greenwashing: The Effects of Green Marketing on Environmental and Product Perceptions. *Journal of Business Ethics*, *171*(4), 719-739. https://doi.org/10.1007/s10551-020-04461-0

Tang, L., Laban, P., & Durrett, G. (2024). MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents. *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing*, 8818-8847. https://doi.org/10.18653/v1/2024.emnlp-main.499

Thorne, J., Vlachos, A., Christodoulopoulos, C., & Mittal, A. (2018). FEVER: a Large-scale Dataset for Fact Extraction and VERification. *Proceedings of the 2018 Conference of the North American Chapter of
          the Association for Computational Linguistics: Human Language
          Technologies, Volume 1 (Long Papers)*, 809-819. https://doi.org/10.18653/v1/n18-1074

U.S. Securities and Exchange Commission. (2022a). *SEC Charges BNY Mellon Investment Adviser for Misstatements and Omissions Concerning ESG Considerations*. https://web.archive.org/web/20240603154813id_/https://www.sec.gov/news/press-release/2022-86

U.S. Securities and Exchange Commission. (2022b). *SEC Charges Goldman Sachs Asset Management for Failing to Follow its Policies and Procedures Involving ESG Investments*. https://web.archive.org/web/20240614190917id_/https://www.sec.gov/news/press-release/2022-209

U.S. Securities and Exchange Commission. (2023). *Deutsche Bank Subsidiary DWS to Pay $25 Million for Anti-Money Laundering Violations and Misstatements Regarding ESG Investments*. https://web.archive.org/web/20240305150147id_/https://www.sec.gov/news/press-release/2023-194

U.S. Securities and Exchange Commission. (2024a). *SEC Charges Advisory Firm WisdomTree with Failing to Adhere to Its Own Investment Criteria For ESG-Marketed Funds*. https://web.archive.org/web/20260620101442id_/https://www.sec.gov/newsroom/press-releases/2024-173

U.S. Securities and Exchange Commission. (2024b). *SEC Charges Invesco Advisers for Making Misleading Statements About Supposed Investment Considerations*. https://web.archive.org/web/20250916110910id_/https://www.sec.gov/newsroom/press-releases/2024-179

Varma, S., & Simon, R. (2006). Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics*, *7*(1). https://doi.org/10.1186/1471-2105-7-91

Vilas, P., Andreu, L., & Serrano-Cinca, C. (2024). The limited role of sustainability in mutual fund investor decisions: A machine learning approach. *Expert Systems with Applications*, *247*, 123288. https://doi.org/10.1016/j.eswa.2024.123288

Wadden, D., Lin, S., Lo, K., Wang, L. L., van Zuylen, M., Cohan, A., & Hajishirzi, H. (2020). Fact or Fiction: Verifying Scientific Claims. *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, 7534-7550. https://doi.org/10.18653/v1/2020.emnlp-main.609

Wang, W., Wei, F., Dong, L., Bao, H., Yang, N., & Zhou, M. (2020). MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers. *arXiv*. https://doi.org/10.48550/arxiv.2002.10957

Webersinke, N., Kraus, M., Bingler, J. A., & Leippold, M. (2021). ClimateBert: A Pretrained Language Model for Climate-Related Text. *arXiv*. https://doi.org/10.48550/arxiv.2110.12010

Williams, A., Nangia, N., & Bowman, S. (2018). A Broad-Coverage Challenge Corpus for Sentence Understanding through Inference. *Proceedings of the 2018 Conference of the North American Chapter of
          the Association for Computational Linguistics: Human Language
          Technologies, Volume 1 (Long Papers)*, 1112-1122. https://doi.org/10.18653/v1/n18-1101

Wolf, T., Debut, L., Sanh, V., Chaumond, J., Delangue, C., Moi, A., Cistac, P., Rault, T., Louf, R., Funtowicz, M., Davison, J., Shleifer, S., von Platen, P., Ma, C., Jernite, Y., Plu, J., Xu, C., Le Scao, T., Gugger, S., … Rush, A. (2020). Transformers: State-of-the-Art Natural Language Processing. *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations*, 38-45. https://doi.org/10.18653/v1/2020.emnlp-demos.6

Xiao, S., Liu, Z., Zhang, P., Muennighoff, N., Lian, D., & Nie, J. Y. (2023). C-Pack: Packed Resources For General Chinese Embeddings. *arXiv*. https://doi.org/10.48550/arxiv.2309.07597

Yang, Y., UY, M. C. S., & Huang, A. (2020). FinBERT: A Pretrained Language Model for Financial Communications. *arXiv*. https://doi.org/10.48550/arxiv.2006.08097

Yin, W., Hay, J., & Roth, D. (2019). Benchmarking Zero-shot Text Classification: Datasets, Evaluation and Entailment Approach. *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP)*, 3912-3921. https://doi.org/10.18653/v1/d19-1404

Yu, E. P. y., Luu, B. V., & Chen, C. H. (2020). Greenwashing in environmental, social and governance disclosures. *Research in International Business and Finance*, *52*, 101192. https://doi.org/10.1016/j.ribaf.2020.101192
