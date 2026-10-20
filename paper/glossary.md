# Glossary

**Trust Erosion Delta (ΔT).** Entity-level indicator of how strongly an institution's own sustainability claims, published before an audit date τ, are contradicted by third-party evidence available before τ: the mean, over the institution's claims, of the claim-level divergence D(c). A text-based risk indicator for human review, not a finding of misconduct.

**Claim-level divergence D(c).** For a claim c, the largest value of P(contradiction) − P(entailment) given by a natural-language-inference model over the k = 5 most relevant admissible evidence items; ranges from −1 (fully entailed) to +1 (fully contradicted).

**ΔT-v1 (previous formulation).** The earlier sentiment-gap definition: mean FinBERT sentiment of owned text minus mean sentiment of retrieved text (or the cosine distance between their mean embeddings). Used only as a baseline.

**Semantic fragility / semantic robustness.** An institution is semantically fragile at τ when many of its claims meet contradicting evidence (high ΔT), and semantically robust when its claims are entailed by, or not addressed by, the evidence (low or negative ΔT).

**Algorithmic Transparency Paradox.** The motivating conjecture that sustainability claims become liabilities when retrieval-based systems place them next to contradicting evidence. Not tested in this study.

**Claim gate.** Classifier that selects sustainability claims among owned sentences (sentence embedding plus zero-shot NLI score, logistic regression).

**Natural language inference (NLI).** Task of deciding whether a premise entails, contradicts or is neutral towards a hypothesis; here premise = evidence item, hypothesis = claim.

**Relevance gating.** Restricting NLI scoring of each claim to its most similar evidence items by sentence-embedding cosine similarity.

**Calibration.** Mapping a score to a probability whose stated values match observed frequencies; measured by expected calibration error (ECE) and the Brier score.

**Audit cutoff τ.** The date at which the audit is performed; owned claims and evidence must be dated before τ. In the external validation τ = e − 12 months.

**Event date e.** Earliest public report of a specific regulatory matter (press report of an investigation, complaint, Wells notice, proceedings or regulator announcement).

**Leakage filter.** Rules that remove evidence dated after τ or reporting the enforcement matter itself (regulator named together with the institution, or case-specific subject terms).

**Positive / control institution.** A positive received a verified ESG-misstatement enforcement action within 36 months after τ; a control is a matched institution for which a documented search found no such action ("no case found").

**Evidence card.** Output unit of the audit: a claim, its strongest contradicting evidence item (excerpt, source, date) and the NLI probabilities.

**Topic confound.** Dependence of a score on the vocabulary of the retrieval queries rather than on the institution; diagnosed by decomposing score variance into entity and topic components.

**Greenwashing.** Selective or misleading communication about environmental performance.

**ESG.** Environmental, social and governance criteria.

**GDELT.** Global Database of Events, Language and Tone; open news index used through its DOC 2.0 API.
