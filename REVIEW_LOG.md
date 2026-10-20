# Independent review log

**Procedure.** A fresh sub-agent with no access to the project files, code or history was given only the PDF of the
manuscript (`paper/pdf/manuscript_anonymized.pdf`, version of 2026-10-20 03:07 NZDT) and the supervisor's four
requirements, and asked to act as a hostile ESWA reviewer (requirements, internal consistency, overclaiming, leakage,
statistics, references). Its report is summarised below with the response to every point. Locations in the
responses refer to the revised manuscript. Items marked *already fixed* had been corrected in the build that
followed the PDF the reviewer read (the reviewer's copy predated the reference-list rebuild).

Overall recommendation of the reviewer: **reject in current form, resubmission encouraged (major revision at best)**.

## B. Supervisor requirements

| Req. | Reviewer | Response |
|---|---|---|
| R1 | Partly met: explicit in form, but the scorer is withdrawn as contribution; framework parts are standard | Accepted in substance. The framing now states plainly that the scorer is equivalent to zero-shot NLI (Abstract; §1 contribution 2; §3.2) and that the contribution is the auditing framework and protocol, whose benefits are modest. R1 is met in form; the substance is reported honestly rather than inflated. |
| R2 | Partly met: many strawmen; only strong baseline ties; missing fine-tuned, LLM, factual-consistency verifiers | Added (post hoc, DEVIATIONS V6): DeBERTa-v3-base NLI fine-tuned on development pairs (5 seeds), MiniCheck-RoBERTa-Large, Qwen2.5-0.5B-Instruct zero-shot verifier (§5.3, Table 3 lower block, §6.2). Lexicon/sentiment/similarity baselines are retained because they define the previous approach, and the text now says they are weak by construction (§6.2). Result: the fine-tuned verifier outperforms ΔT-new (mean AUROC 0.824 vs 0.740, every seed p < 0.001); the Abstract, contributions, §8.1 and §9 now state this. |
| R3 | Largely met; test reuse for ablations; gating no-op at k=5; leakage filter not ablated | Ablation conclusions now drawn from CV only (§6.3); gating evidence labelled exploratory with CIs and applied to the baseline as well (§6.4, Fig. 4b); leakage-filter ablation added (§7.3). |
| R4 | Not met: only financial evaluation is negative; cards spurious; no in-domain or user evaluation | Accepted as a finding, not fixable by rewriting. The paper now says so explicitly (Abstract, §7.6, §8.3, §9). The application demonstrates the pipeline end-to-end on real institutions with regulator records, an operating-point and cost analysis, and shows its current limits; we do not claim demonstrated practical value beyond that. Flagged to the authors as the main weakness. |

## C. Major issues

| # | Point | Response |
|---|---|---|
| C1 | Novelty over zero-shot NLI not justified; tie-break rule not applied as written (max(con) within 0.005 and simpler) | Correct. The implemented tie-break only compared the stacking variant with unsupervised forms. Disclosed in §3.2 and DEVIATIONS V6; selection not changed post hoc (test already evaluated). The paper now states that the claim-level scorer is, in effect, zero-shot NLI. |
| C2 | Relevance gating not shown confirmatorily; distractors easy; truncated axis; baseline denied gating; claim gate NLI feature adds nothing | Gating now applied to both scorers, bootstrap CIs added, full-range axis (Fig. 4b); text labels the result exploratory and "a direction, not a size" (§6.4); abstract softened. Claim gate: §6.1 states the NLI feature brings no measurable benefit. |
| C3 | Strong baselines missing; strawmen | See R2. AlignScore not run (needs its own package and checkpoint conversion; MiniCheck covers the factual-consistency family). |
| C4 | Practical value not demonstrated; all high-D cards spurious; operating points useless | Accepted; §7.6 now states that none of the shown high-divergence pairs is a genuine contradiction, §7.5 that the cost-weighted threshold is worse than flagging everyone, §8.3 that value as an audit aid is unproven and requires in-domain verification and human precision assessment. |
| C5a | DWS "included" vs "could not be audited" | Clarified: DWS analysed at its pre-event cutoff (Table 4) but not auditable at the present-day audit (§7.6). |
| C5b | Table 7 evidence dated 2026; case studies not introduced | Case-study audit (τ = 2026-10-01) now introduced in §5.4 with the meaning of dates (revision timestamp / capture date). |
| C5c | Calibrator not monotone; "one-parameter Platt" | Cards use the stacking variant (all aggregates), which is not monotone in D; Platt (slope and intercept) is monotone. Both stated (§3.2, §4(iv), Table 7 caption). |
| C5d | Matched design broken; jurisdiction sums | Stated in §7.1; matched-set restricted analysis added (§7.2); Dutch controls without Dutch positive noted (§7.8). |
| C5e | "On 18 cases" vs 10 analysed | Contribution 4 rewritten. |
| C5f | n = 18 for pilot index; 20 institutions / 35 cells | Explained in Table 6 caption and §7.4 (cells need ≥ 3 items). |
| C6a | Bootstrap CI excludes 0.5 but permutation p = 0.064; contradictory sentence | §7.2 explains the approximate bootstrap with 10 positives and treats the inverse association as inconclusive; §8.2 sentence removed. |
| C6b | Raw η² biased; over-interpretation of confound | ω² and crossed random-effects shares added (Fig. 6b, §7.4). Result: the pilot index is topic-driven under every summary; the claim that ΔT-new is institution-dominated was an η² artefact and has been withdrawn; H4 part 2 not claimed. Abstract and conclusion revised. |
| C6c | McNemar ≠ F1 test; non-significance ≠ equivalence | §6.1 rewritten. |
| C6d | Calibration overstated; Brier skill small | Brier skill vs prevalence forecast, ECE CI, slope/intercept and maximum probability reported; wording changed (§6.4). |
| C6e | Balance inferred from non-significance | Standardised mean differences added; imbalance described as moderate (Table 5, §7.1). |
| C6f | ΔT-v1 beats ΔT-new at nominal level | Discussed (§7.2, §8.2, §9): superiority of NLI holds on labelled verification, not on this outcome. |
| C6g | Test reused for ablations; "rises with k" | Ablation conclusions now from CV (monotone in k in CV); test values described as noisier single draws (§6.3). |
| C7a | Outcome censoring for late cutoffs | Window-observed sensitivity analysis added (§7.2); limitation stated (§8.2, §8.4). |
| C7b | Sanctioned claims may not be in claim set | Stated (§8.2). |
| C7c | Evidence not really "time-stamped" | Abstract now says "dated"; §5.4 and §8.4 explain that encyclopaedic content may predate its revision date. |
| C7d | Leakage control asserted not demonstrated; could be differential | Leakage-filter ablation added (§7.3); the unit test's role described accurately. |
| C7e | Claim-gate out-of-domain precision | Stated as limitation (§8.4); German sentence flagged (§7.6). |
| C8 | Overclaiming; unused concepts; pre-specification unverifiable | Abstract, contributions and conclusion revised; ΔT name explained as a label (§1); commit history of the analysis plan provided in supplementary material and repository. |
| C9 | Hypotheses undefined; parameters missing; Table 1 sizes; cross-reference; data availability | Hypotheses H1, H3, H3b, H4 stated (§5.2; no H2 because RQ2 is descriptive); M, θ, C, k reported (§5.4); Table 1 sizes; cross-references fixed; data and code availability section added. |
| C10 | AI disclosure inconsistent; human verification not described | §5.6 and the declaration now agree (authors' brief → agent-drafted plan); a flagged placeholder asks the authors to describe their human verification before submission. |
| C11 | Reference problems | Regulator documents: real titles, cited in Table 4, a/b suffixes, duplicate URL merged (*already fixed*). Kim & Lyon corrected to 2015 (DOI fixed). Stammbach et al. now cited as ACL 2023. ESWA papers added (Saquete et al., 2020; Evans et al., 2021; Hilal et al., 2022; Vilas et al., 2024) and MiniCheck (Tang et al., 2024). Remaining arXiv citations (DeBERTa, RAG, calibration, scikit-learn) have no DOI-registered proceedings versions that could be verified via Crossref/DataCite; kept as arXiv with the verified DOI. |

## D. Minor issues

| # | Response |
|---|---|
| 1 | Fixed (McDonald casing). |
| 2–3 | Reference formatting comes from bibliographic metadata; Huang et al. italics/asterisk and "Uy"/"Yu" capitalisation follow Crossref/DataCite records; residual cosmetic issues are left for the typesetter and noted for the authors. |
| 4 | Displayed equations numbered (1)–(5); "old Eq. 3" replaced by "previous definition". |
| 5 | Fig. 1 redrawn (larger text, actual evidence sources, calibration node). §3.1 wording adjusted. |
| 6 | Fig. 4b full-range axis with CIs. |
| 7 | Fig. 3 crosses are single test draws (caption); BART row explained in §6.3. |
| 8 | "unrounded difference" added. |
| 9 | Abstract no longer uses the ambiguous phrase. |
| 10 | "later subject to ESG-misstatement enforcement or advertising rulings". |
| 11 | "(addition)" replaced by "(post hoc)". |
| 12 | §7.5 retitled; lead time stated as non-informative. |
| 13 | Column renamed "Highest-divergence evidence"; German claim discussed. |
| 14 | CV F1 values for gate, embedding LR and ClimateBERT reported. |
| 15 | Pair-level macro-F1 of the logistic layer added; secondary results labelled descriptive. |
| 16 | Categories assigned by rules (not annotators); the 40th case reported. |
| 17 | Platt described with slope and intercept. |
| 18 | Climate-FEVER: "No licence stated by the providers; research use". |
| 19 | Introduction no longer suggests supervisory use. |
| 20 | Line numbers: enabled in the Word file; statements are in the title page; highlights in a separate file (ESWA practice). |
| 21 | Headings kept with following text in the PDF style. |
| 22 | Identical AUROCs explained (§7.2): the extra items exist for only a handful of institutions and change no rank. |

## Items not addressed and why
- AlignScore and an LLM larger than 0.5B parameters were not run (memory limit of the 8 GB machine; licence/packaging of AlignScore checkpoints). MiniCheck and Qwen2.5-0.5B cover the families.
- No in-domain labelled financial claim–evidence set and no human precision study: these require human annotation and are listed as the main future work and as a point for the authors.
- Full fine-tuning of DeBERTa-v3-base did not fit in 8 GB; the embeddings and lower half of the encoder were frozen (documented in §5.3 and the code).
