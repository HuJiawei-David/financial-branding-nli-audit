# Limitations and threats to validity (working list; the manuscript states each where it matters)

## Construct validity
- ΔT measures *detected textual contradiction* between an institution's own claims and third-party text available before τ. It does not measure compliance, actual environmental performance, or wrongdoing. Absence of contradicting evidence is not evidence of truth.
- The claim-level scorer is an NLI model trained on general-domain and encyclopaedic data (MNLI, FEVER, ANLI). Owned claims (marketing prose, fund descriptions) and evidence (headlines, encyclopaedia and NGO sentences) differ from its training distribution; A2 shows the scorer works on Climate-FEVER, not that it works equally well on financial claims.
- Contradictions are judged sentence-pair by sentence-pair; claims that are refuted only by aggregating several facts (multi-hop), by numbers, or by omission (the HSBC and ING rulings concern omitted context) are hard to detect.
- The zero-shot scorer is not the best available verifier: an NLI model fine-tuned on Climate-FEVER development pairs scores higher on held-out claims (post hoc). The fine-tuned model was not used in Part B because it was not part of the frozen pipeline; whether in-domain fine-tuning helps on financial web text is untested and requires labelled financial claim–evidence pairs.
- The fine-tuned baseline freezes the embeddings and lower half of the encoder (8 GB memory limit); full fine-tuning might score higher still.

## Internal validity / leakage
- Event dates use the earliest public report found (regulator documents and dated press reports). An earlier, unretrieved report (e.g. the Wall Street Journal article on DWS around 1 August 2021) would move e earlier; with τ = e − 12 months the evidence window is unlikely to contain it, but this cannot be excluded for every case.
- The leakage filter is rule-based (regulator names, case subject terms, enforcement phrases) and applied identically to positives and matched controls; it may remove some legitimate evidence and may miss paraphrased reports.
- Wayback captures are incomplete and uneven across institutions; owned pages available before τ differ in number and type between institutions.

## External validity / statistical power
- Part B has few positives (pilot-scale external validation); CIs are wide and a null result is weak evidence of absence of an effect.
- Controls are "no case found" in a documented search, not verified compliant (label noise towards the null).
- The positive cases are concentrated in Australia (ASIC) and in asset management / superannuation; banks are represented by two advertising rulings (UK ASA, Dutch RCC). Results by case type are descriptive.
- Evidence coverage differs by institution size and jurisdiction (small Australian funds have little English-language coverage), which can correlate with outcomes; size-matched controls and a volume baseline mitigate but do not remove this.

## Data-source constraints
- Google News RSS, the Wikipedia action API and the arXiv export API are disallowed by robots.txt and were not used. GDELT throttled requests heavily (≈1 accepted request per 10–20 min), so the main Part B analysis relies on Wikipedia revisions and NGO pages, and GDELT items enter only a sensitivity analysis and the confound diagnostic for the pilot institutions (DEVIATIONS V4).
- GDELT and NGO coverage is English-language; Dutch- and German-language evidence is under-represented.

## Reproducibility
- Live web sources change; cached raw responses (not redistributable) are needed for exact reproduction.
- Generative-AI assistance: the code and analyses were produced by an AI coding agent under a written brief; the authors must review the code, data and claims before submission.
