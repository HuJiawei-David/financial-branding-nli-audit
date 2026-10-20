"""Evidence cards for the case-study institutions (DWS and the six institutions of the pilot study): the claims with
the highest divergence D(c), each with its strongest contradicting evidence item. Descriptive output only; a high
divergence is a prompt for human review, not a finding of misconduct."""
from __future__ import annotations

import pandas as pd

from src.utils import PROC, RESULTS, ROOT, write_json

N_CARDS = 3
CASE_KEYS = ["dws@now", "deutsche_bank@now", "jpmorgan@now", "nubank@now", "revolut@now", "triodos@now", "amalgamated@now"]


def main():
    claims = pd.read_parquet(RESULTS / "partb_claims.parquet")
    ent = pd.read_csv(RESULTS / "partb_entities.csv")
    ent["key"] = ent.entity + ent.role.map(lambda r: "@now" if r == "case_study" else "")
    cards, md = {}, ["# Evidence cards (case-study institutions, audit date 2026-10-01)\n",
                     "Descriptive output of the ΔT monitor. D = max over the claim's top-5 evidence items of P(contradiction) − "
                     "P(entailment); P = calibrated probability that the claim is contradicted by its evidence. A high value "
                     "flags a claim–evidence pair for human review; it is not evidence of wrongdoing.\n"]
    for key in CASE_KEYS:
        g = claims[claims.entity == key]
        if "pool" in g and (g.pool == "with_gdelt").any():
            g = g[g.pool == "with_gdelt"]
        row = ent[ent.key == key]
        info = row.iloc[0].to_dict() if len(row) else {}
        if g.empty:
            cards[key] = {"name": info.get("name"), "excluded": info.get("excluded"), "cards": []}
            md.append(f"\n## {info.get('name', key)}\n\nNo card: {info.get('excluded') or 'no scored claims'}.\n")
            continue
        top = g.sort_values("D", ascending=False).head(N_CARDS)
        items = []
        md.append(f"\n## {info.get('name', key)}  (ΔT = {info.get('dt_new'):.3f}; {int(info.get('n_claims'))} claims, "
                  f"{int(info.get('n_evidence'))} evidence items)\n")
        for _, c in top.iterrows():
            it = {"claim": c.claim[:300], "evidence": c.top_con_evidence[:300], "source": c.top_con_source,
                  "date": c.top_con_date, "url": c.top_con_url, "D": float(c.D), "P_contradicted": float(c.P_contradicted),
                  "p_contradiction": float(c.top_con_p), "p_entailment": float(c.top_con_ent),
                  "relevance": float(c.top_con_rel)}
            items.append(it)
            md.append(f"- **Claim (owned page):** {it['claim']}\n  - **Strongest contradicting evidence:** {it['evidence']} "
                      f"({it['source']}, {it['date']}) — P(contradiction) = {it['p_contradiction']:.2f}, P(entailment) = "
                      f"{it['p_entailment']:.2f}, relevance = {it['relevance']:.2f}; D = {it['D']:.2f}; calibrated P = "
                      f"{it['P_contradicted']:.2f}\n")
        cards[key] = {"name": info.get("name"), "dt_new": info.get("dt_new"), "n_claims": info.get("n_claims"),
                      "n_evidence": info.get("n_evidence"), "cards": items}
    write_json(cards, RESULTS / "evidence_cards.json")
    out = ROOT / "paper" / "supplementary"
    out.mkdir(parents=True, exist_ok=True)
    (out / "evidence_cards.md").write_text("\n".join(md))


if __name__ == "__main__":
    main()
