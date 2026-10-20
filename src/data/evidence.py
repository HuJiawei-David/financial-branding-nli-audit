"""Third-party evidence for Part B from GDELT DOC 2.0, restricted to [tau - 24 months, tau], plus the
automated leakage filter (configs/leakage_rules.yaml)."""
from __future__ import annotations

import re
from datetime import date

import pandas as pd
import yaml

from src.data.news import gdelt, months_before
from src.utils import CONFIGS, PROC, get_logger

log = get_logger("evidence")
EV_DIR = PROC / "evidence"
EV_DIR.mkdir(parents=True, exist_ok=True)

TOPICS = {  # topic -> (query set, GDELT expression); 3 topics per entity because GDELT throttles heavily (DEVIATIONS V2)
    "neutral_esg": ("neutral_esg", "(sustainability OR sustainable OR climate OR ESG)"),
    "adversarial": ("adversarial", '(greenwashing OR greenwash OR "fossil fuel" OR coal OR controversy OR scandal OR criticism)'),
    "offtopic_neutral": ("offtopic_neutral", '(app OR "interest rates" OR results OR earnings)'),
}


def _wrap(name: str) -> str:
    from src.data.news import gdelt_terms
    name = gdelt_terms(name)
    top = re.sub(r"\([^)]*\)", "", name)
    return f"({name})" if " OR " in top else name


MAIN = ("main", "")  # main ΔT evidence: entity-name query without topic terms


def collect_main(ent: dict, tau: date, window_months: int = 24, tag: str = "tau") -> pd.DataFrame:
    """Main evidence pool for ΔT-new: GDELT items for the entity name alone (no topic framing), plus Google News
    RSS only if explicitly enabled (robots.txt disallows it; see DECISIONS D5)."""
    path = EV_DIR / f"{ent['id']}__main_{tag}_{tau.isoformat()}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    start = months_before(tau, window_months)
    items = gdelt(_wrap(ent["gdelt_name"]), start, tau, purpose=f"evidence_main:{ent['id']}:{tag}")
    rows = [{**it, "entity": ent["id"], "topic": "main", "query_set": "main"} for it in items]
    import os
    if os.environ.get("ALLOW_GNEWS_RSS") == "1":
        from src.data.news import google_news
        q = " OR ".join(f'"{n}"' for n in ent.get("name_terms", [])) or ent["name"]
        rows += [{**it, "entity": ent["id"], "topic": "main", "query_set": "main"}
                 for it in google_news(q, start, tau, purpose=f"evidence_main:{ent['id']}:{tag}")]
    df = pd.DataFrame(rows)
    if len(df):
        df = df[df.title.str.len() > 15]
    df.to_parquet(path)
    log.info(f"{ent['id']} main {tag} {tau}: {len(df)} items")
    return df


def collect_entity(ent: dict, tau: date, window_months: int = 24, tag: str = "tau") -> pd.DataFrame:
    """Topic-framed GDELT queries (neutral ESG / adversarial / off-topic) for the confound diagnostic and the
    query-set ablation."""
    path = EV_DIR / f"{ent['id']}__{tag}_{tau.isoformat()}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    start = months_before(tau, window_months)
    rows = []
    for topic, (qset, expr) in TOPICS.items():
        items = gdelt(f"{_wrap(ent['gdelt_name'])} {expr}", start, tau, purpose=f"evidence:{ent['id']}:{tag}")
        for it in items:
            rows.append({**it, "entity": ent["id"], "topic": topic, "query_set": qset})
    df = pd.DataFrame(rows)
    if len(df):
        df = df[df.title.str.len() > 15]
    df.to_parquet(path)
    log.info(f"{ent['id']} {tag} {tau}: {len(df)} items")
    return df


# ------------------------------------------------------------------------------------------- leakage filter
def load_rules() -> dict:
    return yaml.safe_load(open(CONFIGS / "leakage_rules.yaml"))


def leak_reason(title: str, item_date: str | None, tau: date, ent: dict, rules: dict) -> str | None:
    """Return a reason string if the evidence item must be excluded, else None."""
    if item_date is None or item_date > tau.isoformat():
        return "dated after tau or undated"
    t = title.lower()
    case_rules = rules.get("cases", {}).get(ent.get("case") or ent.get("matched_case") or "", {})
    regs = rules["regulator_terms"].get(ent["region"], []) + case_rules.get("regulator_terms", [])
    names = [n.lower() for n in ent.get("name_terms", [])]
    if any(re.search(rf"\b{re.escape(n)}\b", t) for n in names) and any(re.search(rf"\b{re.escape(r.lower())}\b", t) for r in regs):
        return "mentions entity together with regulator"
    for term in case_rules.get("subject_terms", []) + rules.get("global_subject_terms", []):
        if term.lower() in t:
            return f"case subject term: {term}"
    return None


def apply_filter(df: pd.DataFrame, ent: dict, tau: date, rules: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    if df.empty:
        return df, df
    reasons = [leak_reason(t, d, tau, ent, rules) for t, d in zip(df.title, df.date)]
    df = df.assign(leak_reason=reasons)
    return df[df.leak_reason.isna()].drop(columns="leak_reason"), df[df.leak_reason.notna()]
