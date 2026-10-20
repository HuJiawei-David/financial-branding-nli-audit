"""Part B data collection driver.

Phases (each resumable; outputs cached per entity):
  owned_cases   : owned content for case-study firms at t_now (no dependence on event dates)
  timeline      : event table (e, tau) for positives and controls -> data/processed/partb_timeline.csv
  owned         : owned content in [tau-24m, tau] for positives and controls
  evidence      : GDELT evidence in [tau-24m, tau] for positives and controls (5 topics)
  evidence_cases: GDELT evidence for case-study firms in the 24 months before t_now
"""
from __future__ import annotations

import sys
import time
from datetime import date

import pandas as pd
import yaml

from src.data import evidence as EV
from src.data import owned as OW
from src.data.event_dates import validate
from src.data.news import months_before
from src.utils import CONFIGS, PROC, get_logger, load_config

log = get_logger("partb_collect")
T_NOW = date(2026, 10, 1)
LAG_MONTHS = 12


def entities() -> list[dict]:
    ents = yaml.safe_load(open(CONFIGS / "entities.yaml"))
    for e in ents:
        import re

        e["name_terms"] = re.findall(r'"([^"]+)"', e["gdelt_name"])
    return ents


def timeline() -> pd.DataFrame:
    ev = validate().set_index("case")
    ents = entities()
    by_id = {e["id"]: e for e in ents}
    rows = []
    for e in ents:
        if e["role"] == "positive":
            c = ev.loc[e["case"]]
            ed = date.fromisoformat(c.event_date_e)
            rows.append({"entity": e["id"], "role": "positive", "case": e["case"], "matched_case": e["case"],
                         "event_date_e": ed.isoformat(), "final_order_date": c.final_order_date,
                         "first_regulator_action_date": c.first_regulator_action_date, "case_type": c.case_type,
                         "tau": months_before(ed, LAG_MONTHS).isoformat()})
    pos = {r["entity"]: r for r in rows}
    for e in ents:
        if e["role"] == "control":
            p = pos[e["matched_to"]]
            rows.append({"entity": e["id"], "role": "control", "case": None, "matched_case": p["case"],
                         "matched_to": e["matched_to"], "event_date_e": None, "final_order_date": None,
                         "first_regulator_action_date": None, "case_type": p["case_type"], "tau": p["tau"]})
    for e in ents:
        if e["role"] == "case_study" or e["id"] == "dws":
            rows.append({"entity": e["id"], "role": "case_study", "case": e.get("case"), "matched_case": e.get("case"),
                         "tau": T_NOW.isoformat(), "case_type": None})
    df = pd.DataFrame(rows)
    for col in ("region", "type", "name"):
        df[col] = df.entity.map(lambda i: by_id[i][col])
    df.to_csv(PROC / "partb_timeline.csv", index=False)
    return df


def _with_retry(fn, tries=4, wait=600):
    from src.data.news import GdeltFailure, GdeltQueryError
    for attempt in range(tries):
        try:
            return fn()
        except GdeltQueryError as ex:
            log.error(f"GDELT rejected query, entity skipped (fix gdelt_name): {ex}")
            return None
        except GdeltFailure as ex:
            log.warning(f"GDELT failure ({ex}); retry {attempt + 1}/{tries} in {wait} s")
            time.sleep(wait)
    raise RuntimeError("GDELT unavailable; rerun this phase later (completed entities are cached)")


def _wayback_retry(fn, tries=4, wait=300):
    for attempt in range(tries):
        try:
            return fn()
        except OW.NetworkFailure as ex:
            log.warning(f"Wayback failure ({str(ex)[:120]}); retry {attempt + 1}/{tries} in {wait} s")
            time.sleep(wait)
    log.error("Wayback unavailable; skipping (rerun the phase later; completed entities are cached)")


def run(phase: str):
    ents = {e["id"]: e for e in entities()}
    if phase == "owned_cases":
        for e in ents.values():
            if e["role"] == "case_study" or e["id"] == "dws":
                for attempt in range(3):  # network failures are retried; incomplete crawls are never cached
                    try:
                        OW.collect_entity(e, T_NOW, tag="now")
                        break
                    except OW.NetworkFailure as ex:
                        log.warning(f"{e['id']}: network failure ({ex}); retry {attempt + 1}/3 in 120 s")
                        time.sleep(120)
        return
    if phase in ("evidence_cases", "evidence_main_cases"):
        for e in ents.values():
            if e["role"] == "case_study" or e["id"] == "dws":
                if phase == "evidence_main_cases":
                    _with_retry(lambda: EV.collect_main(e, T_NOW, tag="now"))
                else:
                    _with_retry(lambda: EV.collect_entity(e, T_NOW, tag="now"))
        return
    if phase == "ngo_wiki_cases":
        from src.data import ngo_wiki as NW
        for e in ents.values():
            if e["role"] == "case_study" or e["id"] == "dws":
                _wayback_retry(lambda: NW.collect_entity(e, T_NOW, tag="now"))
        return
    tl = timeline() if phase == "timeline" else pd.read_csv(PROC / "partb_timeline.csv")
    if phase == "timeline":
        log.info(tl.groupby("role").size().to_dict())
        return
    tl = tl[tl.role != "case_study"]
    # positives first, then controls in matched order, so a partial run is still balanced
    tl = tl.assign(_o=tl.role.map({"positive": 0, "control": 1})).sort_values(["_o", "matched_case"])
    for _, r in tl.iterrows():
        e = ents[r.entity]
        tau = date.fromisoformat(r.tau)
        if phase == "owned":
            _wayback_retry(lambda: OW.collect_entity(e, tau, tag="tau"))
        elif phase == "evidence":
            _with_retry(lambda: EV.collect_entity(e, tau, tag="tau"))
        elif phase == "evidence_main":
            _with_retry(lambda: EV.collect_main(e, tau, tag="tau"))
        elif phase == "ngo_wiki":
            from src.data import ngo_wiki as NW
            _wayback_retry(lambda: NW.collect_entity(e, tau, tag="tau"))


if __name__ == "__main__":
    run(sys.argv[1])
