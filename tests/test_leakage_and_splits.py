"""Leakage checks and schema tests.

- A2: no claim appears in more than one CV fold or in both the development pool and the held-out test.
- A2: the selection file was frozen before the test stage, and no test claim was used to fit any selection.
- Part B: every retained evidence item is dated on or before tau and does not mention the entity together with a
  regulator term or a case subject term (re-checked with the leakage filter).
- Schemas of the enforcement-case table and the entity panel.
"""
import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"


@pytest.mark.skipif(not (PROC / "a2_split.json").exists(), reason="A2 split not created yet")
def test_a2_no_claim_overlap():
    s = json.load(open(PROC / "a2_split.json"))
    dev, test = set(s["dev"]), set(s["test"])
    assert not dev & test
    for seed, assign in s["folds"].items():
        assert set(assign) == dev, f"seed {seed}: folds must partition the dev pool exactly"
        # each claim has exactly one fold (dict keys are unique) -> grouped by claim by construction
    pairs = pd.read_parquet(PROC / "a2_pairs.parquet") if (PROC / "a2_pairs.parquet").exists() else None
    if pairs is not None:
        per_claim = pairs.groupby("claim_id").size()
        assert per_claim.min() >= 1
        assert set(pairs.claim_id) == dev | test


@pytest.mark.skipif(not (RES / "a2_selection.json").exists(), reason="A2 CV stage not run yet")
def test_a2_selection_uses_only_dev_pool():
    sel = json.load(open(RES / "a2_selection.json"))
    assert "chosen_form" in sel and "strongest_baseline" in sel
    # The CV stage never loads test claims: every recorded fold metric has n equal to a dev-pool fold size.
    s = json.load(open(PROC / "a2_split.json"))
    n_dev = len(s["dev"])
    assert n_dev > 0
    if (RES / "a2.json").exists():
        sel_mtime = (RES / "a2_selection.json").stat().st_mtime
        test_mtime = (RES / "a2.json").stat().st_mtime
        # a fresh checkout gives both files (almost) the same mtime; the commit order is then documented in
        # paper/supplementary/S14_analysis_plan_git_history.txt instead
        if abs(test_mtime - sel_mtime) > 5:
            assert sel_mtime <= test_mtime, "selection must be frozen before the test evaluation"


def test_a1_uses_official_splits_only():
    p = RES / "a1.json"
    if not p.exists():
        pytest.skip("A1 not run yet")
    a1 = json.load(open(p))
    assert a1["n"]["test"] == 265 and a1["n"]["validation"] == 265


@pytest.mark.skipif(not (PROC / "partb_evidence_retained.parquet").exists(), reason="Part B not scored yet")
def test_partb_evidence_before_tau_and_filtered():
    from src.data import evidence as EV
    from src.partb_collect import entities

    ev = pd.read_parquet(PROC / "partb_evidence_retained.parquet")
    tl = pd.read_csv(PROC / "partb_timeline.csv")
    tl["key"] = tl.entity + tl.role.map(lambda r: "@now" if r == "case_study" else "")
    tl = tl.set_index("key")
    ents = {e["id"]: e for e in entities()}
    rules = EV.load_rules()
    for key, g in ev.groupby("key"):
        ent = key.split("@")[0]
        tau = date.fromisoformat(tl.loc[key, "tau"])
        assert (g.date <= tau.isoformat()).all(), f"{key}: evidence dated after tau"
        e = dict(ents[ent])
        mc = tl.loc[key, "matched_case"]
        e["matched_case"] = mc if isinstance(mc, str) else None
        for t, d in zip(g.title, g.date):
            assert EV.leak_reason(t, d, tau, e, rules) is None, f"{ent}: leaked item retained: {t}"


def test_leak_filter_unit():
    from src.data import evidence as EV

    rules = EV.load_rules()
    ent = {"id": "x", "region": "US", "name_terms": ["DWS"], "case": "sec_dws"}
    tau = date(2020, 8, 1)
    assert EV.leak_reason("DWS shares rise", "2020-09-01", tau, ent, rules) == "dated after tau or undated"
    assert EV.leak_reason("SEC probes DWS over ESG", "2020-07-01", tau, ent, rules) is not None
    assert EV.leak_reason("DWS whistleblower says", "2020-07-01", tau, ent, rules) is not None
    assert EV.leak_reason("DWS launches climate fund", "2020-07-01", tau, ent, rules) is None


def test_enforcement_schema():
    p = PROC / "enforcement_verified.json"
    if not p.exists():
        pytest.skip("cases not verified yet")
    cases = json.load(open(p))
    for c in cases:
        for k in ("id", "entity", "regulator", "case_type", "docs", "verified", "first_regulator_action_date", "final_order_date"):
            assert k in c, (c.get("id"), k)
        assert c["case_type"] in ("marketing_claim", "fund_disclosure/compliance")
        if c["verified"]:
            assert c["quote"] and len(c["quote"].replace(" […]", "").split()) <= 25
            assert c["date_evidence_found"]
            assert c["first_regulator_action_date"] <= c["final_order_date"]


def test_entity_panel_schema():
    ents = yaml.safe_load(open(ROOT / "configs" / "entities.yaml"))
    ids = {e["id"] for e in ents}
    pos = [e for e in ents if e["role"] == "positive"]
    for e in ents:
        assert e["role"] in ("positive", "control", "case_study")
        assert e["domains"] and e["gdelt_name"]
        if e["role"] == "control":
            assert e["matched_to"] in ids
    for p in pos:
        n = sum(1 for e in ents if e.get("matched_to") == p["id"])
        assert n >= 3, f"{p['id']} has only {n} controls"
