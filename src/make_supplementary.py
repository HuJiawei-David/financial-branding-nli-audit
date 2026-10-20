"""Assemble paper/supplementary/: entity panel with exclusions, verified cases and event-date sources, leakage rules,
collection logs (query/request summaries), coverage by source, full result tables, evidence cards."""
from __future__ import annotations

import json
import shutil

import pandas as pd

from src.utils import CONFIGS, LOGS, PROC, RESULTS, ROOT

SUP = ROOT / "paper" / "supplementary"


def main():
    SUP.mkdir(parents=True, exist_ok=True)
    ent = pd.read_csv(RESULTS / "partb_entities.csv")
    cols = ["entity", "name", "role", "region", "type", "case", "matched_to", "tau", "event_date_e", "final_order_date",
            "excluded", "n_owned_sentences", "n_claims", "n_evidence", "vol_wiki_words", "vol_ngo_items", "dt_new", "dt_v1"]
    ent[[c for c in cols if c in ent]].to_csv(SUP / "S1_entity_panel_and_scores.csv", index=False)
    pd.read_csv(PROC / "event_table.csv").to_csv(SUP / "S2_enforcement_cases_and_event_dates.csv", index=False)
    shutil.copy(CONFIGS / "leakage_rules.yaml", SUP / "S3_leakage_rules.yaml")
    shutil.copy(CONFIGS / "entities.yaml", SUP / "S4_entity_panel_config.yaml")
    q = [json.loads(l) for l in open(LOGS / "queries.jsonl")] if (LOGS / "queries.jsonl").exists() else []
    pd.DataFrame(q).to_csv(SUP / "S5_news_query_log.csv", index=False)
    reqs = [json.loads(l) for l in open(LOGS / "http_requests.jsonl")]
    r = pd.DataFrame(reqs)
    r["host"] = r.url.str.extract(r"https?://([^/]+)/")
    r["outcome"] = r.status.fillna(-2).astype(int).astype(str)
    r.groupby(["host", "outcome"]).size().reset_index(name="n_requests").to_csv(SUP / "S6_http_request_summary.csv", index=False)
    pd.read_csv(RESULTS / "partb_coverage.csv").to_csv(SUP / "S7_evidence_coverage_by_source.csv", index=False)
    a2 = json.load(open(RESULTS / "a2.json"))
    pd.DataFrame([{"method": k, "family": v["family"], **{f"test_{m}": v["test"].get(m) for m in ("auroc", "auprc", "f1", "brier", "ece")},
                   "cv_auroc_mean": (v.get("cv") or {}).get("auroc", [None])[0]} for k, v in a2["methods"].items()]).to_csv(SUP / "S8_A2_all_methods.csv", index=False)
    pd.DataFrame([{"ablation": k, **v} for k, v in a2["ablations_test"].items()]).to_csv(SUP / "S9_A2_ablations_calibrated_variant_test.csv", index=False)
    pb = json.load(open(RESULTS / "partb.json"))
    pd.DataFrame([{"score": k, "label": pb["labels"].get(k, k), **{m: v[m] for m in ("auroc", "auprc", "perm_p_one_sided", "n", "n_pos")},
                   "auroc_ci_low": v["auroc_ci"][0], "auroc_ci_high": v["auroc_ci"][1]} for k, v in pb["metrics"].items()]).to_csv(SUP / "S10_partB_all_scores.csv", index=False)
    shutil.copy(ROOT / "DEVIATIONS.md", SUP / "S11_deviations_from_analysis_plan.md")
    pd.DataFrame([{"candidate_form": k, "cv_auroc_mean": v["auroc"][0], "cv_auroc_sd": v["auroc"][1],
                   "cv_brier_mean": (v.get("brier") or [None])[0]} for k, v in a2["candidates_cv"].items()]
                 ).sort_values("cv_auroc_mean", ascending=False).to_csv(SUP / "S12_A2_candidate_forms_cv.csv", index=False)
    json.dump({"secondary_tasks": a2["secondary"], "refutes_only_sensitivity": a2["sensitivity_refutes_only_test"]},
              open(SUP / "S13_A2_secondary_results.json", "w"), indent=1)
    import subprocess
    log = subprocess.run(["git", "log", "--date=iso", "--format=%h %ad %s", "--", "PREREGISTRATION.md", "results/a2_selection.json",
                          "results/a2.json", "DEVIATIONS.md"], capture_output=True, text=True, cwd=ROOT).stdout
    shutil.copy(ROOT / "PREREGISTRATION.md", SUP / "S14_analysis_plan.md")
    hist = SUP / "S14_analysis_plan_git_history.txt"
    # never replace the record of the original working repository with a shorter history (e.g. a fresh release clone)
    if not hist.exists() or len(log.splitlines()) >= len(hist.read_text().splitlines()):
        hist.write_text(log)
    if (ROOT / "REVIEW_LOG.md").exists():
        shutil.copy(ROOT / "REVIEW_LOG.md", SUP / "S15_independent_review_and_responses.md")
    (SUP / "README.md").write_text(
        "# Supplementary material\n\n"
        "- S1 entity panel (positives, matched controls, case-study firms) with cutoffs, exclusions and scores\n"
        "- S2 verified enforcement cases: regulator, document URL, verbatim quote, amount, earliest-report source\n"
        "- S3 leakage rules; S4 entity panel configuration (domains, search names)\n"
        "- S5 log of every news-index query (status, items); S6 summary of all HTTP requests by host and outcome\n"
        "- S7 evidence coverage per institution and source\n"
        "- S8–S10 full result tables (A2 methods, A2 ablations of the calibrated variant, Part B scores)\n"
        "- S11 deviations from the analysis plan, with timing relative to results\n"
        "- S12 all candidate claim-level forms (development-pool CV); S13 secondary A2 tasks and REFUTES-only sensitivity\n"
        "- S14 analysis plan as committed before test evaluation, with its git history\n"
        "- S15 independent critical review of the manuscript and responses\n"
        "- evidence_cards.md: evidence cards of the case-study institutions (top three claims each)\n")


if __name__ == "__main__":
    main()
