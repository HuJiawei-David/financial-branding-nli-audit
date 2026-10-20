"""Write results/design.json: design constants of the study, read from the code and configs that use them,
so that the manuscript never hand-types a setup number."""
from __future__ import annotations

import pandas as pd

from src import partb_score as PS
from src.data import evidence as EV
from src.data.owned import MAX_PAGES
from src.utils import PROC, RESULTS, load_config, read_json, write_json


def main():
    seeds = load_config("seeds")
    sel = read_json(RESULTS / "a2_selection.json")
    a2s = read_json(PROC / "a2_split.json")
    d = {
        "window_months": 24, "lag_months": 12, "outcome_horizon_months": 36,
        "k": PS.K, "max_claims": PS.MAX_CLAIMS, "min_claims": PS.MIN_CLAIMS, "min_evidence": PS.MIN_EVIDENCE,
        "max_pages_per_domain": MAX_PAGES, "n_topics_confound": len(EV.TOPICS),
        "n_seeds": len(seeds["seeds"]), "n_folds": seeds["n_folds"], "n_bootstrap": seeds["n_bootstrap"],
        "n_permutations": seeds["n_permutations"], "holdout_fraction": 0.2,
        "n_candidates": len(sel["candidates"]), "tie_tolerance": 0.005,
        "n_dev_claims": len(a2s["dev"]), "n_test_claims": len(a2s["test"]),
        "cost_fn": 5, "cost_fp": 1, "top_fraction": 0.10, "wayback_seconds_per_request": 4.5,
        "ece_bins": 15, "n_error_examples": 40, "quote_max_words": 25, "excerpt_max_chars": 300, "target_positives": 12, "target_controls": 36, "chance_auroc": 0.5,
    }
    write_json(d, RESULTS / "design.json")


if __name__ == "__main__":
    main()
