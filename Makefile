# Reproducible pipeline. `make all` runs from cached raw data to the final documents and verifies them.
# `make fresh` deletes derived results and re-downloads the public datasets (cached third-party web responses are
# kept: GDELT, the Wayback Machine and regulator pages are rate-limited; set FRESH=1 to refetch them anyway).
PY := .venv/bin/python
CAF := $(shell command -v caffeinate >/dev/null 2>&1 && echo "caffeinate -i")

.PHONY: all smoke venv test partA partB collect collect-gdelt refs figures paper pdf verify fresh clean-derived

all: test partA partB refs figures paper verify

venv:
	python3 -m venv .venv && $(PY) -m pip install -r requirements.lock

smoke:
	$(CAF) $(PY) -m src.smoke

test:
	$(PY) -m pytest -q tests

partA:
	$(PY) -m src.models_meta   # revisions, licences and sizes of the model checkpoints (local cache + hub tags)
	$(CAF) $(PY) -m src.a2_features
	$(CAF) $(PY) -m src.a1_claims
	@test -f results/a2_selection.json || $(CAF) $(PY) -m src.a2_verify cv   # selection is frozen once created
	$(CAF) $(PY) -m src.a2_verify test
	$(CAF) $(PY) -m src.a2_extra
	$(CAF) $(PY) -m src.a2_more_baselines   # post hoc verifiers; model outputs cached in data/processed/more_baselines_cache
	$(PY) -m pytest -q tests/test_leakage_and_splits.py

# Part B data collection (Wayback owned pages, Wikipedia revisions, NGO pages). Cached per institution.
collect:
	$(PY) -m src.data.enforcement
	$(PY) -m src.partb_collect timeline
	$(CAF) $(PY) -m src.partb_collect owned
	$(CAF) $(PY) -m src.partb_collect owned_cases
	$(CAF) $(PY) -m src.partb_collect ngo_wiki
	$(CAF) $(PY) -m src.partb_collect ngo_wiki_cases

# Optional: GDELT news queries (heavily throttled; can take many hours; sensitivity analysis only).
collect-gdelt:
	$(CAF) $(PY) -m src.partb_collect evidence_main
	$(CAF) $(PY) -m src.partb_collect evidence_cases

partB: collect
	$(CAF) $(PY) -m src.partb_score
	$(PY) -m src.partb_eval
	$(PY) -m src.partb_extra
	$(PY) -m src.partb_cards
	$(PY) -m src.design
	$(CAF) $(PY) -m src.cost
	$(PY) -m src.make_supplementary
	$(PY) -m pytest -q tests/test_leakage_and_splits.py

refs:
	$(PY) -m src.refs

figures:
	$(PY) -m src.viz.figures

paper:
	$(PY) -m src.build_paper
	$(PY) -m src.build_titlepage

pdf:
	$(PY) -m src.make_pdf

verify:
	$(PY) -m src.verify_paper

clean-derived:
	rm -rf results/*.json results/*.csv results/*.parquet results/models figures/* paper/build paper/pdf \
	       paper/manuscript_anonymized.* paper/highlights.* paper/glossary.* paper/cover_letter.* paper/title_page.docx \
	       data/processed/a2_*.parquet

fresh: clean-derived
	git checkout -- results/a2_selection.json 2>/dev/null || true   # the frozen CV selection is part of the record
	rm -rf data/raw/datasets
	$(MAKE) smoke
