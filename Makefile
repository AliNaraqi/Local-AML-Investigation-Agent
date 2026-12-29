# Convenience targets. Every one is a thin wrapper over the `aml` CLI; nothing
# here does work the CLI cannot.
VENV    ?= .venv
PY      ?= $(VENV)/bin/python
AML     ?= $(VENV)/bin/aml
DATASET ?= HI-Small
MODEL   ?= xgboost

.PHONY: help install test test-slow lint pipeline demo dashboard serve clean offline-check

help:
	@grep -E '^[a-z-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "};{printf "  %-16s %s\n", $$1, $$2}'

install:  ## Create the venv and install everything
	uv venv --python 3.11 $(VENV)
	uv pip install -e ".[dev,detection,agent]"

test:  ## Fast test suite
	$(PY) -m pytest

test-slow:  ## Real-data audits (needs an ingested dataset)
	$(PY) -m pytest -m slow

lint:  ## Ruff
	$(VENV)/bin/ruff check src tests dashboard

pipeline:  ## Full pipeline on the real dataset
	$(AML) ingest   --dataset $(DATASET)
	$(AML) split    --dataset $(DATASET)
	$(AML) features --dataset $(DATASET)
	$(AML) validate --dataset $(DATASET) --strict
	$(AML) train    --dataset $(DATASET)
	$(AML) alerts   --dataset $(DATASET) --model $(MODEL)

demo:  ## Miniature synthetic release, no download needed
	$(AML) demo

dashboard:  ## Streamlit dashboard on localhost
	$(VENV)/bin/streamlit run dashboard/app.py --server.address 127.0.0.1

serve:  ## MCP evidence server for one case (set CASE_ID, ACCOUNT, FROM, TO)
	$(AML) serve --case-id $(CASE_ID) --account-id $(ACCOUNT) \
	  --window-start $(FROM) --window-end $(TO)

offline-check:  ## Prove the pipeline runs with outbound network disabled
	$(PY) scripts/offline_check.py

clean:  ## Remove caches (never data or models)
	rm -rf .pytest_cache .ruff_cache **/__pycache__
