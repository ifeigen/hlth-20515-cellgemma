PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest

.PHONY: data baselines test repro paper clean

data:
	$(PYTHON) -u src/prep_datasets.py --step all

baselines:
	$(PYTHON) -u src/evaluate_benchmark.py --baselines-only

test:
	$(PYTEST) -v tests/test_verifiers.py

repro:
	$(PYTHON) -u src/build_repro_manifest.py

paper:
	cd paper && pdflatex -interaction=nonstopmode hlth20515_cellgemma.tex && pdflatex -interaction=nonstopmode hlth20515_cellgemma.tex && pdflatex -interaction=nonstopmode hlth20515_cellgemma.tex

clean:
	rm -rf __pycache__ src/__pycache__ tests/__pycache__ .pytest_cache
