PYTHON ?= .venv/bin/python

.PHONY: setup download train quick test lint

setup:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements.txt

download:
	$(PYTHON) scripts/download_data.py

train:
	$(PYTHON) main.py

quick:
	$(PYTHON) main.py --quick

test:
	.venv/bin/pytest -v

lint:
	.venv/bin/ruff check .
