PYTHON ?= .venv/bin/python
RUFF := $(PYTHON) -m ruff

.PHONY: test lint format format-check typecheck check

test:
	$(PYTHON) -m unittest discover -s tests -v

lint:
	$(RUFF) check backend.py chat_storage.py streamlit_app.py tests

format:
	$(RUFF) format backend.py chat_storage.py streamlit_app.py tests

format-check:
	$(RUFF) format --check backend.py chat_storage.py streamlit_app.py tests

typecheck:
	$(PYTHON) -m mypy

check: test lint format-check typecheck
