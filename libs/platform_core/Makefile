include ../../scripts/make/shell.mk

.PHONY: lint test check _check-unbudgeted

lint:
	$(PYTHON) ../../tools/maketools/scripts/run.py venv-check
	$(PYTHON) ../../tools/maketools/scripts/run.py lock-check
	poetry sync --no-cache --with dev
	$(PYTHON) ../../tools/maketools/scripts/run.py guard
	poetry run ruff check .
	poetry run ruff format --check --diff .
	$(MYPY_RESULTS) poetry run mypy src tests scripts

# Test running lives in the shared launcher, tools/maketools (the ``test``
# command), so it is defined once instead of being copy-pasted into every
# Makefile. That duplication is why a process-lifecycle bug had to be fixed
# 36 times rather than once.
#
# The launcher keeps the per-run coverage path this recipe always had:
# coverage writes one SQLite file at a fixed path, and two overlapping runs
# corrupt it, which surfaces as a spurious failure on a run whose tests all
# passed; several sessions work this repo at once, so overlap is normal. It
# adds a pre-run sweep and runs the suite in a new session it reaps, so a run
# that dies cannot strand its xdist workers; its module header carries the
# 2026-08-19 incident that motivated both.
#
# Required validation keeps coverage; mutation is explicitly requested.
.PHONY: mutation _test-setup
test mutation: _test-setup

_test-setup:
	$(PYTHON) ../../tools/maketools/scripts/run.py lock-check
	poetry sync --no-cache --with dev

test:
	$(PYTHON) ../../tools/maketools/scripts/run.py test

mutation:
	$(PYTHON) ../../tools/maketools/scripts/run.py test --mutation

check:
	$(PYTHON) ../../tools/maketools/scripts/run.py check-budget
	@echo "=== ALL CHECKS PASSED ==="

_check-unbudgeted: lint | test
