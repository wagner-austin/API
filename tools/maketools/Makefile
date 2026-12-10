include ../../scripts/make/shell.mk

.PHONY: lint test check _check-unbudgeted lint-makefiles lift-check lift-refresh

# lift-check runs after read-only ruff and mypy checks so a lifted file that
# drifted from its MCPs pin fails by name (src/maketools/lift.py, MCPs board
# task 1b152218).
lint:
	$(PYTHON) scripts/run.py venv-check
	$(PYTHON) ../../tools/maketools/scripts/run.py lock-check
	poetry sync --no-cache --with dev
	$(PYTHON) scripts/run.py guard
	poetry run ruff check .
	poetry run ruff format --check --diff .
	$(MYPY_RESULTS) poetry run mypy src tests scripts
	$(PYTHON) scripts/run.py lint-makefiles
	$(PYTHON) scripts/run.py lift-check

# Coverage data goes to a per-run path under runs/, not the default fixed
# .coverage: two overlapping runs would corrupt one file, and several
# sessions work this repo at once. The launcher owns the token and the
# scoped cleanup; see src/maketools/test_run.py.
#
# Required validation keeps coverage; mutation is explicitly requested.
.PHONY: mutation _test-setup
test mutation: _test-setup

_test-setup:
	$(PYTHON) ../../tools/maketools/scripts/run.py lock-check
	poetry sync --no-cache --with dev

test:
	$(PYTHON) scripts/run.py test

mutation:
	$(PYTHON) scripts/run.py test --mutation

# Every package's check runs under the five-minute budget (MCPs board task
# 1b152218): check-budget runs _check-unbudgeted, the old prerequisites,
# and fails a passing check past 300 s with exit 3, naming its time.
check:
	$(PYTHON) ../../tools/maketools/scripts/run.py check-budget
	@echo "=== ALL CHECKS PASSED ==="

_check-unbudgeted: lint | test

lint-makefiles:
	$(PYTHON) scripts/run.py lint-makefiles

lift-check:
	$(PYTHON) scripts/run.py lift-check

# Re-lift every file lift-lock.json names from a commit of the MCPs checkout
# beside this repository: make lift-refresh REVISION=<sha>.
lift-refresh:
	$(PYTHON) scripts/run.py lift-refresh ../../../MCPs $(REVISION)
