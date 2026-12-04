# tools/maketools' deploy cases, executed on a rootless daemon (board task
# 465689f5).
#
# `make check` here runs tools/maketools' `execution` target: each case goes
# through the real compose_up, must pass its compose file's own healthcheck,
# and goes through the real compose_down, under a project minted for the
# run. It is the fleet project tools/maketools-execution, which requires the
# `linux` and `docker` tags, so the fleet builds it as a node's execdocker
# user against that user's rootless daemon, which cannot reach the stack's.
# tools/maketools' own `make check` skips the cases on every machine, so
# without this project the deploy path met a real daemon only when somebody
# deployed a service.
#
# The one case is the fixture service this directory holds (Dockerfile,
# docker-compose.yml). grandma-api, github-stats-api, opportunity-radar-api
# and transcript-api were the cases until API's second wave archived them on
# 2026-12-04 (MCPs board task e990a28b), and the services left,
# Model-Trainer and covenant-radar-api, each reserve a GPU the rootless
# daemon has no runtime for.
include ../../scripts/make/shell.mk

# The images the deploy cases build, one target per case. The fleet runs
# each as its own install step, before the timed check (registry
# projects/tools/maketools-execution.json), so the check's own builds read a
# warm build cache, the budget measures the deploys, and the verdict's
# phases= names each case's build seconds (MCPs board task eb6586e4). Each
# line is the build its case's compose file declares, from the repository
# root, which tools/maketools/tests/test_execution_images.py holds to those
# files and to the registry's steps.
.PHONY: lint test check _check-unbudgeted image-deploy-fixture

# The fixture's build prints its steps: the verdict's steps= reads each
# step's seconds off them (API tools/fleet build_steps.py).
image-deploy-fixture:
	docker build --progress plain --file ../../tools/maketools-execution/Dockerfile ../..

# This directory holds no Python of its own, only this recipe and the
# fixture service's Dockerfile and compose file, so its lint is the grammar
# every tracked Makefile keeps to.
lint:
	$(PYTHON) ../../tools/maketools/scripts/run.py lint-makefiles

# `make`, never $(MAKE): on serendipity $(MAKE) is a path with spaces, which
# PowerShell splits (tools/fleet-execution/Makefile carries the incident).
test:
	make -C ../maketools execution

check:
	$(PYTHON) ../../tools/maketools/scripts/run.py check-budget
	@echo "=== ALL CHECKS PASSED ==="

_check-unbudgeted: lint test
