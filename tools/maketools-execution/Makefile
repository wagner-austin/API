# tools/maketools' deploy cases, executed on a rootless daemon (board task
# 465689f5).
#
# `make check` here runs tools/maketools' `execution` target: each service
# covered goes through the real compose_up, must pass its compose file's own
# healthcheck, and goes through the real compose_down, under a project minted
# for the run. It is the fleet project tools/maketools-execution, which
# requires the `linux` and `docker` tags, so the fleet builds it as a node's
# execdocker user against that user's rootless daemon, which cannot reach the
# stack's. tools/maketools' own `make check` skips the cases on every
# machine, so without this project a service's image, entry and healthcheck
# met a real daemon only when somebody deployed it.
include ../../scripts/make/shell.mk

# The images the deploy cases build, one target per service. The fleet runs
# each as its own install step, before the timed check (registry
# projects/tools/maketools-execution.json), so the check's own builds read a
# warm build cache, the budget measures the deploys, and the verdict's
# phases= names each service's build seconds. On loki on 2026-11-01, with
# an empty build cache, the eight cases took 460 to 654 s and the check 664
# s; warm, the whole check took 31 s (MCPs board task eb6586e4). Each line
# is the build its service's compose file declares, from the repository
# root, which tools/maketools/tests/test_execution_images.py holds to those
# files and to the registry's steps. data-bank-api, music-wrapped-api,
# qr-api and turkic-api left with their packages, archived on 2026-11-01
# (MCPs board task a276f973).
#
# The deploy case's one subject is now the fixture service this directory
# holds (Dockerfile, docker-compose.yml; MCPs board task e990a28b), since
# API's second wave archives the four services below and the services left
# each reserve a GPU the rootless daemon has no runtime for. Their four
# targets stay only until the fleet's rolled registry names the fixture's
# step, and leave with the services.
.PHONY: lint test check _check-unbudgeted image-deploy-fixture image-github-stats-api \
	image-grandma-api image-opportunity-radar-api image-transcript-api

# The fixture's build prints its steps: the verdict's steps= reads each
# step's seconds off them (API tools/fleet build_steps.py).
image-deploy-fixture:
	docker build --progress plain --file ../../tools/maketools-execution/Dockerfile ../..

# The four targets the rolled registry still runs as install steps build
# nothing: no deploy case uses those images any more, and building them cold
# overran the check's 300 s budget on loki before the fixture's case ran
# (fleet job f9ed2ed1: github-stats-api 78 s, grandma-api 219 s).
image-github-stats-api:
	@echo "image-github-stats-api: no deploy case uses this image, so nothing is built"

image-grandma-api:
	@echo "image-grandma-api: no deploy case uses this image, so nothing is built"

image-opportunity-radar-api:
	@echo "image-opportunity-radar-api: no deploy case uses this image, so nothing is built"

image-transcript-api:
	@echo "image-transcript-api: no deploy case uses this image, so nothing is built"

# This directory holds no code of its own, only this recipe, so its lint is
# the grammar every tracked Makefile keeps to.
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
