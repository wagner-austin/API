# The shell every Makefile in this monorepo runs its recipes under.
#
# INCLUDED AS THE FIRST LINE OF EVERY MAKEFILE, at the depth the Makefile
# sits (`include scripts/make/shell.mk` at the root, `../scripts/make/shell.mk`
# from libs/, services/, clients/, `../../` from a package). tools/maketools'
# lint-makefiles guard refuses a Makefile that sets SHELL anywhere else, and
# refuses a recipe that uses either shell's private syntax; the grammar is in
# that guard's docstring and in tools/maketools/README.md.
#
# ONE SHELL. Every node runs Linux, and every recipe runs under /bin/sh,
# one plain command per line: `@echo` for output, make's own `$(VAR)` for
# substitution, and a script by path for anything with logic. `-eu -c` so
# an unset variable or a failing command in a line fails the line.
#
# PYTHON is the SYSTEM interpreter, used only to launch
# tools/maketools/scripts/run.py, which needs nothing installed:
# `python3`, since Debian-family Linux provides no `python`.
SHELL := /bin/sh
.SHELLFLAGS := -eu -c
PYTHON := python3

# Repository root and maketools launcher, resolved once from this prologue so
# every package Makefile shares the structured report variables below
# (MCPs board task dc4da9cc, lifted from MCPs scripts/make/shell.mk).
MAKETOOLS_ROOT := $(dir $(lastword $(MAKEFILE_LIST)))../..
MAKETOOLS_RUN := $(MAKETOOLS_ROOT)/tools/maketools/scripts/run.py
CHECK_RESULTS_PREFIX = $(if $(filter $(abspath $(MAKETOOLS_ROOT)),$(CURDIR)),,$(subst /,+,$(patsubst $(abspath $(MAKETOOLS_ROOT))/%,%,$(CURDIR))))
MYPY_RESULTS = $(PYTHON) $(MAKETOOLS_RUN) mypy-results --prefix=$(CHECK_RESULTS_PREFIX)

# check-fleet: this package's HEAD checked on a fleet node, the verdict
# waited for and printed (MCPs board task 4412816f). A session host runs no
# make check, and API had no way to put one of its own packages on the
# queue but a hand-pushed staging ref and a raw dispatch_submit. The target
# runs the ONE check-fleet, MCPs' maketools, from the MCPs clone beside this
# repository's (this file's directory is two below the root, and the clone
# one above it), which keys an API package by its bare path as the
# registry here does and reads the stack's address and keys from that MCPs
# clone; nothing of it is copied into tools/maketools. A tree with no MCPs
# clone beside it is refused when the target runs, never when make parses
# this file, so a fleet node's export of API parses as before.
# `make check-fleet TASK=<uuid>` addresses the verdict to that task.
MCPS_MAKETOOLS_RUN := $(dir $(lastword $(MAKEFILE_LIST)))../../../MCPs/packages/maketools/scripts/run.py

.PHONY: check-fleet probe probe-fleet
check-fleet:
	$(if $(wildcard $(MCPS_MAKETOOLS_RUN)),,$(error MAKETOOLS_LAUNCHER_MISSING: check-fleet runs MCPs' maketools from $(MCPS_MAKETOOLS_RUN), and no MCPs clone sits beside this one))
	$(PYTHON) -u $(MCPS_MAKETOOLS_RUN) check-fleet

# Diagnostic quick-probe targets (MCPs board task fbda6232): `make probe TESTS=<filter>`
# runs targeted pytest nodes on a fleet node without coverage or lint; `make probe-fleet
# TESTS=<filter>` stages and submits to the dedicated probe lane from a session host.
probe:
	$(PYTHON) -u $(MAKETOOLS_RUN) probe

probe-fleet:
	$(if $(wildcard $(MCPS_MAKETOOLS_RUN)),,$(error MAKETOOLS_LAUNCHER_MISSING: probe-fleet runs MCPs' maketools from $(MCPS_MAKETOOLS_RUN), and no MCPs clone sits beside this one))
	$(PYTHON) -u $(MCPS_MAKETOOLS_RUN) probe-fleet

# Every Makefile includes this file first, so the target above would be each
# package's default goal; clearing it hands that back to the Makefile's own
# first target, as before the target was added.
.DEFAULT_GOAL :=
