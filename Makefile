# The executable definition of MuFinder's local commands. README.md,
# docs/quality_and_automation.rst, the PR template and CI refer to these
# targets rather than spelling the commands out.

PYTHON ?= python

# The full suite runs in the foreground with at most 4 workers locally: each
# xdist worker loads Qt, and more workers can exhaust the machine. Linux CI uses
# PYTEST_WORKERS=auto and Windows CI uses 2. `--dist loadscope` keeps each test module (or
# `Test*` class) on one worker so module-scoped fixtures and AST caches are not
# rebuilt across workers, and `--max-worker-restart=0` makes a crashed worker
# fail fast with its traceback instead of spawning a replacement worker under
# `loadscope`.
PYTEST_WORKERS ?= 4
PYTEST_ARGS ?=
PYTEST_XDIST = -n $(PYTEST_WORKERS) --dist loadscope --max-worker-restart=0

# CI splits the suite into SHARDS groups that run on separate runners.
# test-shard runs group SHARD and writes its coverage data to
# .coverage.shard-SHARD with no report and no gate; `make coverage` combines
# every shard's data and enforces the threshold from [tool.coverage.report].
# Local shards use pytest-split, including explicit selectors in PYTEST_ARGS.
# CI_SHARD=1 selects whole files before collection, records fresh timings
# separately from the pinned cache and checks against a full collection on
# shard 1. Keep the status probe on the local path.
# CI passes SHARDS for four Linux shards, eight Windows shards or four
# screenshot shares. The default serves local runs of either target.
SHARDS ?= 4
SHARD ?= 1
SHARD1_OVERHEAD ?= 0

# Default focused set for test-fast: CASTEP output parsing, submission
# planning, job lifecycle, the local runner and selected dashboard and submission checks.
# Override with FILES="tests/path/test_x.py ...".
FILES ?= \
	tests/castep_io/test_output_parser.py \
	tests/app/test_workflow_submission.py \
	tests/services/test_job_execution_controller.py \
	tests/services/test_local_runner.py \
	tests/app/test_submission_dialog.py \
	tests/app/test_castep_setup_dialog.py \
	tests/app/test_convergence_widget.py \
	tests/app/test_job_dashboard.py::test_dashboard_row_buttons_run_their_action_for_their_job \
	tests/app/test_job_dashboard.py::test_dashboard_dismiss_button_confirms_before_dismissing \
	tests/app/main_window/test_planned_jobs_submission.py::test_an_accepted_run_writes_its_jobs_files_journal_and_cluster_targets

.PHONY: logos install test test-unit test-shard coverage test-fast harness screenshots screenshots-shard docs lint format quality

# Equivalent: uv sync --extra dev --extra scientific-backends
install:
	$(PYTHON) -m pip install -e ".[dev,scientific-backends]"

logos:
	$(PYTHON) scripts/build_logo_assets.py

test:
	$(PYTHON) -m pytest $(PYTEST_XDIST) -m "not screenshots" $(PYTEST_ARGS)

test-unit:
	$(PYTHON) -m pytest $(PYTEST_XDIST) --no-cov --ignore=tests/app -m unit $(PYTEST_ARGS)

# The shards skip the tests that check the documentation screenshots: CI's
# docs-screenshots jobs render every one of them (see screenshots-shard).
test-shard: export COVERAGE_FILE = .coverage.shard-$(SHARD)
ifeq ($(CI_SHARD),1)
SHARD_ARGS = @.pytest_cache/shard-$(SHARD).txt --durations=25 --store-durations --clean-durations --durations-path=.test_durations.shard-$(SHARD)
else
SHARD_ARGS = --splits $(SHARDS) --group $(SHARD) --splitting-algorithm duration_based_chunks
endif
test-shard:
ifeq ($(CI_SHARD),1)
	$(PYTHON) -m scripts.select_test_shard $(SHARD)/$(SHARDS) --shard1-overhead $(SHARD1_OVERHEAD)
ifeq ($(SHARD),1)
	$(PYTHON) -m pytest -p scripts.collect_test_ids --collect-only -qq --no-cov -m "not screenshots"
endif
endif
	$(PYTHON) -m pytest $(PYTEST_XDIST) $(SHARD_ARGS) \
		-m "not screenshots" --cov-report= --cov-fail-under=0 $(PYTEST_ARGS)

coverage:
	$(PYTHON) -m coverage combine --keep
	$(PYTHON) -m coverage report

test-fast:
	$(PYTHON) -m pytest --no-cov $(FILES)

harness:
	$(PYTHON) -m pytest --no-cov tests/test_agent_harness.py

# The documentation screenshots are rendered from the application, not committed:
# scripts/render_docs_screenshots.py (the scripts/docs_screenshots package)
# writes them to docs/_generated/screenshots and touches its .stamp once every
# screenshot is written. `make screenshots` always renders; `make docs` renders
# only when a render input is newer than the stamp or the stamp is missing.
SCREENSHOT_STAMP = docs/_generated/screenshots/.stamp
SCREENSHOT_SOURCES = $(shell find scripts/docs_screenshots scripts/render_docs_screenshots.py \
	src/mufinder tests/fixtures uv.lock -type f -not -path '*/__pycache__/*' -not -name '*.pyc')

screenshots:
	$(PYTHON) scripts/render_docs_screenshots.py

# CI renders the screenshots as SHARDS shares on separate runners; this renders
# share SHARD and does not touch the stamp.
screenshots-shard:
	$(PYTHON) scripts/render_docs_screenshots.py --shard $(SHARD)/$(SHARDS)

$(SCREENSHOT_STAMP): $(SCREENSHOT_SOURCES)
	$(PYTHON) scripts/render_docs_screenshots.py

docs: $(SCREENSHOT_STAMP)
	$(PYTHON) -m sphinx -W -b html docs docs/_build/html

# ruff is installed by the dev extra, pinned to one minor version so local
# formatting matches CI. lint checks both the lint rules and the formatting;
# format rewrites the files in place.
RUFF_PATHS = src tests scripts docs/api/examples docs/conf.py packaging

lint:
	$(PYTHON) -m ruff check $(RUFF_PATHS)
	$(PYTHON) -m ruff format --check $(RUFF_PATHS)

format:
	$(PYTHON) -m ruff format $(RUFF_PATHS)

quality: lint docs test
