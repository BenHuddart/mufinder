Quality and Automation
======================

Quality gates
-------------

All implemented and future functionality must satisfy these gates:

- Unit and integration tests must pass.
- Lint and formatting checks must pass (``make lint``).
- Agent-harness structural tests must pass.
- Coverage must remain at or above 85 percent (enforced by pytest-cov).
- Sphinx documentation must build with warnings treated as errors.
- New functionality is incomplete until tests and docs are included.

.. _agent-verification:

Agent verification
~~~~~~~~~~~~~~~~~~

Before review, run focused tests for the affected files with ``make test-fast FILES="…"``,
followed by ``make lint``, ``make harness``, ``make docs`` and the local test
tier that matches the diff:

- **Pure non-``app`` changes** (no edits under ``src/mufinder/app/``,
  ``tests/conftest.py`` or ``tests/support/``): run ``make test-unit``.
- **App or shared-test-infrastructure changes** (any edit under
  ``src/mufinder/app/``, ``tests/conftest.py`` or ``tests/support/``): run the
  full ``make test``.

When the maintainer approves a batch of changes for autonomous execution, agents
may omit local ``make test`` for each pull request in the batch. All other local
checks (focused tests, ``make test-unit``, ``make lint``, ``make harness`` and
``make docs``) still apply. This exception applies whether the agent stops at
draft pull requests or has separate permission to merge.

Record the focused tests and any omitted local run in the pull request. Report
CI results and combined coverage separately. Both ``make test`` and CI shards
exclude tests marked ``screenshots`` (while keeping the unmarked registry and
caption checks in ``tests/docs/test_docs_screenshots.py``); CI renders or
restores the images in separate jobs, and ``make test-fast
FILES="tests/docs/test_docs_screenshots.py"`` runs the local image decode and
size checks.

Every merge requires full CI on the current pull request head, including all test
and screenshot shards and the combined coverage gate. After a push, check the new
commit. If CI is unavailable or incomplete, leave the pull request open.

Windows development
-------------------

Use native 64-bit Windows Python 3.12, Git, uv and the Visual Studio Build
Tools with the C++ desktop workload and Windows SDK. The scientific extras
install NumPy but omit muLFC on Windows. Build the same version as the Windows
release after each exact sync. From PowerShell in the checkout run::

    uv sync --locked --python 3.12 --extra dev --extra scientific-backends
    uv pip install --python .venv/Scripts/python.exe git+https://github.com/bonfus/muLFC.git@v0.0.4
    .venv/Scripts/python.exe -c "import lfclib, mulfc, muesr"

Use GNU Make with POSIX find and Bash on the path. Keep the checkout and
Windows temporary directory short. On systems with the 260-character path
limit, allow room for pytest's worker and test folders, nested project
entities and temporary files for atomic saves. Aim for a private Windows
``TEMP`` and ``TMP`` path of 30 characters or fewer. A deep temporary directory
can cause a save to fail even when the project folder itself fits.

Run the targets below with the Windows interpreter, including when Make runs
under WSL. In a WSL shell in the mounted checkout use
``make PYTHON=.venv/Scripts/python.exe test PYTEST_WORKERS=2``. Use a desktop
session with working OpenGL for the documentation render.

Local commands
--------------

The ``Makefile`` is the single definition of the local commands; this page, the
README, the pull-request template and CI refer to its targets. Pass
``PYTHON=/path/to/python`` to use a specific interpreter.

- ``make install`` installs MuFinder editable with the ``dev`` and
  ``scientific-backends`` extras, both of which the test suite needs.
  ``uv sync --extra dev --extra scientific-backends`` is equivalent.
  On Windows both need the extra muLFC step in `Windows development`_.
- ``make test`` runs the full suite (excluding tests marked ``screenshots``,
  matching ``make test-shard``) with the 85 percent coverage gate on four
  ``pytest-xdist`` workers using ``--dist loadscope``. Run it in the foreground
  and keep it at four workers or fewer: each worker loads Qt, and more can
  exhaust the machine. The gate is ``fail_under`` in ``[tool.coverage.report]``,
  the one place the threshold is set.
- ``make test-unit`` runs the non-``app`` tests marked ``unit`` on
  ``pytest-xdist`` workers (``--dist loadscope``) without coverage
  (``--ignore=tests/app -m unit``) as a fast local unit feedback loop and the
  required local test tier for pure non-``app`` changes. Because
  ``tests/conftest.py`` imports Qt and widget helpers lazily, pure unit workers
  run without importing ``PySide6.QtWidgets``.
- ``make test-shard SHARD=n SHARDS=m`` runs group ``n`` of ``m`` contiguous
  duration-balanced chunks of the suite (``pytest-split`` with
  ``--splitting-algorithm duration_based_chunks`` and ``--dist loadscope``) and
  writes that group's coverage data to ``.coverage.shard-n`` with no report and
  no gate. ``make coverage`` combines every ``.coverage.shard-*`` file and
  enforces the gate. CI adds ``CI_SHARD=1`` to select whole files before
  collection on four test shards per platform. All shards
  deselect the tests marked ``screenshots``, which check the rendered
  documentation screenshots. CI renders those in separate jobs.
- ``make test-fast`` runs focused tests without coverage. With no arguments it
  runs the targeted execution checks listed below. Use ``make test-fast
  FILES="tests/science/test_supercell.py"`` to select specific files.
  Where Bash is available, the shell template and cluster keyword tests pass
  both packaged templates and rendered scripts to ``bash -n`` on standard input
  as UTF-8 bytes with LF line endings. This keeps Windows checkout paths and
  output newline translation out of the syntax check.
- ``make harness`` runs the AST- and filesystem-only agent-harness structural
  and test-policy checks (``tests/test_agent_harness.py``, completing in under
  1.5 s without importing ``PySide6``, ``numpy``, ``scipy``, ``ase`` or
  ``mufinder`` modules at runtime).
- ``make screenshots`` renders the documentation screenshots into
  ``docs/_generated/screenshots`` (see `Documentation screenshots`_), and
  ``make screenshots-shard SHARD=n SHARDS=m`` renders share ``n`` of ``m``.
- ``make docs`` renders the screenshots when they are out of date (see `When
  the renderer runs`_), then builds this Sphinx site with warnings treated as
  errors.
- ``make lint`` runs ``ruff check`` and ``ruff format --check`` over ``src``,
  ``tests``, ``scripts``, the API example scripts in ``docs/api/examples``,
  ``docs/conf.py`` and ``packaging`` (see `Code formatting`_).
- ``make format`` applies ``ruff format`` to the same files.
- ``make quality`` runs ``lint``, ``test`` and ``docs``, the gates CI enforces.

To skip the Qt widget tests while iterating, run ``make test-unit`` or select by
marker with ``python -m pytest --no-cov -m "not gui"``. ``tests/conftest.py``
marks every test under ``tests/app/`` or using the ``qapp`` fixture as ``gui``
and every other test as ``unit``.

Code formatting
---------------

``ruff format`` owns the layout of every Python file that ``make lint`` checks.
It runs with its defaults and a line length of 100, set in ``[tool.ruff]`` in
``pyproject.toml``. Run ``make format`` before committing: ``make lint`` fails on
any file the formatter would change, and CI runs ``make lint``. Layout is not
hand-tuned and is not a review topic.

The ``dev`` extra pins ruff to one minor version, because the formatter's style
can change between minor releases and a different version would reformat files
that CI accepts. CI installs the exact version in ``uv.lock``; the pin keeps a
``pip`` install (``make install``) on the same minor version. Patch releases do
not change the formatter's style, so ``uv lock --upgrade-package ruff`` within
the pinned minor version can ride along with any change.

Moving to a new minor version is a pull request of its own:

1. Raise the range in the ``dev`` extra to the next minor version, for example
   ``ruff>=0.18,<0.19``, and run ``uv lock --upgrade-package ruff``.
2. Run ``make format``, then ``make lint``, and fix anything the new version's
   lint rules report.
3. Commit the version change, then the ``make format`` output alone in a
   ``style:`` commit.
4. If the formatter changed any file, add the ``style:`` commit's hash to
   ``.git-blame-ignore-revs`` in a third commit, and merge the pull request with
   a merge commit. If it changed nothing, squash as usual.

Open the pull request when few others are open: every branch cut before it
needs the update step at the end of this section.

The formatter removes the indentation that every line of a docstring after the
summary shares. An indented example keeps its indentation only when a line of
prose at the docstring's own indentation sits beside it, such as ``Usage:``
before an indented command.

``.git-blame-ignore-revs`` lists the commits that only reformat code. GitHub's
blame view skips them; to do the same locally, run this once per clone::

    git config blame.ignoreRevsFile .git-blame-ignore-revs

A pull request that reformats code is merged with a merge commit rather than
squashed, so the reformatting commit keeps the hash listed in
``.git-blame-ignore-revs``.

To bring a branch cut before a reformat up to date, run ``make format`` on the
branch and commit the result, then merge ``main``. Both sides then carry the
same layout, so the only conflicts left are real ones.

PySide test shutdown note
-------------------------

The pytest configuration in ``tests/conftest.py`` includes a final
``atexit`` process-exit hook. This is intentional: some macOS/PySide6 runs
can trigger a segmentation fault during late interpreter shutdown after tests
and coverage have already completed.

The hook records pytest's final exit status, flushes stdout/stderr, and exits
the process deterministically so CI and local runs report stable outcomes
without post-run crashes.

Test-suite performance
----------------------

CI runs on 4-vCPU runners. Keep these in place when changing the test setup:

- **Fast-fail lint and four-shard Linux CI runs.** The ``lint`` job runs
  ``make lint``, ``make harness`` and the ``.test_durations`` cache lookup
  before ``test-shard`` starts (``needs: lint``), so style, harness and
  test-policy failures report immediately without booting four test runners.
  Linux CI splits the suite into four sets of files and runs each on its own
  runner with a 20-minute job timeout. System library installation
  checks ``dpkg -s`` for each package first, skips ``apt-get`` when all
  required libraries are already present, and passes ``--no-install-recommends``
  when installing missing packages. Coverage is measured per shard and combined before the gate, so the
  threshold applies to the whole suite exactly as in ``make test``. Each shard
  uploads its ``.coverage.shard-n`` file as a ``coverage-shard-n`` artifact,
  and the ``tests`` job deletes them once the gate passes (see
  `Automation policy`_).
- **CI file selection and verification.** On both platforms
  ``scripts.select_test_shard`` lists ``test_*.py`` and ``*_test.py`` under
  ``tests/`` and totals recorded seconds per current file. It assigns whole
  files longest first to the lightest shard via ``scripts.docs_screenshots.shards.partition``,
  breaking ties by path and shard number. Unknown files use the median known
  weight (minimum weight 0.1 s). To offset shard 1's serial unsplit
  ``--collect-only`` step, ``--shard1-overhead`` (passed through ``Makefile``
  as ``SHARD1_OVERHEAD``) seeds shard 1's initial load in single-worker
  duration seconds (``effective_workers * serial_collect_seconds``: ``180`` on
  Windows at ``PYTEST_WORKERS=4`` for ~64 s collection at ~2.8x effective
  parallelism, and ``32`` on Linux at 4 vCPUs for ~8 s collection) whenever
  ``count > 1`` and recorded timings
  exist; if seeding would leave any shard empty, selection falls back to the
  unseeded split. A missing or malformed timing history gives equal file
  weights (without seeding) and counts as empty for cache refresh. Each shard
  passes only its paths to pytest
  through an argument file and records fresh timings separately in
  ``.test_durations.shard-n``. Shard 1 also uploads ``.test_ids.shard-1``
  from an unsplit serial ``--collect-only --no-cov -m "not screenshots"``
  run. ``scripts.merge_test_shards`` requires readable, non-empty SQLite coverage
  data and valid nonempty timings from every shard and checks that the IDs match
  that collection exactly once. Logs include counts and SHA256 digests for the selected
  files, collected IDs and merged IDs.
- **Recorded durations and budget enforcement.** The Linux ``lint`` job
  looks up the newest duration cache once per run with branch-first fallback
  (``test-durations-<ref>-`` → ``test-durations-main-`` → ``test-durations-``),
  and every shard restores that exact key so all four split from the same file
  (a shard whose entry has gone fails rather than split differently). Each
  shard records the durations of the tests it ran (``--store-durations
  --clean-durations``) and uploads them in its ``coverage-shard-n`` artifact.
  For tests with subtests the controller records setup, the entire parent call
  and teardown once. The parent call already includes its subtests, whose
  individual times remain in pytest's reports but do not add to the shard
  estimate. The ``tests`` job always merges all four shard duration files into
  one ``.test_durations`` file and runs ``scripts/check_test_durations.py``
  even if the combined coverage gate fails, writing a Top-20 slowest-tests and
  Top-10 slowest-scopes Markdown table to ``$GITHUB_STEP_SUMMARY`` and failing
  CI if either coverage falls below the gate or any unlisted test exceeds
  ``10.0 s`` (or unlisted ``loadscope`` scope exceeds ``90.0 s``). When both
  gates pass, it saves a branch-scoped cache entry on ``main``, on
  ``workflow_dispatch``, or whenever at least 20 percent of collected nodeids
  were missing from the restored cache. If the cache expires after the
  shards restore it, the ``tests`` job counts all IDs as missing for refresh.
  Local ``make test-shard`` without
  ``CI_SHARD=1`` splits by test count when there is no timing file.
- **Scope-local workers.** ``make test``, ``make test-unit`` and
  ``make test-shard`` run ``pytest-xdist`` with ``--dist loadscope`` and
  ``--max-worker-restart=0``, keeping each test module (and each ``Test*``
  class inside a module) on one worker so module-scoped fixtures and AST caches
  are not rebuilt across workers, and failing fast with the worker's traceback
  instead of restarting a crashed worker under ``loadscope``. Large test
  modules group independent tests into cohesive ``Test*`` classes. CI assigns each
  file to one shard. Within that shard, ``loadscope`` can schedule each class
  on a separate worker, while module-level functions share a single scope.
- **``uv`` installs.** CI installs from ``uv.lock`` with
  ``uv sync --locked``, which takes seconds where ``pip`` took close to a
  minute per job. Linux jobs and ``windows-shard`` keep ``setup-uv``'s download
  cache enabled so full dependency syncs avoid re-downloading and unpacking
  wheels; the lightweight Windows aggregation job sets ``enable-cache: false``
  and installs only locked ``coverage`` parsed from ``uv.lock`` via stdlib
  ``tomllib`` plus the dependency-free editable package
  (``uv pip install --no-deps -e .``). ``--locked`` fails the job when
  ``uv.lock`` does not match ``pyproject.toml``, so a stale lock cannot merge;
  run ``uv lock`` and commit the result to fix it.

- **Incremental garbage collection between tests.** The autouse per-test Qt
  cleanup in ``tests/conftest.py`` runs ``gc.collect()`` after each GUI test so
  leaked widgets are destroyed before the next one starts. A full collection
  walks every tracked object (around 200k once Qt, VTK, SciPy and matplotlib
  are imported), and paying that after every test would cost close to half of
  the suite's run time. The cleanup therefore freezes each collection's
  survivors with ``gc.freeze()``, so the next collection only scans what the
  next test allocated. Every 250 GUI-test teardowns per worker — and at
  session finish — the cleanup unfreezes everything and runs a full collection,
  so a reference cycle that outlives one test is still reclaimed.
- **``sys.monitoring`` coverage.** ``[tool.coverage.run]`` sets
  ``core = "sysmon"``, which measures line coverage with much less overhead
  than the default C tracer on Python 3.12+. Enabling branch coverage would
  silently fall back to the slower tracer on Python 3.12 and 3.13.
- **Slow-test report.** CI passes ``--durations=25``, so the slowest test
  phases are listed at the end of every CI shard log. Check that list when CI time
  creeps up; locally, ``make test PYTEST_ARGS="--no-cov --durations=25"``
  gives the same report.

- **Fixture and harness costs.** ``tests/conftest.py`` redirects ``QSettings``
  to a worker-scoped temporary root for the whole session; GUI tests that
  already request ``tmp_path`` switch ``QSettings`` to that ``tmp_path``, while
  other GUI tests bind a unique, non-materialized path
  ``<session-root>/t-<n>`` via ``use_temporary_settings`` so zero directories
  are created unless ``QSettings`` flushes to disk. ``_after_qt_cleanup``
  depends on ``_isolate_qsettings`` so Qt windows close, flush close-time
  settings, delete widgets, and run teardown GC before ``QSettings`` switches
  back to the session root. Pure ``unit`` tests without ``qapp`` skip per-test
  ``QSettings`` switching, automatic per-test ``MonkeyPatch`` allocation (tests
  that request ``monkeypatch`` explicitly still receive it), Qt widget
  teardown, and widget-module imports. A session-installed wrapper on
  ``mufinder.castep_setup._app_data_directory`` resets its per-test state
  between tests and allocates an isolated catalog directory under a
  worker-local temporary root lazily with ``mkdtemp`` only when
  ``_app_data_directory()`` is called. ``tests/test_agent_harness.py`` carries
  ``pytest.mark.xdist_group("harness")``, caches file text and read-only syntax
  trees by ``Path`` across checks, scopes literal Qt style AST walks to
  ``src/mufinder/app``, skips Qt/schema/settings fixture imports during
  standalone harness runs (zero ``PySide6``, ``numpy``, ``scipy``, ``ase`` or
  ``mufinder`` runtime imports), and releases its caches on module exit.
- **Canonical theme and drift restoration.** The session ``qapp`` fixture
  patches ``QFontDatabase.systemFont`` for ``GeneralFont`` to ``12 px``
  (``text_scale() == 1.0``), applies MuFinder's light theme once, detaches
  the theme trackers, and snapshots that canonical state. At teardown,
  function-scoped ``monkeypatch`` patches unwind, per-test Qt cleanup detaches
  trackers without wiping the base style or registered fonts and deletes the
  test's windows, ``restore_app_theme`` callbacks run, and an ``O(1)``
  canonical-state check finishes teardown—doing zero work when untouched and
  restoring canonical light theme at designed scale only when theme mode,
  text scale, base style, stylesheet, palette, tooltip palette, or application
  font drifted.
- **Tracked unparented worker-thread cleanup.** Per-test Qt teardown inspects
  already-imported thread registries through ``sys.modules.get`` (never
  importing ``mufinder.app`` in pure-unit tests): it calls ``worker.stop()``
  before ``QThread.quit()`` and a bounded ``wait`` on
  ``mufinder.app.relaxation_import_dialog._LIVE_SCANS``, quits and waits on
  ``mufinder.app.cluster_connection_check._LIVE_ATTEMPTS``, waits boundedly on
  ``mufinder.app.uep_wizard._ABANDONED_UEP_THREADS``, checks
  ``mufinder.app.cluster_controller.worker_threads_abandoned()``, and fails
  deterministically if any tracked worker thread remains running.
- **Local SSH tests.** The loopback server reuses one session-cached RSA host
  key, stops accepting connections and waits for the listener to finish
  registering any negotiated transport before closing the transports. Channel
  workers poll every 50 ms, forwarding relays poll every 20 ms and shutdown
  checks that the listener, channel and forwarding threads exited.

Portable filesystem tests
~~~~~~~~~~~~~~~~~~~~~~~~~

Use the ``file_symlinks`` or ``folder_symlinks`` fixture only for cases that
create that kind of link. Each probes creation under ``tmp_path`` with the
current privileges. Use ``distinct_trailing_space_folders`` when a folder and
a name with a final space must coexist. Keep ordinary paths in independent cases. Use
``folder_write_denied`` when a real read-only folder must prevent changes.
For error reporting, ``tests.support.filesystem.unreadable`` uses mode denial
where effective and otherwise refuses one operation on the chosen path.
``refuse_path`` supplies a specific filesystem error without changing permissions.

Test cost
~~~~~~~~~

- A test below the app layer runs in about 10 ms; a widget test costs tens of
  times that.
- A regression test goes at the lowest layer that reproduces the bug. A widget
  or main-window test is for a bug in the wiring itself: a signal not
  connected, a control not updated, a confirmation not shown.
- For tests writing maximum-length or legacy seeds, ``long_tmp_path`` gives
  the resolved pytest directory an extended-length prefix on Windows. This
  keeps the full seed and file names under deep temporary directories without
  changing system settings. Use ``tmp_path`` for ordinary path handling.
- For a test of one convergence page, ``standalone_sweep`` in
  ``tests/support/convergence_sweeps.py`` connects the real widget and
  controller to a fresh project, recording requests to the surrounding window
  (with ``reopen()`` for save-and-reload checks and ``save_supercell`` /
  ``change_host`` accepting a ``SweepPage`` directly). ``standalone_sweep_harness``
  mounts the sweep page inside a ``StandaloneJobsHarness`` when real
  ``JobsController`` file-disposition prompts, ``JobFileCleanup``, autosave
  status reporting or keyboard focus are under test. Use ``sweep_page`` with a
  full window for interactions with other pages, dashboard routing or
  ``MainWindow.open_project``. All three use ``finish_sweep(page)`` for
  completed rows.
- For tests of ``JobsController`` or ``JobDashboard`` that do not exercise
  ``MainWindow`` layout, docks, system tray or multi-page routing, use
  ``standalone_jobs_controller`` (``tests/support/jobs_controller.py``) or
  ``standalone_job_dashboard`` (``tests/support/dashboard.py``).
- A new case for behaviour that already has a test is a new parameter, not a
  new test. When several cases must leave the same project unchanged,
  use labelled subtests with fresh patches and compare the original snapshot
  after each attempt. ``tests/app/main_window/test_planned_jobs_submission.py``
  does this to test the shared ``JobsController`` cancellation and refusal
  branches once across ready, ended and mixed row selections while checking
  every workflow's accepted submission against
  ``tests/data/accepted_submissions.json``. Cases that change the project get
  a fresh window.
- Cross-workflow table, parameter-dialog, keyboard, accessible-name and plot
  contracts live in their shared baseline suites
  (``test_job_table_baseline.py``, ``test_parameter_dialog_baseline.py``,
  ``test_keyboard_baseline.py``, ``test_accessible_names.py`` and
  ``test_plot_canvas_layout.py``); keep per-widget and per-window suites focused
  on workflow-specific behaviour rather than repeating baseline clauses. When a
  rule is promoted into a baseline suite or ``tests/test_agent_harness.py``,
  delete the superseded point-fix tests in the same pull request.
- Test active compatibility read shims in one table-driven codec test at the
  ``persistence`` or ``from_json`` boundary and delete those cases when the
  shim retires; do not add tests for removed or silently ignored fields (see
  :doc:`/compatibility_policy`, Regression-test lifecycle).
- Synchronise asynchronously with deterministic events or
  ``tests/support/qt.py:pump_until`` rather than ``time.sleep``
  (``PINNED_TEST_SLEEP_FILES`` forbids new ``time.sleep`` calls in ``tests/``).
- The energy-barrier drift tests check the full direction-and-magnitude matrix
  directly against ``cell_host_drift`` and run the downstream Voronoi and IDPP
  invariance check on one generic non-axial differential drift per host, charge
  state and site pair.
- A test that needs more than about a second locally says why in a comment,
  and uses the smallest structure and grid that still shows the behaviour.
- ``--timeout=30`` in ``[tool.pytest.ini_options]`` is the hard per-test limit:
  a test that runs longer fails with a stack dump. The screenshot-rendering
  test turns it off (``@pytest.mark.timeout(0)``) and limits its renderer by
  the number of scenes instead. The limit ends the test process at once, so a
  test that waits for a child process gives it a shorter timeout; otherwise
  the child is left running. Tests that genuinely require more than ``3 s``
  locally (or ``10 s`` on CI) carry ``@pytest.mark.slow`` and a documented
  reason in ``PINNED_SLOW_TESTS`` (``scripts/check_test_durations.py``). CI
  runs ``scripts/check_test_durations.py`` on the merged durations and fails if
  any unlisted test exceeds ``10.0 s`` or any unlisted ``loadscope`` scope
  exceeds ``90.0 s``. The *Slow-test report* above lists the slowest tests of
  each CI shard, and the ``tests`` job writes the merged Top-20 tests and
  Top-10 scopes summary to ``$GITHUB_STEP_SUMMARY``.

Test layout
-----------

Tests mirror ``src/mufinder/`` 1:1: each layer package has a test package of
the same name (``tests/app``, ``tests/domain``, ``tests/services``,
``tests/workflow`` and so on) with one ``test_<module>.py`` per source module
outside ``REGISTERED_BASELINE_MODULES``, ``tests/scripts`` mirrors ``scripts/``
(for example ``tests/scripts/test_check_test_durations.py``), and
``tests/setup`` holds the tests of the top-level modules
(``main``, ``cluster_setup``, ``branding`` and the version metadata). The
structural tests in ``tests/test_agent_harness.py``, the golden-input rendering
test, the settings-isolation guard and ``tests/conftest.py`` stay at the top
level. The test packages have no
``__init__.py``, so pytest imports every test module by its file name: a test
file name must be unique across the whole ``tests`` tree. The one exception is
``tests/app/workflow_controllers``, which has an ``__init__.py`` so that its
modules can take the names of the controller modules they test
(``test_base.py``, ``test_uep.py``) without clashing with ``tests/workflow`` and
``tests/science``.

``tests/app/main_window`` holds the integration tests that drive
``MainWindow`` itself, one module per subject: window close, unsaved-save
prompts, cluster shutdown and shell lifecycle (``test_close_lifecycle.py``),
planned-job submission and golden accepted-submission round-trips
(``test_planned_jobs_submission.py``), the jobs dashboard's flushes and
status bar, each workflow's actions, and the project, structure and
site-generation actions. ``tests/app/jobs_controller`` holds tests of cluster
and local submission, dashboard actions and job recovery; non-window cases run
on ``standalone_jobs_controller`` while focused tests keep ``MainWindow`` for
window-level signals, close handling and navigation wiring. The Job Dashboard
widget's own tests are in ``tests/app/test_job_dashboard.py``, running on a
standalone jobs harness for widget behaviour and ``MainWindow`` for tray and
dock integration. A workflow controller's own
behaviour is tested through the controller in ``tests/app/workflow_controllers``,
which has one module per module of ``mufinder.app.workflow_controllers``; the
shared sweep behaviour of ``sweep_convergence`` is tested through the cutoff
controller in ``test_convergence_cutoff.py``. A window test covers what only the
window does, such as its signal wiring, its dialogs and the real submission
path.

``tests/docs`` checks the structure of the Sphinx sources and their citations,
never their wording. ``test_docs_build_inputs.py`` asserts that every page under
``docs/`` is reStructuredText (Sphinx has no Markdown parser configured, so a
``.md`` page would never be built), that every page is reachable from a toctree
in ``docs/index.rst``, and that each
literature DOI the user guides cite stays on its page; a new citation is added
to its ``CITED_DOIS`` table. Tests do not pin prose phrases, ``conf.py`` lines
or stylesheet values: whether a page describes the code correctly is checked in
review, and the ``-W`` build catches broken references and missing assets.

The Python API pages are build outputs. ``docs/api/index.rst`` holds a recursive
``autosummary`` over the library packages, and Sphinx writes one page per
module, class, function and exception into ``docs/api/generated`` (ignored by
git) from the templates in ``docs/_templates/autosummary``. Those pages are
reached through the ``autosummary`` directive rather than a toctree, so the
reachability check skips them. A docstring that is not valid reStructuredText
fails the ``-W`` build.

Pages that moved when the site was split into sections keep their old URLs:
``REDIRECTS`` in ``docs/conf.py`` maps each former document name to its new
page, and the HTML build writes a stub at the old name that forwards the
browser. ``tests/docs/test_docs_redirects.py`` checks that every target is a
current page and that no old name is still one. A page that moves adds a row.

Accessible-name census
----------------------

``tests/app/test_accessible_names.py`` opens every workflow page of a project
with the shared host structure, after staging one job row on each page that
stages rows, and counts the visible controls a screen reader could announce
only by their kind. A control counts when it is a button whose text is empty
or one character, a line edit, combo box, spin box, item view or slider, and
it has no accessible name and no ``QLabel`` buddy (a form-layout row label is
a buddy). Line edits inside a combo or spin box, and table headers, are not
counted. ``UNNAMED_CONTROL_BUDGET`` is a ratchet: a page may keep at most its
budget of unnamed controls, a page it does not list has none (so a new page
arrives with every control named), and a budget above a page's count fails
until it is lowered. The Job Dashboard is counted with the pages, with one
job listed: its header strip and its jobs table. Every page is at zero, so the
table is empty. A failure
lists each unnamed control with its kind, text and tooltip; name it where it
is built (see :doc:`/architecture`, Widget contract). The census holds no
dialogs, but the same count runs on every parameter dialog a workflow opens,
which must have no unnamed control: the shared dialog of the row workflows
and each workflow's own subclass. Their ``Task`` field or locked task text, search box
and the ``Farms`` spin box of Quantum Corrections and Energy Barriers are
named after their visible labels, and each parameter's info and ``Reset``
buttons have names of their own, which say the keyword. The
same count also runs on the quantum analysis dialog across its tabs (and its
pair and help dialogs), checking that its help buttons
carry ``Info on <thing>`` accessible names.

Job-table and parameter-dialog baselines
----------------------------------------

``JOB_TABLES`` in ``tests/support/job_tables.py`` registers every job table:
each Cutoff and K-Point Convergence sweep, Pristine Relaxation, UEP, each Muon
Relaxations charge-state tab, Hyperfine Coupling, Quantum Corrections, Energy
Barriers and the Job Dashboard. Each entry is a small adapter (where the table
and its count label are, how rows are added, which tab shows it) and names the
clauses that do not apply to it, with the reason. ``open_job_table`` opens one
project for every table, puts rows on the chosen table, runs the rows that are
to have a job through ``Run selected locally`` with a recording runner (so each
job has its input folder on disk and nothing runs) and puts each job in its
state.

The row-label tests wait for the main window to be active again after
reopening a project. On the offscreen Qt platform, closing the progress
dialog for a slow load can leave the cell editor without keyboard focus.

``tests/app/test_job_table_baseline.py`` runs one contract against every
registered table: every removal entry point (the row's
control, Remove selected, Delete, Backspace, the row menu) asks before anything
changes and declining changes nothing; Cancel, Escape or Enter at the file
question changes nothing; removing a running job cancels it first and the
confirmation says so; for several rows every question is asked, in table
order, before anything changes; the status message counts the rows removed
and uses the word of the button chosen; focus is on the table after a removal;
the row menu opens on a right-click, the Menu key and Shift+F10, and on a row
outside the selection acts on that row; Cancel from the menu asks first; run
buttons and menu entries are disabled with a reason when no row can run, and a
selection of only blank rows runs nothing; a blank row's controls are named
``row N`` (with charge state on Muon Relaxations) and refresh when rows leave;
a row's Configure opens that row,
Configure selected the selection, and a completed row's dialog is read-only.
The page is compared before and after: rows and their values, the selection,
the count label, the jobs, cancellation requests, the files under ``files/``,
the stored form and definitions, and whether the project has unsaved changes.
Non-mutating clauses sharing the same initial job-state setup run as labelled
subtests on one scene per table, checking the unchanged snapshot after each
clause and variant so state leakage fails immediately; mutating clauses each
open a fresh scene. The dashboard read-count checks reset the counters and
menu patches for redraw, context menu, row button and resubmission, and
compare the project with the same snapshot after each action.

``tests/app/test_parameter_dialog_baseline.py`` checks each workflow's
parameter dialog (``PARAMETER_DIALOGS``): that
the shared rows come first in their order and are all shown, apart from the
rows ``SHARED_ROW_EXCEPTIONS`` in ``mufinder.app.workflow_parameters`` records
for that workflow stage with the reason, that ``+ Add parameter`` offers no
parameter already shown as a row, that Configure and Inspect titles
follow one pattern, that the dialog names the rows it applies to, that
the dialog, made as short as it goes at each of several widths from the
narrowest, shows every wrapped line above and below its rows in full (the
catalog notice, that line with the workflow's note, the ``mixed`` note), that
at its least width every row's info button, and the ``Reset`` of every changed row,
stay on show with no sideways scroll, that the row writes the same ``.cell`` and
``.param`` for the same settings however the dialog shows them, and after
``Reset`` the same as a row never changed, that
OK is the default and Escape cancels, and that an accepted read-only dialog
changes nothing. The seven read-only and structural clauses share one staged
scene per workflow via labelled subtests (checking that the scene stays
unchanged after each clause), the input-rendering clauses share one scene per
``(workflow, project_defaults)``, and the narrow-width wrapping and control
visibility checks instantiate the four distinct parameter-dialog classes
directly from ``workflow_parameter_specs`` without ``MainWindow``.
``tests/app/test_accessible_names.py`` likewise builds parameter dialogs
directly from ``workflow_parameter_specs``, and
``tests/app/test_keyboard_baseline.py`` shares one staged window across its
non-mutating page checks while resetting focus between routes.

In both modules ``KNOWN_DIVERGENCES`` holds each clause a table or workflow
does not meet yet, as a strict expected failure for that table alone, naming
its issue where there is one; fixing the divergence makes the test pass and
the mark fail until the entry is removed. A new job table, or a page that
gains a table with a row menu, must be added to ``JOB_TABLES`` (or to
``NOT_JOB_TABLES`` with a reason); a new parameter dialog class must be opened
by a ``PARAMETER_DIALOGS`` workflow (or listed in ``NOT_FROM_A_TABLE``). The
registry tests fail until it is.

Documentation screenshots
-------------------------

The documentation screenshots are build outputs: no image under ``docs/`` is
committed for them. ``scripts/render_docs_screenshots.py`` runs the
``scripts/docs_screenshots`` package, which writes each one to
``docs/_generated/screenshots`` (ignored by git) as ``<name>.webp``, and a page
shows it with a ``figure`` directive whose path is relative to the page, for
example ``../_generated/screenshots/<name>.webp`` from a page in
``docs/user_guide/``.

Qt draws on its ``offscreen`` platform at twice the logical size. VTK uses
native Windows OpenGL on Windows and EGL elsewhere. pyvistaqt's ``QtInteractor``
needs a native window, so the renderer gives the 3D viewers an off-screen
PyVista plotter that paints its frame instead. Settings and app data go to a
temporary directory, so a local run leaves the developer's own MuFinder
configuration alone.

The package
~~~~~~~~~~~

- ``render.py`` sets the Qt, VTK and settings environment when it is first
  imported, before anything imports Qt, so every module of the package that
  touches Qt imports it first. It holds what every scene shares: the
  off-screen viewer, the grab targets, ``render`` and its project cache,
  ``synthetic_runs``, ``magnetic_project`` and ``custom_site`` (the saved
  project of a host with a magnetic model and a Magnetic Fields form, and a
  custom muon site) and the scene steps more than one example uses. Before
  each grab ``settle`` processes events and delivers the deferred deletes a
  headless run would otherwise leave pending, so a widget given to
  ``deleteLater`` is gone as it would be in the running application; a viewer
  deleted that way is not rendered. After
  each scene it hides the windows the scene left shown (an analysis window,
  say) one at a time, delivering the events each hide queues, and only then
  hides and deletes the main window: Qt crashes delivering an Enter event to
  a window destroyed with its parent.
- ``synthetic.py`` writes the CASTEP outputs the projects need: ``-out.cell``
  files, ``.castep`` results, a BFGS geometry-optimisation log
  (``bfgs_log_text``) with falling energies and forces, a model charge density
  of superposed Gaussian atomic shells (``den_fmt_text``) with the
  single-point output the UEP analysis reads beside it (``uep_castep_text``),
  a Gamma-point ``.phonon`` file for a linear X–μ–X complex embedded in a
  supercell (``triatomic_phonon_text``) and imported-run outputs. It imports no Qt, so tests import it directly.
- ``examples/`` holds one module per example project. Each defines its
  project builders, the scene steps only its scenes use, and ``SCENES``, a
  dictionary from screenshot name to ``Scene``.
- ``shards.py`` shares the screenshots out between render workers and CI
  shards (see `Sharing the render`_). It imports no Qt, so tests import it
  directly. ``durations.json`` beside it records each screenshot's seconds.
- ``stamp.py`` checks the filenames of a full render and identifies images
  that tests can reuse (see `When the renderer runs`_).
- ``watchdog.py`` gives each scene a time limit (``scene_deadline``). A scene
  that runs past it ends the renderer with exit status 3: stderr names the
  scene and holds the stack of every thread, and the renderer's scratch
  directory is cleaned up first. If an open file blocks renaming the scratch
  directory, cleanup retries between writes before attempting to remove it
  in place. A hang that holds the GIL is caught 30 seconds
  later by ``faulthandler``, which dumps the same stacks under a ``Timeout``
  heading and leaves the scratch directory behind. It imports no Qt, so tests
  import it directly.
- ``workers.py`` runs the worker processes of a render with ``--jobs`` above
  one. Each worker lists the scenes it has written in a file the parent reads.
  A worker that exits non-zero is reported on stderr with its exit status
  (the signal's name when a signal ended it), the scenes of its share, the
  scene it was on and the scenes it had written. After a POSIX crash signal
  or a Windows access violation (``0xC0000005``), a fresh worker immediately
  retries only the unwritten scenes, once, while other workers continue.
  A crash after all scenes were written needs no retry. A second crash with
  scenes still unwritten or an ordinary error exit (a scene raised or ran past
  its limit) fails the render. Workers stopped by ``SIGINT``, ``SIGTERM`` or
  Windows Ctrl+C are never retried.
  Every render process enables ``faulthandler``, so a crash inside Qt prints
  the Python stack of every thread. It imports no Qt, so tests import it
  directly.
- ``registry.py`` lists the example modules in render order as ``EXAMPLES``
  and merges their scenes into ``SCREENSHOTS``. A screenshot name belongs to
  exactly one example.
- ``__main__.py`` is the command line. With no arguments it renders every
  screenshot; ``--example NAME`` renders one example's scenes, names render
  those screenshots, ``--list`` prints the names it would render, and
  ``--output`` writes somewhere other than ``docs/_generated/screenshots``.
  ``--shard K/N`` narrows the selection to the ``K``-th of ``N`` shares.
  ``--jobs N`` (one by default on Windows, up to four CPUs elsewhere) splits the selection into ``N``
  shares the same way and renders each in a worker process, a run with names
  of its own share; ``--jobs 1`` renders in one process.
  ``--store-durations`` renders in one process and records each screenshot's
  seconds in ``durations.json``.
  ``--scene-timeout SECONDS`` (default: 300, at most 86400) is each scene's
  time limit, its project's build included; worker processes inherit it. Like the
  application, the renderer starts ``mufinder.app.gui_garbage_collector``, so
  Qt objects are freed on the GUI thread only.

Scenes
~~~~~~

Each entry of an example's ``SCENES`` maps a file name to a ``Scene``:

- a project builder, a function that writes a saved project into a scratch
  directory and returns its root;
- the navigator route to open (``None`` leaves the Project Home showing);
- an optional ``setup`` step that drives the window, such as clicking
  ``Calculate dipolar field``;
- the grab target: ``Window`` (the whole main window, optionally with the Job
  Dashboard shown), ``Page`` (one page widget, named by its ``MainWindow``
  attribute, or returned by a callable for a page kept per saved item, and
  laid out at a given logical size), ``Dock`` (a dock widget, by title),
  ``Dialog`` (the modal dialog an opener callable shows, matched by class
  name, so a dialog opened from another dialog can be grabbed, optionally
  grabbing only a ``region`` of it, such as one panel or a rectangle around
  one row) or
  ``Floating`` (a non-modal window, such as the geometry progress or UEP
  analysis window, that an opener callable shows and returns). Each target
  takes an optional ``prepare`` step that receives the grabbed widget before
  the grab.

``render`` builds each project builder's project once per process, keyed on
the builder, and opens a fresh copy of it for every scene, so the scenes of an
example share one build and a scene that changes or saves its project leaves
the next scene's copy alone. A saved project stores its paths relative to its
root, so a copy opens as the original does. A builder that drives a
``MainWindow`` runs inside the renderer's ``QApplication`` like any scene.

The renderer opens the project in a real ``MainWindow`` with the status bar
hidden, since its keyword-catalog and cluster-connection warnings describe the
scratch settings rather than the page. A dialog is dismissed after its grab,
and a scene whose dialog never opens fails rather than hanging. Each window is
deleted once its scene is saved, so the next window's style sheet is not slowed
by widgets that are no longer shown.

Prefer ``Page`` grabs about 1000 to 1200 logical pixels wide: the theme scales
a figure to the content column, so a full-window grab at 1440 pixels makes its
text small. Keep ``Window`` for views about the window as a whole, such as the
Project Home and the Job Dashboard.

Images
~~~~~~

Each grab is written as lossless WebP (Qt's WebP writer at quality 100), so
the decoded pixels are exactly those grabbed, at about half the size of a PNG.
A ``build-finished`` hook in ``docs/conf.py`` post-processes the HTML pages:
every WebP image under ``_images/`` gets ``loading="lazy"`` and
``decoding="async"``, and, unless its figure sets a ``:width:`` or
``:height:``, explicit ``width`` and ``height`` attributes in CSS pixels, the
file's pixel size divided by the renderer's scale factor. The renderer fixes
``QT_SCALE_FACTOR`` at that factor rather than inheriting it from the
environment, and a test keeps the two constants equal. The browser reserves
each screenshot's space before it
loads and fetches only the screenshots near the viewport; the theme's
``max-width: 100%`` and ``height: auto`` still scale an image down to the
content column. Other images are left alone.

The examples
~~~~~~~~~~~~

Five examples supply the screenshots, one module each, listed in render order.
Each page of :doc:`/user_guide/examples/cof2`, :doc:`/user_guide/examples/fe`,
:doc:`/user_guide/examples/mnsi`, :doc:`/user_guide/examples/alpha_n2` and
:doc:`/user_guide/examples/gdru2si2` tells the story its scenes illustrate and
cites the values they reproduce, and the workflow pages and the
:doc:`/getting_started/first_project` tutorial reuse the same scenes.

- ``cof2.py``: rutile CoF₂ through every stage from the host structure to the
  local field. Its CASTEP outputs are synthetic, tuned to published values. It
  holds every scene of the tutorial and of the project home, host structure,
  supercell, convergence, pristine relaxation, UEP, site generation,
  relaxation analysis, comparison table, relaxation import, journal and
  job-running pages, plus the CoF₂ scenes of the Magnetic Fields page (the
  antiferromagnet, its dipolar tensor and its nuclear relaxation).
- ``fe.py``: bcc iron, the ferromagnet scenes of the Magnetic Fields page and
  its theory page.
- ``mnsi.py``: the MnSi helix, the incommensurate scenes of the Magnetic Fields
  page and its theory page.
- ``alpha_n2.py``: solid nitrogen, every scene of the Quantum Corrections page
  and its theory page, from real CASTEP outputs.
- ``gdru2si2.py``: GdRu₂Si₂, every scene of the Energy Barriers page, from
  real CASTEP outputs.

A scene belongs to exactly one module; to find the one behind a figure, look
the figure's name up in that module's ``SCENES`` table, or run
``python scripts/render_docs_screenshots.py --list --example <name>``.

The iron and MnSi projects run no CASTEP job: a host structure and a magnetic
model are enough for the real ``muesr`` field calculation the scenes make. The
CoF₂, α-N₂ and GdRu₂Si₂ ``results_project`` builders drive a ``MainWindow``
through the stages as its buttons do, with a local runner that writes each job's
outputs instead of starting CASTEP.

The CoF₂ example
^^^^^^^^^^^^^^^^

``examples/cof2.py`` holds every scene the other four do not. Its host is rutile CoF₂ with
antiparallel spins on the two Co, ``PBE`` as the project functional and a saved
2x2x2 supercell.

``fixture_project`` is the configured-but-unsubmitted project of the setup
scenes: a cutoff sweep (300 to 800 eV) and a k-point sweep (the grids
``Generate from spacing…`` gives down to 0.04 Å⁻¹), none submitted, and
ten candidate muon sites from ``ProjectService.generate_candidate_sites``,
one 1 Å from each fluorine and six random with a fixed seed. The builders make
the calls the application makes, including the sweep widgets' own form logic,
so the saved project is one the application could have written.
``converged_project`` adopts 600 eV and a 4x4x6 grid with illustrative sweep
data pinned on the Convergence Testing overview, and ``dashboard_project``
binds failed, stopped and cancelled jobs to three cutoff rows.

``results_project`` starts from the converged project, adds the
antiferromagnetic model, opens the project in a ``MainWindow`` and drives each
workflow as its buttons do: a spin-polarised pristine relaxation and its
comparison table, a UEP source row with a seeded batch search and its
clustering, the ten starts staged with ``Both charge states`` as positive-muon
and muonium relaxations in the 2x2x2 supercell, one analysis workspace per
charge state, clustered and pinned, the phonon job of the lowest positive-muon
site, the distortion-corrected 4c site on the Magnetic Fields page, and the 4c
to 4c paths on the Energy Barriers page.
Jobs are submitted through ``JobExecutionController.submit_local_jobs`` with a
local runner whose ``submit`` writes the job's CASTEP outputs into its directory
instead of starting CASTEP; each job is then finished through the window's
local-runner completion handler, so result dispatch, stored results, derived
structures and relaxed sites are those a real run produces. A message box
during the build fails it rather than hanging it, except the k-point
rescaling notice the build's supercell rows are known to raise.

The outputs are synthetic and tuned so that the application's analysis of
them reproduces the cited values. The pristine relaxation ends on the host
cell with sub-percent changes. The UEP source job is a model density of Co²⁺
and F⁻ Gaussian shells, not a CASTEP density. Each start relaxes as a
positive muon to one of three clusters (``POSITIVE_SITES``) with the energies
and neighbour displacements of the MuFinder paper, and as muonium to the
nearer of two (``MUONIUM_SITES``). The phonon run embeds the F–μ–F modes of
Möller *et al.* in the relaxed supercell. ``tests/science/test_magnetic_fields.py`` pins the CoF₂ field values
and ``tests/docs/test_docs_synthetic.py`` pins the phonon, density and
single-point outputs. The UEP batch search and its ZPE run in the scene's
thread with seeded random starts, so every build finds the same minima.

``running_relaxation_project`` stops the pristine relaxation part-way through
its output for the geometry progress window. Reopening a project ends its local
jobs, since no local runner survives the application, so that scene puts the
job back in the running state the local runner keeps and points the progress
monitor at its ``.castep``. The relaxation-import scene scans a hand-authored
folder of three CoF₂ runs (see
:doc:`/relaxation_import`, "Research data boundary") and drops the scan's notice
that no keyword catalog is installed, as the other scenes hide it.

The iron example
^^^^^^^^^^^^^^^^

``examples/fe.py`` holds the Magnetic Fields scenes of the bcc iron worked
example (:doc:`/user_guide/examples/fe`). Each builder from ``fe_project`` saves
the two-atom conventional cell with 2.2 μB per Fe along c, a Magnetic Fields
form with the contact coupling that gives -1.11 T, every equivalent site and a
spherical sample, and the octahedral or tetrahedral site as a custom position.
The scenes run the ``muesr`` calculation over the fixed 100 Å summation sphere (a 73 x 73 x 73 box of cells for bcc Fe), which keeps the cubic symmetry of the Lorentz sphere
exactly, so components that vanish by symmetry print as ``0``. The results
tables are made tall enough to list every equivalent site, the
demagnetizing-shape, measured-magnetisation and equivalent-site scenes grab the
page's ``Calculation`` card alone, and the workspaces scene saves one workspace
per site and shows the octahedral one beside the navigator.

The manganese silicide example
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``examples/mnsi.py`` holds the Magnetic Fields scenes of the incommensurate
helix worked example (:doc:`/user_guide/examples/mnsi`). Each builder from
``mnsi_project`` saves the eight-atom B20 cell, the helix, and a Magnetic Fields
form with the muon at the 4a site with every equivalent site, no demagnetizing
field and the contact coupling that reproduces the edges of the published
prediction. The helix is built by the ``Add magnetic component`` dialog itself,
driven through the choices the page describes: a left-handed helix of 0.385 μB
Mn moments along the typed vector q = (0.0147, 0.0147, 0.0147), which is stored
in the first q-basis row. The scenes show the ``Magnetic structure manager``
with the helix and its ``Propagation vectors:`` strip, the
``Edit propagation-vector basis`` dialog, ``Edit magnetic component`` reopened
on ``q1``, ``Add magnetic component`` opened on an empty draft,
the results page, the distribution plot of the four sites, and the
distribution breakdown at site II. The distribution is sampled on a grid of
phases, which is deterministic, so every render gives the same pixels.

The α-N₂ example
^^^^^^^^^^^^^^^^

``examples/alpha_n2.py`` holds the scenes of the solid nitrogen worked example
(:doc:`/user_guide/examples/alpha_n2`), which the Quantum Corrections pages
show. The relaxed muon supercell and its Γ-point phonon run come from the
data set of Gomilšek *et al.* (2023). ``tests/fixtures/alpha_n2/README.md``
records their source and the anonymisation of three warning headings in the
phonon ``.castep`` file. The data set holds no relaxation log, so the scenes
use ``castep_text`` to build one from the dispersion-corrected energy of the
undisplaced cell. The phonon job uses the fixture ``.castep`` and ``.phonon``.

``host_project`` saves the eight-atom Pa-3 cell of the calculation, its edge
half the relaxed supercell's and its x from the bond of the molecules away from
the muon, with a saved 2x2x2 supercell, the paper's 1200 eV and 2x2x2 grid set
by hand as the project defaults, and one manual start at (0, 1/4, 1/4).
``results_project`` drives that project in a ``MainWindow`` as the CoF₂
results project does: the start staged as a positive-muon relaxation in the
supercell whose local runner writes the real relaxed cell, one analysis
workspace clustered and pinned, and the pinned site's phonon row configured
through its dialog (ultrasoft pseudopotentials, a ``1e-10`` eV SCF tolerance)
and run. ``configured_project`` stops before the phonon job is submitted, for
the editable configuration dialog. The 3D viewers of the displacements and the
phonon modes look down a, in which plane the [011] complex lies.
``tests/docs/test_docs_alpha_n2.py`` checks the fixtures against the data
set's checksums and pins the geometry, the displacements, the zero-point
energies, mode frequencies, widths and witnesses that the pages report. The
scenes show the host, the relaxation workspace, the displacements, the Muon
Sites summary, the configuration dialog, the completed result, and the two
tabs of the analysis window with the help of ``Muon coupling``.

The GdRu₂Si₂ example
^^^^^^^^^^^^^^^^^^^^

``examples/gdru2si2.py`` holds the Energy Barriers worked example
(:doc:`/user_guide/examples/gdru2si2`), and unlike the other examples its
outputs are real: the relaxed supercells, the NEB band and the Γ-point phonons
of Huddart *et al.* (2025), kept under ``tests/fixtures/gdru2si2`` with a
``README.md`` naming their source. The NEB band is the data set's
``_farm001.ts`` trimmed to its header, its endpoints and the images of its last
iteration, the only images the ``.ts`` parser reads. Only the ``.castep`` logs
are synthesised, with ``castep_text`` around the real final energies.

``generation_project`` saves the ten-atom conventional cell with a
ferromagnetic spin on each Gd, a 2x2x1 supercell, 1000 eV and a 5x5x5 grid of
the supercell set by hand as the project defaults, and the random starts of the
paper's generation rules (0.5 Å between starts and their symmetry equivalents,
1.0 Å from atoms) with a fixed seed. ``results_project`` adds the two Table SI
sites as custom positions and drives the window as the CoF₂ results project
does: two spin-polarised positive-muon relaxations in the supercell whose
local runner writes the real relaxed cell of the nearer site, one analysis
workspace clustered and pinned, the phonon jobs of both sites with 4 farms and
the real ``.phonon`` files, and on the Energy Barriers page the paths from site
1 to itself up to 3 Å and from site 1 to site 2, the shortest of which is
configured in its NEB dialog (40 images, 4 farms, 0.08 eV/Å, 3x3x3) and run with
the trimmed band written as ``<seed>_farm001.ts``. ``configured_project``
stops before that NEB job is submitted, for the configuration dialog and its
``Farms`` row, which a ``region`` rectangle grabs alone. The 3D viewers of
the path preview and the transition state look down a, where the muon stands
clear of the atom columns. ``tests/docs/test_docs_gdru2si2.py`` pins the
barrier, the image count, the zero-point energies, the witnesses and the site
positions that the page reports.

Sharing the render
~~~~~~~~~~~~~~~~~~

A screenshot's cost is its window, its drive and its grab, about three
seconds on a developer machine; the first screenshot of a project in a process
also builds that project. ``shards.partition`` weighs each screenshot by its
seconds in ``durations.json``, or by the median of the recorded ones when it
has none, and at least 0.1 s. It keeps the screenshots of one project
together, so each share builds a project once, and splits a project's
screenshots into consecutive pieces only when they alone weigh more than an
even share. The pieces go,
heaviest first, to the lightest share, and each share renders in registry
order. Only the ratios between the durations matter, so they are recorded
from a single-process run on any machine:
``python scripts/render_docs_screenshots.py --store-durations`` rewrites
every entry, and naming screenshots records only those and keeps the rest.

When the renderer runs
~~~~~~~~~~~~~~~~~~~~~~

``make screenshots`` always renders every screenshot. A full render writes
to a clean staging directory, checks the exact set of filenames and moves
the images into ``docs/_generated/screenshots``. It writes ``.stamp`` there
last. A partial render or a failed render never writes the stamp.

``make docs`` renders when the stamp is missing or older than a file in
``scripts/docs_screenshots``, ``src/mufinder`` or ``tests/fixtures``, the
renderer entry point or ``uv.lock``. Delete the stamp to force a render.
``make quality`` builds the docs before testing so both checks can use
the same images.

The local stamp records a digest of the Python version, the names and
contents of those inputs and the registered images. The ``screenshots``-marked
tests in ``tests/docs/test_docs_screenshots.py`` reuse the images only when
that digest matches. A missing or changed image, a changed or removed input, or
an empty stamp makes those tests render into temporary directories (passing
``--jobs 1`` inside a ``pytest-xdist`` worker so nested render processes do not
oversubscribe CPUs). Each path checks the saved images independently of Sphinx.

In ``.github/workflows/ci.yml`` the screenshots render in four
``docs-screenshots`` jobs on separate runners, one per share, since a single
runner's four CPUs limit how fast its workers can render. Each job restores its
share of ``docs/_generated/screenshots`` from the GitHub Actions cache, keyed
on the share and on a hash of ``scripts/docs_screenshots``,
``scripts/render_docs_screenshots.py``, ``src/mufinder``, ``tests/fixtures`` and
``uv.lock``. On a miss it runs ``make screenshots-shard`` and saves the images
under that key; on a hit it installs nothing. Either way it uploads its share
as an artifact. The ``docs`` job waits for all four, downloads the shares into
``docs/_generated/screenshots`` and touches ``.stamp``, so ``make docs`` runs
Sphinx alone. A pull request that changes only pages therefore renders
nothing. ``tests/docs/test_docs_screenshots.py`` checks that the four shares
together render every screenshot exactly once. Once ``make docs`` passes, the
``docs`` job deletes the ``docs-screenshots`` artifacts (see `Automation policy`_).

A ``docs-screenshots`` job stops after 20 minutes and the Pages build after 30,
so a hang outside a scene, which ``--scene-timeout`` does not cover, fails the
run instead of holding a runner for hours.

The build job of ``.github/workflows/pages.yml`` restores the whole of
``docs/_generated/screenshots`` from one cache entry under the same hash. On a
hit it touches ``.stamp`` and ``make docs`` skips the render; on a miss ``make
docs`` renders every screenshot and the job saves them under that key.

Adding a screenshot
~~~~~~~~~~~~~~~~~~~

1. Add an entry to the ``SCENES`` of the example whose project it shows,
   reusing its project builders and the ``setup`` and ``prepare`` steps
   where they fit. A screenshot that needs a new project adds a builder to
   that example; one that needs a new kind of host adds an example module and
   lists it in ``registry.py``.
2. Render it alone and record its duration,
   ``python scripts/render_docs_screenshots.py --store-durations <name>``
   (``--list`` prints the names), and look at the image: it must not show an
   error, an empty table or a clipped control. Commit the updated
   ``durations.json``.
3. Reference it from a page with a ``figure`` directive, an ``:alt:`` text and
   a one-line caption.

``tests/docs/test_docs_screenshots.py`` runs the renderer in subprocesses,
since importing ``render.py`` configures Qt and VTK for the whole process. It
batches the registry's ``--list`` queries in one subprocess per worker and
fails if a page references an image the registry does not render, the
registry renders one no page uses, or
an example module under ``examples/`` is missing from the registry. It also
fails if ``durations.json`` does not list exactly the registry's screenshots,
in registry order, or if a CI share is empty. Without matching
local images it renders each example with ``--example`` in its own process,
with a timeout proportional to its
scene count; that process shares the example's scenes between its ``--jobs``
workers, and ``pytest-xdist`` spreads the examples across test workers. These
render tests carry the ``screenshots`` marker, which both ``make test``
and ``make test-shard`` deselect; run
``make test-fast FILES="tests/docs/test_docs_screenshots.py"`` to exercise them
locally. The renderer rejects a grab under 64
pixels in either dimension or with a single colour in a 64 by 64 pixel sample.
Small text dialogs can compress well, so the tests decode each saved image
and check its dimensions independently of the WebP file size.
``tests/docs/test_docs_screenshot_shards.py`` checks how ``shards.py`` splits
and balances the screenshots and merges recorded durations.
``tests/docs/test_docs_synthetic.py`` reads the ``synthetic.py`` outputs back
through the application's CASTEP and geometry-progress parsers, and
``tests/docs/test_docs_images.py`` builds a one-page Sphinx project with the
``docs/conf.py`` image hook and checks the attributes it writes.

Shared test helpers
-------------------

Test inputs that several modules build come from one place. Use these rather
than a module-local copy; a module that needs different values passes them at
the call site or binds them once with ``functools.partial``.

- ``tests/support/structures.py``: ``host_structure(...)`` builds a
  ``Structure`` from a lattice (cubic edge or explicit vectors), species and
  fractional positions, returning fresh lists on every call. Presets:
  ``si_pair_host`` (two Si atoms, 4.0 Å cube by default),
  ``relaxation_import_host`` (one Si atom at the origin), ``silicon_oxide_host``
  (O-Si-O in a 10 Å cube), ``hydrogen_host`` (one H atom),
  ``magnetic_silicon_oxide_host`` (Si and O in an orthorhombic box with spins
  and a propagation vector) and ``hexagonal_magnesium_oxide_host`` (Mg and O in
  a hexagonal cell).
- ``tests/support/symmetry_hosts.py``: hosts that exercise the symmetry code.
- ``tests/support/jobs.py``: ``make_job(...)`` builds a bare ``Job``, or, given
  ``service`` and ``document``, registers one through ``ProjectService.add_job``.
- ``tests/support/cluster_ssh.py``: ``FakeSSH`` stands in for an
  ``SSHConnection`` whose remote filesystem is a dict;
  ``TimestampedFakeSSH`` adds remote mtimes and ``OutputUnavailableSSH`` fails
  every download.
- ``tests/support/qt.py``: ``pump_until(predicate, timeout=...)`` spins the
  event loop until a queued signal has been delivered.
- ``tests/support/main_window.py``: ``open_project_with_host`` and
  ``window_with_host`` open a project with a host structure in a
  ``MainWindow``; ``select_route`` picks a route's navigator row as the user
  does;
  ``patch_continuation_cluster_dialog``, ``patch_continuation_cluster_runner``
  and ``add_cluster_input_job`` stand in for the cluster submission dialog and
  SSH runner; ``stage_quantum_row`` stages an eligible Quantum Corrections
  row, optionally with the legacy singlepoint job an older project holds.
- ``tests/support/pyvista_fakes.py``: ``FakePlotter`` stands in for
  pyvistaqt's ``QtInteractor``, and ``FakePyVistaCanvas`` for the
  structure viewer's canvas, which ``tests/conftest.py`` installs in every Qt test;
  ``count_created_interactors`` gives viewers their production canvas and
  records each interactor (each VTK render window) they create, optionally
  running a callback mid-construction as a ``QOpenGLWidget`` constructor's
  events would, and optionally giving each a native window and a
  ``FakeRenderWindow`` that records being finalized and moved to a new one;
  ``install_fake_picker`` gives a viewer a canvas whose VTK picker hits a
  chosen point, or nothing, for click-selection tests.
- ``tests/support/controllers.py``: ``RecordingBackend`` and ``make_context``
  stand in for the submit backends and the ``WorkflowControllerContext`` a
  workflow controller is built from; ``FakeRowState``, ``no_artifacts``,
  ``completed_castep_result``, ``muon_host_document`` and ``job_with_status``
  build the row states, parsed outputs, host project and jobs the controller
  tests share; ``FakeRelaxationView`` and ``pristine_sync_definition`` stand in
  for the Pristine Relaxation widget and definition.
- ``tests/support/jobs_controller.py``: ``standalone_jobs_controller`` builds a
  ``StandaloneJobsHarness`` wrapping a real ``JobsController``,
  ``JobDashboard``, ``JobExecutionController``, ``JobFileCleanup``,
  ``LocalJobRunner``, ``ClusterController`` and ``workflow_context()`` without
  ``MainWindow``, shutting down its runners cleanly on close.
- ``tests/support/dashboard.py``: ``standalone_job_dashboard`` builds a
  standalone ``JobDashboard`` with stub row actions, and the shared dashboard
  helpers (``job_row``, ``row_actions``, ``run_button``, ``look_button``,
  ``dismiss_button``, ``open_context_menu``, ``give_jobs_rows``) accept a
  ``JobDashboard``, ``StandaloneDashboard``, ``StandaloneJobsHarness`` or
  ``MainWindow``.
- ``tests/support/convergence_sweeps.py``: ``standalone_sweep`` and
  ``standalone_sweep_harness`` build standalone convergence sweep pages, and
  ``finish_sweep``, ``click_remove``, ``save_supercell`` and ``change_host``
  operate on ``SweepPage`` as well as ``MainWindow``.
- ``tests/support/parameter_dialogs.py``: ``workflow_parameter_specs`` returns
  the parameter specifications and locked values for each workflow stage so
  baseline geometry and accessible-name tests can construct parameter dialogs
  directly without ``MainWindow``.
- ``tests/conftest.py`` fixtures: ``main_window`` gives a fresh ``MainWindow``
  that the per-test Qt cleanup closes, and ``project_with_host`` gives
  ``(window, service, document)`` with the default host structure loaded.

Tests never read or write the developer's real settings store. Application code
opens settings with ``mufinder.settings.application_settings()``, which uses
Qt's default format and the MuFinder user scope. In the desktop app the default
is native. Tests and screenshot workers select the INI format and redirect both
user and system scopes to temporary directories. The two-string ``QSettings``
constructor always selects the native format, which cannot be redirected on
macOS or Windows. The fixtures in ``tests/conftest.py`` set a session directory
for shared fixtures and pure ``unit`` tests, switch GUI tests that request
``tmp_path`` to that ``tmp_path``, and bind every other GUI test to a unique,
non-materialized ``<session-root>/t-<n>`` path that stays active through Qt
window-close teardown. The startup probe calls ``use_temporary_settings`` in
its child process and checks the settings path of the window it builds.
``tests/test_settings_isolation.py`` checks where the application store
resolves and verifies write and teardown isolation.

On macOS, Qt discards message-box titles. Tests record the title supplied by
the caller and check the text and buttons on the modal box. Table navigation
tests open cell editors directly because the edit key varies by platform.

Every Qt test shares one application, initialized in MuFinder's canonical light
theme at the designed text scale (``12 px`` general system font,
``text_scale() == 1.0``) with theme trackers detached. After each test, once
function-scoped ``monkeypatch`` patches unwind, the autouse per-test Qt cleanup
in ``tests/conftest.py`` resets shared state: it detaches theme trackers
without wiping the base style or loaded fonts, releases any mouse button or
keyboard modifier left held, asks any ``QThread`` parented into the widget tree
to quit with a bounded wait, closes non-desktop top-level windows child-first
(hiding ``QMainWindow`` instances immediately before closing them so they skip
the save prompt, and marking dirty dialogs discard-confirmed) before draining
events and deleting the test's windows (leaving alone the desktop widget Qt
keeps for the application's lifetime), puts the offscreen pointer back where it
was when the session's application started, runs any ``restore_app_theme``
callbacks, and performs an ``O(1)`` canonical-theme check that restores the
canonical light theme at designed scale whenever theme mode, text scale, base
style, stylesheet, palettes, or application font drifted. ``QTest.mouseMove``
moves the platform's pointer, and a window shown and at once moved onto is not
told the pointer has entered it unless the pointer is over it already.
``tests/test_qt_isolation.py`` checks the cleanup.

GUI-responsiveness trace logging
---------------------------------

``mufinder.services.perf_trace.PerfTrace`` times named stages (via a
``with trace.stage("name"):`` block) and logs one summary line per traced
operation through the standard ``logging`` module. It wraps the main
window's coalesced dashboard flush (one stage per dashboard view, the
autosave, and a final ``event loop (deferred deletes, repaint)`` stage: the
summary is logged from a zero-delay timer after the next event-loop pass, which
deletes the widgets the views released and repaints the window, so the logged
total matches the freeze) and ``ProjectService.save_project`` (total duration plus
``entity_files_written`` and ``entity_files_skipped`` counters), both of which
run on the GUI thread and have been observed to stall the app when many cluster
jobs finish in one burst. ``save_project`` skips rewriting entity files whose
content is unchanged since the last save/load (content-hash dirty tracking), so
a healthy mature project reports a large ``skipped`` count and a small
``written`` count per autosave.

The dashboard summary includes a separate detail section. Timings for
workflow job states, the dashboard table, analysis and navigator are part of
the jobs stage. Hop rows and the explorer are part of Energy barriers.
These times are already included in the parent stages. For performance
comparisons, warm the table, then compare the median of five flushes on
Energy barriers and on the journal with the same jobs and paths. Measure
unchanged jobs, one status change and bursts separately, including autosave.

Each summary logs at ``WARNING`` when any stage exceeds 50 ms or the total
exceeds 200 ms, and at ``DEBUG`` otherwise. To see the per-stage breakdown
during local debugging, enable DEBUG logging for the relevant modules, e.g.:

.. code-block:: python

   import logging
   logging.getLogger("mufinder.app.main_window").setLevel(logging.DEBUG)
   logging.getLogger("mufinder.services.project_service").setLevel(logging.DEBUG)

Native thread pools
-------------------

OpenBLAS, MKL and OpenMP start one worker thread per core unless told
otherwise. MuFinder's linear algebra is small (eigensolves of a few hundred
rows, matrix products in matching, symmetry and phonon analysis), and on a
many-core machine whose other cores are busy, for example with a local CASTEP
run, a full-size pool spends far longer waiting for its threads than
computing. ``mufinder.main.run`` therefore calls
``mufinder.native_threads.cap_native_thread_pools`` as its first step, before
anything imports NumPy (the libraries read the variables once, when they load):

- ``OPENBLAS_NUM_THREADS``, ``OMP_NUM_THREADS`` and ``MKL_NUM_THREADS`` are each
  set to ``4``;
- a variable the user's environment already sets, to any value, is kept;
- the cap is MuFinder's own: the local runner removes the variables it set
  before starting CASTEP (:doc:`/job_lifecycle`, Local runner behavior).

Setting environment variables is cheap, so nothing heavyweight runs before the
splash screen. A computation that needs more threads raises the limit around
that call, with ``threadpoolctl.threadpool_limits`` added as a dependency,
instead of changing the startup cap.

One 401 × 401 ``numpy.linalg.eigh`` (median of five) on a 20-core machine, with
other cores kept busy by spinning processes:

.. list-table::
   :header-rows: 1

   * - Pool size
     - Idle
     - 4 cores busy
     - 16 cores busy
     - 20 cores busy
   * - 20 (library default)
     - 7.7 ms
     - 0.98 s
     - 2.1 s
     - 2.5 s
   * - 4 (MuFinder's cap)
     - 6.3 ms
     - 9.2 ms
     - 18 ms
     - 0.16 s
   * - 1
     - 9.9 ms
     - 9.9 ms
     - 10 ms
     - 24 ms

Startup
-------

``mufinder.main.run`` shows the splash screen, then imports and builds the main
window. Most of that time is imports. PyVista, pyvistaqt and VTK are left until the main
window shows. SciPy, apart from ``scipy.constants``, and the parts of ASE that need it
(``ase.build``, ``ase.io``, ``ase.mep`` and ``ase.neighborlist`` among them) are left until
a calculation uses them, so import those inside the function that does, never at the top
of a module. Nothing before the splash screen imports NumPy, SciPy, ASE or Matplotlib.
``tests/setup/test_main_entrypoint.py`` checks all of this. NumPy, ``scipy.constants``,
Matplotlib and the light parts of ASE load behind the splash. The ``app``, ``science`` and
``services`` packages load their exports on first use (``mufinder._lazy_exports``), so
importing one submodule does not import the others. ``domain`` defers only the constants
it exports, which need SciPy; its enums and models load with the package.
A library that is left until it is
used belongs in ``LAZY_MODULES`` of ``mufinder.app.self_test``, so that a build whose
bundle lacks it fails. ``python -X importtime -c "import mufinder.app.main_window"`` lists what each
import costs.

``QSplashScreen`` waits up to a second, as it is shown, for its window to be visible,
but gets the event before the window is shown and so always waits the full second.
``MuFinderSplashScreen`` skips that wait; ``mufinder.main`` waits for the splash
to be exposed instead.

Structure viewers are created on first show, so building the main window creates
no VTK render window and imports no PyVista. PyVista is imported on a worker
thread once the main window shows (``mufinder.app.pyvista_import``), and the
project home creates its cell survey's viewer just after the page first paints
or, if that is later, when the import ends (:doc:`/architecture`). Opening the
first project of a session, with a five-atom host, on an Apple M2 with 8 GB
(median of five, files already read once since the machine started):

.. list-table::
   :header-rows: 1

   * - PyVista is imported
     - Longest freeze
     - Until the 3D view shows
   * - in the background, before the project opens
     - 0.33 s
     - 0.51 s
   * - by the viewer, on the GUI thread
     - 2.09 s
     - 2.26 s

What is left is mostly the session's first render window, which must be made on
the GUI thread. The import takes 1.3 to 2.3 s and adds about 100 MB to the
process, whether or not a project is opened; the first one after an install can
take far longer. The splash screen stays up for at least
``mufinder.main.MINIMUM_SPLASH_MS`` (0.8 s), so it does not flash past on a fast
start.

Quantum Corrections' analysis window builds only the tab it opens on
(``Phonon modes``) and refreshes its structure viewer once; the other tabs are
built the first time they are shown. On the same machine it opens the GdRu₂Si₂
site 1 phonon fixture (``tests/fixtures/gdru2si2``, 41 atoms) in 0.78 s, idle
or with four cores busy (median of five opens: construct, show and process
events). Almost all of that is the structure viewer: creating it and its first
``set_structure``.

Targeted local execution checks
-------------------------------

The local CASTEP execution feature is validated by targeted tests that cover:

- setup persistence and mpirun discovery behavior
- submission-dialog validation for cores and concurrency
- cutoff-table context-menu submission wiring
- shared dashboard row-button actions for resubmit/cancel/inspect/dismiss
- shared workflow-row submission planning for convergence, relaxation, and UEP workflows
- shared job execution lifecycle orchestration for local and remote runners
- local runner queue/cancel behavior
- CASTEP output parsing for success/failure cases, including zero-K energy and force extraction

``make test-fast`` runs these targeted checks (the ``FILES`` default in the
``Makefile``) during focused iteration. The default includes selected dashboard and accepted
submission cases. Run ``make test-fast FILES="tests/app/main_window"`` for the
whole main-window integration directory. Every case also runs in the full
suite. See :ref:`agent-verification` for
when to run the full suite locally.

Packaged application
--------------------

``Preview Build`` and ``Release Publish`` package MuFinder with PyInstaller
(``packaging/pyinstaller/mufinder.spec``) into a Windows installer
(``packaging/windows/mufinder.iss``) and a macOS disk image
(``packaging/macos/dmg_settings.py``).

- **Versions.** Both install from ``uv.lock`` with
  ``uv sync --locked --extra scientific-backends --extra packaging``, so a release
  holds the versions the tests ran with. The ``packaging`` extra holds the build tools.
- **Older refs.** Both workflows build with the ``packaging`` extra and
  ``--self-test`` of the ref they check out. For a ref without them, such as
  ``v0.9.0``, choose that ref under "Use workflow from" (``gh workflow run --ref``)
  as well as in ``git_ref``, so that its own workflow builds it.
- **Contents.** ``packaging/pyinstaller/bundle_contents.py`` lists the VTK modules in
  the bundle (``VTK_MODULES``) and the modules left out of it
  (``EXCLUDED_MODULES``). PyVista looks its VTK modules up by name at run time, so
  PyInstaller cannot find them. ``tests/support/bundled_vtk.py`` makes the test
  suite refuse any VTK module that is not listed: a feature that needs another one
  adds it to ``VTK_MODULES``.
- **Symbols.** The macOS build strips the local symbols of its libraries, which
  are over half of the largest ones.
- **Self-test.** Each build runs the packaged application with ``--self-test`` and
  fails if a check does (``mufinder.app.self_test``). GitHub's Windows runners have no
  OpenGL, so there it runs with ``--no-drawing``: it loads every library but draws
  nothing. Open a 3D view in the Windows preview build before a release that
  changes VTK, PyVista or the bundle's contents.

Agent harness checks
--------------------

MuFinder keeps repository knowledge and package boundaries executable so future
agent runs can work from local context rather than hidden conversation state.

Run the harness checks after changing ``AGENTS.md``, docs indexes, package
boundaries, or shared architecture:

.. code-block:: bash

   make harness

The harness tests currently verify:

- ``AGENTS.md`` stays within 140 lines and points to the durable docs it depends
  on; no ``CLAUDE.md`` or ``CLAUDE.local.md`` exists to be read in its place.
- Every ``mufinder.*`` path in the shared-homes table (:doc:`/architecture`,
  Shared workflow infrastructure) names a module or package under
  ``src/mufinder``; the check reads the file system and imports nothing.
- The Sphinx index includes the agent harness, architecture, quality,
  compatibility and UI text documents, and ``docs/architecture.rst`` names every layer
  package.
- Lower package layers do not import higher package layers
  (``FORBIDDEN_LAYER_IMPORTS``), and no layer package outside ``mufinder.app``
  imports ``PySide6.QtWidgets`` or ``PySide6.QtGui``.
- Every :class:`~mufinder.domain.enums.WorkflowStage` has a
  :class:`~mufinder.domain.workflows.StageSpec` in ``mufinder.domain.workflows``,
  and every ``calc_type`` declared on a ``WorkflowJobController`` subclass
  (``calc_types``, ``planned_calc_type``, ``job_calc_type``,
  ``definition_calc_type``) is resolved statically from the controller ASTs
  (with zero Qt or ``mufinder.app`` runtime imports) and verified to be
  registered in ``mufinder.domain.workflows`` under its stage.
- ``src/mufinder/app/jobs_controller.py`` does not import or reference
  ``*_CALC_TYPE`` / ``*_CALC_TYPES`` constants, embed workflow ``castep_*``
  string literals, or compare/match on ``.calc_type`` directly; workflow-specific
  behaviour dispatches through ``WorkflowJobController`` hooks instead.
- The ``_on_submit_*`` / ``_materialize_*`` handlers on ``MainWindow`` match
  the pinned set exactly; the set may only shrink (see
  :doc:`/architecture`, Workflow controllers).
- A submission creates no job before it is accepted:
  ``WorkflowSubmissionCoordinator.submission_plan`` and
  ``WorkflowJobController._submit`` use no ``materialize``, ``rematerialize``
  or ``save_materialized``, ``_submit`` plans with ``plan_jobs`` and gives every
  group ``on_accepted``, and no module defines a per-controller
  ``defers_job_creation`` switch for creating jobs before the dialog (see
  :doc:`/architecture`, Jobs created on acceptance).
- ``app/main_window.py`` has no more lines than ``PINNED_MAIN_WINDOW_LINES`` and
  the ``MainWindow`` class no more methods than ``PINNED_MAIN_WINDOW_METHODS``.
  Logic that would grow either belongs on a ``WorkflowJobController`` or in
  ``services``, ``workflow`` or ``science`` (see :doc:`/architecture`). Each pin
  follows the file down: a value below its pin also fails, and the message gives
  the number to pin instead.
- No module in ``mufinder.app`` types a plot text size: sizes come from
  ``plot_text_sizes()`` or the default ``create_plot_canvas`` sets.
- No module in ``mufinder.app`` calls ``subplots_adjust``, and the app modules
  that build a ``FigureCanvasQTAgg`` directly rather than through
  ``create_plot_canvas`` match a pinned set that may only shrink (see
  :doc:`/architecture`, Plot canvas policy).
- No module in ``mufinder.app`` calls ``QMessageBox.question`` or uses a
  ``QMessageBox.StandardButton.Yes`` / ``No`` button (``YesToAll`` and
  ``NoToAll`` included): confirmations go through ``confirm_destructive`` or
  ``confirm_choice`` in ``mufinder.app.workflow_table_utils``, whose buttons
  name their action.
- Only ``set_message_box_details`` in ``mufinder.app.workflow_table_utils``
  calls ``setDetailedText``: every message box with details gets its
  ``Show details…`` toggle, its Enter rule and its screen bound there.
- Every dialog class under ``src/mufinder/app`` that builds a
  ``QDialogButtonBox`` with ``StandardButton.Ok`` renames that button to its
  action (or inherits a parent's rename or listing), apart from the value-entry
  and settings dialogs listed in ``VALUE_DIALOGS_KEEP_OK`` (stale entries
  fail). Static ``QInputDialog.getText`` and ``QInputDialog.getItem`` calls are
  forbidden in ``src/mufinder/app`` outside ``workflow_table_utils.py``:
  single-line text prompts go through ``workflow_table_utils.prompt_text``.
- No module under ``src/mufinder`` other than ``mufinder.app.theme`` and
  ``mufinder.app.splash_screen`` contains a ``#rrggbb`` literal or a
  ``background: transparent`` stylesheet, apart from the allow-lists
  ``PINNED_HEX_COLOUR_LITERALS`` and ``PINNED_TRANSPARENT_STYLESHEETS``, which
  give a reason for each module and may only shrink.
- Job tables are built and wired only through
  ``mufinder.app.workflow_table_utils`` (see :doc:`/architecture`, Shared
  workflow infrastructure). Outside it, no module in ``mufinder.app`` opens a
  menu itself (building or subclassing ``QMenu`` or a subclass of it,
  ``customContextMenuRequested``,
  the ``CustomContextMenu`` or ``ActionsContextMenu`` policy,
  ``contextMenuEvent``, a ``ContextMenu`` event, ``open_row_context_menu``),
  reads the menu keys (``Key_Menu``, ``Key_F10``, ``asks_for_context_menu``,
  ``KEYBOARD_MENU_ECHO``, ``KeyboardRowMenu``) or sets a run control's state
  (``setEnabled``, ``setDisabled`` or ``setToolTip`` on a name with a ``run``,
  ``submit``, ``rerun`` or ``resubmit`` word whose last word is ``button``,
  ``btn`` or ``action``). A module that uses ``wire_job_table``,
  ``bind_row_context_menu``, ``SelectionFeedback`` or ``standard_row_actions``,
  or defines a subclass of one of them or of a class from such a module, builds
  no table from ``QTableWidget``,
  ``QTableView``, ``TabStopTable`` or a subclass of one: it uses
  ``create_workflow_table``. ``JOB_TABLE_WIRING_EXCEPTIONS`` names each use
  that remains, by module and enclosing class and function, with the reason:
  the Job Dashboard's own menu and table, menus that are not on a job table,
  and run buttons that run no job table's rows. A use in another class or
  function of the same module is not excused, and the list may only shrink.
  The check reads names, matching classes by their bare names, so a second use
  of an excused kind in the same function, a control reached through a loop
  variable or a call, and a key sequence written as a string are not seen. That
  every job table is registered is the job-table baseline's check
  (``test_every_job_table_is_registered``).
- Rows are removed with their jobs only through
  ``WorkflowJobController.remove_keys`` and its clean-up (see
  :doc:`/architecture`, Row removal). No module under ``src/mufinder`` reads
  ``confirm_row_removal``, ``confirm_removal_with_jobs``,
  ``prompt_job_file_disposition``, ``_ask_removal_file_disposition``,
  ``clean_up_removed_rows`` or ``delete_job_records`` (a call, a callable
  handed on, a keyword argument or an ``import … as`` alias), calls
  ``execute`` on a receiver whose name holds ``cleanup`` (underscores
  ignored), or deletes a project's job records directly (``jobs`` on a
  receiver whose name holds ``document`` or ``project``, popped with ``pop``
  or ``popitem``, cleared, deleted from, deleted or replaced), outside the
  scopes ``ROW_REMOVAL_HOMES`` names: the procedure, the Muon Relaxations
  override of its clean-up, Remove Sweep, ``JobFileCleanup.execute``, the
  window handle the procedure is given and the pages' confirmations before
  they hand their rows to it. ``ROW_REMOVAL_EXCEPTIONS`` names each other
  use, by module and enclosing class and function, with the reason: Remove
  Imported Relaxations and the magnetic structure builder. Defining,
  declaring or assigning one of these names is not a use; a function's
  decorators and defaults count in the scope it is defined in; a use in
  another class or function of the same module is not excused; an entry no
  longer needed fails, so the exceptions only shrink. A clean-up or a job
  mapping reached through a call's result or a receiver named otherwise is
  not seen.
- ``PINNED_LITERAL_STYLE_CALLS`` counts the ``setContentsMargins``,
  ``setSpacing``, ``setHorizontalSpacing``, ``setVerticalSpacing``,
  ``addSpacing`` and ``setPixelSize`` calls outside ``mufinder.app.theme`` that pass a non-zero literal; a count may only fall (see :doc:`/branding`, Scales).
- No string literal under ``src/mufinder`` (docstrings and ``numpy.einsum``
  subscripts excepted) contains ``(s)`` after a word, three dots, ``->``,
  ``Ang`` or ``Angstrom``, ``dE``, ``dF`` or ``dS``, or `` <= `` or `` >= ``:
  counts go through ``mufinder.domain.text.plural``, the ellipsis is ``…``,
  menu paths are written ``Setup > CASTEP`` and units and symbols are ``Å``,
  ``Å⁻¹``, ``ΔE`` and ``≤`` (see :doc:`/ui_text`). ``PINNED_UI_TEXT_EXCEPTIONS``
  counts the literals that are file text or CASTEP's own names, per file and
  rule; a count may only fall. No widget under ``src/mufinder/app`` shows a
  keyword spec's ``unit`` without ``unit_display_text``.
- No multi-word non-docstring string literal under ``src/mufinder`` uses an
  American spelling (``optimiz*``, ``analyz*``, ``demagnetiz*``, ``magnetiz*``,
  ``polariz*``, ``normaliz*``, ``minimiz*``, ``visualiz*``, ``color``,
  ``center``, ``neighbor*``, ``behavior*``, ``canceled``, ``gray`` or
  ``catalog``), skipping CSS style declarations, HTML tag attributes
  (``<...>``), ``re.compile`` patterns and Matplotlib ``loc=`` / ``color=``
  keyword arguments (see :doc:`/ui_text`). ``PINNED_BRITISH_SPELLING_EXCEPTIONS``
  pins, with a documented reason per file, the literals that match CASTEP output
  or name an internal Python class; counts may only fall.
- No module under ``src/mufinder`` outside ``mufinder.domain.text`` formats a
  three-axis grid with an f-string (``{}x{}x{}``, ``{} x {} x {}``,
  ``{} × {} × {}``, ``{}×{}×{}``) or calls ``.join(...)`` on an ``x`` or ``×``
  separator: display grids, dimensions and supercells go through ``grid_text``,
  ``dimensions_text`` and ``supercell_text`` in ``mufinder.domain.text`` (see
  :doc:`/ui_text`). ``PINNED_GRID_FORMAT_EXCEPTIONS`` pins by module and
  enclosing scope the persisted identifiers that must keep their ASCII form
  (sweep keys, convergence job names, default supercell asset labels and
  journal provenance descriptions), each citing
  ``docs/compatibility_policy.rst``; entries may only shrink.
- Every literal dialog title under ``src/mufinder/app`` (``setWindowTitle``;
  ``QMessageBox`` and ``QFileDialog`` built or called statically;
  ``QInputDialog`` and ``QColorDialog``; a controller's bound ``show_warning``,
  ``show_info`` and ``confirm_choice``; a ``PlotFrame`` or configure request's
  ``title``; and each app function or class that passes its ``title`` on to one
  of these, directly or through an attribute it stores it in) and every literal
  menu entry, button, tab, group-box title, table header, non-mathtext plot
  label and file-dialog / export filter (``addMenu``, ``QMenu`` and subclasses,
  ``setTitle`` on menus and group boxes, ``QGroupBox`` and subclasses,
  ``jobs_group_title`` / ``table_group_title`` keywords, ``*_GROUP_TITLE`` and
  ``RUN_JOBS_TITLE``, ``addAction``, ``QAction``, ``RowMenuAction``,
  ``QPushButton`` / ``QToolButton`` and subclasses, ``addButton``, ``setText``
  on button/action receivers, ``confirm_destructive`` / ``confirm_choice``
  buttons including bound receiver calls, ``addTab``, ``insertTab``,
  ``setTabText``, ``_add_lazy_tab``, ``add_table``, ``create_workflow_table``,
  ``setHorizontalHeaderLabels``, ``setHeaderLabels``, UI header constants
  ``*_HEADERS`` / ``*_COLUMNS`` / ``_KEY_COLUMN_LABEL`` excluding CSV export
  headers, ``set_xlabel``, ``set_ylabel``, ``set_title``, ``suptitle`` skipping
  mathtext containing ``$`` or ``\mathrm``, Qt and ``file_dialogs`` file-dialog
  filters and ``ExportFormat`` descriptions, plus in-scope module constants,
  class-hierarchy attributes and simple ``self.<method>()`` returns passed to
  them) is in sentence case: no word after the first starts with a capital and
  a small letter, apart from proper nouns, mathematical/physical symbols
  (``TITLE_SYMBOLS``), single-quoted option or control names, page and panel
  names, and menu paths :doc:`/ui_text` lists. Strings built dynamically or
  passed through loops or untracked variables are not read.
  ``PINNED_TITLE_CASE_DIALOG_TITLES`` is empty.
- The private methods that two or more workflow widget modules define match
  a pinned name-to-count table; a count may only fall and no new shared name
  may appear (see :doc:`/architecture`, Shared workflow infrastructure).
- No module in ``src/mufinder`` or ``scripts`` other than
  ``mufinder.domain.constants`` types out a physical constant: a number within
  1e-4 (relative) of a CODATA constant or a conversion built from them fails the
  check, which names the constant to import. Powers of ten are skipped, because
  they double as tolerances and SI prefixes, and
  ``mufinder.persistence.migrations`` is allowed, because a migration must
  reproduce the value older projects were written with. Tests keep their own
  reference values, typed independently in ``tests/support/codata.py``.
- No module in ``src/mufinder`` or ``scripts`` defines, at module level, a name
  that ``mufinder.domain.constants`` defines or one of the names that held a
  constant before the home existed (``MU0``, ``MU0_OVER_4PI``, ``MU_B``,
  ``MU_N``, ``HBAR``, ``ANGSTROM_TO_M``, ...). This catches a redefinition the
  value check cannot see, such as ``MU0_OVER_4PI = 1e-7``.
- Only ``mufinder.domain.constants`` imports ``scipy.constants`` or ``ase.units``.
- No ``*coverage*.py`` file may exist anywhere under ``tests/`` (zero
  tolerance); coverage gaps are closed with behaviour tests in the owning
  module's test file.
- Test-pyramid and repository test-policy ratchets (each may only shrink):

  - ``PINNED_MAIN_WINDOW_DIR_TESTS`` pins the exact ``def test_*`` count in
    ``tests/app/main_window/`` so new behaviour tests go to lower layers or
    standalone harnesses instead of growing full-window suites.
  - ``PINNED_OUTSIDE_MAIN_WINDOW_TESTS`` pins per-file ``MainWindow`` fixture
    or constructor usage in every test file (including
    ``tests/app/jobs_controller/``) other than ``tests/app/main_window/`` and
    ``REGISTERED_BASELINE_MODULES``.
  - ``PINNED_NON_MIRRORING_TEST_FILES`` enforces 1:1
    ``tests/<layer>/test_<source_module>.py`` mirroring for every layer package
    outside ``REGISTERED_BASELINE_MODULES``.
  - ``PINNED_LOCAL_TEST_FACTORIES`` pins test files outside ``tests/support/``
    that define local ``_host``, ``_cubic_host``, ``_structure`` or
    ``_make_job`` helpers duplicating ``tests/support/``.
  - ``PINNED_SLOW_TESTS`` and ``PINNED_SLOW_SCOPES`` (shared with
    ``scripts/check_test_durations.py``) require a documented non-empty reason
    for every ``@pytest.mark.slow`` or ``@pytest.mark.timeout(...)`` mark in
    ``tests/``, and fail if any pinned entry loses its mark.
  - ``PINNED_TEST_SLEEP_FILES`` forbids new ``time.sleep(`` calls under
    ``tests/`` outside the pinned file set.
- ``.github/PULL_REQUEST_TEMPLATE.md`` keeps its section headings and
  ``AGENTS.md`` still points to it.
- Source, test, and docs trees do not track Python bytecode artifacts that can
  confuse packaging and review.

A SciPy release that adopts a newer CODATA set changes the constants, the muon
mass and gyromagnetic ratio written to CASTEP inputs, and every result built
from them. Moving to it is a change of its own: raise the ``scipy`` floor in
``pyproject.toml`` to that release, update ``tests/support/codata.py`` to the
new recommended values, regenerate the golden inputs with
``python -m tests.support.golden_inputs``, and state in the pull request that
rendered inputs change. Loosening the tests instead would hide the change.

Automation policy
-----------------

The repository follows GitHub Flow, and its automation is split across
continuous integration and tag-driven publishing:

- Pull requests into ``main`` and pushes to ``main`` after merge run the
  required branch-protection checks: the Linux gates ``lint``, ``tests`` and
  ``docs``, described first, and ``Windows tests``:

  - ``lint``: runs ``make lint`` (``ruff check`` and ``ruff format --check``;
    see `Code formatting`_), ``make harness`` (AST/filesystem structural and
    test-policy checks), and the branch-first ``.test_durations`` cache lookup
    before any test shard starts.
  - ``test-shard`` (``needs: lint``, ``timeout-minutes: 20``): runs
    ``make test-shard CI_SHARD=1 SHARD=n SHARDS=4 PYTEST_WORKERS=auto SHARD1_OVERHEAD=32``
    on four runners using whole-file selection, ``--dist loadscope``
    and ``--max-worker-restart=0``, then ``tests`` validates the raw coverage
    files, merges shard durations, combines coverage with ``make coverage``, runs
    ``scripts/check_test_durations.py`` (writing the Top-20 tests / Top-10
    scopes summary to ``$GITHUB_STEP_SUMMARY`` and enforcing the ``10.0 s``
    test and ``90.0 s`` scope budgets), and saves the branch-scoped duration
    cache on ``main``, ``workflow_dispatch``, or when at least 20 percent of
    collected nodeids were absent from the restored cache. ``tests`` fails if
    ``lint`` or any shard fails.
  - ``make screenshots-shard SHARD=n SHARDS=4`` in four ``docs-screenshots``
    jobs, each skipped when its share is cached (see `When the renderer
    runs`_), then ``make docs`` in the required ``docs`` job: the ``sphinx``
    HTML build with ``-W`` enabled, over the shares the four jobs uploaded.
    ``docs`` fails if any share fails.

- Four ``windows-shard`` jobs run independently of Linux on Windows Server
  2025 with native Python 3.12, Git Bash, GNU Make (exposed as ``make.exe``
  from preinstalled ``C:\mingw64\bin\mingw32-make.exe`` in a temporary directory
  on ``GITHUB_PATH``, falling back to Chocolatey ``make`` only if absent) and
  the scientific backend in `Windows development`_. Each runs
  ``make test-shard CI_SHARD=1 SHARD=n SHARDS=4 PYTEST_WORKERS=4 SHARD1_OVERHEAD=180``
  with a 30-minute timeout. On shard 2 a temporary test passes once
  and fails once to check Make's exit status without coverage or file selection.
  The ``windows-durations`` job selects one Windows timing cache for the run,
  preferring the current ref and falling back to main. An empty cache gives
  approximately equal file counts. A missing selected entry fails the shard.
  Each shard uploads coverage and fresh timings as ``windows-coverage-shard-n``
  for one day. A retry replaces that shard's artifact. The ``Windows tests``
  check requires a successful lookup and all four shards, installs only locked
  ``coverage`` from ``uv.lock`` plus the dependency-free editable package
  (``uv pip install --no-deps -e .``), checks for missing data and repeated test IDs,
  runs ``make coverage`` on Windows alone, and runs
  ``scripts/check_test_durations.py --report-only`` to write the duration
  summary to ``$GITHUB_STEP_SUMMARY`` and compute ``should_save_cache`` without
  failing on Linux timing budgets. It enforces 85 percent coverage, saves the
  merged Windows timings on ``main``, ``workflow_dispatch``, or when at least
  20 percent of collected nodeids were absent from the restored cache (except on
  fork and Dependabot pull requests), and deletes the
  ``windows-coverage-shard-*`` artifacts on pass. Test timing budgets apply only
  on Linux.
  Windows screenshot rendering needs a desktop with OpenGL and is checked
  locally. So do the real images of ``tests/app/test_photo_renderer.py``, which
  the Windows shards skip.

- ``Preview Build`` is a manual GitHub Actions workflow that builds Windows
  and macOS artifacts from any branch, tag, or SHA without publishing a release
  and without running the full suite. It builds as ``Release Publish`` does; see
  `Packaged application`_.

- ``Release Publish`` is triggered by pushing a ``vX.Y.Z`` tag (it can also be
  dispatched manually against an existing tag). It derives the version from the
  tag, builds the Windows and macOS binaries, and publishes the GitHub release.
  Bump the version and stamp ``CHANGELOG.md`` locally with
  ``semantic-release version`` (for example
  ``uvx "python-semantic-release>=10.5,<11" version``) before pushing the tag.
  Its ``build_command`` runs ``uv lock --upgrade-package mufinder`` and stages
  ``uv.lock``, so the version-bump commit updates the lock's ``mufinder``
  version alongside ``pyproject.toml`` and leaves every dependency pin as it was.
  It also runs ``scripts/stamp_release_season.py``, which writes the season of
  that day into ``mufinder.release_season`` for the seasonal decorations. To
  release without decorations whatever the date, set ``RELEASE_SEASON`` there to
  ``"none"``: the script leaves that value alone until a season replaces it.
  Branch protection blocks pushing that version-bump commit to ``main``, so it
  goes through a ``release/vX.Y.Z`` pull request first:

  .. code-block:: bash

     git checkout main && git pull
     uvx "python-semantic-release>=10.5,<11" version   # bumps pyproject.toml + CHANGELOG.md, commits + tags locally
     git checkout -b release/vX.Y.Z                    # branch off the version bump commit
     git checkout main && git reset --hard origin/main  # restore local main
     git push origin release/vX.Y.Z                    # open a PR, wait for CI + merge
     git push origin vX.Y.Z                            # push the tag, which triggers Release Publish

- ``Pages`` rebuilds this Sphinx site, screenshots included, with ``make docs``
  on every push to ``main`` and deploys it to GitHub Pages. GitHub Pages keeps
  its own copy of a deployed site, so once the deployment succeeds the
  ``cleanup`` job deletes the run's uploaded ``github-pages`` artifact; it needs
  ``actions: write`` for that and nothing else. A failed deployment keeps its
  artifact so the deploy job can be re-run, and the upload's one-day retention
  removes it otherwise.

Artifacts carry files between jobs of one run.
In ``CI`` the ``tests``, ``windows`` and ``docs`` jobs delete the
``coverage-shard-*``, ``windows-coverage-shard-*`` and
``docs-screenshots-*`` artifacts through the composite action
``.github/actions/delete-run-artifacts``, which deletes the current run's
artifacts whose names match a regular expression. They delete only when they
succeed, so "Re-run failed jobs" can still download them. ``Release Publish``
deletes the installers once they are attached to the release, with its own
inline step: it checks out the release's source, which for an older tag does
not contain the composite action. An artifact that is not deleted, from a
failed run or from a pull request opened from a fork or by Dependabot (whose
token is read-only), expires under its ``retention-days``: one day for the CI
shards and three for preview builds.

The repository's default ``GITHUB_TOKEN`` permission for workflows is
read-only. A workflow that needs to write (``Pages``, ``Release Publish``)
declares the exact permissions it needs in a ``permissions`` block; ``CI``
declares ``contents: read``, and its ``tests``, ``windows`` and ``docs`` jobs
add ``actions: write`` to delete their artifacts. No workflow runs a coding agent on GitHub; agents
work locally and open pull requests like any other contributor.

Merges should be blocked when either gate fails.

Branch workflow
---------------

Pull requests are restricted to repository collaborators through the
repository's *Collaborators only* pull-request setting. Anyone can open an
issue. ``CONTRIBUTING.md`` states this policy for outside readers, and the
``.github/ISSUE_TEMPLATE/`` forms structure bug reports and feature requests.

The expected branch lifecycle is:

1. Branch short-lived ``feature/*`` (or ``fix/*``) branches off ``main``. Small
   features should merge within about a week; longer-lived branches are allowed
   when a feature genuinely needs it.
2. Open a pull request directly into ``main`` and let CI run the full quality
   gates; merges are blocked until they pass. PR bodies follow
   ``.github/PULL_REQUEST_TEMPLATE.md``; GitHub only injects the template into
   the web form, so agents opening PRs with ``gh pr create --body`` must read
   the file first. PR titles carry a Conventional Commits prefix, which
   ``semantic-release`` parses to derive version bumps and the changelog.
3. Use ``Preview Build`` to produce distributable artifacts from any branch when
   validation is needed.
4. Release by pushing a ``vX.Y.Z`` tag from ``main``; the ``Release Publish``
   workflow builds the binaries and publishes the GitHub release.
