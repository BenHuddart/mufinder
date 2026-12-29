# MuFinder agent guide

These rules bind all coding agents. `tests/test_agent_harness.py` checks this guide and caps it at 140 lines.

## What MuFinder is

A PySide6 desktop application for muon stopping-site workflows with CASTEP: host structures, supercells, convergence
testing, pristine relaxation, UEP screening, site generation, muon relaxation/analysis, magnetic fields, quantum
corrections and energy barriers, with local/cluster jobs tracked in a job dashboard.

## Where to read first

| Need | Read |
|---|---|
| Package layers, shared homes, controller contract | `docs/architecture.rst` |
| Commands, CI gates, release steps | `docs/quality_and_automation.rst` |
| Job states and transitions | `docs/job_lifecycle.rst` |
| Aliases, shims, migrations | `docs/compatibility_policy.rst` |
| Current persisted names and their limits | `docs/persisted_data.rst` |
| Product requirements | `docs/project_specification.rst` |
| CASTEP keyword catalog discovery and generation | `docs/castep_keyword_catalog.rst` |
| k-point spacing and grid round-trip rules | `docs/castep/kpoint_spacing_convention.rst` |
| Feature surface per workflow | `docs/user_guide/overview.rst` and the user guide |
| Wording of UI text: case, counts, ellipsis, Remove vs Delete | `docs/ui_text.rst` |
| How this repository is organised for agents | `docs/agent_harness.rst` |
| What a review reports, what to do with a finding, when it stops | `REVIEW.md` |

## Making a change

1. Branch `feature/*` or `fix/*` off `main`; never commit to `main`.
2. Find the owning layer and the concern's shared home in `docs/architecture.rst` first.
3. Change implementation, tests and docs together; a change is incomplete until tests and docs match.
4. Before review run focused tests, `make lint`, `make harness`, `make docs` and tiered local tests: `make test-unit`
   for pure non-`app` changes, or full `make test` for `src/mufinder/app/`, `tests/conftest.py` or `tests/support/`
   changes. Only approved autonomous batches may omit local `make test`. Require full CI on the current PR head before merging.
5. Open a PR into `main` with a Conventional Commits title (`feat:`, `fix:`, `docs:`, `refactor:`, `chore:`).
   Write the body from `.github/PULL_REQUEST_TEMPLATE.md`; `gh pr create --body` does not apply it.
6. Before renaming or removing persisted fields, aliases or public helpers, read `docs/compatibility_policy.rst` and
   `docs/persisted_data.rst`, and add a ledger entry.

## Package layers

Dependencies flow inward: `app` → `services` / `workflow` / `science` → `domain` / `castep_io` / `persistence`.
Lower layers never import higher ones, and nothing outside `mufinder.app` imports Qt widgets (`tests/test_agent_harness.py`).

| Layer | Owns |
|---|---|
| `domain` | Dataclasses, enums, durable records. Imports no other MuFinder package. |
| `castep_io` | CASTEP parsing, writing, schema, presets, validation. |
| `persistence` | JSON storage and codecs. |
| `science` | Numerical and crystallographic algorithms. UI-free and service-free. |
| `workflow` | Expands resolved workflow state into `JobSpec` objects and rendered inputs. |
| `services` | Project state, local and cluster execution, scheduling. No widgets. |
| `app` | PySide widgets, dialogs, theme, main window. Delegates logic downward. |

## Reuse before you write

Every cross-workflow concern has one home under "Shared workflow infrastructure" in `docs/architecture.rst`.
Read it first, extend helpers there in the same PR rather than copying a sibling (`PINNED_DUPLICATED_WIDGET_METHODS`),
and keep computation, validation and state mutation in `services`, `workflow` or `science` (never a widget or `MainWindow`).

- Job-submitting workflows are `WorkflowJobController` subclasses plus shared-helper widgets; never add `_on_submit_*` / `_materialize_*` handlers to `MainWindow`.
- Build/wire workflow job tables via `create_workflow_table` and `workflow_table_utils` (barring documented `JOB_TABLE_WIRING_EXCEPTIONS` such as the Job Dashboard); remove rows with jobs through `WorkflowJobController.remove_keys` or `ROW_REMOVAL_HOMES` (e.g. `remove_sweep`); normal submissions defer job creation/writes to `on_accepted` via `plan_jobs` (`docs/architecture.rst` covers continuation rewrites).
- Shared UI dispatch points (menus, shortcuts, controller/dashboard actions) use `mufinder.app.action_errors`; ordinary Qt slots rely on the `mufinder.main` `sys.excepthook` fallback.
- Styling lives in `theme.py` (`plot_series_colours`, `page_margins()` and peers): no `#rrggbb` or `background: transparent` stylesheets outside `theme.py` / `splash_screen.py`, and no nonzero literal `setContentsMargins`, `setSpacing` or `setPixelSize` outside `theme.py` (barring pinned ratchets; lower pins as counts fall). Use `controls_scroll_area` / `reading_scroll_area` (no bare `QScrollArea(`) and `export_dialogs.py` / `file_dialogs.py` for save dialogs.
- Physical constants live in `mufinder.domain.constants` (from `scipy.constants`, units in names); never type one elsewhere.

## Standing rules

- **UI text.** Sentence case for dialog titles, menus, buttons, actions and tabs (`docs/ui_text.rst`); no `(s)` or
  `...` (use `…`); use `>` for menu paths (`Setup > CASTEP`) and `→` for value changes (never `->`).
- **Delete keys.** Every delete, remove, cancel or reset shortcut binds `QKeySequence.StandardKey.Delete` and
  `Qt.Key.Key_Backspace` (macOS delivers Delete as Backspace) and has a focused regression test.
- **Shared parameter order.** Workflow configuration dialogs show `basis_precision`, `cut_off_energy`, `elec_energy_tol`,
  `kpoint_mp_grid` first via `app/workflow_parameters.py` (`SHARED_ROW_EXCEPTIONS` records omissions); workflow rows follow.
- **Plots.** Build figures with `create_plot_canvas`; wrap a plot sharing a dialog in `PlotFrame`; never call
  `subplots_adjust` or disable the layout engine.
- **Confirmations.** Confirm every remove, cancel, reset, dismiss or delete action from every entry point.
  Never use `QMessageBox.question` or `Yes`/`No`; use `confirm_destructive` / `confirm_choice` (`workflow_table_utils`)
  with action-named buttons, safe choice as both default and Escape, and `DONT_CANCEL_TEXT` or a keep-action label when confirming cancellation.
- **Startup.** Nothing heavyweight runs before the splash screen is shown.
- **Review findings.** Fix a finding that clears the bar in `REVIEW.md` and comes from the diff; document or file the rest.
- **Accessible names.** Name every control; `tests/app/test_accessible_names.py` checks pages.
- **Keyboard.** Dialogs get Tab order from layouts (no Tab code); dialogs adding controls while open call
  `set_screen_tab_order`. Enter presses the default, Escape cancels.
- **Baselines.** Register new job tables in `JOB_TABLES` (`tests/support/job_tables.py`), parameter dialogs in
  `PARAMETER_DIALOGS` / `NOT_FROM_A_TABLE` (`test_parameter_dialog_baseline.py`), plot dialogs in `PLOT_DIALOGS`
  (`tests/app/test_plot_canvas_layout.py`) and dialogs in `test_keyboard_baseline.py`.

## CASTEP rules

- CASTEP's licence keeps its source and bundled manuals confidential. In the repo, issues and PRs record
  only what its public documentation states or a run shows; never copy its source or help text or cite its source.
- `castep_keywords.json` is never committed. Metadata is discovered at runtime through
  `MUFINDER_CASTEP_KEYWORDS_JSON` and `Setup > CASTEP`; see `docs/castep_keyword_catalog.rst`.
- `docs/castep/keyword_catalog.yaml` is the authoritative list of implemented keywords and
  their formatting rules. Never invent keywords, block names, values, units or syntax;
  leave a gap unimplemented and note it in the catalog.
- Keep the split: `castep_io/schema.py` discovers metadata and defines the supported subset,
  `castep_io/validators.py` validates, and `cell_writer.py` / `param_writer.py` render validated
  data only. Extend in that order: docs and schema, then validators and writers, then tests.
- Rendering is deterministic: uppercase keywords, fixed ordering, `%BLOCK` / `%ENDBLOCK` delimiters,
  stable scalar formatting. Raise descriptive errors; never ignore an unsupported or conflicting option.

## Tests

- Mirror `src/mufinder/` 1:1 (`tests/<layer>/test_<module>.py`) outside registered baselines; no `*coverage*.py` files.
- Reuse factories/fixtures in `tests/support/` and `tests/conftest.py` (no local copies); keep fixtures minimal and avoid `time.sleep`.
- Follow the layer pyramid: test through public entry points in `science`, `services` or `workflow` before a widget, and a standalone
  widget/controller before `MainWindow` (ratcheted in `tests/test_agent_harness.py`).
- Cover normal paths, validation/failure modes and persistence. Extend an existing parametrised/subtest case before adding a test;
  delete superseded point-fix tests when promoting a rule to a baseline or harness; test active legacy read shims in one table-driven
  `persistence` / `from_json` codec test (delete when retired; zero tests for removed/ignored fields). See *Test cost* in `docs/quality_and_automation.rst`.
- `tests/test_agent_harness.py` enforces the rules in `docs/quality_and_automation.rst` (*Agent harness checks*); run `make harness`
  after changing `AGENTS.md`, UI, layout, text, boundaries, tests or docs.

## Docs

- `docs/` is a contract, not a changelog. Describe current behaviour: no "previously", no
  migration narrative, no ordinal history, no `MainWindow._*` method names.
- Plans and reviews live in GitHub issues, not in `docs/`.
- Sphinx builds with `-W`; every new page goes in a toctree in `docs/index.rst`.

## Commands

The `Makefile` is the executable definition; run its targets, not the raw commands.

```bash
make install                          # dev + scientific-backends extras (or: uv sync --extra dev --extra scientific-backends)
make test-fast FILES="tests/app/test_convergence_widget.py"   # focused tests, no coverage
make test-unit                        # pure non-app unit suite (--ignore=tests/app -m unit, no coverage)
make test                             # full suite (-m "not screenshots", coverage >= 85 %; foreground, at most 4 workers)
make lint                             # ruff check and ruff format --check
make format                           # ruff format; layout is the tool's, never hand-tuned
make docs                             # sphinx -W
make harness                          # tests/test_agent_harness.py
```
