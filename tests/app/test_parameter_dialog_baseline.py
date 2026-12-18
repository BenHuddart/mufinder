"""Every workflow's parameter dialog meets one contract, opened as a user opens it.

``PARAMETER_DIALOGS`` names, for each workflow stage, the job table (in
``tests/support/job_tables.py``) whose Configure opens its dialog and the dialog
class it opens. Each dialog is opened from a row of that table in the scene
project of :func:`~tests.support.job_tables.open_job_table`, and answered in
place of the user (:func:`~tests.support.job_tables.answer_parameter_dialogs`).

The contract: the shared rows ``basis_precision``, ``cut_off_energy``,
``elec_energy_tol`` and ``kpoint_mp_grid`` come first, in that order, among the
rows a dialog shows, and every dialog shows all four, apart from the rows
``SHARED_ROW_EXCEPTIONS`` in ``mufinder.app.workflow_parameters`` records for its
workflow stage with the reason, which it leaves out; ``+ Add parameter`` offers
no parameter that is already a row in the dialog; Configure and Inspect
titles follow one pattern, in sentence case (``docs/ui_text.rst``); the dialog
names the rows it applies to; made as short as it goes at each of several
widths from the narrowest, the dialog shows every wrapped line above and below
its rows in full; at its least width every row's ⓘ, and the ``Reset`` of
every changed row, stay on show without a sideways scroll; OK is the default
button and Escape cancels; a read-only dialog changes nothing when it is
accepted; and the row writes the same ``.cell`` and ``.param`` for the same
settings, kept under ``tests/data/parameter_dialog_inputs/``, however the
dialog shows them (a missing file is written and the test fails once). ``tests/app/test_accessible_names.py`` and
``tests/app/test_keyboard_baseline.py`` check a parameter dialog's names and Tab
order on dialogs they build directly; this module opens each workflow's own.

As in the job-table baseline, ``KNOWN_DIVERGENCES`` holds the strict expected
failures, each naming its issue, and ``test_every_parameter_dialog_class_is_opened``
fails when a dialog class is added that no workflow here opens.
"""

from __future__ import annotations

import importlib
import pkgutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QDialog, QPushButton

import mufinder.app
import mufinder.app.param_dialog as param_dialog_module
from mufinder.app import workflow_table_utils
from mufinder.app.param_dialog import ParameterDialog
from mufinder.app.workflow_dialogs import (
    HyperfineCouplingConfigDialog,
    NudgedElasticBandConfigDialog,
    QuantumCorrectionsConfigDialog,
    included_rows_text,
)
from mufinder.app.workflow_parameters import SHARED_ROW_EXCEPTIONS
from mufinder.castep_io.catalog_overrides import KNOWN_WORKFLOWS
from mufinder.castep_io.types import ValueWithUnit
from tests.support.job_tables import (
    JOB_TABLES,
    READY,
    Scene,
    answer_parameter_dialogs,
    block_modal_dialogs,
    changes,
    configure_rows,
    dialog_text,
    open_job_table,
    parameter_rows,
    require,
    scene_states,
    select_rows,
    snapshot,
)
from tests.support.keyboard import DialogKeys
from tests.support.parameter_dialogs import (
    add_parameter_offers,
    choose_exclusive,
    cut_lines_at_the_shortest,
    exclusive_names,
    hidden_row_controls_at_least_width,
    workflow_parameter_specs,
    wrapped_lines,
)
from tests.support.qt import open_and_take_focus
from tests.support.ui_text import title_case_words

#: The rows every workflow dialog shows first, in this order.
SHARED_ROWS = ("basis_precision", "cut_off_energy", "elec_energy_tol", "kpoint_mp_grid")

#: Workflow stage -> (the job table whose Configure opens its dialog, the dialog's class).
PARAMETER_DIALOGS: dict[str, tuple[str, str]] = {
    "convergence_cutoff": ("convergence_cutoff", "ParameterDialog"),
    "convergence_kpoint": ("convergence_kpoint", "ParameterDialog"),
    "pristine_relaxation": ("pristine_relaxation", "ParameterDialog"),
    "uep": ("uep", "ParameterDialog"),
    "muon_relaxation": ("muon_relaxations:positive_muon", "ParameterDialog"),
    "hyperfine_coupling": ("hyperfine_coupling", "HyperfineCouplingConfigDialog"),
    "quantum_corrections": ("quantum_corrections", "QuantumCorrectionsConfigDialog"),
    "energy_barriers": ("energy_barriers", "NudgedElasticBandConfigDialog"),
}

#: Job tables that open a dialog registered above under another table, with the reason.
SHARED_DIALOGS: dict[str, str] = {
    "muon_relaxations:muonium": "Each charge-state tab opens the Muon Relaxations dialog.",
}

#: Parameter dialog classes no workflow table opens, with where they are opened instead.
NOT_FROM_A_TABLE: dict[str, str] = {
    "ContinueRelaxationDialog": (
        "Continue relaxation… on a relaxation row opens it, with the run's changes beside "
        "the parameters; tests/app/test_continue_relaxation_dialog.py checks its rows."
    ),
}

# (clause, workflow) -> "<issue>: <what the dialog does instead>", or the same
# line without a number where no issue covers it yet.
KNOWN_DIVERGENCES: dict[tuple[str, str], str] = {}

CLAUSES = (
    "shared_rows_first",
    "every_shared_row_shown",
    "add_parameter_offers_no_shown_row",
    "title_pattern",
    "names_its_rows",
    "wrapped_lines_in_full",
    "row_controls_at_least_width",
    "ok_default_escape_cancels",
    "read_only_changes_nothing",
    "written_inputs_unchanged",
)


def cases(clause: str) -> list:
    params = []
    for workflow in PARAMETER_DIALOGS:
        marks = []
        if (clause, workflow) in KNOWN_DIVERGENCES:
            marks.append(
                pytest.mark.xfail(
                    strict=True, raises=AssertionError, reason=KNOWN_DIVERGENCES[clause, workflow]
                )
            )
        params.append(pytest.param(workflow, marks=marks, id=workflow))
    return params


@pytest.fixture(autouse=True)
def _no_blocking_dialogs(monkeypatch) -> None:
    block_modal_dialogs(monkeypatch)


@pytest.fixture
def window(shown_main_window):
    return shown_main_window


def _scene(window, tmp_path, monkeypatch, workflow: str, *states: str) -> Scene:
    entry = JOB_TABLES[PARAMETER_DIALOGS[workflow][0]]
    return open_job_table(window, tmp_path, monkeypatch, entry, scene_states(entry, *states))


def _open_dialog(
    scene: Scene, monkeypatch, rows=(0,), on_open=None, accept: bool = True
) -> ParameterDialog:
    opened = answer_parameter_dialogs(monkeypatch, on_open=on_open, accept=accept)
    configure_rows(scene, list(rows))
    require(len(opened) == 1, f"{len(opened)} dialogs opened")
    expected = {table: dialog for table, dialog in PARAMETER_DIALOGS.values()}
    shared = {table: PARAMETER_DIALOGS["muon_relaxation"][1] for table in SHARED_DIALOGS}
    opened_class = type(opened[0]).__name__
    require(opened_class == {**expected, **shared}[scene.entry.name], opened_class)
    return opened[0]


#: One representative workflow stage per distinct parameter dialog class,
#: used for direct geometry checks without constructing a ``MainWindow``.
DISTINCT_DIALOG_WORKFLOWS: tuple[str, ...] = (
    "uep",
    "hyperfine_coupling",
    "quantum_corrections",
    "energy_barriers",
)

#: Read-only / structural clauses checked together in one shared scene per workflow.
READ_ONLY_CLAUSES: tuple[str, ...] = (
    "shared_rows_first",
    "every_shared_row_shown",
    "add_parameter_offers_no_shown_row",
    "title_pattern",
    "names_its_rows",
    "ok_default_escape_cancels",
    "read_only_changes_nothing",
)


def _run_clause(subtests, clause: str, workflow: str, check) -> None:
    """Run ``clause`` for ``workflow`` as a subtest, enforcing ``KNOWN_DIVERGENCES``."""

    with subtests.test(clause):
        if (clause, workflow) not in KNOWN_DIVERGENCES:
            check()
            return
        with pytest.raises(AssertionError):
            check()


def _direct_dialog(workflow: str) -> ParameterDialog:
    """Construct ``workflow``'s parameter dialog class directly without a ``MainWindow``."""

    specs, locked = workflow_parameter_specs(workflow)
    intro = included_rows_text("rows", ("Row 1", "Row 2")) + (
        "\nWorkflow note: parameters apply to every selected calculation row."
    )
    cls_name = PARAMETER_DIALOGS[workflow][1]
    if cls_name == "HyperfineCouplingConfigDialog":
        return HyperfineCouplingConfigDialog(specs=specs, intro_text=intro)
    if cls_name == "QuantumCorrectionsConfigDialog":
        return QuantumCorrectionsConfigDialog(specs=specs, num_farms=1, intro_text=intro)
    if cls_name == "NudgedElasticBandConfigDialog":
        return NudgedElasticBandConfigDialog(specs=specs, num_farms=1, intro_text=intro)
    return ParameterDialog(
        specs=specs,
        workflow_stage=workflow,
        locked_values=locked,
        intro_text=intro,
    )


def _assert_scene_unchanged(before, scene: Scene, *, when: str) -> None:
    select_rows(scene, [])
    changed = changes(before, snapshot(scene))
    assert not changed, f"{when}: {changed}"


@pytest.mark.parametrize("workflow", list(PARAMETER_DIALOGS))
def test_read_only_and_structural_parameter_dialog_clauses(
    window, tmp_path, monkeypatch, subtests, workflow
) -> None:
    """All seven read-only/structural clauses share one scene per workflow."""

    scene = _scene(window, tmp_path, monkeypatch, workflow, READY, READY, "running")
    select_rows(scene, [])
    initial = snapshot(scene)
    labels = [scene.table.item(row, 0).text() for row in (0, 1)]

    def check_shared_rows_first() -> None:
        with monkeypatch.context() as patch:
            shown = parameter_rows(_open_dialog(scene, patch, rows=(0,), accept=False))
        shared = [name for name in shown if name in SHARED_ROWS]
        assert shared == [name for name in SHARED_ROWS if name in shared]
        assert shown[: len(shared)] == shared, shown
        _assert_scene_unchanged(initial, scene, when="shared_rows_first")

    def check_every_shared_row_shown() -> None:
        with monkeypatch.context() as patch:
            shown = parameter_rows(_open_dialog(scene, patch, rows=(0,), accept=False))
        excepted = SHARED_ROW_EXCEPTIONS.get(workflow, {})
        # A recorded exception is left out, so a record that no longer holds fails too.
        assert [name for name in SHARED_ROWS if name not in shown] == [
            name for name in SHARED_ROWS if name in excepted
        ]
        _assert_scene_unchanged(initial, scene, when="every_shared_row_shown")

    def check_add_parameter_offers_no_shown_row() -> None:
        checked: dict[str, list[str]] = {}
        with monkeypatch.context() as patch:

            def _inspect(dialog: ParameterDialog) -> None:
                checked["shown"] = parameter_rows(dialog)
                checked["offered"] = add_parameter_offers(dialog, patch)

            _open_dialog(scene, patch, rows=(0,), on_open=_inspect, accept=False)
        require("offered" in checked and bool(checked["offered"]), checked)
        duplicates = sorted(set(checked["offered"]) & set(checked["shown"]))
        assert duplicates == [], duplicates
        _assert_scene_unchanged(initial, scene, when="add_parameter_offers_no_shown_row")

    def check_title_pattern() -> None:
        # Row 2 is running (locked on every table), so its dialog is the Inspect one.
        with monkeypatch.context() as patch:
            configure = _open_dialog(scene, patch, rows=(0,), accept=False).windowTitle()
            inspect = _open_dialog(scene, patch, rows=(2,), accept=False).windowTitle()
        assert configure.startswith("Configure ") and configure.endswith(" parameters"), configure
        assert not title_case_words(configure, pages=False), configure
        assert inspect == "Inspect " + configure.removeprefix("Configure "), (configure, inspect)
        _assert_scene_unchanged(initial, scene, when="title_pattern")

    def check_names_its_rows() -> None:
        with monkeypatch.context() as patch:
            one = dialog_text(_open_dialog(scene, patch, rows=(0,), accept=False))
            both = dialog_text(_open_dialog(scene, patch, rows=(0, 1), accept=False))
        assert labels[0] in one, (labels[0], one)
        assert all(label in both for label in labels), (labels, both)
        _assert_scene_unchanged(initial, scene, when="names_its_rows")

    def check_ok_default_escape_cancels() -> None:
        pressed: dict[str, object] = {}

        def _press_keys(dialog: ParameterDialog) -> None:
            keys = DialogKeys(dialog)
            open_and_take_focus(dialog)
            try:
                pressed["default"] = keys.default_buttons()
                pressed["escape"] = keys.press(Qt.Key.Key_Escape, dialog).closed
            finally:
                dialog.hide()
                QApplication.processEvents()

        select_rows(scene, [0])
        before = snapshot(scene)
        with monkeypatch.context() as patch:
            # Escape rejects, so the dialog answers Cancel even after a value changed in it.
            _open_dialog(scene, patch, rows=(0,), on_open=_press_keys, accept=False)
        assert pressed == {"default": ["QPushButton('OK')"], "escape": "reject"}
        changed = changes(before, snapshot(scene))
        assert not changed, changed
        _assert_scene_unchanged(initial, scene, when="ok_default_escape_cancels")

    def check_read_only_changes_nothing() -> None:
        # Opening a row's dialog makes it the selection, as any click into the row does.
        select_rows(scene, [2])
        before = snapshot(scene)
        with monkeypatch.context() as patch:
            dialog = _open_dialog(scene, patch, rows=(2,), accept=True)
        assert dialog.windowTitle().startswith("Inspect"), dialog.windowTitle()
        changed = changes(before, snapshot(scene))
        assert not changed, changed
        _assert_scene_unchanged(initial, scene, when="read_only_changes_nothing")

    checks = {
        "shared_rows_first": check_shared_rows_first,
        "every_shared_row_shown": check_every_shared_row_shown,
        "add_parameter_offers_no_shown_row": check_add_parameter_offers_no_shown_row,
        "title_pattern": check_title_pattern,
        "names_its_rows": check_names_its_rows,
        "ok_default_escape_cancels": check_ok_default_escape_cancels,
        "read_only_changes_nothing": check_read_only_changes_nothing,
    }
    for clause in READ_ONLY_CLAUSES:
        _run_clause(subtests, clause, workflow, checks[clause])


def test_the_kpoint_dialog_shows_every_shared_row_first_once_the_project_has_a_cutoff(
    window, tmp_path, monkeypatch
) -> None:
    # The recorded k-point exception holds only while the project has no default cutoff.
    scene = _scene(window, tmp_path, monkeypatch, "convergence_kpoint", READY)
    # As when a cutoff is typed into the page's Project Defaults.
    window._kpoint_convergence_view.project_defaults_strip.cutoff_energy_change_requested.emit(
        500.0
    )
    require(scene.document.project.recommended_cutoff_energy == 500.0, "cutoff not set")

    shown = parameter_rows(_open_dialog(scene, monkeypatch))

    assert shown[: len(SHARED_ROWS)] == list(SHARED_ROWS), shown


@pytest.mark.parametrize(
    "workflow",
    [
        pytest.param(
            workflow,
            marks=(
                [
                    pytest.mark.xfail(
                        strict=True,
                        raises=AssertionError,
                        reason=KNOWN_DIVERGENCES["wrapped_lines_in_full", workflow],
                    )
                ]
                if ("wrapped_lines_in_full", workflow) in KNOWN_DIVERGENCES
                else []
            ),
            id=workflow,
        )
        for workflow in DISTINCT_DIALOG_WORKFLOWS
    ],
)
def test_every_wrapped_line_is_shown_in_full_at_the_least_size(qapp, monkeypatch, workflow) -> None:
    # The starter catalog's notice shows whichever catalog this machine has set up.
    monkeypatch.setattr(
        param_dialog_module, "keyword_catalog_status", lambda: SimpleNamespace(is_starter=True)
    )
    dialog = _direct_dialog(workflow)
    try:
        # Every line shows: the catalog notice, the intro with any note, the mixed-values note.
        dialog.set_mixed_names(parameter_rows(dialog)[:1])
        dialog.show()
        QApplication.processEvents()
        lines = [label.objectName() for label in wrapped_lines(dialog)]
        cut = cut_lines_at_the_shortest(dialog)
    finally:
        dialog.hide()
        dialog.deleteLater()
        QApplication.processEvents()

    require(
        {"catalogFallbackNotice", "parameterDialogIntro", "hintText"} <= set(lines),
        lines,
    )
    assert cut == []


@pytest.mark.parametrize(
    "workflow",
    [
        pytest.param(
            workflow,
            marks=(
                [
                    pytest.mark.xfail(
                        strict=True,
                        raises=AssertionError,
                        reason=KNOWN_DIVERGENCES["row_controls_at_least_width", workflow],
                    )
                ]
                if ("row_controls_at_least_width", workflow) in KNOWN_DIVERGENCES
                else []
            ),
            id=workflow,
        )
        for workflow in DISTINCT_DIALOG_WORKFLOWS
    ],
)
def test_every_row_control_stays_on_show_at_the_least_width(qapp, workflow) -> None:
    dialog = _direct_dialog(workflow)
    try:
        # Changed rows show their Reset, which must stay on show too.
        _other_choices(dialog)
        resets = [name for name, button in dialog._reset_buttons.items() if not button.isHidden()]
        hidden = hidden_row_controls_at_least_width(dialog)
    finally:
        dialog.hide()
        dialog.deleteLater()
        QApplication.processEvents()

    require(bool(resets), resets)
    assert hidden == []


# ------------------------------------------------------------------- the registry


def _parameter_dialog_classes() -> set[str]:
    for module in pkgutil.walk_packages(mufinder.app.__path__, "mufinder.app."):
        importlib.import_module(module.name)
    found = {ParameterDialog.__name__}
    pending = list(ParameterDialog.__subclasses__())
    while pending:
        cls = pending.pop()
        pending.extend(cls.__subclasses__())
        if cls.__module__.startswith("mufinder.app."):
            found.add(cls.__name__)
    return found


def test_every_parameter_dialog_class_is_opened() -> None:
    opened = {dialog for _table, dialog in PARAMETER_DIALOGS.values()}
    classes = _parameter_dialog_classes()

    assert classes - opened - set(NOT_FROM_A_TABLE) == set(), (
        "Add the workflow that opens each new parameter dialog to PARAMETER_DIALOGS"
    )
    assert (opened | set(NOT_FROM_A_TABLE)) - classes == set(), "Remove dialogs that are gone"


def test_each_charge_state_tab_opens_the_muon_relaxations_dialog(
    window, tmp_path, monkeypatch
) -> None:
    for name in SHARED_DIALOGS:
        entry = JOB_TABLES[name]
        scene = open_job_table(window, tmp_path, monkeypatch, entry, (READY,))
        # _open_dialog checks the class each table opens.
        assert parameter_rows(_open_dialog(scene, monkeypatch))


def test_every_job_table_with_configure_opens_a_registered_dialog() -> None:
    tables = {table for table, _dialog in PARAMETER_DIALOGS.values()} | set(SHARED_DIALOGS)
    configurable = {
        name
        for name, entry in JOB_TABLES.items()
        if "configure_selected_opens_selection" not in entry.not_applicable
    }

    assert configurable == tables


def test_every_shared_row_exception_names_a_dialog_here_a_shared_row_and_a_reason() -> None:
    # Keyed by workflow stage, as PARAMETER_DIALOGS is, so every record is checked above.
    assert set(PARAMETER_DIALOGS) <= set(KNOWN_WORKFLOWS)
    for stage, rows in SHARED_ROW_EXCEPTIONS.items():
        assert stage in PARAMETER_DIALOGS, stage
        for name, reason in rows.items():
            assert name in SHARED_ROWS and reason.strip(), (stage, name)


def test_every_divergence_names_a_workflow_and_a_clause() -> None:
    for clause, workflow in KNOWN_DIVERGENCES:
        assert workflow in PARAMETER_DIALOGS and clause in CLAUSES, (clause, workflow)


# ------------------------------------------------------------------- the written inputs

#: Each workflow's written inputs, one file per workflow and way of answering its dialog.
WRITTEN_INPUTS = Path(__file__).parents[1] / "data" / "parameter_dialog_inputs"


def _as_opened(dialog: ParameterDialog) -> None:
    del dialog


def _other_choices(dialog: ParameterDialog) -> None:
    # The other keyword of each either-or pair, and a tighter SCF tolerance.
    others = [
        name for name in exclusive_names(dialog) if dialog._in_inactive_exclusive_choice(name)
    ]
    for name in others:
        choose_exclusive(dialog, name)
    tolerance = dialog._rows.get("elec_energy_tol")
    if tolerance is not None and tolerance.editor is not None:
        value = tolerance.editor.value()
        tolerance.editor.set_value(ValueWithUnit(value.value / 10, value.unit))


def _reset_every_changed_row(dialog: ParameterDialog) -> None:
    # Reset shows on each row that differs from its default; take it on every one.
    for button in list(dialog._reset_buttons.values()):
        if not button.isHidden():
            button.click()
    require(all(button.isHidden() for button in dialog._reset_buttons.values()), "Reset left")


ANSWERS = {"as_opened": _as_opened, "other_choices": _other_choices}


def _written_inputs(scene: Scene, monkeypatch) -> str:
    shown = block_modal_dialogs(monkeypatch)
    select_rows(scene, [0])
    (run,) = [
        button
        for button in scene.view.findChildren(QPushButton)
        if button.text() == workflow_table_utils.RUN_SELECTED_LOCAL_TEXT and button.isVisible()
    ]
    before_submitted = len(scene.submitted)
    run.click()
    QApplication.processEvents()
    if len(scene.submitted) == before_submitted:
        # The page refused to run the row; what it said is the outcome to keep.
        return "".join(f"=== {title}\n{text}\n" for title, text in shown)
    parts = []
    for job in scene.submitted[-1]:
        folder = scene.folder(job)
        require(folder is not None, job.label)
        for path in sorted(folder.glob("*.cell")) + sorted(folder.glob("*.param")):
            parts.append(f"=== {path.name}\n{path.read_text(encoding='utf-8')}")
    return "".join(parts)


@pytest.mark.parametrize("project_defaults", [False, True], ids=["no_defaults", "defaults"])
@pytest.mark.parametrize("workflow", cases("written_inputs_unchanged"))
def test_the_written_inputs_follow_the_settings_not_the_dialog(
    window, tmp_path, monkeypatch, subtests, workflow, project_defaults
) -> None:
    # The same settings write the same .cell and .param, however the dialog shows them.
    # One scene per (workflow, project_defaults) runs as_opened -> other_choices -> reset
    # sequentially on row 0 (each subtest re-runs row 0's defined job in place).
    scene = _scene(window, tmp_path, monkeypatch, workflow, READY)
    if project_defaults:
        # As when a cutoff and a grid are typed into the page's Project Defaults.
        strip = window._kpoint_convergence_view.project_defaults_strip
        strip.cutoff_energy_change_requested.emit(500.0)
        strip.kpoint_grid_change_requested.emit((4, 4, 4))
        require(scene.document.project.recommended_kpoint_grid == (4, 4, 4), "no grid")
    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_k: True)
    defaults = "defaults" if project_defaults else "no_defaults"

    steps = (
        ("as_opened", _as_opened, WRITTEN_INPUTS / f"{workflow}-{defaults}-as_opened.txt"),
        (
            "other_choices",
            _other_choices,
            WRITTEN_INPUTS / f"{workflow}-{defaults}-other_choices.txt",
        ),
        # Reset after other_choices writes what the unchanged row writes.
        (
            "reset",
            _reset_every_changed_row,
            WRITTEN_INPUTS / f"{workflow}-{defaults}-as_opened.txt",
        ),
    )
    for answer, handler, expected in steps:
        with subtests.test(answer):
            opened: list[ParameterDialog] = []

            def _exec(dialog: ParameterDialog, _handler=handler) -> int:
                _handler(dialog)
                opened.append(dialog)
                return QDialog.DialogCode.Accepted

            with monkeypatch.context() as patch:
                patch.setattr(ParameterDialog, "exec", _exec)
                configure_rows(scene, [0])
                require(len(opened) == 1, f"{len(opened)} dialogs opened")
                written = _written_inputs(scene, patch)
            if not expected.exists() and answer != "reset":
                expected.parent.mkdir(parents=True, exist_ok=True)
                expected.write_text(written, encoding="utf-8")
                pytest.fail(f"wrote {expected.name}; check it and run again")
            assert written == expected.read_text(encoding="utf-8")
