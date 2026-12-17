"""A row table's labels and the jobs bound to them.

Pristine Relaxation, a Muon Relaxations tab and UEP share the row table
(``RowTableWidget``) and the row controller (``LabelledRowController``). A
row's jobs are bound to its key (its label, charge-qualified on Muon) in the
definitions it ran from:

- renaming a row moves its jobs to the new label, in every definition that
  binds the old one, so the old label is free and the row's removal takes them;
- a label a definition still binds with no row showing it (left by an older
  build's rename) is refused to a new or renamed row;
- of two rows a saved form gives one label, a locked one may be renamed when
  the other has the settings their job ran with; the job stays with that row.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox, QPushButton
import pytest

from mufinder.app import workflow_table_utils
from mufinder.domain.charge_states import POSITIVE_MUON_CHARGE_STATE
from mufinder.domain.models import Structure
from mufinder.app.uep_types import UepConfig, UepSourceRow
from mufinder.app.workflow_config_codecs import serialize_uep_config, stored_row_keys

from tests.support.job_tables import (
    JOB_TABLES,
    Scene,
    answer_questions,
    open_job_table,
    put_table_on_show,
    remove,
)
from tests.support.jobs import set_job_state
from tests.support.submission_snapshot import reopen_saved
from tests.support.qt import (
    answer_next_message_box,
    open_and_take_focus,
    pump_until,
    record_warnings,
    select_table_rows,
    type_into_cell,
)

#: The row tables, by their ``JOB_TABLES`` name, with each one's controller.
ROW_TABLES = {
    "pristine_relaxation": "_pristine_relaxation_controller",
    "muon_relaxations:positive_muon": "_muon_relaxation_controller",
    "uep": "_uep_controller",
}


def _controller(scene: Scene):
    return getattr(scene.window, ROW_TABLES[scene.entry.name])


def _labels(scene: Scene) -> list[str]:
    column = scene.view._LABEL_COLUMN
    return [scene.table.item(row, column).text() for row in range(scene.table.rowCount())]


def _statuses(scene: Scene) -> list[str]:
    column = scene.view._STATUS_COLUMN
    return [
        scene.table.item(row, column).text().strip().lower()
        for row in range(scene.table.rowCount())
    ]


def _bindings(scene: Scene, job_id) -> list[str]:
    """The mapping keys by which the page's definitions bind ``job_id``."""

    return [
        key
        for definition in _controller(scene).definitions()
        for key, bound in definition.parameters.get("job_ids_by_label", {}).items()
        if bound == str(job_id)
    ]


def _definition_keys(scene: Scene) -> set[str]:
    """Every row key the page's definitions list a row under (charge-qualified on Muon)."""

    return {
        key
        for definition in _controller(scene).definitions()
        for row in definition.parameters.get("configuration", {}).get("rows", [])
        for key in stored_row_keys(row)
    }


def _reopen(scene: Scene, monkeypatch: pytest.MonkeyPatch) -> None:
    window = scene.window
    # Opening records the project in Open Recent and the remembered folder.
    monkeypatch.setattr(window._recent_projects, "record", lambda _path: None)
    monkeypatch.setattr(window._file_dialogs, "remember", lambda *_args: None)
    reopen_saved(window, window._document)
    # A slow reopen shows a progress dialog. Offscreen Qt can leave no window
    # active when it closes, so restore the same precondition as open_job_table.
    open_and_take_focus(window)
    put_table_on_show(window, scene.entry)


def _rename(scene: Scene, row: int, label: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Type ``label`` into ``row``'s label cell; no box may open."""

    with monkeypatch.context() as patch:
        warnings = record_warnings(patch)
        type_into_cell(scene.table, row, scene.view._LABEL_COLUMN, label)
    assert warnings == []


@pytest.mark.parametrize("reopened", [False, True], ids=["open", "reopened"])
@pytest.mark.parametrize("name", list(ROW_TABLES))
def test_renaming_a_row_moves_its_job_to_the_new_label(
    shown_main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, reopened: bool
) -> None:
    scene = open_job_table(
        shown_main_window, tmp_path, monkeypatch, JOB_TABLES[name], ("ready", "failed")
    )
    job = scene.jobs[1]
    assert job is not None
    folder = scene.folder(job)
    assert folder is not None and folder.exists()
    old = _labels(scene)[1]
    (old_key,) = _bindings(scene, job.id)
    new_key = old_key.replace(old, "renamed")

    _rename(scene, 1, "renamed", monkeypatch)

    # The row shows its job, which every definition now binds under the new label.
    assert _labels(scene)[1] == "renamed"
    assert _statuses(scene)[1] == "failed"
    assert set(_bindings(scene, job.id)) == {new_key}
    assert new_key in _definition_keys(scene) and old_key not in _definition_keys(scene)
    if reopened:
        _reopen(scene, monkeypatch)
        assert _labels(scene) == [_labels(scene)[0], "renamed"]
        assert _statuses(scene)[1] == "failed"
        assert set(_bindings(scene, job.id)) == {new_key}

    # The old label is free: another row takes it and shows no job.
    _rename(scene, 0, old, monkeypatch)
    assert _labels(scene) == [old, "renamed"]
    assert _statuses(scene)[0] != "failed"

    # Removing the renamed row takes its job and folder; the other row stays.
    answer_questions(scene, monkeypatch)
    remove(scene, [1], "Remove selected", monkeypatch)
    assert _labels(scene) == [old]
    assert job.id not in scene.window._document.jobs
    assert not folder.exists()


def test_renaming_a_positive_muon_row_leaves_the_muonium_row_its_job(
    shown_main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scene = open_job_table(
        shown_main_window,
        tmp_path,
        monkeypatch,
        JOB_TABLES["muon_relaxations:positive_muon"],
        ("ready", "failed"),
    )
    window = scene.window
    # The same site, relaxed as muonium too, on the Muonium tab.
    muonium = JOB_TABLES["muon_relaxations:muonium"]
    put_table_on_show(window, muonium)
    muonium_table = muonium.table(window)
    select_table_rows(muonium_table, [1])
    (run,) = [
        button
        for button in window._main_stack.currentWidget().findChildren(QPushButton)
        if button.text() == workflow_table_utils.RUN_SELECTED_LOCAL_TEXT and button.isVisible()
    ]
    run.click()
    QApplication.processEvents()
    (muonium_job,) = scene.submitted[-1]
    set_job_state(muonium_job, "failed")
    put_table_on_show(window, scene.entry)
    old = _labels(scene)[1]
    assert _bindings(scene, muonium_job.id) == [f"muonium:{old}"]

    _rename(scene, 1, "renamed", monkeypatch)

    assert set(_bindings(scene, scene.jobs[1].id)) == {"positivemuon:renamed"}
    assert _bindings(scene, muonium_job.id) == [f"muonium:{old}"]
    window._muon_relaxation_controller.refresh_view()
    column = window._muon_relaxation_view._LABEL_COLUMN
    assert muonium_table.item(1, column).text() == old
    assert (
        muonium_table.item(1, window._muon_relaxation_view._STATUS_COLUMN).text().strip().lower()
        == "failed"
    )
    # The positive-muon label is free in its own tab.
    _rename(scene, 0, old, monkeypatch)
    assert _labels(scene) == [old, "renamed"]


def test_renaming_a_uep_row_moves_its_jobs_on_every_source_structure(
    shown_main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scene = open_job_table(
        shown_main_window, tmp_path, monkeypatch, JOB_TABLES["uep"], ("ready", "failed")
    )
    window, document, service = scene.window, scene.document, scene.window._project_service
    old = _labels(scene)[1]
    host_definition = window._uep_controller.active_definition()
    assert host_definition is not None
    # The same row, run on a relaxed structure as well.
    relaxed = Structure(
        label="Relaxed host",
        lattice_vectors=[[4.1, 0.0, 0.0], [0.0, 4.1, 0.0], [0.0, 0.0, 4.1]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(document, relaxed)
    other_job = service.add_job(
        document,
        label="uep_other",
        workflow_stage=host_definition.workflow_stage,
        calc_type="castep_uep_source",
    )
    set_job_state(other_job, "failed")
    service.register_uep_definition(
        document,
        input_structure_id=relaxed.id,
        parameters=serialize_uep_config(UepConfig(rows=(UepSourceRow(label=old),))),
        output_directory=tmp_path / "uep_relaxed",
        job_ids_by_label={old: str(other_job.id)},
    )
    document.ui_state[window._uep_controller.active_key] = str(host_definition.id)

    _rename(scene, 1, "renamed", monkeypatch)

    assert _bindings(scene, scene.jobs[1].id) == ["renamed"]
    assert _bindings(scene, other_job.id) == ["renamed"]
    assert old not in _definition_keys(scene)
    answer_questions(scene, monkeypatch)
    remove(scene, [1], "Remove selected", monkeypatch)
    assert scene.jobs[1].id not in document.jobs and other_job.id not in document.jobs


@pytest.mark.parametrize("name", list(ROW_TABLES))
def test_a_label_an_older_build_left_bound_cannot_be_taken(
    shown_main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    scene = open_job_table(
        shown_main_window, tmp_path, monkeypatch, JOB_TABLES[name], ("ready", "failed")
    )
    window, table, column = scene.window, scene.table, scene.view._LABEL_COLUMN
    job = scene.jobs[1]
    assert job is not None
    first, held = _labels(scene)
    held_keys = _bindings(scene, job.id)
    assert len(held_keys) == 1

    # An older build renamed the ended row in the saved form only: its definition
    # still binds the old label to the job, and no row shows that label.
    form = window._document.ui_state[_controller(scene).form_state_key]
    (saved_row,) = [
        row
        for row in form["rows"]
        if row.get("label") == held
        and row.get("charge_state", POSITIVE_MUON_CHARGE_STATE) == POSITIVE_MUON_CHARGE_STATE
    ]
    saved_row["label"] = "renamed"
    _reopen(scene, monkeypatch)
    assert _labels(scene) == [first, "renamed"]
    assert _bindings(scene, job.id) == held_keys
    answer_questions(scene, monkeypatch)
    remove(scene, [0], "Remove selected", monkeypatch)
    assert _labels(scene) == ["renamed"]

    scene.entry.add_rows(window, 1)

    new_label = _labels(scene)[1]
    assert new_label != held
    assert _statuses(scene)[1] != "failed"

    seen = answer_next_message_box(key=Qt.Key.Key_Return)
    type_into_cell(table, 1, column, held)
    assert pump_until(lambda: "text" in seen and QApplication.activeModalWidget() is None)
    pump_until(lambda: QApplication.focusWidget() is table, timeout=0.5)

    assert seen["text"] == (
        f"An existing job already has the job label '{held}'. "
        f"The row keeps its label '{new_label}'."
    )
    assert _labels(scene) == ["renamed", new_label]
    assert QApplication.focusWidget() is table
    assert (table.currentRow(), table.currentColumn()) == (1, column)
    assert job.id in window._document.jobs
    assert _bindings(scene, job.id) == held_keys


@pytest.mark.parametrize("name", list(ROW_TABLES))
def test_a_saved_repeat_whose_job_ended_can_rename_the_row_its_job_did_not_run(
    shown_main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    scene = open_job_table(
        shown_main_window, tmp_path, monkeypatch, JOB_TABLES[name], ("completed",)
    )
    window, table, column = scene.window, scene.table, scene.view._LABEL_COLUMN
    job = scene.jobs[0]
    assert job is not None
    folder = scene.folder(job)
    label = _labels(scene)[0]
    keys = _bindings(scene, job.id)

    # A form saved before repeats were refused: a second row with the label and
    # other settings, right after the first in its table.
    form = window._document.ui_state[_controller(scene).form_state_key]
    index = next(index for index, row in enumerate(form["rows"]) if row.get("label") == label)
    repeat = dict(form["rows"][index])
    repeat["supercell_matrix"] = [[2, 0, 0], [0, 1, 0], [0, 0, 1]]
    form["rows"].insert(index + 1, repeat)
    _reopen(scene, monkeypatch)
    assert _labels(scene) == [label, label]
    assert _statuses(scene) == ["completed", "completed"]
    # The row the job ran stays locked; its repeat can be renamed.
    assert not table.item(0, column).flags() & Qt.ItemFlag.ItemIsEditable
    assert table.item(1, column).flags() & Qt.ItemFlag.ItemIsEditable

    _rename(scene, 1, "renamed", monkeypatch)

    assert _labels(scene) == [label, "renamed"]
    assert _statuses(scene) == ["completed", "ready"]
    assert _bindings(scene, job.id) == keys
    _reopen(scene, monkeypatch)
    assert _labels(scene) == [label, "renamed"]
    assert _statuses(scene) == ["completed", "ready"]

    # The renamed row goes alone and the job stays with the other row.
    asked = answer_questions(scene, monkeypatch)
    remove(scene, [1], "Remove selected", monkeypatch)
    assert asked.questions == []
    assert _labels(scene) == [label]
    assert job.id in window._document.jobs
    assert folder is not None and folder.exists()
    assert _bindings(scene, job.id) == keys


@pytest.mark.parametrize("name", list(ROW_TABLES))
def test_a_punctuation_variant_of_a_bound_label_is_refused_and_own_variant_moves_job(
    shown_main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    scene = open_job_table(
        shown_main_window, tmp_path, monkeypatch, JOB_TABLES[name], ("ready", "failed")
    )
    window, table, column = scene.window, scene.table, scene.view._LABEL_COLUMN
    job = scene.jobs[1]
    assert job is not None
    first, held = _labels(scene)
    # Build a punctuation/whitespace variant guaranteed to differ from ``held``
    # while normalising to the same CASTEP seed name.
    variant = held.replace("_", " ") if "_" in held else held.replace(" ", "_")
    assert variant != held
    held_keys = _bindings(scene, job.id)
    assert len(held_keys) == 1

    # Renaming the row with its own job to a punctuation variant moves its binding.
    _rename(scene, 1, variant, monkeypatch)
    assert _labels(scene)[1] == variant
    assert _statuses(scene)[1] == "failed"
    variant_key = held_keys[0].replace(held, variant)
    assert set(_bindings(scene, job.id)) == {variant_key}

    # Now leave ``variant`` bound in the definition with no row showing it (as an older build could).
    form = window._document.ui_state[_controller(scene).form_state_key]
    (saved_row,) = [
        row
        for row in form["rows"]
        if row.get("label") == variant
        and row.get("charge_state", POSITIVE_MUON_CHARGE_STATE) == POSITIVE_MUON_CHARGE_STATE
    ]
    saved_row["label"] = "renamed"
    _reopen(scene, monkeypatch)
    assert _labels(scene) == [first, "renamed"]
    assert set(_bindings(scene, job.id)) == {variant_key}

    # Typing ``held`` (which normalises to the same seed name as bound ``variant``) is refused.
    seen = answer_next_message_box(key=Qt.Key.Key_Return)
    type_into_cell(table, 0, column, held)
    assert pump_until(lambda: "text" in seen and QApplication.activeModalWidget() is None)
    pump_until(lambda: QApplication.focusWidget() is table, timeout=0.5)

    assert seen["text"] == (
        f"The label '{held}' uses the same CASTEP seed name as an existing job ('{variant}'). "
        f"The row keeps its label '{first}'."
    )
    assert _labels(scene) == [first, "renamed"]
    assert set(_bindings(scene, job.id)) == {variant_key}


def test_muon_relaxation_seed_collision_is_scoped_to_each_charge_state_tab(
    shown_main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scene = open_job_table(
        shown_main_window,
        tmp_path,
        monkeypatch,
        JOB_TABLES["muon_relaxations:positive_muon"],
        ("ready", "ready"),
    )
    window = scene.window
    positive_table = scene.table
    column = scene.view._LABEL_COLUMN
    assert _labels(scene) == ["Site 1", "Site 2"]

    # Row 0 cannot take 'Site_2', which normalises to the same seed name as row 1 ('Site 2').
    seen = answer_next_message_box(key=Qt.Key.Key_Return)
    type_into_cell(positive_table, 0, column, "Site_2")
    assert pump_until(lambda: "text" in seen and QApplication.activeModalWidget() is None)
    assert pump_until(lambda: QApplication.focusWidget() is positive_table, timeout=0.5)
    assert seen["text"] == (
        "The label 'Site_2' uses the same CASTEP seed name as another row ('Site 2'). "
        "The row keeps its label 'Site 1'."
    )
    assert _labels(scene) == ["Site 1", "Site 2"]

    # Give Positive muon row 0 a new label and verify its variant is allowed on the Muonium tab.
    _rename(scene, 0, "Alpha_1", monkeypatch)
    muonium = JOB_TABLES["muon_relaxations:muonium"]
    put_table_on_show(window, muonium)
    muonium_table = muonium.table(window)
    with monkeypatch.context() as patch:
        warnings = record_warnings(patch)
        type_into_cell(muonium_table, 0, column, "Alpha 1")
    assert warnings == []
    assert muonium_table.item(0, column).text() == "Alpha 1"


@pytest.mark.parametrize("name", ["pristine_relaxation", "muon_relaxations:positive_muon", "uep"])
def test_legacy_completed_colliding_rows_do_not_block_running_an_unrelated_row(
    shown_main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    scene = open_job_table(
        shown_main_window,
        tmp_path,
        monkeypatch,
        JOB_TABLES[name],
        ("completed", "completed", "ready"),
    )
    window, table = scene.window, scene.table
    first, second, third = _labels(scene)
    variant = first.replace("_", " ") if "_" in first else first.replace(" ", "_")
    assert variant != first

    # Re-key the second completed row to a punctuation variant of the first,
    # mirroring a project saved before seed-name collisions were refused.
    controller = _controller(scene)
    is_muon = name == "muon_relaxations:positive_muon"
    prefix = "positivemuon:" if is_muon else ""

    def matches_second(row: dict) -> bool:
        return row.get("label") == second and (
            not is_muon or row.get("charge_state") == "positive_muon"
        )

    form = window._document.ui_state[controller.form_state_key]
    for row in form["rows"]:
        if matches_second(row):
            row["label"] = variant
    for definition in controller.definitions():
        config = definition.parameters.get("configuration", {})
        for row in config.get("rows", []):
            if matches_second(row):
                row["label"] = variant
        mapping = definition.parameters.get("job_ids_by_label", {})
        old_key = f"{prefix}{second}"
        new_key = f"{prefix}{variant}"
        if old_key in mapping:
            mapping[new_key] = mapping.pop(old_key)
    _reopen(scene, monkeypatch)
    assert _labels(scene) == [first, variant, third]
    assert _statuses(scene)[:2] == ["completed", "completed"]

    select_table_rows(table, [2])
    (run,) = [
        button
        for button in window._main_stack.currentWidget().findChildren(QPushButton)
        if button.text() == workflow_table_utils.RUN_SELECTED_LOCAL_TEXT and button.isVisible()
    ]
    before_count = len(scene.submitted)
    with monkeypatch.context() as patch:
        warnings = record_warnings(patch)
        run.click()
        QApplication.processEvents()
    assert warnings == []
    assert len(scene.submitted) == before_count + 1


def test_restored_row_colliding_with_hidden_bound_job_is_refused_before_submission(
    shown_main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scene = open_job_table(
        shown_main_window,
        tmp_path,
        monkeypatch,
        JOB_TABLES["pristine_relaxation"],
        ("ready", "failed"),
    )
    window, table = scene.window, scene.table
    _first, held = _labels(scene)
    variant = held.replace("_", " ")
    assert variant != held

    # Older project: the definition binds ``held`` to a job while the saved
    # form shows an unlocked row with its punctuation variant ``variant``.
    form = window._document.ui_state[_controller(scene).form_state_key]
    form["rows"] = [
        {**row, "label": variant} if row.get("label") == held else row for row in form["rows"]
    ]
    _reopen(scene, monkeypatch)

    select_table_rows(table, [1])
    (run,) = [
        button
        for button in window._main_stack.currentWidget().findChildren(QPushButton)
        if button.text() == workflow_table_utils.RUN_SELECTED_LOCAL_TEXT and button.isVisible()
    ]
    before_count = len(scene.submitted)
    with monkeypatch.context() as patch:
        warnings = record_warnings(patch)
        run.click()
        QApplication.processEvents()
    assert len(scene.submitted) == before_count
    assert warnings == [
        (
            "Duplicate label",
            f"The job label '{variant}' uses the same CASTEP seed name as an existing job ('{held}').",
        )
    ]


@pytest.mark.parametrize("name", list(ROW_TABLES))
def test_overlong_row_label_is_refused_when_typed(
    shown_main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    scene = open_job_table(shown_main_window, tmp_path, monkeypatch, JOB_TABLES[name], ("ready",))
    table, column = scene.table, scene.view._LABEL_COLUMN
    original = _labels(scene)[0]
    too_long = "x" * 140

    seen = answer_next_message_box(key=Qt.Key.Key_Return)
    # The static warning helper discards the window title on macOS.
    with patch.object(QMessageBox, "warning", wraps=QMessageBox.warning) as warning:
        type_into_cell(table, 0, column, too_long)
        assert pump_until(lambda: "text" in seen and QApplication.activeModalWidget() is None)
    assert pump_until(lambda: QApplication.focusWidget() is table, timeout=0.5)

    assert warning.call_args.args[1] == "Label too long"
    assert "128-character limit" in str(seen["text"])
    assert f"The row keeps its label '{original}'." in str(seen["text"])
    assert _labels(scene) == [original]


@pytest.mark.parametrize("name", ["pristine_relaxation", "uep"])
def test_overlong_job_name_prefix_warns_inline_and_blocks_submission(
    shown_main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    scene = open_job_table(shown_main_window, tmp_path, monkeypatch, JOB_TABLES[name], ("ready",))
    window, view, table = scene.window, scene.view, scene.table
    assert view._name_prefix is not None
    assert view._name_prefix_warning is not None
    assert view._name_prefix_warning.isHidden()

    # Setting a prefix that makes the combined seed exceed 128 chars shows an inline warning.
    view._name_prefix.setText("p" * 130)
    QApplication.processEvents()
    assert not view._name_prefix_warning.isHidden()
    assert "128-character limit" in view._name_prefix_warning.text()

    # Clicking Run refuses submission with a clear warning box instead of failing silently.
    select_table_rows(table, [0])
    (run_button,) = [
        button
        for button in window._main_stack.currentWidget().findChildren(QPushButton)
        if button.text() == workflow_table_utils.RUN_SELECTED_LOCAL_TEXT and button.isVisible()
    ]
    before_count = len(scene.submitted)
    with monkeypatch.context() as patch:
        warnings = record_warnings(patch)
        run_button.click()
        QApplication.processEvents()
    assert len(scene.submitted) == before_count
    assert len(warnings) == 1
    assert warnings[0][0] == "Job name too long"
    assert "128-character limit" in warnings[0][1]

    # Shortening the prefix clears the warning and allows submission to succeed.
    view._name_prefix.setText("short_prefix")
    QApplication.processEvents()
    assert view._name_prefix_warning.isHidden()
    run_button.click()
    QApplication.processEvents()
    assert len(scene.submitted) == before_count + 1


def test_run_selected_ignores_overlong_unselected_row_while_inline_warning_stays_visible(
    shown_main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scene = open_job_table(
        shown_main_window,
        tmp_path,
        monkeypatch,
        JOB_TABLES["pristine_relaxation"],
        ("ready", "ready"),
    )
    window, view, table = scene.window, scene.view, scene.table

    # Simulate an older project with one valid row and one overlong legacy row label.
    form = window._document.ui_state[_controller(scene).form_state_key]
    form["rows"][1]["label"] = "x" * 140
    _reopen(scene, monkeypatch)

    assert view._name_prefix_warning is not None
    assert not view._name_prefix_warning.isHidden()

    # Selecting only the valid row runs cleanly without being blocked by the unselected row.
    select_table_rows(table, [0])
    (run_button,) = [
        button
        for button in window._main_stack.currentWidget().findChildren(QPushButton)
        if button.text() == workflow_table_utils.RUN_SELECTED_LOCAL_TEXT and button.isVisible()
    ]
    before_count = len(scene.submitted)
    with monkeypatch.context() as patch:
        warnings = record_warnings(patch)
        run_button.click()
        QApplication.processEvents()
    assert warnings == []
    assert len(scene.submitted) == before_count + 1

    # Selecting the overlong row itself still blocks submission with a clear warning.
    select_table_rows(table, [1])
    with monkeypatch.context() as patch:
        warnings = record_warnings(patch)
        run_button.click()
        QApplication.processEvents()
    assert len(scene.submitted) == before_count + 1
    assert len(warnings) == 1
    assert warnings[0][0] == "Job name too long"


def test_muon_run_ignores_overlong_row_on_other_charge_tab(
    shown_main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scene = open_job_table(
        shown_main_window,
        tmp_path,
        monkeypatch,
        JOB_TABLES["muon_relaxations:positive_muon"],
        ("ready",),
    )
    window, table = scene.window, scene.table

    # Add an overlong legacy row on the muonium tab while staying on the positive muon tab.
    form = window._document.ui_state[_controller(scene).form_state_key]
    muonium_row = dict(form["rows"][0])
    muonium_row["label"] = "m" * 140
    muonium_row["charge_state"] = "muonium"
    form["rows"].append(muonium_row)
    _reopen(scene, monkeypatch)

    select_table_rows(table, [0])
    (run_button,) = [
        button
        for button in window._main_stack.currentWidget().findChildren(QPushButton)
        if button.text() == workflow_table_utils.RUN_SELECTED_LOCAL_TEXT and button.isVisible()
    ]
    before_count = len(scene.submitted)
    with monkeypatch.context() as patch:
        warnings = record_warnings(patch)
        run_button.click()
        QApplication.processEvents()
    assert warnings == []
    assert len(scene.submitted) == before_count + 1
