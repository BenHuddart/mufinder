"""Sweep rows keep their results while the sweep list changes, on both sweep pages.

Each test runs a sweep through :func:`tests.support.convergence_sweeps.finish_sweep`
in a ``MainWindow``, then changes the page's list as the user would: Add,
the generator, an in-place edit, a removal, a prefix edit. A row whose value
is in the active definition shows its job, whatever the job name prefix says;
any other row reads ``ready``. The generator only adds values not listed yet,
and Add and the generator put the rows in order of sweep value.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QMessageBox

import mufinder.app.main_window as main_window_module
from mufinder.app.convergence_widget import CutoffRangeDialog
from mufinder.app.kpoint_convergence_widget import KPointSpacingDialog
from mufinder.app.main_window import MainWindow
from mufinder.domain.enums import JobStatus
from mufinder.domain.models import Job
from mufinder.persistence.codec import to_jsonable

from mufinder.app.convergence_types import sweep_point_params
from mufinder.app.workflow_config_codecs import deserialize_convergence_config
from mufinder.services.convergence_sweeps import convergence_sweep_ids

from tests.support.controllers import accept_submission, start_again_by_reset
from tests.support.jobs import set_job_state
from tests.support.convergence_sweeps import SweepPage, click_remove, finish_sweep, sweep_page
from tests.support.main_window import open_project_with_host

SWEEPS = ("cutoff", "kpoint")


def _finished_page(window: MainWindow, tmp_path, kind: str) -> tuple[SweepPage, dict[Any, Job]]:
    open_project_with_host(window, tmp_path)
    page = sweep_page(window, kind)
    return page, finish_sweep(window, page)


def _row_texts(page: SweepPage) -> dict[Any, tuple[str, str, str]]:
    """Each row's status, total energy and max force as the table shows them."""

    view = page.view
    table = view._table
    rows: dict[Any, tuple[str, str, str]] = {}
    for row in range(table.rowCount()):
        key = view._key_at_row(row, strict=False)
        rows[key] = tuple(
            table.item(row, column).text()
            for column in (
                view._STATUS_COLUMN,
                view._TOTAL_ENERGY_COLUMN,
                view._MAX_FORCE_COLUMN,
            )
        )
    return rows


def _assert_finished_rows_kept(page: SweepPage, jobs: dict[Any, Job], *, keys=None) -> None:
    states = page.controller.build_states()
    texts = _row_texts(page)
    for key in page.finished if keys is None else keys:
        assert states[key].status == "completed"
        assert states[key].job_id == jobs[key].id
        assert states[key].total_energy is not None
        assert states[key].max_force is not None
        assert states[key].max_stress is not None
        status, energy, force = texts[key]
        assert status == "completed"
        assert energy and force


def _assert_ready(page: SweepPage, key: Any) -> None:
    state = page.controller.build_states()[key]
    assert state.status == "ready"
    assert state.job_id is None
    assert state.total_energy is None
    assert _row_texts(page)[key] == ("ready", "", "")


def _add(page: SweepPage, monkeypatch: pytest.MonkeyPatch, key: Any) -> None:
    monkeypatch.setattr(page.view, "prompt_new_key", lambda: key)
    page.view._add_button.click()


def _generate(page: SweepPage, monkeypatch: pytest.MonkeyPatch, keys: tuple[Any, ...]) -> None:
    monkeypatch.setattr(page.view, "generate_keys", lambda: keys)
    page.view._generate_button.click()


@pytest.mark.parametrize("kind", SWEEPS)
def test_adding_a_value_keeps_the_finished_rows_and_examine(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    page, jobs = _finished_page(main_window, tmp_path, kind)
    assert page.view._examine_button.isEnabled()

    _add(page, monkeypatch, page.extra)

    assert list(_row_texts(page)) == [*page.finished, page.extra]
    _assert_finished_rows_kept(page, jobs)
    _assert_ready(page, page.extra)
    assert page.view._examine_button.isEnabled()


@pytest.mark.parametrize("kind", SWEEPS)
def test_generating_values_keeps_the_finished_rows(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    page, jobs = _finished_page(main_window, tmp_path, kind)
    _generate(page, monkeypatch, (page.finished[0], page.extra, page.another))

    assert list(_row_texts(page)) == [*page.finished, page.extra, page.another]
    _assert_finished_rows_kept(page, jobs)
    _assert_ready(page, page.extra)
    _assert_ready(page, page.another)
    assert page.view._examine_button.isEnabled()


@pytest.mark.parametrize("kind", SWEEPS)
def test_generating_below_inside_and_above_the_list_adds_only_new_values_in_order(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    page, jobs = _finished_page(main_window, tmp_path, kind)
    view = page.view
    _add(page, monkeypatch, page.extra)
    configured = {**view._effective_params_for_key(page.extra), "max_scf_cycles": 77}
    view._set_parameter_values(page.extra, configured, {"max_scf_cycles"})

    _generate(
        page,
        monkeypatch,
        (page.another, page.finished[1], page.between, page.extra, page.below),
    )

    first, *rest = page.finished
    assert list(_row_texts(page)) == [
        page.below,
        first,
        page.between,
        *rest,
        page.extra,
        page.another,
    ]
    _assert_finished_rows_kept(page, jobs)
    for key in (page.below, page.between, page.extra, page.another):
        _assert_ready(page, key)
    assert view._parameter_values[page.extra]["max_scf_cycles"] == 77
    assert view._added_advanced[page.extra] == {"max_scf_cycles"}
    assert view.collect_state()[page.controller.keys_state_field] == [
        view._CODEC.to_state(key) for key in _row_texts(page)
    ]


@pytest.mark.parametrize("kind", SWEEPS)
def test_add_puts_a_value_below_the_list_first(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    page, jobs = _finished_page(main_window, tmp_path, kind)

    _add(page, monkeypatch, page.below)
    _add(page, monkeypatch, page.between)

    first, *rest = page.finished
    assert list(_row_texts(page)) == [page.below, first, page.between, *rest]
    _assert_finished_rows_kept(page, jobs)
    _assert_ready(page, page.below)


@pytest.mark.parametrize("kind", SWEEPS)
def test_an_edited_row_sorted_by_an_add_is_removed_by_its_own_x(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    page, jobs = _finished_page(main_window, tmp_path, kind)
    view = page.view
    _add(page, monkeypatch, page.extra)
    (row,) = view._rows_for_keys((page.extra,))
    view._table.item(row, view._KEY_COLUMN).setText(view._CODEC.format(page.below))
    # Add proposes the same value again; the edited row sorts to the top.
    _add(page, monkeypatch, page.extra)
    assert list(_row_texts(page)) == [page.below, *page.finished, page.extra]

    click_remove(page, page.below)

    assert list(_row_texts(page)) == [*page.finished, page.extra]
    _assert_finished_rows_kept(page, jobs)
    _assert_ready(page, page.extra)


@pytest.mark.parametrize("kind", SWEEPS)
def test_an_edited_row_stays_put_until_the_next_add(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    page, jobs = _finished_page(main_window, tmp_path, kind)
    view = page.view
    _add(page, monkeypatch, page.extra)
    (row,) = view._rows_for_keys((page.extra,))

    view._table.item(row, view._KEY_COLUMN).setText(view._CODEC.format(page.below))

    assert list(_row_texts(page)) == [*page.finished, page.below]

    _add(page, monkeypatch, page.another)

    assert list(_row_texts(page)) == [page.below, *page.finished, page.another]
    _assert_finished_rows_kept(page, jobs)


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_repeated_value_keeps_its_job_on_the_finished_row_through_a_sort(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    page, jobs = _finished_page(main_window, tmp_path, kind)
    view = page.view
    first = page.finished[0]
    _add(page, monkeypatch, page.extra)
    (added_row,) = view._rows_for_keys((page.extra,))
    view._table.item(added_row, view._KEY_COLUMN).setText(view._CODEC.format(first))

    _add(page, monkeypatch, page.another)

    finished_row, repeat_row = view._rows_for_keys((first,))
    assert (finished_row, repeat_row) == (0, 1)
    editable = Qt.ItemFlag.ItemIsEditable
    assert not view._table.item(finished_row, view._KEY_COLUMN).flags() & editable
    assert view._table.item(finished_row, view._STATUS_COLUMN).text() == "completed"
    assert view._table.item(repeat_row, view._KEY_COLUMN).flags() & editable
    assert view._table.item(repeat_row, view._STATUS_COLUMN).text() != "completed"
    assert page.controller.build_states()[first].job_id == jobs[first].id


@pytest.mark.parametrize("kind", SWEEPS)
def test_the_selection_and_row_buttons_move_with_their_rows(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    page, jobs = _finished_page(main_window, tmp_path, kind)
    view = page.view
    last = page.finished[-1]
    view.select_rows_for_keys((last,))

    _add(page, monkeypatch, page.below)

    assert view._selected_keys() == (last,)
    configured: list[tuple[Any, ...]] = []
    monkeypatch.setattr(view, "_open_parameter_dialog", configured.append)
    for key in (page.below, last):
        view._table.clearSelection()
        (row,) = view._rows_for_keys((key,))
        view._table.cellWidget(row, view._CONFIGURE_COLUMN).click()
    assert configured == [(page.below,), (last,)]

    click_remove(page, page.below)

    assert list(_row_texts(page)) == list(page.finished)
    _assert_finished_rows_kept(page, jobs)


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_project_saved_with_replace_ticked_generates_without_replacing(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    window = main_window
    page, jobs = _finished_page(window, tmp_path, kind)
    view, controller = page.view, page.controller
    document = window._document
    form = document.ui_state[controller.form_state_key]
    form["range"] = {**form["range"], "replace_existing": True}
    window._project_service.save_project(document)
    window._document = window._project_service.load_project(document.project_root)
    window._refresh_ui_after_project_change()

    assert "replace_existing" not in view.collect_state()["range"]
    dialog_type = CutoffRangeDialog if kind == "cutoff" else KPointSpacingDialog
    monkeypatch.setattr(dialog_type, "exec", lambda _self: QDialog.DialogCode.Accepted)

    view._generate_button.click()

    keys = list(_row_texts(page))
    assert set(page.finished) < set(keys)
    assert keys == sorted(keys, key=view._CODEC.order)
    _assert_finished_rows_kept(page, jobs)
    saved = window._document.ui_state[controller.form_state_key]
    assert "replace_existing" not in saved["range"]


@pytest.mark.parametrize("kind", SWEEPS)
def test_editing_an_unsubmitted_row_in_place_keeps_the_finished_rows(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    page, jobs = _finished_page(main_window, tmp_path, kind)
    _add(page, monkeypatch, page.extra)
    view = page.view

    (row,) = view._rows_for_keys((page.extra,))
    view._table.item(row, view._KEY_COLUMN).setText(view._CODEC.format(page.another))

    assert list(_row_texts(page)) == [*page.finished, page.another]
    _assert_finished_rows_kept(page, jobs)
    _assert_ready(page, page.another)


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_finished_row_stays_locked_while_the_list_has_an_added_value(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    page, _jobs = _finished_page(main_window, tmp_path, kind)
    _add(page, monkeypatch, page.extra)
    view = page.view

    (finished_row,) = view._rows_for_keys((page.finished[0],))
    (added_row,) = view._rows_for_keys((page.extra,))
    editable = Qt.ItemFlag.ItemIsEditable
    assert not view._table.item(finished_row, view._KEY_COLUMN).flags() & editable
    assert view._table.item(added_row, view._KEY_COLUMN).flags() & editable


@pytest.mark.parametrize("kind", SWEEPS)
def test_removing_rows_while_a_value_is_unsaved_keeps_the_other_finished_rows(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    page, jobs = _finished_page(main_window, tmp_path, kind)
    _add(page, monkeypatch, page.extra)
    first, *rest = page.finished

    click_remove(page, first)

    assert list(_row_texts(page)) == [*rest, page.extra]
    _assert_finished_rows_kept(page, jobs, keys=rest)
    _assert_ready(page, page.extra)

    click_remove(page, page.extra)

    assert list(_row_texts(page)) == rest
    _assert_finished_rows_kept(page, jobs, keys=rest)


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_prefix_edit_keeps_the_finished_rows_and_examine(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    page, jobs = _finished_page(main_window, tmp_path, kind)
    _add(page, monkeypatch, page.extra)

    page.view._name_prefix.setText("renamed")

    _assert_finished_rows_kept(page, jobs)
    _assert_ready(page, page.extra)
    assert page.view._examine_button.isEnabled()
    first, *rest = page.finished
    assert page.controller.jobs_for_keys([first, page.extra]) == [jobs[first]]

    click_remove(page, first)

    assert list(_row_texts(page)) == [*rest, page.extra]
    _assert_finished_rows_kept(page, jobs, keys=rest)


@pytest.mark.parametrize("kind", SWEEPS)
def test_the_dashboard_finds_a_finished_row_after_a_prefix_edit(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    window = main_window
    page, jobs = _finished_page(window, tmp_path, kind)
    page.view._name_prefix.setText("renamed")
    first = page.finished[-1]

    window._on_open_in_stage_from_dashboard([jobs[first].id])

    assert page.view._selected_keys() == (first,)


@pytest.mark.parametrize("kind", SWEEPS)
def test_jobs_for_keys_finds_the_finished_rows_while_the_list_has_an_added_value(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    page, jobs = _finished_page(main_window, tmp_path, kind)
    _add(page, monkeypatch, page.extra)
    first = page.finished[0]

    assert page.controller.jobs_for_keys([first, page.extra]) == [jobs[first]]
    assert page.controller.key_for_job(jobs[first].id) == first


@pytest.mark.parametrize("kind", SWEEPS)
def test_examine_with_an_unrun_row_examines_the_finished_rows_and_adopts_from_the_run(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    window = main_window
    page, jobs = _finished_page(window, tmp_path, kind)
    definition = page.controller.active_definition()
    _add(page, monkeypatch, page.extra)
    dialogs: list[SimpleNamespace] = []

    class _FakeExaminer:
        def __init__(self, points, **kwargs) -> None:
            self.record = SimpleNamespace(points=points, kwargs=kwargs, adopted=[])
            dialogs.append(self.record)
            self.default_adopted = SimpleNamespace(connect=self.record.adopted.append)
            self.state_changed = SimpleNamespace(connect=lambda _callback: None)

        def exec(self) -> int:
            return 0

        def state_snapshot(self) -> dict[str, object]:
            return {}

    monkeypatch.setattr(main_window_module, "ConvergenceExaminerDialog", _FakeExaminer)

    page.view._examine_button.click()

    (dialog,) = dialogs
    completed = [state.job_id for state in dialog.points.values() if state.status == "completed"]
    assert completed == [jobs[key].id for key in page.finished]

    (adopted,) = dialog.adopted
    adopted(page.finished[-1], "converged", 0.001, 0.05, None)
    assert page.controller.active_definition() is definition
    if kind == "cutoff":
        assert window._document.project.recommended_cutoff_energy == page.finished[-1]
    else:
        assert window._document.project.recommended_kpoint_grid == page.finished[-1]


@pytest.mark.parametrize("prefix", [None, "renamed"])
@pytest.mark.parametrize("kind", SWEEPS)
def test_run_all_after_adding_a_value_submits_only_the_new_row(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str, prefix: str | None
) -> None:
    window = main_window
    page, jobs = _finished_page(window, tmp_path, kind)
    _add(page, monkeypatch, page.extra)
    if prefix is not None:
        page.view._name_prefix.setText(prefix)
    # The backends start only the defined jobs they are given; finished ones stay as they are.
    started: list[list[Job]] = []
    monkeypatch.setattr(
        window._jobs,
        "submit_jobs_locally",
        lambda jobs, **kwargs: (
            started.append([job for job in jobs if job.status == JobStatus.DEFINED]),
            accept_submission(jobs, kwargs),
        ),
    )
    monkeypatch.setattr(QMessageBox, "information", lambda *_args: None)
    page.view._table.clearSelection()

    page.view._run_local_button.click()

    (batch,) = started
    new_label = page.controller.job_name(prefix or "sweep", page.extra)
    assert [job.label for job in batch] == [new_label]
    assert all(job.status == JobStatus.COMPLETED for job in jobs.values())
    _assert_finished_rows_kept(page, jobs)
    assert page.controller.build_states()[page.extra].job_id == batch[0].id

    # Saved and opened again, every row keeps its job.
    document = window._document
    window._project_service.save_project(document)
    window._document = window._project_service.load_project(document.project_root)
    window._refresh_ui_after_project_change()

    _assert_finished_rows_kept(page, jobs)
    states = page.controller.build_states()
    assert states[page.extra].job_id == batch[0].id
    assert states[page.extra].job_label == new_label
    assert [states[key].job_label for key in page.finished] == [
        jobs[key].label for key in page.finished
    ]


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_listed_row_without_a_job_is_labelled_with_the_edited_prefix(
    main_window, tmp_path, kind: str
) -> None:
    page, _jobs = _finished_page(main_window, tmp_path, kind)
    unrun = page.finished[0]
    definition = page.controller.active_definition()
    del definition.parameters[page.controller.mapping_name][page.controller.mapping_key(unrun)]

    page.view._name_prefix.setText("renamed")

    state = page.controller.build_states()[unrun]
    assert state.status == "ready"
    assert state.job_label == page.controller.job_name("renamed", unrun)


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_prefix_edit_after_a_run_names_only_new_jobs_and_keeps_the_sweep(
    main_window, tmp_path, kind: str
) -> None:
    window = main_window
    page, jobs = _finished_page(window, tmp_path, kind)
    controller = page.controller
    sweep = controller.active_definition()
    page.view.set_form_state(
        {
            "name_prefix": "other",
            controller.keys_state_field: [
                page.view._CODEC.to_state(key) for key in (*page.finished, page.extra)
            ],
        }
    )

    page.view.configure_requested.emit(page.view.build_config())

    assert controller.active_definition() is sweep
    assert sweep.parameters["configuration"]["name_prefix"] == "sweep"
    states = controller.build_states()
    _assert_finished_rows_kept(page, jobs)
    assert states[page.extra].job_label == controller.job_name("other", page.extra)


@pytest.mark.parametrize("kind", SWEEPS)
def test_an_added_row_edited_to_a_finished_value_stays_editable(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    page, jobs = _finished_page(main_window, tmp_path, kind)
    _add(page, monkeypatch, page.extra)
    view = page.view
    first = page.finished[0]
    (finished_row,) = view._rows_for_keys((first,))
    (added_row,) = view._rows_for_keys((page.extra,))

    view._table.item(added_row, view._KEY_COLUMN).setText(view._CODEC.format(first))

    editable = Qt.ItemFlag.ItemIsEditable
    assert not view._table.item(finished_row, view._KEY_COLUMN).flags() & editable
    assert view._table.item(added_row, view._KEY_COLUMN).flags() & editable
    assert view._table.item(added_row, view._STATUS_COLUMN).text() != "completed"

    view._table.item(added_row, view._KEY_COLUMN).setText(view._CODEC.format(page.another))

    _assert_finished_rows_kept(page, jobs)
    _assert_ready(page, page.another)


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_legacy_definition_keeps_its_label_bindings_beside_another_prefix(
    main_window, tmp_path, kind: str
) -> None:
    window = main_window
    page, jobs = _finished_page(window, tmp_path, kind)
    controller = page.controller
    legacy = controller.active_definition()
    first, *rest = page.finished
    # The same points configured under another prefix, binding one job of its own.
    page.view._name_prefix.setText("other")
    page.view.configure_requested.emit(page.view.build_config())
    other = controller.active_definition()
    own = window._project_service.add_job(
        window._document,
        label=controller.job_name("other", first),
        workflow_stage=controller.stage,
        calc_type=controller.job_calc_type,
    )
    other.parameters[controller.mapping_name] = {controller.mapping_key(first): str(own.id)}
    # The first sweep goes back to being active, written before job mappings existed.
    page.view._name_prefix.setText("sweep")
    window._document.ui_state[controller.active_key] = str(legacy.id)
    del legacy.parameters[controller.mapping_name]
    legacy.parameters["job_labels"] = [jobs[key].label for key in page.finished]

    states = controller.build_states()

    assert [states[key].job_id for key in page.finished] == [jobs[key].id for key in page.finished]
    assert controller.mapping_name not in legacy.parameters


# -- Removing and configuring a row by its own buttons ------------------------------------


def _row_list(page: SweepPage) -> list[tuple[str, str]]:
    """Each row's value text and status, in table order (a repeated value shows twice)."""

    view = page.view
    table = view._table
    return [
        (
            table.item(row, view._KEY_COLUMN).text(),
            table.item(row, view._STATUS_COLUMN).text(),
        )
        for row in range(table.rowCount())
    ]


def _edit_value(page: SweepPage, row: int, key: Any) -> None:
    view = page.view
    view._table.item(row, view._KEY_COLUMN).setText(view._CODEC.format(key))


def _button(page: SweepPage, row: int, column: int):
    view = page.view
    view._table.clearSelection()
    return view._table.cellWidget(row, column)


@pytest.mark.parametrize("kind", SWEEPS)
def test_an_edited_rows_x_removes_that_row(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str, confirmed_destructive_actions
) -> None:
    page, jobs = _finished_page(main_window, tmp_path, kind)
    view = page.view
    _add(page, monkeypatch, page.extra)
    added_row = view._table.rowCount() - 1
    _edit_value(page, added_row, page.another)

    _button(page, added_row, view._REMOVE_COLUMN).click()

    assert [prompt["text"] for prompt in confirmed_destructive_actions] == [
        f"Remove 1 {view._REMOVAL_NOUN[0]}?"
    ]
    assert list(_row_texts(page)) == list(page.finished)
    _assert_finished_rows_kept(page, jobs)


@pytest.mark.parametrize("kind", SWEEPS)
def test_an_edited_rows_x_removes_that_row_after_another_is_added(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    page, jobs = _finished_page(main_window, tmp_path, kind)
    view = page.view
    _add(page, monkeypatch, page.extra)
    edited_row = view._table.rowCount() - 1
    _edit_value(page, edited_row, page.another)
    _add(page, monkeypatch, page.extra)
    (edited_row,) = view._rows_for_keys((page.another,))

    _button(page, edited_row, view._REMOVE_COLUMN).click()

    assert set(_row_texts(page)) == {*page.finished, page.extra}
    _assert_finished_rows_kept(page, jobs)
    _assert_ready(page, page.extra)


@pytest.mark.parametrize("kind", SWEEPS)
def test_an_edited_rows_configure_opens_that_row(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    page, _jobs = _finished_page(main_window, tmp_path, kind)
    view = page.view
    _add(page, monkeypatch, page.extra)
    added_row = view._table.rowCount() - 1
    _edit_value(page, added_row, page.another)
    opened: list[tuple[Any, ...]] = []
    monkeypatch.setattr(view, "_open_parameter_dialog", opened.append)

    _button(page, added_row, view._CONFIGURE_COLUMN).click()

    assert opened == [(page.another,)]


def _with_repeat(page: SweepPage, monkeypatch: pytest.MonkeyPatch) -> int:
    """Add a row and type the first finished value into it; return its row."""

    _add(page, monkeypatch, page.extra)
    repeat_row = page.view._table.rowCount() - 1
    _edit_value(page, repeat_row, page.finished[0])
    return repeat_row


def _press(page: SweepPage, how: str, row: int) -> None:
    view = page.view
    table = view._table
    table.clearSelection()
    if how == "x":
        table.cellWidget(row, view._REMOVE_COLUMN).click()
    elif how == "delete":
        table.selectRow(row)
        view._delete_shortcut.activated.emit()
    elif how == "backspace":
        table.setCurrentCell(row, view._STATUS_COLUMN)
        table.clearSelection()
        view._backspace_shortcut.activated.emit()
    else:
        table.selectRow(row)
        view._remove_selected_button.click()


@pytest.mark.parametrize("how", ["x", "delete", "backspace", "remove_selected"])
@pytest.mark.parametrize("kind", SWEEPS)
def test_removing_a_repeated_value_removes_that_row_only(
    main_window,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    how: str,
    confirmed_destructive_actions,
) -> None:
    page, jobs = _finished_page(main_window, tmp_path, kind)
    view = page.view
    repeat_row = _with_repeat(page, monkeypatch)
    cancelled: list[object] = []
    view.cancel_requested.connect(cancelled.append)

    _press(page, how, repeat_row)

    assert [(p["text"], p["detail"]) for p in confirmed_destructive_actions] == [
        (f"Remove 1 {view._REMOVAL_NOUN[0]}?", "")
    ]
    assert [text for text, _status in _row_list(page)] == [
        view._CODEC.format(key) for key in page.finished
    ]
    _assert_finished_rows_kept(page, jobs)
    assert cancelled == []
    assert all(job.id in main_window._document.jobs for job in jobs.values())


@pytest.mark.parametrize("kind", SWEEPS)
def test_removing_the_original_of_a_repeated_value_leaves_the_repeat_ready(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    page, jobs = _finished_page(main_window, tmp_path, kind)
    view = page.view
    _with_repeat(page, monkeypatch)
    first, *rest = page.finished

    _press(page, "x", 0)

    assert [text for text, _status in _row_list(page)] == [
        *(view._CODEC.format(key) for key in rest),
        view._CODEC.format(first),
    ]
    _assert_finished_rows_kept(page, jobs, keys=rest)
    _assert_ready(page, first)


@pytest.mark.parametrize("kind", SWEEPS)
def test_configure_on_a_repeated_value_says_so_and_changes_nothing(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    page, _jobs = _finished_page(main_window, tmp_path, kind)
    view = page.view
    repeat_row = _with_repeat(page, monkeypatch)
    opened: list[tuple[Any, ...]] = []
    told: list[str] = []
    monkeypatch.setattr(view, "_open_parameter_dialog", opened.append)
    monkeypatch.setattr(
        QMessageBox, "information", lambda _parent, title, _text: told.append(title)
    )

    _button(page, repeat_row, view._CONFIGURE_COLUMN).click()

    assert opened == []
    assert told == [view._REPEATED_VALUE_MESSAGE[0]]


# -- One definition per sweep, updated in place ---------------------------------------


def _run_all(window: MainWindow, page: SweepPage, monkeypatch: pytest.MonkeyPatch) -> list[Job]:
    """Press Run All Locally; return the jobs it starts (new or ended), which the backend accepts.

    The backends start only the defined and ended jobs they are given; a finished
    one in the batch stays as it is.
    """

    given: list[Job] = []
    monkeypatch.setattr(
        window._jobs,
        "submit_jobs_locally",
        lambda jobs, **kwargs: (
            given.extend(job for job in jobs if job.status in {JobStatus.DEFINED, JobStatus.ENDED}),
            accept_submission(jobs, kwargs),
        ),
    )
    monkeypatch.setattr(QMessageBox, "information", lambda *_args: None)
    page.view._table.clearSelection()
    page.view._run_local_button.click()
    return given


def _stage_definitions(window: MainWindow, page: SweepPage) -> list[Any]:
    return [
        definition
        for definition in window._document.calculations.values()
        if definition.workflow_stage == page.controller.stage
    ]


def _ran_with(page: SweepPage, key: Any) -> dict[str, object]:
    definition = page.controller.active_definition()
    config = deserialize_convergence_config(definition.parameters["configuration"])
    return sweep_point_params(config, key)


def _configure_records(window: MainWindow, page: SweepPage) -> list[Any]:
    return [
        record
        for record in window._document.provenance
        if record.action == f"configure_{page.controller.stage.value}"
    ]


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_sweep_keeps_one_definition_through_runs_added_values_and_row_parameters(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    window = main_window
    page, jobs = _finished_page(window, tmp_path, kind)
    sweep = page.controller.active_definition()

    _add(page, monkeypatch, page.extra)
    (first_run,) = _run_all(window, page, monkeypatch)
    set_job_state(first_run, "completed")
    _add(page, monkeypatch, page.another)
    page.view._set_parameter_values(page.another, {"max_scf_cycles": 123}, set())
    (second_run,) = _run_all(window, page, monkeypatch)

    assert _stage_definitions(window, page) == [sweep]
    assert convergence_sweep_ids(window._document, page.controller.stage) == [sweep.id]
    mapping = sweep.parameters[page.controller.mapping_name]
    assert mapping[page.controller.mapping_key(page.extra)] == str(first_run.id)
    assert mapping[page.controller.mapping_key(page.another)] == str(second_run.id)
    assert _ran_with(page, page.another)["max_scf_cycles"] == 123
    _assert_finished_rows_kept(page, jobs)


@pytest.mark.parametrize("kind", SWEEPS)
def test_finished_rows_keep_their_results_and_parameters_when_the_functional_changes(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    window = main_window
    page, jobs = _finished_page(window, tmp_path, kind)
    before = {key: _ran_with(page, key) for key in page.finished}
    functional = "LDA" if before[page.finished[0]].get("xc_functional") != "LDA" else "PBE"
    window._document.project.recommended_xc_functional = functional
    window._refresh_convergence_project_defaults()
    _add(page, monkeypatch, page.extra)

    given = _run_all(window, page, monkeypatch)

    assert [job.label for job in given] == [page.controller.job_name("sweep", page.extra)]
    _assert_finished_rows_kept(page, jobs)
    assert {key: _ran_with(page, key) for key in page.finished} == before
    assert _ran_with(page, page.extra)["xc_functional"] == functional
    # A finished row's dialog shows what it ran with.
    assert page.view._effective_params_for_key(page.finished[0]) == page.view._sanitize(
        before[page.finished[0]]
    )


def test_finished_kpoint_rows_keep_their_cutoff_when_the_adopted_cutoff_changes(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    page, jobs = _finished_page(window, tmp_path, "kpoint")
    before = {key: _ran_with(page, key) for key in page.finished}
    window._document.project.recommended_cutoff_energy = 777.0
    window._refresh_convergence_project_defaults()
    _add(page, monkeypatch, page.extra)

    given = _run_all(window, page, monkeypatch)

    assert len(given) == 1
    _assert_finished_rows_kept(page, jobs)
    assert {key: _ran_with(page, key) for key in page.finished} == before
    assert float(_ran_with(page, page.extra)["cut_off_energy"].value) == 777.0


@pytest.mark.parametrize("kind", SWEEPS)
def test_run_with_every_row_finished_offers_nothing(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    window = main_window
    page, _jobs = _finished_page(window, tmp_path, kind)
    window._document.project.recommended_xc_functional = "PBE0"
    window._refresh_convergence_project_defaults()

    assert _run_all(window, page, monkeypatch) == []
    assert {state.status for state in page.controller.build_states().values()} == {"completed"}


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_failed_row_with_new_parameters_runs_again_in_its_own_job_and_folder(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    window = main_window
    page, jobs = _finished_page(window, tmp_path, kind)
    first = page.finished[0]
    failed = set_job_state(jobs[first], "failed")
    page.controller.refresh_view()
    page.view._set_parameter_values(first, {"max_scf_cycles": 321}, set())
    monkeypatch.setattr(
        window._jobs,
        "prepare_jobs_for_resubmission",
        start_again_by_reset(window._project_service),
    )

    given = _run_all(window, page, monkeypatch)

    assert [job.id for job in given] == [failed.id]
    assert failed.label == page.controller.job_name("sweep", first)
    assert _ran_with(page, first)["max_scf_cycles"] == 321
    folder = window._job_output_directory(failed)
    assert folder is not None and folder.name == failed.label
    param = (folder / f"{failed.label}.param").read_text(encoding="utf-8")
    assert "321" in param
    assert len(window._document.jobs) == len(jobs)
    assert _stage_definitions(window, page) == [page.controller.active_definition()]


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_cell_change_after_a_run_starts_a_second_sweep_and_keeps_the_first(
    main_window, tmp_path, kind: str
) -> None:
    window = main_window
    page, jobs = _finished_page(window, tmp_path, kind)
    controller = page.controller
    first = controller.active_definition()
    saved = to_jsonable(first)
    document = window._document
    asset = window._project_service.create_workflow_supercell_asset(
        document,
        workflow_stage=controller.stage,
        host_structure_id=document.project.host_structure_id,
        matrix=[[2, 0, 0], [0, 1, 0], [0, 0, 1]],
        reuse_existing=False,
    )
    controller.select_simulation_cell(str(asset.id))

    page.view.configure_requested.emit(page.view.build_config())

    second = controller.active_definition()
    assert second is not first
    assert second.input_structure_ids == [asset.id]
    assert to_jsonable(first) == saved
    assert convergence_sweep_ids(document, controller.stage) == [first.id, second.id]
    assert second.parameters["configuration"]["name_prefix"] == "sweep 2"
    assert page.view._name_prefix_text() == "sweep 2"
    assert {state.status for state in controller.build_states().values()} == {"ready"}
    assert all(job.id in document.jobs for job in jobs.values())


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_cell_change_before_a_run_moves_the_sweep(main_window, tmp_path, kind: str) -> None:
    window = main_window
    open_project_with_host(window, tmp_path)
    page = sweep_page(window, kind)
    controller = page.controller
    page.view.set_form_state(
        {
            "name_prefix": "sweep",
            controller.keys_state_field: [page.view._CODEC.to_state(page.finished[0])],
        }
    )
    page.view.configure_requested.emit(page.view.build_config())
    sweep = controller.active_definition()
    document = window._document
    asset = window._project_service.create_workflow_supercell_asset(
        document,
        workflow_stage=controller.stage,
        host_structure_id=document.project.host_structure_id,
        matrix=[[2, 0, 0], [0, 1, 0], [0, 0, 1]],
        reuse_existing=False,
    )
    controller.select_simulation_cell(str(asset.id))

    page.view.configure_requested.emit(page.view.build_config())

    assert controller.active_definition() is sweep
    assert sweep.input_structure_ids == [asset.id]
    assert sweep.parameters["simulation_cell_mode"] == "saved_supercell"
    assert _stage_definitions(window, page) == [sweep]


@pytest.mark.parametrize("kind", SWEEPS)
def test_an_unrun_sweep_takes_the_edited_prefix_as_its_name_unique_on_the_page(
    main_window, tmp_path, kind: str
) -> None:
    window = main_window
    open_project_with_host(window, tmp_path)
    page = sweep_page(window, kind)
    controller = page.controller
    key = page.view._CODEC.to_state(page.finished[0])
    page.view.set_form_state({"name_prefix": "first", controller.keys_state_field: [key]})
    page.view.configure_requested.emit(page.view.build_config())
    sweep = controller.active_definition()

    page.view.set_form_state({"name_prefix": "second", controller.keys_state_field: [key]})
    page.view.configure_requested.emit(page.view.build_config())

    assert controller.active_definition() is sweep
    assert sweep.parameters["configuration"]["name_prefix"] == "second"

    # Another sweep of the page holds "Second" (one a cell change left, say).
    other = window._project_service.register_convergence_cutoff_definition(
        window._document,
        input_structure_id=sweep.input_structure_ids[0],
        parameters={**sweep.parameters["configuration"], "name_prefix": "Second"},
        output_directory=window._document.project_root / "files" / controller.output_folder,
    )
    other.workflow_stage = controller.stage
    window._document.ui_state["convergence_sweeps"] = {
        controller.stage.value: [str(sweep.id), str(other.id)]
    }
    window._document.ui_state[controller.active_key] = str(sweep.id)
    page.view.configure_requested.emit(page.view.build_config())

    assert sweep.parameters["configuration"]["name_prefix"] == "second 2"
    assert page.view._name_prefix_text() == "second 2"


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_run_that_changed_the_sweep_records_it_as_configured_and_one_that_did_not_does_not(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    window = main_window
    page, jobs = _finished_page(window, tmp_path, kind)
    _add(page, monkeypatch, page.extra)

    _run_all(window, page, monkeypatch)
    assert len(_configure_records(window, page)) == 1

    # A run of a failed row, the sweep unchanged, adds no record.
    set_job_state(jobs[page.finished[0]], "failed")
    page.controller.refresh_view()
    monkeypatch.setattr(
        window._jobs,
        "prepare_jobs_for_resubmission",
        start_again_by_reset(window._project_service),
    )
    _run_all(window, page, monkeypatch)
    assert len(_configure_records(window, page)) == 1

    _add(page, monkeypatch, page.another)
    _run_all(window, page, monkeypatch)
    records = _configure_records(window, page)
    assert len(records) == 2
    assert len(records[-1].parameters["configuration"]["sweep_values"]) == len(page.finished) + 2


@pytest.mark.parametrize("kind", SWEEPS)
def test_moving_a_recorded_sweep_to_another_cell_records_it_as_configured(
    main_window, tmp_path, kind: str
) -> None:
    window = main_window
    open_project_with_host(window, tmp_path)
    page = sweep_page(window, kind)
    controller = page.controller
    key = page.view._CODEC.to_state(page.finished[0])
    page.view.set_form_state({"name_prefix": "sweep", controller.keys_state_field: [key]})
    page.view.configure_requested.emit(page.view.build_config())
    controller.write_held_records()
    document = window._document
    asset = window._project_service.create_workflow_supercell_asset(
        document,
        workflow_stage=controller.stage,
        host_structure_id=document.project.host_structure_id,
        matrix=[[2, 0, 0], [0, 1, 0], [0, 0, 1]],
        reuse_existing=False,
    )
    controller.select_simulation_cell(str(asset.id))

    page.view.configure_requested.emit(page.view.build_config())
    controller.write_held_records()

    records = _configure_records(window, page)
    assert len(records) == 2
    assert asset.id in records[-1].input_entity_ids


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_new_job_never_takes_the_folder_of_another_sweeps_job(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    window = main_window
    page, jobs = _finished_page(window, tmp_path, kind)
    controller = page.controller
    first = page.finished[0]
    # Each finished job of the first sweep has its folder, as a run leaves it.
    output = window._document.project_root / "files" / controller.output_folder
    for job in jobs.values():
        (output / job.label).mkdir(parents=True, exist_ok=True)
        (output / job.label / f"{job.label}.castep").write_text("first sweep", encoding="utf-8")
    folder = output / jobs[first].label
    document = window._document
    asset = window._project_service.create_workflow_supercell_asset(
        document,
        workflow_stage=controller.stage,
        host_structure_id=document.project.host_structure_id,
        matrix=[[2, 0, 0], [0, 1, 0], [0, 0, 1]],
        reuse_existing=False,
    )
    controller.select_simulation_cell(str(asset.id))
    # The second sweep runs one row, then its prefix is set back to the first sweep's name.
    (row,) = page.view._rows_for_keys((page.finished[-1],))
    page.view._table.selectRow(row)
    monkeypatch.setattr(
        window._jobs, "submit_jobs_locally", lambda run, **kwargs: accept_submission(run, kwargs)
    )
    page.view._run_local_button.click()
    assert controller.active_definition().parameters["configuration"]["name_prefix"] == "sweep 2"
    page.view._name_prefix.setText("sweep")

    given = _run_all(window, page, monkeypatch)

    assert given
    assert not {job.label for job in jobs.values()} & {job.label for job in given}
    assert (folder / f"{jobs[first].label}.castep").read_text(encoding="utf-8") == "first sweep"


def test_a_sweep_started_by_a_cell_change_takes_the_current_defaults(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The finished rows keep what they ran with; the new sweep's rows start from today's defaults."""

    window = main_window
    page, _jobs = _finished_page(window, tmp_path, "kpoint")
    controller = page.controller
    first = controller.active_definition()
    saved = to_jsonable(first)
    configured = page.finished[1]
    page.view._set_parameter_values(configured, {"max_scf_cycles": 77}, set())
    document = window._document
    document.project.recommended_cutoff_energy = 777.0
    window._refresh_convergence_project_defaults()
    asset = window._project_service.create_workflow_supercell_asset(
        document,
        workflow_stage=controller.stage,
        host_structure_id=document.project.host_structure_id,
        matrix=[[2, 0, 0], [0, 1, 0], [0, 0, 1]],
        reuse_existing=False,
    )
    controller.select_simulation_cell(str(asset.id))

    page.view.configure_requested.emit(page.view.build_config())

    second = controller.active_definition()
    assert second is not first
    assert to_jsonable(first) == saved
    config = deserialize_convergence_config(second.parameters["configuration"])
    for key in page.finished:
        if key != configured:
            params = sweep_point_params(config, key)
            assert float(params["cut_off_energy"].value) == 777.0
    # A row the user configured keeps the user's values.
    expected = page.view._sanitize({"max_scf_cycles": 77})
    assert sweep_point_params(config, configured)["max_scf_cycles"] == expected["max_scf_cycles"]
