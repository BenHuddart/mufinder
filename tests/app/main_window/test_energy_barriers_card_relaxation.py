"""Driving a transition state's relaxation from the Energy Barriers step card.

The card stages, configures, runs, cancels and inspects the saddle's relaxation
through ``Muon Sites > Relaxations``, which owns it: the same dialogs, checks
and confirmations as the page's own controls, and the page shows the row as the
card left it.
"""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QPushButton

from mufinder.app import workflow_table_utils
from mufinder.app.param_dialog import ParameterDialog
from mufinder.app.workflow_controllers import energy_barriers as energy_barriers_module
from mufinder.app.workflow_table_utils import confirm_destructive as _real_confirm_destructive
from mufinder.castep_io.types import ValueWithUnit
from mufinder.domain.enums import JobStatus
from mufinder.services.project_service import ProjectService

from tests.support.energy_barriers import (
    seed_energy_barriers_document,
    seed_relaxed_transition_state,
    seed_unrelaxed_transition_state,
)
from tests.support.main_window import (
    capture_failed_job_dialogs,
    fake_local_submission,
    select_route,
)
from tests.support.job_tables import table_row_control
from tests.support.qt import answer_next_message_box

STAGED_ACTIONS = [
    "configure_relaxation",
    "run_relaxation_local",
    "run_relaxation_cluster",
    "unstage_relaxation",
    "show_relaxation",
]


def _relaxation_buttons(card) -> list[str]:
    return [
        action
        for action in card.visible_action_ids()
        if action.endswith("_relaxation") or action.startswith("run_relaxation")
    ]


#: What the hops' initial endpoint ran with, as its ``.cell`` and ``.param`` record it.
ENDPOINT_SETTINGS = {"kpoint_mp_grid": (2, 2, 2), "cut_off_energy": ValueWithUnit(400.0, "eV")}


@pytest.fixture
def card_page(shown_main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Open a project whose two hops share one unrelaxed transition state; show the first."""

    window = shown_main_window
    # The jobs these tests start have no process behind them: nothing polls for one.
    window._jobs.check_timer.stop()
    window.show()
    window.resize(1280, 960)
    window.activateWindow()
    QTest.qWaitForWindowActive(window)
    service = ProjectService()
    doc, _definition, source, _output_root = seed_energy_barriers_document(
        service, tmp_path, paths=2
    )
    ts = seed_unrelaxed_transition_state(doc, name="TS 1")
    service.save_project(doc)
    assert window.open_project(doc.project_root)
    doc = window._document
    reactant_job_id = source["reactant_job_id"]
    monkeypatch.setattr(
        energy_barriers_module,
        "source_relaxation_parameter_values",
        lambda job, _directory: dict(ENDPOINT_SETTINGS) if str(job.id) == reactant_job_id else {},
    )
    monkeypatch.setattr(
        energy_barriers_module,
        "observed_relaxation_settings",
        lambda _document, job, _directory: (
            {"cut_off_energy": (400.0, "ev"), "kpoint_mp_grid": (2, 2, 2)}
            if str(job.id) == reactant_job_id
            else None
        ),
    )
    select_route(window, "energy_barriers")
    controller = window._energy_barriers_controller
    assert controller.set_path_saddle(["source-key", "source-key-2"], ts.id)
    view = window._energy_barriers_view
    view._sources_table.selectRow(0)
    QApplication.processEvents()
    assert view.current_hop_key() == "source-key"
    return window, doc, ts, controller, view


def _muon_rows(window, site_id) -> list[dict]:
    state = window._muon_relaxation_view.collect_state()
    return [row for row in state["rows"] if str(row.get("site_id")) == str(site_id)]


def _route(window) -> str:
    return window._project_navigator.current_route() or ""


def test_stage_relaxation_stays_on_the_card_and_stages_one_row(card_page) -> None:
    window, doc, ts, controller, view = card_page
    card = view.hop_card
    assert _relaxation_buttons(card) == ["stage_relaxation"]
    assert card.line_text("relaxation")[0] == "not staged"

    card.button("stage_relaxation").click()

    assert _route(window) == "energy_barriers"
    assert view.current_hop_key() == "source-key"
    rows = _muon_rows(window, ts.representative_site_id)
    assert len(rows) == 1
    assert card.line_text("relaxation")[0] == "staged, not submitted"
    assert _relaxation_buttons(card) == STAGED_ACTIONS
    assert window.focusWidget() is card.button("configure_relaxation")
    # Staged with this hop's endpoint settings, and saved as staging saves.
    assert tuple(rows[0]["parameter_values"]["kpoint_mp_grid"]) == (2, 2, 2)
    assert doc.ui_state["muon_relaxation_form"]["rows"][0]["label"] == rows[0]["label"]
    assert "comparable" not in card.line_text("relaxation")[1]

    # Staging again, from this hop or the other that shares the saddle, adds nothing.
    key = rows[0]["label"]
    assert (
        controller.stage_transition_state_relaxation(str(ts.id), hop_key="source-key-2")
        == f"positivemuon:{key}"
    )
    assert len(_muon_rows(window, ts.representative_site_id)) == 1
    view._sources_table.selectRow(1)
    QApplication.processEvents()
    assert view.current_hop_key() == "source-key-2"
    assert card.line_text("relaxation")[0] == "staged, not submitted"
    assert "stage_relaxation" not in _relaxation_buttons(card)

    # Muon Sites shows the row the card staged, as staged.
    select_route(window, "muon_relaxations")
    assert len(_muon_rows(window, ts.representative_site_id)) == 1
    assert window._muon_relaxation_view.has_row(f"positivemuon:{key}")


def _submitting(window, monkeypatch: pytest.MonkeyPatch, *, accept: bool = True):
    """Answer the local submission dialog; the jobs it accepts start running, as a runner starts them."""

    submitted = fake_local_submission(window, monkeypatch, accept=accept)
    record = window._job_execution.submit_local_jobs

    def _start(jobs, **kwargs):
        for job in jobs:
            job.status = JobStatus.ACTIVE
        return record(jobs, **kwargs)

    monkeypatch.setattr(window._job_execution, "submit_local_jobs", _start)
    return submitted


def _staged(card_page):
    window, doc, ts, controller, view = card_page
    view.hop_card.button("stage_relaxation").click()
    (row,) = _muon_rows(window, ts.representative_site_id)
    return f"positivemuon:{row['label']}"


@pytest.mark.parametrize("accept", [True, False], ids=["accept", "dismiss"])
def test_configure_opens_the_rows_own_dialog_over_the_window(
    card_page, monkeypatch: pytest.MonkeyPatch, accept: bool
) -> None:
    window, doc, ts, controller, view = card_page
    key = _staged(card_page)
    before = _muon_rows(window, ts.representative_site_id)[0]["parameter_values"]
    opened: list[ParameterDialog] = []

    def _answer(dialog: ParameterDialog) -> QDialog.DialogCode:
        opened.append(dialog)
        if accept:
            dialog._rows["geom_max_iter"].editor.set_value(77)
            return QDialog.DialogCode.Accepted
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(ParameterDialog, "exec", _answer)
    view.hop_card.button("configure_relaxation").click()

    assert len(opened) == 1
    assert opened[0].windowTitle().startswith("Configure")
    assert opened[0].parent() is window
    params = _muon_rows(window, ts.representative_site_id)[0]["parameter_values"]
    if accept:
        assert params.get("geom_max_iter") == 77
        stored = doc.ui_state["muon_relaxation_form"]["rows"][0]
        assert stored["parameter_values"]["geom_max_iter"] == 77
    else:
        assert params == before
    assert window.focusWidget() is view.hop_card.button("run_relaxation_local")
    assert view.current_hop_key() == "source-key"
    assert window._muon_relaxation_view.has_row(key)


def test_run_local_submits_that_row_once_and_only_when_accepted(
    card_page, monkeypatch: pytest.MonkeyPatch
) -> None:
    window, doc, ts, controller, view = card_page
    key = _staged(card_page)
    jobs_before = set(doc.jobs)

    # Dismissing the submission dialog leaves the row staged and writes nothing.
    submitted = _submitting(window, monkeypatch, accept=False)
    view.hop_card.button("run_relaxation_local").click()
    assert submitted == []
    assert set(doc.jobs) == jobs_before
    assert view.hop_card.line_text("relaxation")[0] == "staged, not submitted"

    submitted = _submitting(window, monkeypatch)
    view.hop_card.button("run_relaxation_local").click()
    # A second click on what the card showed submits nothing more.
    assert controller.run_relaxation_action("run_relaxation_local", "source-key") is False

    assert len(submitted) == 1
    (job,) = submitted[0]
    assert job.status == JobStatus.ACTIVE
    assert set(doc.jobs) - jobs_before == {job.id}
    assert _route(window) == "energy_barriers"
    assert "cancel_relaxation" in _relaxation_buttons(view.hop_card)
    assert window.focusWidget() is view.hop_card.button("cancel_relaxation")
    assert window._muon_relaxation_view.has_row(key)


def test_a_second_action_while_one_is_under_way_does_nothing(
    card_page, monkeypatch: pytest.MonkeyPatch
) -> None:
    window, doc, ts, controller, view = card_page
    _staged(card_page)
    nested: list[bool] = []
    owner = window._muon_relaxation_controller

    def _configure(_key: str) -> bool:
        nested.append(controller.run_relaxation_action("run_relaxation_local", "source-key"))
        return False

    monkeypatch.setattr(owner, "configure_row", _configure)
    view.hop_card.button("configure_relaxation").click()
    assert nested == [False]


def _run(card_page, monkeypatch):
    window, doc, ts, controller, view = card_page
    _staged(card_page)
    submitted = _submitting(window, monkeypatch)
    view.hop_card.button("run_relaxation_local").click()
    (job,) = submitted[0]
    return job


def test_cancel_names_the_saddle_and_the_other_hops_that_use_it(
    card_page, monkeypatch: pytest.MonkeyPatch
) -> None:
    window, doc, ts, controller, view = card_page
    job = _run(card_page, monkeypatch)
    cancelled: list[list] = []
    monkeypatch.setattr(window._jobs, "cancel_jobs", lambda jobs: cancelled.append(list(jobs)))
    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", _real_confirm_destructive)

    seen = answer_next_message_box(click="Don't cancel")
    view.hop_card.button("cancel_relaxation").click()
    assert "'TS 1'" in seen["text"]
    assert "1 other hop links this transition state" in seen["informative"]
    assert "siteA → siteB" in seen["informative"]
    assert cancelled == []

    seen = answer_next_message_box(click="Cancel relaxation")
    view.hop_card.button("cancel_relaxation").click()
    assert cancelled == [[job]]
    assert view.current_hop_key() == "source-key"


def test_cancel_after_the_job_finished_cancels_nothing(
    card_page, monkeypatch: pytest.MonkeyPatch
) -> None:
    window, doc, ts, controller, view = card_page
    job = _run(card_page, monkeypatch)
    cancelled: list[list] = []
    monkeypatch.setattr(window._jobs, "cancel_jobs", lambda jobs: cancelled.append(list(jobs)))
    asked: list[object] = []
    monkeypatch.setattr(
        workflow_table_utils, "confirm_destructive", lambda *a, **k: asked.append(a) or True
    )
    # The job ends after the card showed it running, before Cancel is pressed.
    job.status = JobStatus.COMPLETED

    assert controller.run_relaxation_action("cancel_relaxation", "source-key") is False
    assert asked == []
    assert cancelled == []
    assert "cancel_relaxation" not in _relaxation_buttons(view.hop_card)


def test_a_failed_relaxation_is_inspected_and_run_again(
    card_page, monkeypatch: pytest.MonkeyPatch
) -> None:
    window, doc, ts, controller, view = card_page
    job = _run(card_page, monkeypatch)
    job.status = JobStatus.ENDED
    job.error_message = "CASTEP stopped"
    controller.refresh_view()
    card = view.hop_card
    assert card.line_text("relaxation")[0] == "failed"
    assert _relaxation_buttons(card) == [
        "configure_relaxation",
        "run_relaxation_local",
        "run_relaxation_cluster",
        "inspect_relaxation",
        "show_relaxation",
    ]
    dialogs = capture_failed_job_dialogs(monkeypatch)
    card.button("inspect_relaxation").click()
    assert len(dialogs) == 1
    assert window.focusWidget() is card.button("inspect_relaxation")

    submitted = _submitting(window, monkeypatch)
    card.button("run_relaxation_local").click()
    assert len(submitted) == 1
    assert "cancel_relaxation" in _relaxation_buttons(card)


@pytest.mark.parametrize("accept", [True, False], ids=["remove", "keep"])
def test_unstage_goes_through_the_pages_removal_question(
    card_page, monkeypatch: pytest.MonkeyPatch, accept: bool
) -> None:
    window, doc, ts, controller, view = card_page
    _staged(card_page)
    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", _real_confirm_destructive)
    seen = answer_next_message_box(click="Remove 1 row" if accept else "Cancel")
    view.hop_card.button("unstage_relaxation").click()

    assert seen["title"] == "Remove row"
    assert seen["escape"] == seen["default"] == "Cancel"
    rows = _muon_rows(window, ts.representative_site_id)
    card = view.hop_card
    if accept:
        assert rows == []
        assert _relaxation_buttons(card) == ["stage_relaxation"]
        assert window.focusWidget() is card.button("stage_relaxation")
    else:
        assert len(rows) == 1
        assert "unstage_relaxation" in _relaxation_buttons(card)


def test_show_in_muon_sites_selects_the_row(card_page) -> None:
    window, doc, ts, controller, view = card_page
    key = _staged(card_page)
    page = window._muon_relaxation_view
    for table in page._all_tables():
        table.clearSelection()
    view.hop_card.button("show_relaxation").click()
    assert _route(window) == "muon_relaxations"
    assert page._selected_keys() == [key]


def test_a_row_staged_with_other_settings_is_named_not_overwritten(
    card_page, monkeypatch: pytest.MonkeyPatch
) -> None:
    window, doc, ts, controller, view = card_page
    # Staged elsewhere in a 2×2×2 supercell with another k-point grid.
    owner = window._muon_relaxation_controller
    owner.stage_transition_state_row(
        ts.representative_site_id,
        charge_state="positive_muon",
        supercell_matrix=((2, 0, 0), (0, 2, 0), (0, 0, 2)),
        parameter_values={"kpoint_mp_grid": (1, 1, 1)},
    )
    before = _muon_rows(window, ts.representative_site_id)
    controller.refresh_view()

    status, details = view.hop_card.line_text("relaxation")
    assert status == "staged, not submitted"
    assert (
        "Staged with a 2×2×2 supercell and a 1×1×1 k-point grid; this hop's endpoints use "
        "the unit cell and a 2×2×2 k-point grid: energies will not be comparable."
    ) in details
    controller.run_relaxation_action("stage_relaxation", "source-key")
    assert _muon_rows(window, ts.representative_site_id) == before


def test_each_charge_state_has_its_own_row(card_page) -> None:
    window, doc, ts, controller, view = card_page
    owner = window._muon_relaxation_controller
    muonium = owner.stage_transition_state_row(ts.representative_site_id, charge_state="muonium")
    assert muonium and muonium.startswith("muonium:")
    controller.refresh_view()
    assert _relaxation_buttons(view.hop_card) == ["stage_relaxation"]

    view.hop_card.button("stage_relaxation").click()
    rows = _muon_rows(window, ts.representative_site_id)
    assert sorted(row["charge_state"] for row in rows) == ["muonium", "positive_muon"]


def test_a_reclassified_saddle_offers_no_relaxation_actions(card_page) -> None:
    window, doc, _ts, controller, view = card_page
    from mufinder.services.stopping_sites import set_stopping_site_kind

    relaxed, _job, _structure, _hessian = seed_relaxed_transition_state(
        ProjectService(), doc, name="TS relaxed", host_fractional=(0.5, 0.3, 0.25)
    )
    assert controller.set_path_saddle(["source-key"], relaxed.id)
    controller.refresh_view()
    assert view.hop_card.line_shown("relaxation")

    set_stopping_site_kind(doc, relaxed.id, "stopping_site")
    controller.refresh_view()

    assert not view.hop_card.line_shown("relaxation")
    assert _relaxation_buttons(view.hop_card) == []
    # An action asked for after the change does nothing.
    assert controller.run_relaxation_action("stage_relaxation", "source-key") is False
    assert _muon_rows(window, relaxed.representative_site_id) == []


def test_the_card_opens_the_same_dialog_as_the_rows_own_configure(
    card_page, monkeypatch: pytest.MonkeyPatch
) -> None:
    window, doc, ts, controller, view = card_page
    key = _staged(card_page)
    shown: list[tuple[str, list[str], bool]] = []

    def _look(dialog: ParameterDialog) -> QDialog.DialogCode:
        shown.append((dialog.windowTitle(), list(dialog._rows), dialog.isModal()))
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(ParameterDialog, "exec", _look)
    view.hop_card.button("configure_relaxation").click()
    select_route(window, "muon_relaxations")
    page = window._muon_relaxation_view
    location = page._row_location_for_key(key)
    assert location is not None
    control = table_row_control(location[0], location[1], "Configure")
    assert control is not None
    control.click()

    assert len(shown) == 2
    assert shown[0] == shown[1]


def test_escape_dismisses_the_dialog_the_card_opens(card_page) -> None:
    window, doc, ts, controller, view = card_page
    _staged(card_page)
    before = _muon_rows(window, ts.representative_site_id)
    seen: dict[str, object] = {}
    timer = QTimer()
    timer.setInterval(10)

    def _escape() -> None:
        dialog = QApplication.activeModalWidget()
        if not isinstance(dialog, ParameterDialog):
            return
        timer.stop()
        seen["default"] = next(
            (button.text() for button in dialog.findChildren(QPushButton) if button.isDefault()),
            None,
        )
        QTest.keyClick(dialog, Qt.Key.Key_Escape)

    timer.timeout.connect(_escape)
    timer.start()
    try:
        view.hop_card.button("configure_relaxation").click()
    finally:
        timer.stop()

    assert seen["default"] == "OK"
    assert _muon_rows(window, ts.representative_site_id) == before
    assert window.focusWidget() is view.hop_card.button("run_relaxation_local")


def test_a_page_row_of_another_site_under_the_key_is_not_touched(
    card_page, monkeypatch: pytest.MonkeyPatch
) -> None:
    window, doc, ts, controller, view = card_page
    key = _staged(card_page)
    owner = window._muon_relaxation_controller
    assert owner.row_site(key) == ts.representative_site_id
    # The page's row under that key now relaxes another site.
    monkeypatch.setattr(owner, "row_site", lambda _key: uuid4())
    opened: list[object] = []
    monkeypatch.setattr(ParameterDialog, "exec", lambda dialog: opened.append(dialog) or 0)
    submitted = _submitting(window, monkeypatch)

    view.hop_card.button("configure_relaxation").click()
    view.hop_card.button("run_relaxation_local").click()

    assert opened == []
    assert submitted == []
    assert "not on Muon Sites" in window.statusBar().currentMessage()


@pytest.mark.parametrize("dispatched", [True, False], ids=["accepted", "dismissed"])
def test_run_on_cluster_submits_that_row_to_the_cluster(
    card_page, monkeypatch: pytest.MonkeyPatch, dispatched: bool
) -> None:
    window, doc, ts, controller, view = card_page
    key = _staged(card_page)
    owner = window._muon_relaxation_controller
    asked: list[tuple[list[str], str]] = []

    def _submit(keys, *, target, default_cluster_name=None):
        asked.append((list(keys), target))
        owner._last_submit_dispatched = dispatched

    monkeypatch.setattr(owner, "submit", _submit)
    jobs_before = set(doc.jobs)
    view.hop_card.button("run_relaxation_cluster").click()

    assert asked == [([key], "cluster")]
    assert set(doc.jobs) == jobs_before
    assert view.current_hop_key() == "source-key"
