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
from mufinder.domain.enums import JobActivity, JobStatus
from mufinder.services.project_service import ProjectService
from mufinder.workflow.energy_barriers import NUDGED_ELASTIC_BAND_CALC_TYPE

from tests.support.energy_barriers import (
    neb_job,
    seed_energy_barriers_document,
    seed_relaxed_transition_state,
    seed_unrelaxed_transition_state,
)
from tests.support.main_window import (
    CONTINUATION_CLUSTER,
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
    "remove_relaxation",
    "show_relaxation",
]
#: What must not come under the pointer after a click: it cancels, removes or leaves the page.
UNSAFE_UNDER_POINTER = {
    "cancel_relaxation",
    "remove_relaxation",
    "show_relaxation",
    "unlink",
    "choose_ts",
    "run_hessian",
    *(
        f"{verb}_{role}_hessian"
        for verb in ("cancel", "show")
        for role in ("saddle", "initial", "final")
    ),
}


def _relaxation_buttons(card) -> list[str]:
    return [
        action
        for action in card.visible_action_ids()
        if action.endswith("_relaxation") or action.startswith("run_relaxation")
    ]


#: What the hops' initial endpoint ran with, as its ``.cell`` and ``.param`` record it.
ENDPOINT_SETTINGS = {"kpoint_mp_grid": (2, 2, 2), "cut_off_energy": ValueWithUnit(400.0, "eV")}


def _open_card_page(
    window,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    settings_by_side=None,
    project_cutoff_eV: float | None = None,
    read_inputs: bool = False,
):
    """Open a project whose two hops share one unrelaxed transition state; show the first.

    ``settings_by_side`` gives each endpoint's input settings (``"reactant"``,
    ``"product"``); with it the second hop starts at the product, so the two
    hops' initial sites differ. By default only the reactant has inputs.
    ``read_inputs`` reads the endpoints' own input files, which the seeded
    jobs never wrote, rather than ``settings_by_side``.
    """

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
    if settings_by_side is None:
        settings_by_side = {"reactant": ENDPOINT_SETTINGS}
    else:
        reversed_hop = doc.ui_state["energy_barriers_form"]["generated_sources"][1]
        for name in ("site", "run", "job", "structure"):
            reversed_hop[f"reactant_{name}_id"], reversed_hop[f"product_{name}_id"] = (
                source[f"product_{name}_id"],
                source[f"reactant_{name}_id"],
            )
        reversed_hop["path_start_fractional"] = source["path_end_fractional"]
        reversed_hop["path_end_fractional"] = source["path_start_fractional"]
        for definition in doc.calculations.values():
            configuration = definition.parameters.get("configuration", {})
            if "sources" in configuration:
                configuration["sources"] = [
                    dict(entry)
                    for entry in doc.ui_state["energy_barriers_form"]["generated_sources"]
                ]
    if project_cutoff_eV is not None:
        doc.project.recommended_cutoff_energy = project_cutoff_eV
    ts = seed_unrelaxed_transition_state(doc, name="TS 1")
    service.save_project(doc)
    assert window.open_project(doc.project_root)
    doc = window._document
    by_job = {source[f"{side}_job_id"]: settings for side, settings in settings_by_side.items()}

    def _observed(settings):
        observed = {}
        for name, value in settings.items():
            if isinstance(value, ValueWithUnit):
                observed[name] = (value.value, value.unit.casefold())
            else:
                observed[name] = tuple(value)
        return observed

    monkeypatch.setattr(
        energy_barriers_module,
        "source_relaxation_parameter_values",
        lambda job, _directory: dict(by_job.get(str(job.id), {})),
    )
    if not read_inputs:
        monkeypatch.setattr(
            energy_barriers_module,
            "observed_relaxation_settings",
            lambda _document, job, _directory: (
                _observed(by_job[str(job.id)]) if str(job.id) in by_job else None
            ),
        )

        def _files_found(_document, job, _directory):
            # An endpoint with settings has its .cell; its .param only while it gives
            # a cut-off or a basis precision.
            if str(job.id) not in by_job:
                return False, False
            settings = by_job[str(job.id)]
            return any(name in settings for name in ("cut_off_energy", "basis_precision")), True

        monkeypatch.setattr(energy_barriers_module, "relaxation_input_files_found", _files_found)
    select_route(window, "energy_barriers")
    controller = window._energy_barriers_controller
    assert controller.set_path_saddle(["source-key", "source-key-2"], ts.id)
    view = window._energy_barriers_view
    view._sources_table.selectRow(0)
    QApplication.processEvents()
    assert view.current_hop_key() == "source-key"
    return window, doc, ts, controller, view


@pytest.fixture
def card_page(shown_main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Open a project whose two hops share one unrelaxed transition state; show the first."""

    return _open_card_page(shown_main_window, tmp_path, monkeypatch)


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
    assert card.line_warnings("relaxation") == ""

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
            job.activity = JobActivity.SUBMITTING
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
    # Accepted, the focus moves on to the next step; dismissed, it stays on Configure….
    following = "run_relaxation_local" if accept else "configure_relaxation"
    assert window.focusWidget() is view.hop_card.button(following)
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
def test_remove_row_goes_through_the_pages_removal_question(
    card_page, monkeypatch: pytest.MonkeyPatch, accept: bool
) -> None:
    window, doc, ts, controller, view = card_page
    _staged(card_page)
    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", _real_confirm_destructive)
    seen = answer_next_message_box(click="Remove 1 row" if accept else "Cancel")
    view.hop_card.button("remove_relaxation").click()

    assert seen["title"] == "Remove row"
    assert seen["escape"] == seen["default"] == "Cancel"
    # Over the window, naming the transition state the row relaxes.
    assert seen["parent"] is window
    assert seen["informative"].endswith(
        "It is the relaxation of the transition state 'TS 1', which stays in the Site "
        "catalogue and can be staged again."
    )
    rows = _muon_rows(window, ts.representative_site_id)
    card = view.hop_card
    if accept:
        assert rows == []
        assert _relaxation_buttons(card) == ["stage_relaxation"]
        assert window.focusWidget() is card.button("stage_relaxation")
    else:
        assert len(rows) == 1
        assert "remove_relaxation" in _relaxation_buttons(card)


def test_the_page_asks_its_own_removal_question_unchanged(
    card_page, monkeypatch: pytest.MonkeyPatch
) -> None:
    window, doc, ts, controller, view = card_page
    key = _staged(card_page)
    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", _real_confirm_destructive)
    seen = answer_next_message_box(click="Cancel")
    page = window._muon_relaxation_view

    assert page.remove_row(key) is False

    assert seen["parent"] is page
    assert "transition state" not in seen["informative"]


def test_show_in_muon_sites_selects_the_row(card_page) -> None:
    window, doc, ts, controller, view = card_page
    key = _staged(card_page)
    page = window._muon_relaxation_view
    for table in page._all_tables():
        table.clearSelection()
    link = view.hop_card.button("show_relaxation")
    # A link beside or under the status that says where the row is, not one of the
    # line's buttons; its tooltip names the page.
    assert link.text() == "Muon Sites →"
    assert link.toolTip() == "Show the relaxation's row in Muon Sites > Relaxations."
    assert link.accessibleName() == "Show transition-state relaxation in Muon Sites"
    assert link.focusPolicy() & Qt.FocusPolicy.TabFocus
    assert "show_relaxation" not in view.hop_card._lines["relaxation"].buttons
    link.click()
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

    status, _details = view.hop_card.line_text("relaxation")
    assert status == "staged, not submitted"
    assert (
        "Staged with a 2×2×2 supercell and a 1×1×1 k-point grid; this hop's endpoints use "
        "the unit cell and a 2×2×2 k-point grid: energies will not be comparable."
    ) == view.hop_card.line_warnings("relaxation")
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
    # Dismissed, so the focus stays on Configure…, not on the step after it.
    assert window.focusWidget() is view.hop_card.button("configure_relaxation")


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
    assert "another site's row" in window.statusBar().currentMessage()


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


def test_the_card_follows_the_relaxation_job_as_it_starts_and_ends(
    card_page, monkeypatch: pytest.MonkeyPatch
) -> None:
    window, doc, ts, controller, view = card_page
    job = _run(card_page, monkeypatch)
    card = view.hop_card
    assert card.line_text("relaxation")[0] == "submitting"

    # The runner reports the start: the card follows, as the Muon Sites row does.
    window._jobs._on_local_job_started(job.id)
    assert card.line_text("relaxation")[0] == "running"
    assert "cancel_relaxation" in _relaxation_buttons(card)

    window._jobs._on_local_job_failed(job.id, "CASTEP stopped")
    window._flush_dashboard(persist=False)
    assert card.line_text("relaxation")[0] == "failed"
    assert "inspect_relaxation" in _relaxation_buttons(card)


def test_the_band_line_and_the_hops_table_follow_a_neb_job_as_it_starts(card_page) -> None:
    window, doc, ts, controller, view = card_page
    service = ProjectService()
    definition = controller.active_definition()
    neb = neb_job(service, doc, "barrier_neb", NUDGED_ELASTIC_BAND_CALC_TYPE)
    neb.status = JobStatus.ACTIVE
    neb.activity = JobActivity.SUBMITTING
    definition.parameters["job_ids_by_label"]["source-key"] = str(neb.id)
    controller.refresh_view()
    card = view.hop_card
    assert card.line_text("band")[0] == "submitting"

    window._jobs._on_local_job_started(neb.id)

    assert card.line_text("band")[0] == "running"
    assert view.source_row_values(view._source_rows[0])[1] == "running"


@pytest.mark.parametrize("staged_from", ["source-key", "source-key-2"])
def test_a_staged_row_is_compared_by_what_it_would_run_with_from_either_hop(
    shown_main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, staged_from: str
) -> None:
    # The first hop's initial site ran at the project's 1000 eV, the second's at 800 eV.
    window, doc, ts, controller, view = _open_card_page(
        shown_main_window,
        tmp_path,
        monkeypatch,
        settings_by_side={
            "reactant": {"cut_off_energy": ValueWithUnit(1000.0, "eV")},
            "product": {"cut_off_energy": ValueWithUnit(800.0, "eV")},
        },
        project_cutoff_eV=1000.0,
    )
    assert controller.stage_transition_state_relaxation(str(ts.id), hop_key=staged_from)
    cutoffs = {"source-key": "1000 eV", "source-key-2": "800 eV"}
    other = "source-key-2" if staged_from == "source-key" else "source-key"

    for row, hop in ((0, "source-key"), (1, "source-key-2")):
        view._sources_table.selectRow(row)
        QApplication.processEvents()
        assert view.current_hop_key() == hop
        warnings = view.hop_card.line_warnings("relaxation")
        if hop == staged_from:
            assert warnings == ""
        else:
            assert warnings == (
                f"Staged with a cut-off of {cutoffs[staged_from]}; this hop's endpoints use "
                f"a cut-off of {cutoffs[other]}: energies will not be comparable."
            )


def _action_at(window, card, point) -> str:
    """The card action whose control is at global ``point``, ``""`` for none."""

    widget = window.childAt(window.mapFromGlobal(point))
    ids = {button: action for action, button in card._buttons.items()}
    while widget is not None:
        if widget in ids:
            return ids[widget]
        widget = widget.parentWidget()
    return ""


@pytest.mark.parametrize("size", [(1280, 960), (1160, 776)], ids=["1280x960", "1160x776"])
def test_nothing_destructive_lands_under_the_pointer_after_an_action(
    card_page, monkeypatch: pytest.MonkeyPatch, size: tuple[int, int]
) -> None:
    window, doc, ts, controller, view = card_page
    window.resize(*size)
    QApplication.processEvents()
    card = view.hop_card
    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", _real_confirm_destructive)

    def _click(action: str) -> str:
        button = card.button(action)
        card.scroll_area().ensureWidgetVisible(button)
        QApplication.processEvents()
        point = button.mapToGlobal(button.rect().center())
        assert _action_at(window, card, point) == action
        button.click()
        QApplication.processEvents()
        return _action_at(window, card, point)

    # Stage → Configure…; Remove row → Stage relaxation; Run local → Cancel.
    assert _click("stage_relaxation") not in UNSAFE_UNDER_POINTER
    answer_next_message_box(click="Remove 1 row")
    assert _click("remove_relaxation") not in UNSAFE_UNDER_POINTER
    assert _relaxation_buttons(card) == ["stage_relaxation"]
    _click("stage_relaxation")
    _submitting(window, monkeypatch)
    assert _click("run_relaxation_local") not in UNSAFE_UNDER_POINTER
    assert "cancel_relaxation" in _relaxation_buttons(card)


def test_staging_without_the_initial_sites_inputs_says_it_used_the_defaults(
    shown_main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window, doc, ts, controller, view = _open_card_page(
        shown_main_window, tmp_path, monkeypatch, settings_by_side={}, read_inputs=True
    )
    view.hop_card.button("stage_relaxation").click()

    assert view.hop_card.line_warnings("relaxation") == (
        "Staged with the project's default settings: the initial site's input files were not found."
    )


def test_staging_without_the_initial_sites_parameter_file_names_the_settings_it_defaulted(
    shown_main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The endpoint's .cell still gives its k-points; only its .param is missing.
    window, doc, ts, controller, view = _open_card_page(
        shown_main_window,
        tmp_path,
        monkeypatch,
        settings_by_side={"reactant": {"kpoint_mp_grid": (5, 5, 5)}},
    )
    view.hop_card.button("stage_relaxation").click()

    assert view.hop_card.line_warnings("relaxation") == (
        "Staged with the project's default cut-off and basis precision: "
        "the initial site's parameter file was not found."
    )


def test_the_choose_window_stops_offering_to_stage_once_the_row_exists(card_page) -> None:
    window, doc, ts, controller, view = card_page
    explorer = view.transition_state_explorer
    controller.refresh_view()
    rows = [row.site_id for row in explorer._saved_rows]
    explorer._saved_table.selectRow(rows.index(str(ts.id)))
    QApplication.processEvents()
    button = explorer._stage_relaxation_button
    assert explorer.selected_saved_site_id() == str(ts.id)
    assert button.isEnabled()

    button.click()
    QApplication.processEvents()

    assert len(_muon_rows(window, ts.representative_site_id)) == 1
    assert explorer.selected_saved_site_id() == str(ts.id)
    assert not button.isEnabled()
    assert button.toolTip() == (
        "This transition state is already staged in Muon Sites > Relaxations."
    )


@pytest.mark.parametrize("clusters", [True, False], ids=["dialog-dismissed", "no-clusters"])
def test_run_on_cluster_from_the_card_does_what_the_pages_run_on_cluster_does_for_one_row(
    card_page, monkeypatch: pytest.MonkeyPatch, clusters: bool
) -> None:
    import mufinder.app.jobs_controller as jobs_controller_module

    window, doc, ts, controller, view = card_page
    key = _staged(card_page)
    # Another row on the page, as a project with other sites to relax has.
    other = seed_unrelaxed_transition_state(doc, name="TS 2", host_fractional=(0.5, 0.5, 0.25))
    owner = window._muon_relaxation_controller
    owner.stage_transition_state_row(other.representative_site_id, charge_state="positive_muon")
    asked: list[str] = []

    class _Dismissed:
        DialogCode = QDialog.DialogCode

        def __init__(self, **_kwargs) -> None:
            asked.append("cluster dialog")

        def exec(self) -> int:
            return QDialog.DialogCode.Rejected

    monkeypatch.setattr(jobs_controller_module, "ClusterSubmissionDialog", _Dismissed)
    monkeypatch.setattr(
        jobs_controller_module,
        "load_cluster_configs",
        lambda _settings: [CONTINUATION_CLUSTER] if clusters else [],
    )
    monkeypatch.setattr(
        window._jobs,
        "_ready_or_offer_setup",
        lambda is_ready, *, title, **_kwargs: bool(is_ready()) or asked.append(title) or False,
    )
    jobs_before = set(doc.jobs)

    def _outcome():
        outcome = (list(asked), window.statusBar().currentMessage(), set(doc.jobs) - jobs_before)
        asked.clear()
        window.statusBar().clearMessage()
        return outcome

    view.hop_card.button("run_relaxation_cluster").click()
    from_card = _outcome()
    page = window._muon_relaxation_view
    assert page.select_rows_for_keys([key])
    page._run_cluster_selected_rows()
    from_page = _outcome()

    assert from_card == from_page
    assert from_card[0] == (["cluster dialog"] if clusters else ["No configured clusters"])
    assert from_card[2] == set()


def test_a_hidden_page_shows_the_job_as_it_stands_when_shown_again(
    card_page, monkeypatch: pytest.MonkeyPatch
) -> None:
    window, doc, ts, controller, view = card_page
    job = _run(card_page, monkeypatch)
    select_route(window, "muon_relaxations")

    window._jobs._on_local_job_started(job.id)
    select_route(window, "energy_barriers")

    assert view.hop_card.line_text("relaxation")[0] == "running"
