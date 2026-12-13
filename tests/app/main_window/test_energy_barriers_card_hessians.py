"""Driving a hop's muon Hessians from the Energy Barriers step card.

``Run missing Hessians…`` submits every Hessian Quantum Corrections has
neither a row nor a job for, in one submission through that page's own
checks, dialogs and acceptance; each Hessian line's buttons act on its
Quantum Corrections row as the page's own controls do; and the card follows
the jobs as they run.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog

from mufinder.app import workflow_table_utils
from mufinder.app.workflow_dialogs import QuantumCorrectionsConfigDialog
from mufinder.app.workflow_table_utils import confirm_choice as _real_confirm_choice
from mufinder.app.workflow_table_utils import confirm_destructive as _real_confirm_destructive
from mufinder.services.project_service import ProjectService
from mufinder.workflow.quantum import QUANTUM_PHONON_CALC_TYPE

from tests.support.energy_barriers import (
    attach_endpoint_energies_and_zpe,
    seed_energy_barriers_document,
    seed_relaxed_transition_state,
    seed_unrelaxed_transition_state,
)
from tests.support.keyboard import controls_to_reach, tab_walk, unreached
from tests.support.main_window import (
    CONTINUATION_CLUSTER,
    capture_failed_job_dialogs,
    fake_local_submission,
    select_route,
)
from tests.support.qt import answer_next_message_box

#: What must not come under the pointer after a click: it cancels, leaves the page or reruns.
UNSAFE_UNDER_POINTER = {
    "cancel_saddle_hessian",
    "cancel_initial_hessian",
    "cancel_final_hessian",
    "show_saddle_hessian",
    "show_initial_hessian",
    "show_final_hessian",
    "run_hessian",
    "unlink",
    "choose_ts",
}
HESSIAN_LINES = ("hessian", "initial_hessian", "final_hessian")


def _open_hessian_card(
    window,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    relaxed: bool = True,
    clusters: bool = False,
):
    """Open a project whose two hops share their endpoints and one saddle; show the first.

    No site has a muon Hessian. ``relaxed`` relaxes the saddle; otherwise it
    is an unrelaxed transition state, which Quantum Corrections pre-screens.
    ``clusters`` sets up a cluster, so the card asks where to run.
    """

    import mufinder.app.main_window as main_window_module

    monkeypatch.setattr(
        main_window_module,
        "load_cluster_configs",
        lambda _settings: [CONTINUATION_CLUSTER] if clusters else [],
    )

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
    attach_endpoint_energies_and_zpe(service, doc, source)
    if relaxed:
        ts, _job, _structure, _phonon = seed_relaxed_transition_state(service, doc, name="TS 1")
    else:
        ts = seed_unrelaxed_transition_state(doc, name="TS 1")
    service.save_project(doc)
    assert window.open_project(doc.project_root)
    doc = window._document
    select_route(window, "energy_barriers")
    controller = window._energy_barriers_controller
    assert controller.set_path_saddle(["source-key", "source-key-2"], ts.id)
    view = window._energy_barriers_view
    view._sources_table.selectRow(0)
    QApplication.processEvents()
    assert view.current_hop_key() == "source-key"
    return window, doc, ts, controller, view


@pytest.fixture
def hessian_page(shown_main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    return _open_hessian_card(shown_main_window, tmp_path, monkeypatch)


def _submitting(window, monkeypatch: pytest.MonkeyPatch, *, accept: bool = True):
    """Answer the local submission dialog; the jobs it accepts start, as a runner starts them."""

    return fake_local_submission(window, monkeypatch, accept=accept, start=True)


def _hessian_buttons(card, line_id: str) -> list[str]:
    roles = {"hessian": "saddle", "initial_hessian": "initial", "final_hessian": "final"}
    role = roles[line_id]
    return [
        action
        for action in card.visible_action_ids()
        if f"_{role}_hessian" in action or (line_id == "hessian" and action == "run_hessian")
    ]


def _quantum_rows(window) -> dict[str, object]:
    controller = window._quantum_corrections_controller
    return {row.key: row for row in controller.listed_rows()}


def _route(window) -> str:
    return window._project_navigator.current_route() or ""


def _line_keys(controller, key: str = "source-key") -> list[str]:
    projection = controller.hop_projection(key)
    return [
        line.source_key
        for line in (
            projection.saddle_hessian,
            projection.initial_hessian,
            projection.final_hessian,
        )
    ]


def _run_missing(hessian_page, monkeypatch):
    window, doc, ts, controller, view = hessian_page
    submitted = _submitting(window, monkeypatch)
    view.hop_card.button("run_missing_hessians").click()
    (jobs,) = submitted
    return {job.label: job for job in jobs}, jobs


def test_run_missing_hessians_submits_the_hop_in_one_quantum_corrections_submission(
    hessian_page, monkeypatch: pytest.MonkeyPatch
) -> None:
    window, doc, ts, controller, view = hessian_page
    card = view.hop_card
    assert card.button("run_missing_hessians").text() == "Run 3 missing Hessians…"
    keys = _line_keys(controller)
    jobs_before = set(doc.jobs)

    # Dismissing the submission dialog writes nothing and lists nothing.
    submitted = _submitting(window, monkeypatch, accept=False)
    card.button("run_missing_hessians").click()
    assert submitted == []
    assert set(doc.jobs) == jobs_before
    assert _quantum_rows(window) == {}
    assert card.button("run_missing_hessians").text() == "Run 3 missing Hessians…"

    submitted = _submitting(window, monkeypatch)
    card.button("run_missing_hessians").click()
    assert window.statusBar().currentMessage() == "Submitted 3 muon Hessians"
    # A second click submits nothing more: nothing is missing now.
    assert controller.run_hessian_action("run_missing_hessians", "source-key") is False

    (jobs,) = submitted
    assert len(jobs) == 3
    assert {job.calc_type for job in jobs} == {QUANTUM_PHONON_CALC_TYPE}
    assert set(doc.jobs) - jobs_before == {job.id for job in jobs}
    rows = _quantum_rows(window)
    assert set(rows) == set(keys)
    # Every one a muon-only Hessian, the stopping sites' included.
    definition = window._quantum_corrections_controller.active_definition()
    scopes = definition.parameters["phonon_scopes_by_label"]
    assert {scopes[key] for key in keys} == {"muon_only"}
    assert _route(window) == "energy_barriers"
    for line_id in HESSIAN_LINES:
        assert card.line_text(line_id)[0] == "submitting · muon only"
    # Nothing is missing now: the button goes rather than stay greyed out.
    assert card.button("run_missing_hessians").isHidden()
    assert window.focusWidget() is card.button("cancel_saddle_hessian")


def test_the_other_hop_sharing_the_sites_has_nothing_left_to_run(
    hessian_page, monkeypatch: pytest.MonkeyPatch
) -> None:
    window, doc, ts, controller, view = hessian_page
    _run_missing(hessian_page, monkeypatch)

    view._sources_table.selectRow(1)
    QApplication.processEvents()

    assert view.current_hop_key() == "source-key-2"
    assert view.hop_card.button("run_missing_hessians").isHidden()
    assert "cancel_initial_hessian" in view.hop_card.visible_action_ids()


def test_the_card_follows_a_hessian_job_as_it_starts_fails_and_runs_again(
    hessian_page, monkeypatch: pytest.MonkeyPatch
) -> None:
    window, doc, ts, controller, view = hessian_page
    _labels, jobs = _run_missing(hessian_page, monkeypatch)
    saddle_key = _line_keys(controller)[0]
    saddle_job = next(
        job
        for job in jobs
        if window._quantum_corrections_controller.key_for_job(job.id) == saddle_key
    )
    card = view.hop_card

    window._jobs._on_local_job_started(saddle_job.id)
    assert card.line_text("hessian")[0] == "running · muon only"
    # While it runs, Cancel alone: the Job Dashboard and Quantum Corrections show the job.
    assert _hessian_buttons(card, "hessian") == ["cancel_saddle_hessian"]

    window._jobs._on_local_job_failed(saddle_job.id, "CASTEP stopped")
    window._flush_dashboard(persist=False)
    assert card.line_text("hessian")[0] == "failed"
    assert _hessian_buttons(card, "hessian") == [
        "inspect_saddle_hessian",
        "run_hessian",
        "show_saddle_hessian",
    ]
    # A failed Hessian is not missing: Run missing Hessians… does not run it again.
    assert card.button("run_missing_hessians").isHidden()

    dialogs = capture_failed_job_dialogs(monkeypatch)
    card.button("inspect_saddle_hessian").click()
    assert len(dialogs) == 1
    assert window.focusWidget() is card.button("inspect_saddle_hessian")

    # Run muon Hessian… runs it again through Quantum Corrections' own run.
    submitted = _submitting(window, monkeypatch)
    card.button("run_hessian").click()
    assert len(submitted) == 1
    assert card.line_text("hessian")[0] == "submitting · muon only"


def test_an_unrelaxed_saddles_pre_screen_is_asked_once_and_skipped_when_declined(
    shown_main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window, doc, ts, controller, view = _open_hessian_card(
        shown_main_window, tmp_path, monkeypatch, relaxed=False
    )
    card = view.hop_card
    assert card.button("run_missing_hessians").text() == "Run 3 missing Hessians…"
    submitted = _submitting(window, monkeypatch)
    monkeypatch.setattr(workflow_table_utils, "confirm_choice", _real_confirm_choice)

    seen = answer_next_message_box(click="Skip pre-screen")
    card.button("run_missing_hessians").click()

    assert seen["title"] == "Run unrelaxed transition-state pre-screen?"
    assert "TS 1" in seen["text"]
    (jobs,) = submitted
    assert len(jobs) == 2
    assert window.statusBar().currentMessage() == (
        "Submitted 2 muon Hessians; skipped the saddle: not relaxed"
    )
    assert card.button("run_missing_hessians").text() == "Run 1 missing Hessian…"

    # Accepted, the saddle's pre-screen runs, with no second question.
    seen = answer_next_message_box(click="Run pre-screen")
    card.button("run_missing_hessians").click()
    assert len(submitted) == 2 and len(submitted[1]) == 1
    assert window.statusBar().currentMessage() == "Submitted 1 muon Hessian"


def test_cancelling_a_shared_endpoints_hessian_names_the_site_and_the_other_hop(
    hessian_page, monkeypatch: pytest.MonkeyPatch
) -> None:
    window, doc, ts, controller, view = hessian_page
    _labels, jobs = _run_missing(hessian_page, monkeypatch)
    initial_key = _line_keys(controller)[1]
    job = next(
        job
        for job in jobs
        if window._quantum_corrections_controller.key_for_job(job.id) == initial_key
    )
    cancelled: list[list] = []
    monkeypatch.setattr(window._jobs, "cancel_jobs", lambda jobs: cancelled.append(list(jobs)))
    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", _real_confirm_destructive)
    name = window._quantum_corrections_controller.site_name(initial_key)

    seen = answer_next_message_box(click="Don't cancel")
    view.hop_card.button("cancel_initial_hessian").click()
    # The page's name for the site carries its own quotes: quoted once.
    assert name.startswith("'")
    assert seen["text"] == f"Cancel the muon Hessian of {name}?"
    assert "''" not in seen["text"]
    assert "1 other hop uses this Hessian" in seen["informative"]
    assert "siteA → siteB" in seen["informative"]
    assert cancelled == []

    answer_next_message_box(click="Cancel Hessian")
    view.hop_card.button("cancel_initial_hessian").click()
    assert cancelled == [[job]]
    assert view.current_hop_key() == "source-key"


def test_quantum_corrections_link_shows_the_row_on_its_page(
    hessian_page, monkeypatch: pytest.MonkeyPatch
) -> None:
    window, doc, ts, controller, view = hessian_page
    _labels, jobs = _run_missing(hessian_page, monkeypatch)
    final_key = _line_keys(controller)[2]
    final_job = next(
        job
        for job in jobs
        if window._quantum_corrections_controller.key_for_job(job.id) == final_key
    )
    assert "show_final_hessian" not in view.hop_card.visible_action_ids()
    window._jobs._on_local_job_failed(final_job.id, "CASTEP stopped")
    window._flush_dashboard(persist=False)

    view.hop_card.button("show_final_hessian").click()

    assert _route(window) == "quantum_corrections"
    qc_view = window._quantum_corrections_view
    assert qc_view.selected_source_keys() == [final_key]


@pytest.mark.parametrize("accept", [True, False], ids=["accept", "dismiss"])
def test_a_staged_hessians_configure_opens_the_rows_own_dialog(
    hessian_page, monkeypatch: pytest.MonkeyPatch, accept: bool
) -> None:
    window, doc, ts, controller, view = hessian_page
    final_key = _line_keys(controller)[2]
    window._quantum_corrections_controller.ensure_definition([final_key])
    controller.refresh_view()
    card = view.hop_card
    # Staged on Quantum Corrections, a stopping site's row runs in the full cell; the
    # card says so, as the batch's rows read muon only.
    assert card.line_text("final_hessian")[0] == "staged · full cell"
    assert _hessian_buttons(card, "final_hessian") == [
        "configure_final_hessian",
        "run_final_hessian_local",
        "run_final_hessian_cluster",
        "show_final_hessian",
    ]
    opened: list[QDialog] = []

    def _answer(dialog) -> QDialog.DialogCode:
        opened.append(dialog)
        return QDialog.DialogCode.Accepted if accept else QDialog.DialogCode.Rejected

    monkeypatch.setattr(QuantumCorrectionsConfigDialog, "exec", _answer)

    card.button("configure_final_hessian").click()

    assert len(opened) == 1
    assert opened[0].parent() is window
    following = "run_final_hessian_local" if accept else "configure_final_hessian"
    assert window.focusWidget() is card.button(following)
    # Opened again, it is the same dialog.
    card.button("configure_final_hessian").click()
    assert len(opened) == 2

    # Run local runs that row only.
    submitted = _submitting(window, monkeypatch)
    card.button("run_final_hessian_local").click()
    assert len(submitted) == 1 and len(submitted[0]) == 1
    assert window.focusWidget() is card.button("cancel_final_hessian")


@pytest.mark.parametrize("state", ["missing", "staged", "running"])
def test_tab_reaches_every_hessian_button_the_card_shows(
    hessian_page, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    window, doc, ts, controller, view = hessian_page
    if state == "staged":
        window._quantum_corrections_controller.ensure_definition(_line_keys(controller))
        controller.refresh_view()
    elif state == "running":
        _run_missing(hessian_page, monkeypatch)
    card = view.hop_card
    card.button("choose_ts").setFocus()
    QApplication.processEvents()

    walk = tab_walk(window)

    assert not walk.fault, walk.fault
    hessian_controls = [
        entry
        for entry in controls_to_reach(card)
        if any("Hessian" in member.accessibleName() for member in entry)
    ]
    assert hessian_controls
    assert unreached(hessian_controls, walk.stops) == []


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
def test_nothing_destructive_lands_under_the_pointer_after_running_the_missing_hessians(
    hessian_page, monkeypatch: pytest.MonkeyPatch, size: tuple[int, int]
) -> None:
    """A second click where ``Run missing Hessians…`` was finds nothing unsafe.

    This covers an action with no dialog between the two clicks: the batch
    goes straight to the submission once no cluster is set up. After a
    *confirmed* ``Cancel`` the line's link or ``Run muon Hessian…`` can take
    ``Cancel``'s place; that case is accepted, because the confirmation
    question sits between the two clicks, so a double click cannot reach them.
    """

    window, doc, ts, controller, view = hessian_page
    window.resize(*size)
    QApplication.processEvents()
    card = view.hop_card
    button = card.button("run_missing_hessians")
    card.scroll_area().ensureWidgetVisible(button)
    QApplication.processEvents()
    point = button.mapToGlobal(button.rect().center())
    assert _action_at(window, card, point) == "run_missing_hessians"
    # Anywhere on the button, not only its centre.
    inner = button.rect().adjusted(1, 1, -1, -1)
    points = [
        button.mapToGlobal(corner)
        for corner in (inner.topLeft(), inner.topRight(), inner.bottomLeft(), inner.bottomRight())
    ]
    _submitting(window, monkeypatch)

    button.click()
    QApplication.processEvents()

    assert {_action_at(window, card, spot) for spot in (point, *points)}.isdisjoint(
        UNSAFE_UNDER_POINTER
    )
    assert "cancel_saddle_hessian" in card.visible_action_ids()


def test_where_to_run_is_asked_once_and_dismissing_it_submits_nothing(
    shown_main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window, doc, ts, controller, view = _open_hessian_card(
        shown_main_window, tmp_path, monkeypatch, clusters=True
    )
    jobs_before = set(doc.jobs)
    submitted = _submitting(window, monkeypatch)
    monkeypatch.setattr(workflow_table_utils, "confirm_choice", _real_confirm_choice)

    seen = answer_next_message_box()
    view.hop_card.button("run_missing_hessians").click()

    assert seen["title"] == "Run missing Hessians"
    assert seen["buttons"] == ["Run locally", "Run on cluster", "Cancel"]
    assert (seen["default"], seen["escape"]) == ("Cancel", "Cancel")
    assert submitted == []
    assert set(doc.jobs) == jobs_before
    assert window.focusWidget() is view.hop_card.button("run_missing_hessians")

    answer_next_message_box(click="Run locally")
    view.hop_card.button("run_missing_hessians").click()
    assert len(submitted) == 1 and len(submitted[0]) == 3
