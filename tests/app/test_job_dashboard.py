"""The Job Dashboard widget: its rows, status cells, runtime, menus, keys and confirmations.

The tests drive it inside a main window, as the user meets it.
"""

from __future__ import annotations

from mufinder.services.job_monitoring import (
    CANCEL_NOT_SENT_SOURCE,
    RESULT_NOT_RECORDED_PREFIX,
    SUBMISSION_CUT_OFF_SOURCE,
    job_status_word,
    submission_cut_off_message,
)
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QItemSelectionModel, Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QDialog,
    QDockWidget,
    QHeaderView,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QStyleOptionViewItem,
    QVBoxLayout,
    QWidget,
)

import mufinder.app.main_window as main_window_module
import mufinder.app.job_dashboard as job_dashboard_module
import mufinder.app.workflow_table_utils as workflow_table_utils
from mufinder.app.workflow_table_utils import confirm_destructive as _real_confirm_destructive
from mufinder.app import selection_snapshot as selection_snapshot_module
from mufinder.app.selection_snapshot import SelectionScope
from mufinder.app.job_dashboard import JobDashboard, JobDashboardDeps
from mufinder.app.selection_snapshot import RowControlsTable
from mufinder.app.main_window import MainWindow
from mufinder.app.theme import (
    THEME_DARK,
    THEME_LIGHT,
    _FOCUS_RING_NAME,
    apply_theme,
    muted_text_brush,
    status_brush,
)
from mufinder.domain.charge_states import muon_relaxation_calc_type
from mufinder.domain.constants import IMPORTED_JOB_TAG
from mufinder.domain.enums import EndReason, JobActivity, JobStatus, WorkflowStage
from mufinder.services.cluster_runner import QueueCheckSnapshot
from mufinder.services.job_progress import JobProgressMonitor
from mufinder.services.project_service import ProjectService
from tests.support.jobs import set_job_state
from tests.support.dashboard import (
    dismiss_button,
    give_jobs_rows,
    job_row,
    look_button,
    open_context_menu,
    row_actions,
    run_button,
    slot_button,
)
from tests.support.jobs_controller import StandaloneJobsHarness, standalone_jobs_controller
from tests.support.qt import (
    answer_next_message_box,
    press_key,
    select_table_rows,
    send_keyboard_context_menu,
)
from tests.support.row_menu import FakeMenu, install_fake_menu
from tests.support.structures import host_structure
from tests.support.dashboard import add_dashboard_job, orphaned_cluster_job


@pytest.fixture
def dashboard_window(qapp, tmp_path: Path) -> StandaloneJobsHarness:
    """Standalone ``JobDashboard`` + ``JobsController`` harness mounted in a lightweight widget."""

    harness = standalone_jobs_controller(tmp_path, create_document=False)
    layout = QVBoxLayout(harness)
    before_field = QLineEdit(harness)
    after_button = QPushButton("After", harness)
    layout.addWidget(before_field)
    layout.addWidget(harness._job_dashboard.show_dismissed_box)
    layout.addWidget(harness._job_dashboard)
    layout.addWidget(after_button)
    harness._before_field = before_field  # type: ignore[attr-defined]
    harness._after_button = after_button  # type: ignore[attr-defined]
    harness._job_dashboard.bind_delete_keys(harness)
    return harness


def test_same_named_relaxations_have_distinct_badges_and_cancel_prompts(
    dashboard_window, tmp_path, monkeypatch
):
    service = ProjectService()
    doc = service.create_project(tmp_path / "badges", "Badges")
    for charge in ("positive_muon", "muonium"):
        job = service.add_job(
            doc,
            label="Random Site 1",
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            calc_type=muon_relaxation_calc_type(charge),
        )
        set_job_state(job, "running")
    add_dashboard_job(service, doc, "Cutoff", "running")
    dashboard_window._document = doc
    dashboard_window._refresh_jobs_table()
    dashboard = dashboard_window._job_dashboard
    table = dashboard.table
    prompts = []
    monkeypatch.setattr(
        workflow_table_utils,
        "confirm_destructive",
        lambda parent, title, text, detail, *args: prompts.append((text, detail)),
    )
    sizes = []
    for row, name in enumerate(("positive muon", "muonium")):
        item = table.item(row, 0)
        assert item.text() == "Random Site 1"
        assert item.toolTip() == name.capitalize()
        qualified = f"Random Site 1 ({name})"
        assert item.data(Qt.ItemDataRole.AccessibleTextRole) == qualified
        assert run_button(dashboard_window, row).accessibleName() == f"Cancel {qualified}"
        option = QStyleOptionViewItem()
        table.itemDelegateForColumn(0).initStyleOption(option, table.indexFromItem(item))
        assert not option.icon.isNull()
        sizes.append(option.decorationSize.toTuple())
        run_button(dashboard_window, row).click()
        assert prompts[-1][0].startswith("Cancel job '")
        assert ("μ⁺", "Mu")[row] in prompts[-1][0]
        assert prompts[-1][0].endswith(f"{qualified}'?")
    assert sizes[0] == sizes[1]
    assert not table.item(2, 0).toolTip()
    details = []

    def decline_scope(*args, **kwargs):
        details.append(kwargs["detail"])
        return SelectionScope.CANCEL

    monkeypatch.setattr(selection_snapshot_module, "ask_selection_scope", decline_scope)
    button = run_button(dashboard_window, 1)
    button.selection_snapshot_rows = (0, 1)
    button.clicked.emit()
    assert "1 μ⁺, 1 Mu" in details[0]
    assert "row 2 (muonium)" in details[0]
    dashboard.run_menu_action("cancel", list(doc.jobs)[:2])
    assert prompts[-1][1] == "Cancel 1 μ⁺, 1 Mu."
    table.selectAll()
    dashboard.delete_selected()
    assert prompts[-1][0] == "Cancel 3 jobs?"
    assert prompts[-1][1] == "Cancel 1 μ⁺, 1 Mu, 1 other."

    first, second, _ = doc.jobs.values()
    first.label = "Site <b>A</b> & B"
    set_job_state(second, "failed")
    dashboard_window._refresh_jobs_table()
    select_table_rows(table, [0, 1])
    dashboard.delete_selected()
    assert prompts[-1][1].splitlines()[:2] == ["Cancel 1 μ⁺.", "Dismiss 1 Mu."]


def test_main_window_runtime_column_updates_for_running_jobs(
    dashboard_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = dashboard_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "runtime_tick.mufinder", "RuntimeTick")

    job = service.add_job(
        doc,
        label="uep_runtime_job",
        workflow_stage=main_window_module.WorkflowStage.UEP,
        calc_type="castep_uep_source",
    )
    job.status = JobStatus.ACTIVE
    job.activity = JobActivity.RUNNING
    job.started_at = datetime(2026, 4, 20, 16, 0, 0, tzinfo=UTC)

    monkeypatch.setattr(
        job_dashboard_module,
        "utc_now",
        lambda: datetime(2026, 4, 20, 16, 0, 0, tzinfo=UTC),
    )
    window._document = doc
    window._refresh_jobs_table()

    assert window._job_dashboard.runtime_timer.isActive() is True
    assert (
        window._job_dashboard.table.item(0, window._job_dashboard.RUNTIME_COLUMN).text() == "00:00"
    )

    monkeypatch.setattr(
        job_dashboard_module,
        "utc_now",
        lambda: datetime(2026, 4, 20, 16, 1, 5, tzinfo=UTC),
    )
    window._job_dashboard.refresh_runtime_cells()

    assert (
        window._job_dashboard.table.item(0, window._job_dashboard.RUNTIME_COLUMN).text() == "01:05"
    )

    job.status = JobStatus.COMPLETED
    job.completed_at = datetime(2026, 4, 20, 16, 1, 5, tzinfo=UTC)
    window._job_dashboard.refresh_runtime_cells()

    assert window._job_dashboard.runtime_timer.isActive() is False
    window.close()


def test_main_window_cluster_runtime_uses_queue_elapsed_and_ticks_between_polls(
    dashboard_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = dashboard_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "cluster_runtime_tick.mufinder", "ClusterRuntimeTick")

    job = service.add_job(
        doc,
        label="uep_cluster_runtime_job",
        workflow_stage=main_window_module.WorkflowStage.UEP,
        calc_type="castep_uep_source",
    )
    job.status = JobStatus.ACTIVE
    job.activity = JobActivity.RUNNING
    job.execution_target = "redwood"

    window._document = doc
    window._refresh_jobs_table()

    snapshot_time = datetime(2026, 4, 20, 16, 0, 0, tzinfo=UTC)
    monkeypatch.setattr(job_dashboard_module, "utc_now", lambda: snapshot_time)
    window._jobs._on_cluster_queue_checked(
        SimpleNamespace(
            checked_at=snapshot_time,
            elapsed_by_job_id={job.id: "00:12:34"},
        )
    )

    assert (
        window._job_dashboard.table.item(0, window._job_dashboard.RUNTIME_COLUMN).text() == "12:34"
    )
    assert window._job_dashboard.runtime_timer.isActive() is True

    monkeypatch.setattr(
        job_dashboard_module,
        "utc_now",
        lambda: datetime(2026, 4, 20, 16, 1, 4, tzinfo=UTC),
    )
    window._job_dashboard.refresh_runtime_cells()

    assert (
        window._job_dashboard.table.item(0, window._job_dashboard.RUNTIME_COLUMN).text() == "13:38"
    )

    # A poll that no longer reports the job clears its scheduler runtime.
    window._jobs._on_cluster_queue_checked(
        SimpleNamespace(checked_at=snapshot_time, elapsed_by_job_id={})
    )
    assert window._job_dashboard.table.item(0, window._job_dashboard.RUNTIME_COLUMN).text() == ""
    window.close()


def _running_cluster_job(service: ProjectService, doc, label: str):
    job = service.add_job(
        doc,
        label=label,
        workflow_stage=main_window_module.WorkflowStage.UEP,
        calc_type="castep_uep_source",
    )
    job.status = JobStatus.ACTIVE
    job.activity = JobActivity.RUNNING
    job.execution_target = "redwood"
    return job


def _runtime_cells(window: MainWindow) -> dict[str, str]:
    table = window._job_dashboard.table
    return {
        table.item(row, 0).text(): table.item(row, window._job_dashboard.RUNTIME_COLUMN).text()
        for row in range(table.rowCount())
    }


def test_main_window_a_check_of_one_job_keeps_the_other_jobs_scheduler_runtime(
    dashboard_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Check now on one job replaced every job's scheduler elapsed time,
    # so another running job's runtime cell lost its scheduler time.
    window = dashboard_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "partial_check.mufinder", "PartialCheck")
    first = _running_cluster_job(service, doc, "first_running")
    second = _running_cluster_job(service, doc, "second_running")
    window._document = doc
    window._refresh_jobs_table()
    full_check = datetime(2026, 4, 20, 16, 0, 0, tzinfo=UTC)
    one_job_check = full_check + timedelta(minutes=1)
    monkeypatch.setattr(job_dashboard_module, "utc_now", lambda: full_check)
    window._jobs._on_cluster_queue_checked(
        QueueCheckSnapshot(
            checked_at=full_check,
            elapsed_by_job_id={first.id: "00:10:00", second.id: "00:20:00"},
            job_ids=(first.id, second.id),
        )
    )

    monkeypatch.setattr(job_dashboard_module, "utc_now", lambda: one_job_check)
    window._jobs._on_cluster_queue_checked(
        QueueCheckSnapshot(
            checked_at=one_job_check,
            elapsed_by_job_id={first.id: "00:11:30"},
            job_ids=(first.id,),
        )
    )

    # The checked job counts from its new time; the other from its own check.
    assert _runtime_cells(window) == {"first_running": "11:30", "second_running": "21:00"}
    window.close()


def test_main_window_a_checked_job_without_a_scheduler_time_loses_its_runtime(
    dashboard_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = dashboard_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "partial_check_drop.mufinder", "PartialCheckDrop")
    first = _running_cluster_job(service, doc, "first_running")
    second = _running_cluster_job(service, doc, "second_running")
    window._document = doc
    window._refresh_jobs_table()
    checked = datetime(2026, 4, 20, 16, 0, 0, tzinfo=UTC)
    monkeypatch.setattr(job_dashboard_module, "utc_now", lambda: checked)
    window._jobs._on_cluster_queue_checked(
        QueueCheckSnapshot(
            checked_at=checked,
            elapsed_by_job_id={first.id: "00:10:00", second.id: "00:20:00"},
            job_ids=(first.id, second.id),
        )
    )

    window._jobs._on_cluster_queue_checked(
        QueueCheckSnapshot(checked_at=checked, elapsed_by_job_id={}, job_ids=(first.id,))
    )

    assert _runtime_cells(window) == {"first_running": "", "second_running": "20:00"}
    window.close()


def test_main_window_a_resubmitted_job_does_not_take_its_last_runs_scheduler_runtime(
    dashboard_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A job drops out of the checks once it ends, so the time its last check
    # gave is still known when it is submitted again; the new run must not use it.
    window = dashboard_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "resubmitted.mufinder", "Resubmitted")
    job = _running_cluster_job(service, doc, "resubmitted_running")
    window._document = doc
    window._refresh_jobs_table()
    checked = datetime(2026, 4, 20, 16, 0, 0, tzinfo=UTC)
    monkeypatch.setattr(job_dashboard_module, "utc_now", lambda: checked)
    window._jobs._on_cluster_queue_checked(
        QueueCheckSnapshot(
            checked_at=checked,
            elapsed_by_job_id={job.id: "01:30:00"},
            job_ids=(job.id,),
        )
    )
    assert _runtime_cells(window) == {"resubmitted_running": "1:30:00"}

    # Submitted again and running before any check has reported on the new run.
    job.submitted_at = checked + timedelta(minutes=5)
    job.started_at = checked + timedelta(minutes=6)
    monkeypatch.setattr(job_dashboard_module, "utc_now", lambda: checked + timedelta(minutes=7))
    window._refresh_jobs_table()

    assert _runtime_cells(window) == {"resubmitted_running": "01:00"}

    # A stamp an older build saved without a time zone compares as UTC.
    job.submitted_at = job.submitted_at.replace(tzinfo=None)
    window._refresh_jobs_table()
    assert _runtime_cells(window) == {"resubmitted_running": "01:00"}
    window.close()


def test_main_window_runtime_timer_pauses_while_job_dock_hidden(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "dock_pause.mufinder", "DockPause")

    job = service.add_job(
        doc,
        label="uep_dock_job",
        workflow_stage=main_window_module.WorkflowStage.UEP,
        calc_type="castep_uep_source",
    )
    job.status = JobStatus.ACTIVE
    job.activity = JobActivity.RUNNING
    job.started_at = datetime(2026, 4, 20, 16, 0, 0, tzinfo=UTC)
    monkeypatch.setattr(
        job_dashboard_module, "utc_now", lambda: datetime(2026, 4, 20, 16, 0, 0, tzinfo=UTC)
    )

    window._document = doc
    window._refresh_jobs_table()
    assert window._job_dashboard.runtime_timer.isActive() is True

    # Dock becoming not-visible (closed, obscured, or window minimized — all of
    # which emit visibilityChanged(False)) should pause the per-second updates.
    window._job_dashboard.set_visible_to_user(False)
    assert window._job_dashboard._visible_to_user is False
    assert window._job_dashboard.runtime_timer.isActive() is False

    # A live-runtime resync while not visible must not re-arm the timer.
    window._job_dashboard.sync_runtime_timer()
    assert window._job_dashboard.runtime_timer.isActive() is False

    # Becoming visible again re-arms it and refreshes the (now stale) cells.
    window._job_dashboard.set_visible_to_user(True)
    assert window._job_dashboard._visible_to_user is True
    assert window._job_dashboard.runtime_timer.isActive() is True

    window.close()


def _cluster_job_with_retrieval_failure(service, doc, label="r0"):
    job = add_dashboard_job(service, doc, label, "failed")
    job.end_reason = EndReason.OUTPUT_UNAVAILABLE
    job.execution_target = "SCARF"
    job.remote_job_id = "4127731"
    job.remote_directory = "/remote/r0"
    return job


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        ("submitting", ("Cancel", "", "")),
        ("queued", ("Cancel", "", "")),
        ("running", ("Cancel", "", "")),
        ("retrieving", ("Cancel", "", "")),
        ("failed", ("Resubmit…", "Inspect…", "✕")),
        ("stopped", ("Resubmit…", "Inspect…", "✕")),
        ("cancelled", ("Resubmit…", "", "✕")),
    ],
)
def test_dashboard_row_slots_fit_the_state(
    dashboard_window, tmp_path, monkeypatch, status, expected
):
    window = dashboard_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "slots.mufinder", "Slots")
    job = add_dashboard_job(service, doc, "j0", status)
    window._document = doc
    give_jobs_rows(window, monkeypatch)

    window._refresh_jobs_table()

    assert row_actions(window) == expected
    names = {
        "Cancel": "Cancel j0",
        "Resubmit…": "Resubmit j0",
        "Inspect…": "Inspect j0",
        "✕": f"Dismiss {job.label}",
    }
    for slot, shown in enumerate(expected):
        if shown:
            assert slot_button(window, 0, slot).accessibleName() == names[shown]
    window.close()


def test_dashboard_row_offers_check_now_in_place_of_inspect_connected_or_not(
    dashboard_window, tmp_path, monkeypatch
):
    window = dashboard_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "check_slot.mufinder", "CheckSlot")
    job = _cluster_job_with_retrieval_failure(service, doc)
    window._document = doc
    give_jobs_rows(window, monkeypatch)

    window._refresh_jobs_table()
    assert row_actions(window) == ("Resubmit…", "Check now", "✕")
    assert look_button(window).accessibleName() == f"Check now {job.label}"

    window._cluster_runner._connected = True
    window._cluster_runner._connected_cluster_name = "SCARF"
    window._refresh_jobs_table()
    assert row_actions(window) == ("Resubmit…", "Check now", "✕")

    # Once its output has been read to a verdict there is nothing left to fetch.
    job.end_reason = EndReason.CASTEP_ERROR
    window._refresh_jobs_table()
    assert row_actions(window) == ("Resubmit…", "Inspect…", "✕")
    window.close()


#: Each case, the row's slots, and the reason the status tooltip gives for Check now.
_CHECK_NOW_CASES = {
    "cancel-not-sent": (
        ("Resubmit…", "Check now", "✕"),
        "Cancelled in the project only: SCARF was not told, so the job may still be running "
        "there. Use 'Check now' to find out.",
    ),
    "cut-off": (
        ("Resubmit…", "Check now", "✕"),
        "Its submission was cut off while MuFinder was closing; it may be running on SCARF. "
        "Use 'Check now' to find out.",
    ),
    "result-not-recorded": (
        ("Resubmit…", "Check now", "✕"),
        "The job finished, but MuFinder could not record its result. Use 'Check now' to "
        "record it from the output on SCARF.",
    ),
    "cancel-confirmed": (("Resubmit…", "", "✕"), None),
    "cut-off-settled": (("Resubmit…", "", "✕"), None),
    "castep-error": (("Resubmit…", "Inspect…", "✕"), None),
}


@pytest.mark.parametrize("case", list(_CHECK_NOW_CASES))
def test_dashboard_row_offers_check_now_while_cluster_state_is_still_to_fetch(
    dashboard_window, tmp_path, monkeypatch, case
):
    expected, reason = _CHECK_NOW_CASES[case]
    window = dashboard_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "check_cases.mufinder", "CheckCases")
    job = _cluster_job_with_retrieval_failure(service, doc)
    job.last_status_source = "retrieval"
    # A later check that found nothing left this message behind.
    job.last_status_message = "checked; no complete output found"
    if case.startswith(("cancel", "cut-off")):
        set_job_state(job, "cancelled")
    if case == "cancel-not-sent":
        job.last_status_source = CANCEL_NOT_SENT_SOURCE
    elif case.startswith("cut-off"):
        job.remote_job_id = None
        job.error_message = submission_cut_off_message(job)
        if case == "cut-off":
            job.last_status_source = SUBMISSION_CUT_OFF_SOURCE
        else:
            job.last_status_source = "scheduler_poll"
    elif case == "result-not-recorded":
        job.end_reason = EndReason.UNKNOWN
        job.error_message = f"{RESULT_NOT_RECORDED_PREFIX}: unexpected output layout"
    elif case == "castep-error":
        job.end_reason = EndReason.CASTEP_ERROR
    window._document = doc
    give_jobs_rows(window, monkeypatch)

    window._refresh_jobs_table()

    assert row_actions(window) == expected
    tooltip = window._job_dashboard.table.item(0, window._job_dashboard.STATUS_COLUMN).toolTip()
    if reason is None:
        assert "Use 'Check now'" not in tooltip
    else:
        assert reason in tooltip
        assert "Use Inspect" not in tooltip
    # A stamp still awaiting an answer is explained by the reason alone.
    explained = case in {"cancel-not-sent", "cut-off"}
    assert ("Checked; no complete output found." in tooltip) is not explained
    window.close()


def test_dashboard_tooltip_keeps_the_stamp_where_it_gives_no_check_now_reason(
    dashboard_window, tmp_path, monkeypatch
):
    # Without a remote folder the row offers no Check now, so the tooltip has no
    # reason to give and keeps the stamp's own lines.
    window = dashboard_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "no_folder.mufinder", "NoFolder")
    job = _cluster_job_with_retrieval_failure(service, doc)
    set_job_state(job, "cancelled")
    job.remote_directory = None
    job.last_status_source = CANCEL_NOT_SENT_SOURCE
    job.last_status_message = "cancelled in the project only; the scheduler was not told"
    window._document = doc
    give_jobs_rows(window, monkeypatch)

    window._refresh_jobs_table()

    assert row_actions(window) == ("Resubmit…", "", "✕")
    tooltip = window._job_dashboard.table.item(0, window._job_dashboard.STATUS_COLUMN).toolTip()
    assert "Cancelled in the project only; the scheduler was not told." in tooltip
    assert "cancelled_in_project" not in tooltip
    window.close()


#: Why ``Resubmit…`` does not apply to an ended job, on its row button and in the menu.
NO_ROW_REASON = "The selected job is imported or has no workflow row on show."


@pytest.mark.parametrize(
    ("status", "imported", "has_row", "expected"),
    [
        ("failed", False, True, ("Resubmit…", True, "")),
        ("cancelled", False, True, ("Resubmit…", True, "")),
        ("failed", False, False, ("Resubmit…", False, NO_ROW_REASON)),
        ("cancelled", False, False, ("Resubmit…", False, NO_ROW_REASON)),
        ("failed", True, True, ("Resubmit…", False, NO_ROW_REASON)),
        ("cancelled", True, True, ("Resubmit…", False, NO_ROW_REASON)),
    ],
    ids=[
        "failed-with-row",
        "cancelled-with-row",
        "rowless-failed",
        "rowless-cancelled",
        "imported-failed",
        "imported-cancelled",
    ],
)
def test_dashboard_resubmit_button_follows_the_menus_rule_and_reason(
    dashboard_window, tmp_path, monkeypatch, status, imported, has_row, expected
):
    """Issue 80: the row's Resubmit… is enabled when the menu's is, else greyed with its reason."""

    window = dashboard_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "run_slot.mufinder", "RunSlot")
    job = add_dashboard_job(service, doc, "j0", status)
    if imported:
        # Its row still holds it, but MuFinder did not run it.
        job.tags = [*job.tags, IMPORTED_JOB_TAG]
    if has_row:
        monkeypatch.setattr(window._jobs, "_row_for_job", lambda _job: object())
    window._document = doc

    window._refresh_jobs_table()

    button = run_button(window)
    assert (button.text(), button.isEnabled(), button.toolTip()) == expected
    assert not button.isHidden()
    action = open_context_menu(window, monkeypatch).action("Resubmit…")
    assert (action.enabled, action.tooltip) == expected[1:]


def test_dashboard_running_job_offers_cancel_and_no_resubmit_button(
    dashboard_window, tmp_path, monkeypatch
):
    """A running job's run slot is Cancel; the menu's Resubmit… says why it does not apply."""

    window = dashboard_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "running_slot.mufinder", "RunningSlot")
    add_dashboard_job(service, doc, "j0", "running")
    monkeypatch.setattr(window._jobs, "_row_for_job", lambda _job: object())
    window._document = doc

    window._refresh_jobs_table()

    button = run_button(window)
    assert (button.text(), button.isEnabled(), button.toolTip()) == ("Cancel", True, "")
    action = open_context_menu(window, monkeypatch).action("Resubmit…")
    assert (action.enabled, action.tooltip) == (False, "The selected job is running.")


@pytest.mark.parametrize(
    ("unretrieved", "expected"),
    [(False, ("Resubmit…", "Inspect…", "")), (True, ("Resubmit…", "Check now", ""))],
)
def test_dashboard_dismissed_row_keeps_its_actions_but_dismiss(
    dashboard_window, tmp_path, monkeypatch, unretrieved, expected
):
    window = dashboard_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "dismissed_slots.mufinder", "DismissedSlots")
    job = (
        _cluster_job_with_retrieval_failure(service, doc)
        if unretrieved
        else add_dashboard_job(service, doc, "j0", "failed")
    )
    job.dismissed_at = utc_now_for_test()
    window._document = doc
    give_jobs_rows(window, monkeypatch)
    window._job_dashboard.show_dismissed_box.setChecked(True)

    window._refresh_jobs_table()

    assert row_actions(window) == expected
    window.close()


def test_dashboard_slots_line_up_down_the_table_whatever_each_row_shows(
    main_window, tmp_path, monkeypatch
):
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "aligned.mufinder", "Aligned")
    for label, status in (("q", "queued"), ("f", "failed"), ("c", "cancelled")):
        add_dashboard_job(service, doc, label, status)
    _cluster_job_with_retrieval_failure(service, doc)
    window._document = doc
    give_jobs_rows(window, monkeypatch)
    window._sync_project_panels()
    window._refresh_jobs_table()
    window._job_tray.set_collapsed(False)
    window.resize(1400, 1000)
    window.show()
    QApplication.processEvents()
    try:
        table = window._job_dashboard.table
        assert [row_actions(window, row) for row in range(4)] == [
            ("Cancel", "", ""),
            ("Resubmit…", "Inspect…", "✕"),
            ("Resubmit…", "", "✕"),
            ("Resubmit…", "Check now", "✕"),
        ]
        for slot in range(3):
            geometries = {slot_button(window, row, slot).geometry() for row in range(4)}
            assert len(geometries) == 1, slot
            assert (
                slot_button(window, 0, slot).width()
                >= slot_button(window, 0, slot).sizeHint().width()
            )
        # Each slot is as wide as the widest label it can show.
        for slot, texts in ((0, ("Cancel", "Resubmit…")), (1, ("Inspect…", "Check now"))):
            button = slot_button(window, 1, slot)
            widest = max(button.fontMetrics().horizontalAdvance(text) for text in texts)
            assert button.contentsRect().width() >= widest
        # The column holds the three slots without cutting any of them off.
        cell = table.cellWidget(0, window._job_dashboard.ACTION_COLUMN)
        assert table.columnWidth(window._job_dashboard.ACTION_COLUMN) >= cell.sizeHint().width()
    finally:
        window.hide()


def test_dashboard_has_no_more_actions_button(dashboard_window, tmp_path, monkeypatch):
    window = dashboard_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "no_more.mufinder", "NoMore")
    for status in ("running", "failed", "cancelled"):
        add_dashboard_job(service, doc, status, status)
    window._document = doc
    give_jobs_rows(window, monkeypatch)
    window._refresh_jobs_table()

    buttons = window._job_dashboard.findChildren(QPushButton)
    assert not [button for button in buttons if "⋯" in button.text()]
    assert not [button for button in buttons if "more" in button.accessibleName().casefold()]
    for row in range(3):
        assert (
            len(
                window._job_dashboard.table.cellWidget(
                    row, window._job_dashboard.ACTION_COLUMN
                ).row_controls
            )
            == 3
        )
    window.close()


def test_dashboard_jobs_table_is_named_after_the_tray(main_window):
    # A screen reader announces it as "Job Dashboard", not as an unnamed table.
    dock = main_window.findChild(QDockWidget, "jobDashboardDock")
    tables = dock.findChildren(QTableWidget)

    assert [table.accessibleName() for table in tables] == ["Job Dashboard"]


def test_dashboard_dismiss_button_is_an_icon_with_a_name_and_a_tooltip(dashboard_window, tmp_path):
    window = dashboard_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "dismiss_icon.mufinder", "DismissIcon")
    add_dashboard_job(service, doc, "j0", "failed")
    window._document = doc
    window._refresh_jobs_table()

    button = dismiss_button(window)
    assert button.text() == ""
    assert not button.icon().isNull()
    assert button.accessibleName() == "Dismiss j0"
    assert button.toolTip() == (
        "Dismiss this job from the dashboard. 'Show dismissed' lists it again."
    )
    window.close()


def test_dashboard_dismiss_button_confirms_before_dismissing(
    dashboard_window, tmp_path, monkeypatch
):
    window = dashboard_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "dismiss_click.mufinder", "DismissClick")
    job = add_dashboard_job(service, doc, "j0", "failed")
    window._document = doc
    window._refresh_jobs_table()
    dismissed: list[list[object]] = []
    monkeypatch.setattr(
        window._jobs, "_on_dismiss_from_dashboard", lambda ids: dismissed.append(list(ids))
    )
    asked: list[tuple] = []
    answer = [False]
    monkeypatch.setattr(
        workflow_table_utils,
        "confirm_destructive",
        lambda *args, **_kwargs: asked.append(args[1:]) or answer[0],
    )

    dismiss_button(window).click()
    assert dismissed == []

    answer[0] = True
    dismiss_button(window).click()

    assert dismissed == [[job.id]]
    assert asked[0] == (
        "Dismiss job",
        "Dismiss job 'j0' from the dashboard?",
        "The job stays in the project. Show it again with 'Show dismissed'.",
        "Dismiss job",
    )
    window.close()


def test_dashboard_row_buttons_run_their_action_for_their_job(
    dashboard_window, tmp_path, monkeypatch
):
    window = dashboard_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "slot_click.mufinder", "SlotClick")
    jobs = [
        add_dashboard_job(service, doc, label, status)
        for label, status in (
            ("running", "running"),
            ("failed", "failed"),
            ("cancelled", "cancelled"),
        )
    ]
    window._document = doc
    calls: list[tuple[str, list[object]]] = []
    for kind, handler in (
        ("cancel", "_on_cancel_from_dashboard"),
        ("inspect", "_on_inspect_from_dashboard"),
        ("resubmit", "_on_resubmit_from_dashboard"),
    ):
        monkeypatch.setattr(window._jobs, handler, lambda ids, k=kind: calls.append((k, list(ids))))
    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_k: True)
    give_jobs_rows(window, monkeypatch)

    window._refresh_jobs_table()
    run_button(window, 0).click()
    look_button(window, 1).click()
    run_button(window, 1).click()
    run_button(window, 2).click()

    assert calls == [
        ("cancel", [jobs[0].id]),
        ("inspect", [jobs[1].id]),
        ("resubmit", [jobs[1].id]),
        ("resubmit", [jobs[2].id]),
    ]
    window.close()


def test_dashboard_row_buttons_follow_the_job_without_being_rebuilt(
    dashboard_window, tmp_path, monkeypatch
):
    window = dashboard_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "slot_change.mufinder", "SlotChange")
    job = add_dashboard_job(service, doc, "j0", "running")
    window._document = doc
    inspected: list[list[object]] = []
    monkeypatch.setattr(
        window._jobs, "_on_inspect_from_dashboard", lambda ids: inspected.append(list(ids))
    )
    window._refresh_jobs_table()
    buttons = [slot_button(window, 0, slot) for slot in range(3)]
    assert row_actions(window) == ("Cancel", "", "")

    job.status = JobStatus.ENDED
    job.end_reason = EndReason.UNKNOWN
    window._refresh_jobs_table()

    assert [slot_button(window, 0, slot) for slot in range(3)] == buttons
    assert row_actions(window) == ("Resubmit…", "Inspect…", "✕")
    # No row holds the job, so its Resubmit… is greyed with the menu's reason.
    assert (run_button(window).isEnabled(), run_button(window).toolTip()) == (False, NO_ROW_REASON)
    look_button(window).click()
    assert inspected == [[job.id]]

    # Run again, the same button is an enabled Cancel with no reason.
    set_job_state(job, "running")
    window._refresh_jobs_table()

    assert [slot_button(window, 0, slot) for slot in range(3)] == buttons
    assert (run_button(window).text(), run_button(window).isEnabled()) == ("Cancel", True)
    assert run_button(window).toolTip() == ""
    window.close()


@pytest.mark.parametrize("status", ["failed", "stopped", "cancelled"])
def test_dashboard_context_menu_of_an_ended_job_offers_no_reset(
    dashboard_window, tmp_path, monkeypatch, status
):
    window = dashboard_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "context_ended.mufinder", "ContextEnded")
    add_dashboard_job(service, doc, "j0", status)
    window._document = doc
    give_jobs_rows(window, monkeypatch)
    window._refresh_jobs_table()

    menu = open_context_menu(window, monkeypatch)

    assert menu.texts() == [
        "Cancel",
        "Inspect…",
        "Check now",
        "Resubmit…",
        "Dismiss",
        "Open in Cutoff Energy",
    ]
    enabled = {action.text for action in menu.actions if action.enabled}
    assert enabled == {"Resubmit…", "Dismiss", "Open in Cutoff Energy"} | (
        set() if status == "cancelled" else {"Inspect…"}
    )
    window.close()


def test_dashboard_context_menu_offers_check_now_only_with_output_to_fetch(
    dashboard_window, tmp_path, monkeypatch
):
    window = dashboard_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "context_check.mufinder", "ContextCheck")
    add_dashboard_job(service, doc, "running", "running")
    add_dashboard_job(service, doc, "failed", "failed")
    _cluster_job_with_retrieval_failure(service, doc)
    window._document = doc
    window._refresh_jobs_table()

    def check_entry(row):
        menu = open_context_menu(window, monkeypatch, row)
        return next(action for action in menu.actions if action.text.startswith("Check now"))

    assert check_entry(0).enabled is False
    assert check_entry(1).enabled is False
    assert check_entry(2).enabled is True

    window._job_dashboard.table.selectAll()
    menu = open_context_menu(window, monkeypatch, 2)
    entries = {action.text: action.enabled for action in menu.actions}
    assert entries["Check now (1 of 3)"] is True
    assert entries["Cancel (1 of 3)"] is True
    assert entries["Dismiss (2 of 3)"] is True
    assert entries["Inspect… (2 of 3)"] is True
    window.close()


def test_dashboard_row_button_on_a_selected_row_asks_about_the_selection(
    dashboard_window, tmp_path, monkeypatch
):
    window = dashboard_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "slot_scope.mufinder", "SlotScope")
    failed = add_dashboard_job(service, doc, "j0", "failed")
    stopped = add_dashboard_job(service, doc, "j1", "stopped")
    window._document = doc
    acted: list[list[object]] = []
    give_jobs_rows(window, monkeypatch)
    window._refresh_jobs_table()
    monkeypatch.setattr(window._jobs, "_on_resubmit_from_dashboard", lambda ids: acted.append(ids))
    asked: list[str] = []
    monkeypatch.setattr(
        selection_snapshot_module,
        "ask_selection_scope",
        lambda _parent, _title, body, *_a, **_kw: asked.append(body) or SelectionScope.ALL_SELECTED,
    )

    run_button(window).selection_snapshot_rows = (0, 1)
    run_button(window).click()

    assert asked == ["Resubmit all 2 selected jobs?"]
    assert [set(ids) for ids in acted] == [{failed.id, stopped.id}]
    window.close()


def test_dashboard_scope_prompt_survives_the_row_going_away(
    dashboard_window, tmp_path, monkeypatch
):
    window = dashboard_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "prompt_gone.mufinder", "PromptGone")
    first = add_dashboard_job(service, doc, "j0", "failed")
    second = add_dashboard_job(service, doc, "j1", "failed")
    window._document = doc
    acted: list[list[object]] = []
    give_jobs_rows(window, monkeypatch)
    window._refresh_jobs_table()
    monkeypatch.setattr(window._jobs, "_on_resubmit_from_dashboard", lambda ids: acted.append(ids))

    def row_goes_while_asking(*_args, **_kwargs):
        first.dismissed_at = utc_now_for_test()
        window._refresh_jobs_table()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        return SelectionScope.ALL_SELECTED

    monkeypatch.setattr(selection_snapshot_module, "ask_selection_scope", row_goes_while_asking)
    run_button(window).selection_snapshot_rows = (0, 1)
    run_button(window).click()

    assert [set(ids) for ids in acted] == [{first.id, second.id}]
    window.close()


def test_dashboard_rows_show_stage_status_where_and_cores(dashboard_window, tmp_path):
    window = dashboard_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "cells.mufinder", "Cells")
    job = service.add_job(
        doc,
        label="site_1",
        workflow_stage=main_window_module.WorkflowStage.MUON_RELAXATION,
        calc_type="castep_geom_opt",
    )
    job.status = JobStatus.ENDED
    job.end_reason = EndReason.CASTEP_ERROR
    job.error_message = "SCF did not converge in 100 cycles\nmore detail"
    job.execution_target = "SCARF"
    job.remote_job_id = "4127731"
    job.num_processes = 64
    window._document = doc

    window._refresh_jobs_table()

    cell = lambda column: window._job_dashboard.table.item(0, column).text()  # noqa: E731
    assert cell(window._job_dashboard.LABEL_COLUMN) == "site_1"
    assert cell(window._job_dashboard.STAGE_COLUMN) == "Relaxations"
    assert (
        cell(window._job_dashboard.STATUS_COLUMN) == "failed · SCF did not converge in 100 cycles"
    )
    assert cell(window._job_dashboard.WHERE_COLUMN) == "SCARF"
    assert cell(window._job_dashboard.JOB_ID_COLUMN) == "4127731"
    assert cell(window._job_dashboard.CORES_COLUMN) == "64"
    window.close()


def _press(key, *modifiers) -> None:
    """Send a real key press to whatever has keyboard focus now."""

    combined = Qt.KeyboardModifier.NoModifier
    for modifier in modifiers:
        combined |= modifier
    press_key(key, combined)


def _shown_dashboard(window, tmp_path, statuses):
    service = ProjectService()
    doc = service.create_project(tmp_path / "focus.mufinder", "Focus")
    jobs = [
        add_dashboard_job(service, doc, f"j{index}", status)
        for index, status in enumerate(statuses)
    ]
    window._document = doc
    if hasattr(window, "_sync_project_panels"):
        window._sync_project_panels()
    window._refresh_jobs_table()
    if hasattr(window, "_job_tray"):
        window._job_tray.set_collapsed(False)
    window.resize(1400, 1000)
    window.show()
    window.activateWindow()
    QTest.qWaitForWindowActive(window)
    QApplication.processEvents()
    return jobs


def _selected_rows(window) -> list[int]:
    return sorted(
        index.row() for index in window._job_dashboard.table.selectionModel().selectedRows()
    )


def _focus_cell(window, row, column) -> None:
    table = window._job_dashboard.table
    table.setCurrentCell(row, column)
    table.setFocus(Qt.FocusReason.OtherFocusReason)
    QApplication.processEvents()


def _focus(window):
    QApplication.processEvents()
    return QApplication.focusWidget()


def test_dashboard_tab_goes_through_the_current_row_and_out_of_the_table(
    dashboard_window, tmp_path
):
    """The table is one stop on the way round the window, however many rows it has."""

    window = dashboard_window
    _shown_dashboard(window, tmp_path, ["failed"] * 20)
    table = window._job_dashboard.table
    try:
        _focus_cell(window, 3, window._job_dashboard.CORES_COLUMN)

        _press(Qt.Key.Key_Tab)
        assert _focus(window) is look_button(window, 3)

        _press(Qt.Key.Key_Tab)
        assert _focus(window) is dismiss_button(window, 3)

        _press(Qt.Key.Key_Tab)
        assert _focus(window) is not table
        assert not table.isAncestorOf(_focus(window))

        # Round the window and back, with no stop on any other row.
        stops = []
        for _press_number in range(60):
            _press(Qt.Key.Key_Tab)
            stops.append(_focus(window))
            if stops[-1] is table:
                break
        assert stops[-1] is table
        assert not any(table.isAncestorOf(stop) for stop in stops[:-1])
        assert table.currentRow() == 3
    finally:
        window.hide()


def test_dashboard_shift_tab_comes_back_through_the_row_and_out_of_the_table(
    dashboard_window, tmp_path
):
    window = dashboard_window
    _shown_dashboard(window, tmp_path, ["failed", "failed"])
    table = window._job_dashboard.table
    try:
        _focus_cell(window, 1, window._job_dashboard.LABEL_COLUMN)
        _press(Qt.Key.Key_Tab)
        _press(Qt.Key.Key_Tab)
        assert _focus(window) is dismiss_button(window, 1)

        _press(Qt.Key.Key_Tab, Qt.KeyboardModifier.ShiftModifier)
        assert _focus(window) is look_button(window, 1)

        _press(Qt.Key.Key_Tab, Qt.KeyboardModifier.ShiftModifier)
        assert _focus(window) is table
        assert table.currentRow() == 1

        _press(Qt.Key.Key_Tab, Qt.KeyboardModifier.ShiftModifier)
        assert not table.isAncestorOf(_focus(window))
        assert _focus(window) is not table
    finally:
        window.hide()


def test_a_shifted_key_press_leaves_no_modifier_held(dashboard_window, tmp_path):
    """Shift+Tab lets Shift go, so a later selection replaces rather than extends."""

    window = dashboard_window
    _shown_dashboard(window, tmp_path, ["failed"] * 3)
    table = window._job_dashboard.table
    try:
        _focus_cell(window, 2, window._job_dashboard.LABEL_COLUMN)
        _press(Qt.Key.Key_Tab, Qt.KeyboardModifier.ShiftModifier)
        assert QApplication.keyboardModifiers() == Qt.KeyboardModifier.NoModifier

        table.selectRow(0)
        assert _selected_rows(window) == [0]
    finally:
        window.hide()


def test_dashboard_shift_tab_from_after_the_table_lands_on_the_table(dashboard_window, tmp_path):
    window = dashboard_window
    _shown_dashboard(window, tmp_path, ["failed", "failed"])
    table = window._job_dashboard.table
    try:
        _focus_cell(window, 1, window._job_dashboard.LABEL_COLUMN)
        for _control_or_out in range(3):
            _press(Qt.Key.Key_Tab)

        _press(Qt.Key.Key_Tab, Qt.KeyboardModifier.ShiftModifier)

        assert _focus(window) is table
    finally:
        window.hide()


def test_dashboard_tab_leaves_an_empty_table(dashboard_window, tmp_path):
    window = dashboard_window
    _shown_dashboard(window, tmp_path, ["failed"])
    table = window._job_dashboard.table
    # A filter that lists none of the jobs empties the table and leaves the tray open.
    window._job_dashboard.set_state_filter(["running"])
    QApplication.processEvents()
    assert table.rowCount() == 0 and table.isVisible()
    try:
        table.setFocus(Qt.FocusReason.OtherFocusReason)
        assert _focus(window) is table

        _press(Qt.Key.Key_Tab)

        assert _focus(window) is not table
    finally:
        window.hide()


def test_dashboard_tab_leaves_a_clicked_control_from_its_own_row(
    dashboard_window, tmp_path, monkeypatch
):
    """A click inside a selection focuses a button without moving the table's current cell."""

    window = dashboard_window
    _shown_dashboard(window, tmp_path, ["failed", "failed", "failed"])
    table = window._job_dashboard.table
    monkeypatch.setattr(window._job_dashboard, "dispatch_action", lambda *_args, **_kwargs: None)
    try:
        _focus_cell(window, 0, window._job_dashboard.LABEL_COLUMN)
        for row in (0, 1):
            table.selectionModel().select(
                table.model().index(row, 0),
                QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows,
            )
        QTest.mouseClick(look_button(window, 1), Qt.MouseButton.LeftButton)
        assert _focus(window) is look_button(window, 1)
        assert table.currentRow() == 0

        _press(Qt.Key.Key_Tab)
        assert _focus(window) is dismiss_button(window, 1)

        _press(Qt.Key.Key_Tab)
        assert not table.isAncestorOf(_focus(window))
        assert table.currentRow() == 1
    finally:
        window.hide()


def test_dashboard_tab_through_a_row_keeps_a_multi_row_selection(dashboard_window, tmp_path):
    window = dashboard_window
    _shown_dashboard(window, tmp_path, ["failed"] * 3)
    table = window._job_dashboard.table
    try:
        _focus_cell(window, 1, window._job_dashboard.LABEL_COLUMN)
        for row in (1, 2):
            table.selectionModel().select(
                table.model().index(row, 0),
                QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows,
            )

        for _stop in range(3):
            _press(Qt.Key.Key_Tab)
            assert _selected_rows(window) == [1, 2]
    finally:
        window.hide()


def test_dashboard_tab_past_a_row_outside_the_selection_leaves_the_selection(
    dashboard_window, tmp_path, monkeypatch
):
    """Passing through changes nothing; pressing the button moves the highlight as a click does."""

    window = dashboard_window
    (_first, _second, third) = _shown_dashboard(window, tmp_path, ["failed"] * 3)
    table = window._job_dashboard.table
    inspected: list[list[object]] = []
    monkeypatch.setattr(
        window._jobs, "_on_inspect_from_dashboard", lambda ids: inspected.append(list(ids))
    )
    try:
        _focus_cell(window, 2, window._job_dashboard.LABEL_COLUMN)
        table.selectRow(0)
        table.setCurrentCell(
            2, window._job_dashboard.LABEL_COLUMN, QItemSelectionModel.SelectionFlag.NoUpdate
        )

        _press(Qt.Key.Key_Tab)
        assert _focus(window) is look_button(window, 2)
        assert _selected_rows(window) == [0]

        _press(Qt.Key.Key_Return)
        assert inspected == [[third.id]]
        assert _selected_rows(window) == [2]
    finally:
        window.hide()


@pytest.mark.parametrize(
    "key",
    [Qt.Key.Key_PageDown, Qt.Key.Key_PageUp, Qt.Key.Key_Home, Qt.Key.Key_End, Qt.Key.Key_A],
)
def test_dashboard_other_keys_on_a_button_do_not_move_the_table(dashboard_window, tmp_path, key):
    window = dashboard_window
    _shown_dashboard(window, tmp_path, ["failed"] * 20)
    table = window._job_dashboard.table
    try:
        _focus_cell(window, 5, window._job_dashboard.LABEL_COLUMN)
        _press(Qt.Key.Key_Tab)
        assert _focus(window) is look_button(window, 5)

        _press(key)

        assert _focus(window) is look_button(window, 5)
        assert table.currentRow() == 5
        assert _selected_rows(window) == [5]
    finally:
        window.hide()


@pytest.mark.parametrize("key", [Qt.Key.Key_Up, Qt.Key.Key_Down, Qt.Key.Key_Left, Qt.Key.Key_Right])
def test_dashboard_shift_arrow_on_a_button_does_nothing(dashboard_window, tmp_path, key):
    window = dashboard_window
    _shown_dashboard(window, tmp_path, ["failed"] * 3)
    try:
        _focus_cell(window, 1, window._job_dashboard.LABEL_COLUMN)
        _press(Qt.Key.Key_Tab)

        _press(key, Qt.KeyboardModifier.ShiftModifier)

        assert _focus(window) is look_button(window, 1)
        assert _selected_rows(window) == [1]
    finally:
        window.hide()


def test_dashboard_arrow_onto_the_action_cell_stays_in_the_table(dashboard_window, tmp_path):
    window = dashboard_window
    _shown_dashboard(window, tmp_path, ["failed"])
    table = window._job_dashboard.table
    try:
        _focus_cell(window, 0, window._job_dashboard.CORES_COLUMN)

        _press(Qt.Key.Key_Right)

        assert table.currentColumn() == window._job_dashboard.ACTION_COLUMN
        assert _focus(window) is table
    finally:
        window.hide()


def test_dashboard_up_and_down_on_a_button_move_between_rows(dashboard_window, tmp_path):
    window = dashboard_window
    _shown_dashboard(window, tmp_path, ["failed"] * 3)
    table = window._job_dashboard.table
    try:
        _focus_cell(window, 0, window._job_dashboard.LABEL_COLUMN)
        _press(Qt.Key.Key_Tab)
        assert _focus(window) is look_button(window, 0)

        _press(Qt.Key.Key_Up)
        assert _focus(window) is look_button(window, 0)

        _press(Qt.Key.Key_Down)
        assert _focus(window) is look_button(window, 1)
        assert table.currentRow() == 1
        assert _selected_rows(window) == [1]

        _press(Qt.Key.Key_Tab)
        assert _focus(window) is dismiss_button(window, 1)

        _press(Qt.Key.Key_Down)
        assert _focus(window) is dismiss_button(window, 2)

        _press(Qt.Key.Key_Down)
        assert _focus(window) is dismiss_button(window, 2)

        _press(Qt.Key.Key_Up)
        assert _focus(window) is dismiss_button(window, 1)
        assert _selected_rows(window) == [1]
    finally:
        window.hide()


def test_dashboard_down_inside_a_multi_row_selection_keeps_it(dashboard_window, tmp_path):
    window = dashboard_window
    _shown_dashboard(window, tmp_path, ["failed"] * 3)
    table = window._job_dashboard.table
    try:
        _focus_cell(window, 0, window._job_dashboard.LABEL_COLUMN)
        _press(Qt.Key.Key_Tab)
        for row in (0, 1):
            table.selectionModel().select(
                table.model().index(row, 0),
                QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows,
            )

        _press(Qt.Key.Key_Down)
        assert _focus(window) is look_button(window, 1)
        assert _selected_rows(window) == [0, 1]

        _press(Qt.Key.Key_Down)
        assert _focus(window) is look_button(window, 2)
        assert _selected_rows(window) == [2]
    finally:
        window.hide()


def test_dashboard_left_and_right_stay_on_the_row(dashboard_window, tmp_path):
    window = dashboard_window
    _shown_dashboard(window, tmp_path, ["failed"] * 2)
    try:
        _focus_cell(window, 0, window._job_dashboard.LABEL_COLUMN)
        _press(Qt.Key.Key_Tab)

        _press(Qt.Key.Key_Left)
        assert _focus(window) is look_button(window, 0)

        _press(Qt.Key.Key_Right)
        assert _focus(window) is dismiss_button(window, 0)

        _press(Qt.Key.Key_Right)
        assert _focus(window) is dismiss_button(window, 0)

        _press(Qt.Key.Key_Left)
        assert _focus(window) is look_button(window, 0)
    finally:
        window.hide()


def _put_out_of_reach(control, hide: bool) -> None:
    if hide:
        control.setVisible(False)
    else:
        control.setEnabled(False)


@pytest.mark.parametrize("hide", [False, True], ids=["disabled", "hidden"])
def test_dashboard_tab_skips_a_control_that_cannot_take_focus(dashboard_window, tmp_path, hide):
    window = dashboard_window
    _shown_dashboard(window, tmp_path, ["failed"] * 2)
    table = window._job_dashboard.table
    try:
        _put_out_of_reach(look_button(window, 0), hide)
        _focus_cell(window, 0, window._job_dashboard.LABEL_COLUMN)

        _press(Qt.Key.Key_Tab)
        assert _focus(window) is dismiss_button(window, 0)

        # Shift+Tab goes past it too, rather than sticking in the cell.
        _press(Qt.Key.Key_Tab, Qt.KeyboardModifier.ShiftModifier)
        assert _focus(window) is table

        _put_out_of_reach(dismiss_button(window, 1), hide)
        table.setCurrentCell(1, window._job_dashboard.LABEL_COLUMN)
        _press(Qt.Key.Key_Tab)
        assert _focus(window) is look_button(window, 1)

        _press(Qt.Key.Key_Tab)
        assert not table.isAncestorOf(_focus(window))
        assert _focus(window) is not table
    finally:
        window.hide()


@pytest.mark.parametrize("hide", [False, True], ids=["disabled", "hidden"])
def test_dashboard_tab_goes_past_a_row_with_no_control_to_take_focus(
    dashboard_window, tmp_path, hide
):
    window = dashboard_window
    _shown_dashboard(window, tmp_path, ["failed"])
    table = window._job_dashboard.table
    try:
        for control in (look_button(window, 0), dismiss_button(window, 0)):
            _put_out_of_reach(control, hide)
        _focus_cell(window, 0, window._job_dashboard.LABEL_COLUMN)

        _press(Qt.Key.Key_Tab)

        assert _focus(window) is not table
        assert not table.isAncestorOf(_focus(window))
    finally:
        window.hide()


def test_dashboard_control_disabled_while_focused_passes_focus_along_the_row(
    dashboard_window, tmp_path
):
    window = dashboard_window
    _shown_dashboard(window, tmp_path, ["failed"])
    try:
        _focus_cell(window, 0, window._job_dashboard.LABEL_COLUMN)
        _press(Qt.Key.Key_Tab)

        look_button(window, 0).setEnabled(False)

        assert _focus(window) is dismiss_button(window, 0)
    finally:
        window.hide()


def test_dashboard_last_control_disabled_while_focused_stays_on_the_row(dashboard_window, tmp_path):
    window = dashboard_window
    _shown_dashboard(window, tmp_path, ["failed"])
    try:
        _focus_cell(window, 0, window._job_dashboard.LABEL_COLUMN)
        _press(Qt.Key.Key_Tab)
        _press(Qt.Key.Key_Tab)
        assert _focus(window) is dismiss_button(window, 0)

        dismiss_button(window, 0).setEnabled(False)

        assert _focus(window) is look_button(window, 0)
    finally:
        window.hide()


def test_dashboard_down_goes_past_a_row_with_no_control_to_take_focus(dashboard_window, tmp_path):
    window = dashboard_window
    _shown_dashboard(window, tmp_path, ["failed"] * 3)
    try:
        for control in (look_button(window, 1), dismiss_button(window, 1)):
            control.setEnabled(False)
        dismiss_button(window, 2).setEnabled(False)
        _focus_cell(window, 0, window._job_dashboard.LABEL_COLUMN)
        _press(Qt.Key.Key_Tab)
        _press(Qt.Key.Key_Tab)
        assert _focus(window) is dismiss_button(window, 0)

        _press(Qt.Key.Key_Down)

        # Row 2's own ✕ is disabled, so its other control takes focus.
        assert _focus(window) is look_button(window, 2)
    finally:
        window.hide()


def _host_structure_field(window):
    if hasattr(window, "_before_field"):
        return window._before_field
    window._project_service.add_structure(window._document, host_structure())
    window._refresh_ui_after_project_change()
    window._job_tray.set_collapsed(False)
    window.show_page("host_structure")
    QApplication.processEvents()
    return window._host_structure_view._propagation_x


def _leave(window, *jobs) -> None:
    for job in jobs:
        job.dismissed_at = utc_now_for_test()
    window._refresh_jobs_table()
    QApplication.processEvents()


def test_dashboard_field_keeps_focus_when_a_job_leaves(main_window, tmp_path):
    """Focus on a row's button, then in a field: the table's current cell is still that row."""

    window = main_window
    jobs = _shown_dashboard(window, tmp_path, ["running"] * 3)
    table = window._job_dashboard.table
    field = _host_structure_field(window)
    try:
        _focus_cell(window, 1, window._job_dashboard.LABEL_COLUMN)
        _press(Qt.Key.Key_Tab)
        assert _focus(window) is look_button(window, 1)
        QTest.mouseClick(field, Qt.MouseButton.LeftButton)
        assert _focus(window) is field

        _leave(window, jobs[1])

        assert table.rowCount() == 2
        assert _focus(window) is field
    finally:
        window.hide()


def test_dashboard_table_keeps_focus_when_a_job_leaves(dashboard_window, tmp_path):
    window = dashboard_window
    jobs = _shown_dashboard(window, tmp_path, ["running"] * 3)
    table = window._job_dashboard.table
    try:
        _focus_cell(window, 1, window._job_dashboard.LABEL_COLUMN)

        _leave(window, jobs[1])

        assert table.rowCount() == 2
        assert _focus(window) is table
    finally:
        window.hide()


def test_dashboard_clicked_button_passes_focus_to_the_next_row_when_its_row_leaves(
    dashboard_window, tmp_path, monkeypatch
):
    window = dashboard_window
    jobs = _shown_dashboard(window, tmp_path, ["running"] * 3)
    table = window._job_dashboard.table
    monkeypatch.setattr(window._job_dashboard, "dispatch_action", lambda *_args, **_kwargs: None)
    try:
        # The current cell is on another row, so nothing but the hand-over moves focus.
        _focus_cell(window, 2, window._job_dashboard.LABEL_COLUMN)
        QTest.mouseClick(run_button(window, 0), Qt.MouseButton.LeftButton)
        assert _focus(window) is run_button(window, 0)

        _leave(window, jobs[0])

        assert table.rowCount() == 2
        assert _focus(window) is run_button(window, 0)
        assert job_row(window, jobs[1].id) == 0
        assert table.currentRow() == 0
        assert _visible_rings(run_button(window, 0)) == []
    finally:
        window.hide()


def test_dashboard_tabbed_menu_button_passes_focus_to_the_same_control_with_one_ring(
    dashboard_window, tmp_path
):
    window = dashboard_window
    apply_theme(QApplication.instance(), "light")
    jobs = _shown_dashboard(window, tmp_path, ["failed"] * 3)
    try:
        _focus_cell(window, 1, window._job_dashboard.LABEL_COLUMN)
        _press(Qt.Key.Key_Tab)
        _press(Qt.Key.Key_Tab)
        assert _focus(window) is dismiss_button(window, 1)

        _leave(window, jobs[1])

        assert job_row(window, jobs[2].id) == 1
        assert _focus(window) is dismiss_button(window, 1)
        assert len(_visible_rings(dismiss_button(window, 1))) == 1
    finally:
        window.hide()


def test_dashboard_last_row_passes_focus_up_when_it_leaves(dashboard_window, tmp_path):
    window = dashboard_window
    jobs = _shown_dashboard(window, tmp_path, ["running"] * 3)
    try:
        _focus_cell(window, 2, window._job_dashboard.LABEL_COLUMN)
        _press(Qt.Key.Key_Tab)

        _leave(window, jobs[2])

        assert _focus(window) is run_button(window, 1)
    finally:
        window.hide()


def test_dashboard_focus_passes_over_rows_leaving_at_the_same_time(dashboard_window, tmp_path):
    window = dashboard_window
    jobs = _shown_dashboard(window, tmp_path, ["running"] * 4)
    try:
        _focus_cell(window, 1, window._job_dashboard.LABEL_COLUMN)
        _press(Qt.Key.Key_Tab)

        _leave(window, jobs[1], jobs[2])

        assert job_row(window, jobs[3].id) == 1
        assert _focus(window) is run_button(window, 1)
    finally:
        window.hide()


def test_dashboard_focus_skips_a_neighbour_with_no_control_to_take_it(dashboard_window, tmp_path):
    window = dashboard_window
    jobs = _shown_dashboard(window, tmp_path, ["failed"] * 3)
    try:
        for control in (look_button(window, 2), dismiss_button(window, 2)):
            control.setEnabled(False)
        _focus_cell(window, 1, window._job_dashboard.LABEL_COLUMN)
        _press(Qt.Key.Key_Tab)

        _leave(window, jobs[1])

        assert _focus(window) is look_button(window, 0)
    finally:
        window.hide()


def test_dashboard_focus_moves_to_show_dismissed_when_the_last_job_leaves(main_window, tmp_path):
    window = main_window
    jobs = _shown_dashboard(window, tmp_path, ["running"])
    try:
        _focus_cell(window, 0, window._job_dashboard.LABEL_COLUMN)
        _press(Qt.Key.Key_Tab)

        _leave(window, jobs[0])

        # The tray goes back to its strip, whose toggle is disabled with no jobs.
        assert window._job_dashboard.table.rowCount() == 0
        assert _focus(window) is window._job_dashboard.show_dismissed_box
    finally:
        window.hide()


def test_dashboard_hand_over_leaves_the_selection_alone(dashboard_window, tmp_path):
    """A job leaving in the background does not replace what the user selected."""

    window = dashboard_window
    jobs = _shown_dashboard(window, tmp_path, ["running"] * 4)
    table = window._job_dashboard.table
    try:
        _focus_cell(window, 0, window._job_dashboard.LABEL_COLUMN)
        _press(Qt.Key.Key_Tab)
        table.clearSelection()
        for row in (2, 3):
            table.selectionModel().select(
                table.model().index(row, 0),
                QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows,
            )

        _leave(window, jobs[0])

        assert _focus(window) is run_button(window, 0)
        assert _selected_rows(window) == [1, 2]
        assert {job_row(window, jobs[2].id), job_row(window, jobs[3].id)} == {1, 2}
    finally:
        window.hide()


def test_dashboard_row_leaving_under_another_window_hands_over_on_return(
    dashboard_window, tmp_path
):
    """A prompt has the application's focus; the window's own focus still has to move."""

    window = dashboard_window
    jobs = _shown_dashboard(window, tmp_path, ["running"] * 2)
    other = QDialog(window)
    other.setLayout(QVBoxLayout())
    other.layout().addWidget(QLineEdit())
    try:
        _focus_cell(window, 0, window._job_dashboard.LABEL_COLUMN)
        _press(Qt.Key.Key_Tab)
        other.show()
        other.activateWindow()
        QTest.qWaitForWindowActive(other)
        assert window.focusWidget() is run_button(window, 0)

        _leave(window, jobs[0])

        assert window.focusWidget() is run_button(window, 0)
        assert job_row(window, jobs[1].id) == 0

        other.close()
        window.activateWindow()
        QTest.qWaitForWindowActive(window)
        assert _focus(window) is run_button(window, 0)
    finally:
        window.hide()


def test_dashboard_focus_survives_the_project_closing(main_window, tmp_path):
    window = main_window
    _shown_dashboard(window, tmp_path, ["running"] * 2)
    table = window._job_dashboard.table
    try:
        _focus_cell(window, 0, window._job_dashboard.LABEL_COLUMN)
        _press(Qt.Key.Key_Tab)
        assert _focus(window) is run_button(window, 0)

        window._document = None
        window._refresh_jobs_table()
        window._sync_project_panels()

        assert table.rowCount() == 0
        focused = _focus(window)
        assert focused is not None
        assert focused.isVisible()
    finally:
        window.hide()


@pytest.mark.parametrize("key", [Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space])
def test_dashboard_keyboard_presses_every_button_on_the_row(
    dashboard_window, tmp_path, monkeypatch, key
):
    window = dashboard_window
    give_jobs_rows(window, monkeypatch)
    (job,) = _shown_dashboard(window, tmp_path, ["failed"])
    calls: list[tuple[str, list[object]]] = []
    for kind, handler in (
        ("resubmit", "_on_resubmit_from_dashboard"),
        ("inspect", "_on_inspect_from_dashboard"),
        ("dismiss", "_on_dismiss_from_dashboard"),
    ):
        monkeypatch.setattr(window._jobs, handler, lambda ids, k=kind: calls.append((k, list(ids))))
    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_k: True)
    try:
        _focus_cell(window, 0, window._job_dashboard.CORES_COLUMN)

        for slot in range(3):
            _press(Qt.Key.Key_Tab)
            assert _focus(window) is slot_button(window, 0, slot)
            _press(key)

        assert calls == [
            ("resubmit", [job.id]),
            ("inspect", [job.id]),
            ("dismiss", [job.id]),
        ]
    finally:
        window.hide()


def test_dashboard_tab_goes_through_the_three_slots_in_order(
    dashboard_window, tmp_path, monkeypatch
):
    window = dashboard_window
    give_jobs_rows(window, monkeypatch)
    _shown_dashboard(window, tmp_path, ["failed", "queued"])
    table = window._job_dashboard.table
    try:
        _focus_cell(window, 0, window._job_dashboard.LABEL_COLUMN)
        stops = []
        for _stop in range(3):
            _press(Qt.Key.Key_Tab)
            stops.append(_focus(window).accessibleName())
        assert stops == ["Resubmit j0", "Inspect j0", "Dismiss j0"]
        _press(Qt.Key.Key_Tab)
        assert not table.isAncestorOf(_focus(window))

        # A row with one button has one stop; its blank slots are skipped.
        _focus_cell(window, 1, window._job_dashboard.LABEL_COLUMN)
        _press(Qt.Key.Key_Tab)
        assert _focus(window) is run_button(window, 1)
        _press(Qt.Key.Key_Tab)
        assert not table.isAncestorOf(_focus(window))
    finally:
        window.hide()


@pytest.mark.parametrize(
    ("key", "modifier"),
    [
        (Qt.Key.Key_Menu, Qt.KeyboardModifier.NoModifier),
        (Qt.Key.Key_F10, Qt.KeyboardModifier.ShiftModifier),
    ],
    ids=["menu-key", "shift-f10"],
)
def test_dashboard_menu_key_opens_the_context_menu_on_the_current_row(
    dashboard_window, tmp_path, monkeypatch, key, modifier
):
    window = dashboard_window
    _shown_dashboard(window, tmp_path, ["failed", "running"])
    FakeMenu.instances = []
    monkeypatch.setattr(job_dashboard_module, "QMenu", FakeMenu)
    try:
        # From the table: the current row.
        _focus_cell(window, 1, window._job_dashboard.LABEL_COLUMN)
        _press(key, modifier)
        (menu,) = FakeMenu.instances
        assert menu.action("Cancel").enabled is True
        assert _selected_rows(window) == [1]

        # From a row's button: that button's row, even outside the selection.
        _focus_cell(window, 0, window._job_dashboard.LABEL_COLUMN)
        _press(Qt.Key.Key_Tab)
        assert _focus(window) is look_button(window, 0)
        table = window._job_dashboard.table
        table.selectRow(1)
        table.setCurrentCell(
            1, window._job_dashboard.LABEL_COLUMN, QItemSelectionModel.SelectionFlag.NoUpdate
        )
        look_button(window, 0).setFocus(Qt.FocusReason.ShortcutFocusReason)
        _press(key, modifier)
        menu = FakeMenu.instances[-1]
        assert menu.action("Inspect…").enabled is True
        assert menu.action("Cancel").enabled is False
        assert _selected_rows(window) == [0]
    finally:
        window.hide()


def test_dashboard_menu_key_press_after_its_menu_closed_opens_no_second_menu(
    dashboard_window, tmp_path, monkeypatch
):
    """X11 can deliver the Menu key's press after the menu its context-menu event opened."""

    window = dashboard_window
    _shown_dashboard(window, tmp_path, ["failed", "running"])
    install_fake_menu(monkeypatch, also=(job_dashboard_module,))
    try:
        _focus_cell(window, 1, window._job_dashboard.LABEL_COLUMN)
        send_keyboard_context_menu(QApplication.focusWidget())
        assert len(FakeMenu.instances) == 1
        QApplication.processEvents()

        QTest.keyClick(QApplication.focusWidget(), Qt.Key.Key_Menu)
        QApplication.processEvents()

        assert len(FakeMenu.instances) == 1
    finally:
        window.hide()


def test_dashboard_double_click_opens_the_jobs_stage(main_window, tmp_path, monkeypatch):
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "double_click.mufinder", "DoubleClick")
    job = add_dashboard_job(service, doc, "j0", "failed")
    window._document = doc
    window._refresh_jobs_table()
    opened: list[list[object]] = []
    monkeypatch.setattr(
        window, "_on_open_in_stage_from_dashboard", lambda ids: opened.append(list(ids))
    )

    table = window._job_dashboard.table
    table.doubleClicked.emit(table.model().index(0, window._job_dashboard.STATUS_COLUMN))

    assert opened == [[job.id]]
    window.close()


def _visible_rings(control) -> list[QWidget]:
    return [child for child in control.findChildren(QWidget, _FOCUS_RING_NAME) if child.isVisible()]


def test_dashboard_focus_ring_shows_once_on_both_controls(dashboard_window, tmp_path):
    window = dashboard_window
    apply_theme(QApplication.instance(), "light")
    _shown_dashboard(window, tmp_path, ["failed"])
    try:
        _focus_cell(window, 0, window._job_dashboard.CORES_COLUMN)
        for button_at in (look_button, dismiss_button):
            _press(Qt.Key.Key_Tab)
            assert len(_visible_rings(button_at(window, 0))) == 1, button_at.__name__
    finally:
        window.hide()


def test_dashboard_down_after_a_click_shows_the_focus_ring(dashboard_window, tmp_path, monkeypatch):
    """The arrow is keyboard use even though it moves focus from a handler."""

    window = dashboard_window
    apply_theme(QApplication.instance(), "light")
    _shown_dashboard(window, tmp_path, ["failed"] * 2)
    monkeypatch.setattr(window._job_dashboard, "dispatch_action", lambda *_args, **_kwargs: None)
    try:
        QTest.mouseClick(look_button(window, 0), Qt.MouseButton.LeftButton)

        _press(Qt.Key.Key_Down)

        assert _focus(window) is look_button(window, 1)
        assert len(_visible_rings(look_button(window, 1))) == 1
    finally:
        window.hide()


def test_dashboard_table_is_not_editable(dashboard_window):
    assert (
        dashboard_window._job_dashboard.table.editTriggers()
        == QAbstractItemView.EditTrigger.NoEditTriggers
    )


def test_main_window_dashboard_status_uses_color_cues(
    dashboard_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = dashboard_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "jobs_status_colors.mufinder", "JobsStatusColors")
    job = service.add_job(
        doc,
        label="job_failed",
        workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
        calc_type="castep_convergence_cutoff",
    )
    job.status = JobStatus.ENDED
    job.end_reason = EndReason.UNKNOWN
    window._document = doc
    window._refresh_jobs_table()

    status_item = window._job_dashboard.table.item(0, window._job_dashboard.STATUS_COLUMN)
    assert status_item is not None
    assert status_item.foreground().color() == status_brush("failed").color()
    window.close()


def test_main_window_dashboard_shows_job_process_count(dashboard_window, tmp_path: Path) -> None:
    window = dashboard_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "jobs_process_count.mufinder", "JobsProcessCount")
    job = service.add_job(
        doc,
        label="job_running",
        workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
        calc_type="castep_convergence_cutoff",
    )
    job.status = JobStatus.ACTIVE
    job.activity = JobActivity.RUNNING
    job.num_processes = 8
    window._document = doc

    window._refresh_jobs_table()

    processes_item = window._job_dashboard.table.item(0, window._job_dashboard.CORES_COLUMN)
    assert processes_item is not None
    assert processes_item.text() == "8"
    window.close()


def _dashboard_with_jobs(window, service, doc, statuses):
    jobs = [
        add_dashboard_job(service, doc, f"job_{index}_{status}", status)
        for index, status in enumerate(statuses)
    ]
    window._document = doc
    window._refresh_jobs_table()
    window._job_dashboard.table.selectAll()
    return jobs


@pytest.fixture(params=["delete", "backspace"])
def delete_key_shortcut(request):
    """Return the name of each shortcut the dashboard binds to its delete action."""

    return f"{request.param}_shortcut"


def test_dashboard_delete_keys_cancel_active_jobs_and_dismiss_the_rest(
    dashboard_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, delete_key_shortcut
) -> None:
    window = dashboard_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "delete_keys.mufinder", "DeleteKeys")
    running, queued, failed, stopped, cancelled = _dashboard_with_jobs(
        window,
        service,
        doc,
        [
            "running",
            "queued",
            "failed",
            "stopped",
            "cancelled",
        ],
    )
    prompts: list[tuple[str, ...]] = []
    monkeypatch.setattr(
        workflow_table_utils,
        "confirm_destructive",
        lambda _parent, *prompt: prompts.append(prompt) or True,
    )
    events: list[object] = []

    def fake_cancel(jobs):
        events.append(("cancel", jobs))
        window.statusBar().showMessage(f"Cancellation requested for {len(jobs)} jobs")

    monkeypatch.setattr(window._jobs, "cancel_jobs", fake_cancel)

    shortcut = getattr(window._job_dashboard, delete_key_shortcut)
    assert shortcut.context() == Qt.ShortcutContext.WidgetWithChildrenShortcut
    shortcut.activated.emit()

    # One summary before anything is touched, then every job handled.
    assert prompts == [
        (
            "Cancel and dismiss jobs",
            "Cancel 2 jobs and dismiss 3 jobs from the dashboard?",
            "Dismissed jobs stay in the project. Show them again with 'Show dismissed'.",
            "Cancel 2, dismiss 3",
            "Keep them",
        )
    ]
    assert events == [("cancel", [running, queued])]
    assert all(job.dismissed_at is not None for job in (failed, stopped, cancelled))
    assert (
        window.statusBar().currentMessage()
        == "Cancellation requested for 2 jobs; dismissed 3 jobs from the dashboard"
    )
    # Delete never runs a job again or deletes its records.
    assert all(job.id in doc.jobs for job in (running, queued, failed, stopped, cancelled))
    window.close()


def test_dashboard_delete_keys_are_bound_to_both_keys(main_window) -> None:
    window = main_window
    assert window._job_dashboard.delete_shortcut.key() == QKeySequence(
        QKeySequence.StandardKey.Delete
    )
    assert window._job_dashboard.backspace_shortcut.key() == QKeySequence(Qt.Key.Key_Backspace)
    # Bound on the dock, so they also work while its header strip's controls have focus.
    assert window._job_dashboard.delete_shortcut.parent() is window._jobs_dock
    assert window._job_dashboard.backspace_shortcut.parent() is window._jobs_dock


def test_dashboard_confirmations_centre_on_the_main_window(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    parents: list[object] = []
    monkeypatch.setattr(
        workflow_table_utils,
        "confirm_destructive",
        lambda parent, *_args, **_kwargs: parents.append(parent) or False,
    )

    window._job_dashboard.confirm_cancel_and_dismiss(["job"], [])

    assert parents == [window]


@pytest.mark.parametrize(
    ("status", "expected_prompt"),
    [
        (
            "running",
            ("Cancel job", "Cancel job 'job_0_running'?", "", "Cancel job", "Don't cancel"),
        ),
        (
            "failed",
            (
                "Dismiss job",
                "Dismiss job 'job_0_failed' from the dashboard?",
                "The job stays in the project. Show it again with 'Show dismissed'.",
                "Dismiss job",
            ),
        ),
    ],
)
def test_dashboard_delete_key_refused_touches_nothing(
    dashboard_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status, expected_prompt
) -> None:
    window = dashboard_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "delete_refused.mufinder", "DeleteRefused")
    (job,) = _dashboard_with_jobs(window, service, doc, [status])
    prompts: list[tuple[str, ...]] = []
    monkeypatch.setattr(
        workflow_table_utils,
        "confirm_destructive",
        lambda _parent, *prompt: prompts.append(prompt) or False,
    )
    touched: list[str] = []
    monkeypatch.setattr(window._jobs, "cancel_jobs", lambda *_a, **_k: touched.append("cancel"))

    window._job_dashboard.delete_selected()

    assert prompts == [expected_prompt]
    assert touched == []
    assert job.dismissed_at is None
    window.close()


def test_dashboard_delete_key_with_nothing_selected_asks_nothing(
    dashboard_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = dashboard_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "delete_none.mufinder", "DeleteNone")
    add_dashboard_job(service, doc, "j0", "failed")
    window._document = doc
    window._refresh_jobs_table()
    monkeypatch.setattr(
        workflow_table_utils,
        "confirm_destructive",
        lambda *_a, **_k: pytest.fail("nothing is selected, so nothing to ask"),
    )

    window._job_dashboard.delete_selected()
    window.close()


def _dashboard_row_widgets(window, row):
    """Snapshot the cell widgets + items for a dashboard row (identity checks)."""
    return {
        "label": window._job_dashboard.table.item(row, window._job_dashboard.LABEL_COLUMN),
        "status": window._job_dashboard.table.item(row, window._job_dashboard.STATUS_COLUMN),
        "run": run_button(window, row),
        "look": look_button(window, row),
        "dismiss": dismiss_button(window, row),
    }


def test_dashboard_reconcile_reuses_widgets_when_jobs_unchanged(
    dashboard_window, tmp_path: Path
) -> None:
    """Two consecutive refreshes with the same jobs must reuse every cell widget."""
    window = dashboard_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "reconcile_reuse.mufinder", "ReconcileReuse")
    add_dashboard_job(service, doc, "r0", "running")
    add_dashboard_job(service, doc, "r1", "failed")
    window._document = doc

    window._refresh_jobs_table()
    before = [
        _dashboard_row_widgets(window, row) for row in range(window._job_dashboard.table.rowCount())
    ]
    assert len(before) == 2

    window._refresh_jobs_table()
    after = [
        _dashboard_row_widgets(window, row) for row in range(window._job_dashboard.table.rowCount())
    ]
    assert len(after) == 2

    # Every item and every button is the identical object after re-refresh.
    for row_before, row_after in zip(before, after, strict=True):
        for key in row_before:
            assert row_before[key] is row_after[key], f"row widget {key} was recreated"
    window.close()


def test_dashboard_reconcile_status_change_updates_in_place(
    dashboard_window, tmp_path: Path
) -> None:
    """A status change updates the status cell + action button without widget churn."""
    window = dashboard_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "reconcile_status.mufinder", "ReconcileStatus")
    job = add_dashboard_job(service, doc, "s0", "running")
    window._document = doc

    window._refresh_jobs_table()
    before = _dashboard_row_widgets(window, 0)
    assert before["status"].text() == "running"
    assert row_actions(window) == ("Cancel", "", "")

    job.status = JobStatus.ENDED
    job.end_reason = EndReason.UNKNOWN
    window._refresh_jobs_table()
    after = _dashboard_row_widgets(window, 0)

    # Same widget objects, updated text.
    for key in before:
        assert before[key] is after[key], f"row widget {key} was recreated on status change"
    assert after["status"].text() == "failed"
    assert row_actions(window) == ("Resubmit…", "Inspect…", "✕")
    window.close()


def test_dashboard_reconcile_remove_job_removes_only_its_row(
    dashboard_window, tmp_path: Path
) -> None:
    """Dismissing a job removes exactly its row; the surviving row keeps its widgets."""
    window = dashboard_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "reconcile_remove.mufinder", "ReconcileRemove")
    job0 = add_dashboard_job(service, doc, "x0", "failed")
    add_dashboard_job(service, doc, "x1", "running")
    window._document = doc

    window._refresh_jobs_table()
    assert window._job_dashboard.table.rowCount() == 2
    # Capture the surviving (running) row's widgets before removal.
    survivor_before = _dashboard_row_widgets(window, 1)

    job0.dismissed_at = utc_now_for_test()
    window._refresh_jobs_table()

    assert window._job_dashboard.table.rowCount() == 1
    remaining_id = window._job_dashboard.table.item(0, window._job_dashboard.LABEL_COLUMN).data(
        Qt.ItemDataRole.UserRole
    )
    assert remaining_id != str(job0.id)
    # The survivor's widgets are preserved (moved up to row 0 identity intact).
    survivor_after = _dashboard_row_widgets(window, 0)
    for key in survivor_before:
        assert survivor_before[key] is survivor_after[key], f"survivor widget {key} was recreated"
    window.close()


def test_dashboard_reconcile_add_job_inserts_row_preserving_others(
    dashboard_window, tmp_path: Path
) -> None:
    """Adding a job appends a row; existing rows keep their widgets."""
    window = dashboard_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "reconcile_add.mufinder", "ReconcileAdd")
    add_dashboard_job(service, doc, "a0", "running")
    window._document = doc

    window._refresh_jobs_table()
    assert window._job_dashboard.table.rowCount() == 1
    first_before = _dashboard_row_widgets(window, 0)

    new_job = add_dashboard_job(service, doc, "a1", "failed")
    window._refresh_jobs_table()

    assert window._job_dashboard.table.rowCount() == 2
    first_after = _dashboard_row_widgets(window, 0)
    for key in first_before:
        assert first_before[key] is first_after[key], (
            f"existing widget {key} was recreated on insert"
        )
    # New job landed in the appended row (document iteration order).
    assert window._job_dashboard.table.item(1, window._job_dashboard.LABEL_COLUMN).data(
        Qt.ItemDataRole.UserRole
    ) == str(new_job.id)
    window.close()


def test_dashboard_reconcile_button_dispatches_correct_job_id_after_churn(
    dashboard_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After several reconciliations, a button still dispatches its own job id."""
    window = dashboard_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "reconcile_closure.mufinder", "ReconcileClosure")
    job0 = add_dashboard_job(service, doc, "c0", "cancelled")
    job1 = add_dashboard_job(service, doc, "c1", "cancelled")
    window._document = doc
    give_jobs_rows(window, monkeypatch)

    resubmitted: list[list[object]] = []
    monkeypatch.setattr(
        window._jobs, "_on_resubmit_from_dashboard", lambda ids: resubmitted.append(list(ids))
    )

    window._refresh_jobs_table()
    # Churn: remove job0 (dismiss), refresh, re-add nothing but refresh again.
    job0.dismissed_at = utc_now_for_test()
    window._refresh_jobs_table()
    job0.dismissed_at = None
    window._refresh_jobs_table()  # job0 comes back (fresh row/closure)

    # Locate each job's action button by id and click it — must dispatch that job.
    run_button(window, job_row(window, job1.id)).click()
    run_button(window, job_row(window, job0.id)).click()

    assert resubmitted == [[job1.id], [job0.id]]
    window.close()


def utc_now_for_test():
    from datetime import datetime

    return datetime.now(UTC)


def test_main_window_dashboard_scope_prompt_cancel_does_nothing(
    dashboard_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = dashboard_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "snap_scope_cancel.mufinder", "SnapScopeCancel")
    for label in ("j0", "j1"):
        job = service.add_job(
            doc,
            label=label,
            workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
        )
        job.status = JobStatus.ACTIVE
        job.activity = JobActivity.RUNNING
    window._document = doc
    cancelled: list[list[object]] = []
    monkeypatch.setattr(
        window._jobs, "_on_cancel_from_dashboard", lambda ids: cancelled.append(list(ids))
    )
    asked: list[tuple[str, str]] = []
    monkeypatch.setattr(
        selection_snapshot_module,
        "ask_selection_scope",
        lambda _parent, title, body, *a, **_kw: (
            asked.append((title, body)) or SelectionScope.CANCEL
        ),
    )
    window._refresh_jobs_table()

    cancel_btn = run_button(window, 0)
    cancel_btn.selection_snapshot_rows = (0, 1)
    cancel_btn.clicked.emit()

    assert asked == [("Apply to selected jobs?", "Cancel all 2 selected jobs?")]
    assert cancelled == []
    window.close()


@pytest.mark.parametrize(
    ("kind", "statuses", "button_of", "handler", "safe"),
    [
        # A queued job is not running, so the safe answer says what it does
        # whatever state the jobs are in; it is not "Cancel", the action's own word.
        ("cancel", ["queued", "running"], run_button, "_on_cancel_from_dashboard", "Don't cancel"),
        (
            "cancel",
            ["submitting", "retrieving"],
            run_button,
            "_on_cancel_from_dashboard",
            "Don't cancel",
        ),
        ("dismiss", ["failed", "failed"], dismiss_button, "_on_dismiss_from_dashboard", "Cancel"),
    ],
)
@pytest.mark.parametrize(
    ("answer", "acts_on"),
    [
        ({"key": Qt.Key.Key_Return}, None),
        ({"key": Qt.Key.Key_Escape}, None),
        ({"click": "safe"}, None),
        ({"click": "All 2 selected jobs"}, "all"),
        ({"click": "This job only"}, "clicked"),
    ],
)
def test_main_window_dashboard_destructive_prompt_defaults_to_the_safe_answer(
    dashboard_window,
    tmp_path: Path,
    monkeypatch,
    kind,
    statuses,
    button_of,
    handler,
    safe,
    answer,
    acts_on,
) -> None:
    # Cancelling and dismissing act at once, and on a multi-row selection the
    # three-way prompt is their only confirmation: Enter and Escape answer the
    # safe button, which acts on nothing.
    window = dashboard_window
    acted: list[set[object]] = []
    monkeypatch.setattr(window._jobs, handler, lambda ids: acted.append(set(ids)))
    jobs = _shown_dashboard(window, tmp_path, statuses)
    try:
        clicked = jobs[0] if job_row(window, jobs[0].id) == 0 else jobs[1]
        select_table_rows(window._job_dashboard.table, (0, 1))

        if answer.get("click") == "safe":
            answer = {"click": safe}
        seen = answer_next_message_box(**answer)
        QTest.mouseClick(button_of(window, 0), Qt.MouseButton.LeftButton)

        expected = {
            None: [],
            "all": [{job.id for job in jobs}],
            "clicked": [{clicked.id}],
        }[acts_on]
        assert "missing" not in seen
        assert acted == expected
        assert sorted(seen["buttons"]) == sorted(["All 2 selected jobs", "This job only", safe])
        assert seen["default"] == safe
        assert seen["escape"] == safe
    finally:
        window.hide()


@pytest.mark.parametrize("status", ["queued", "running"])
@pytest.mark.parametrize(
    "answer", [{"key": Qt.Key.Key_Return}, {"key": Qt.Key.Key_Escape}, {"click": "Don't cancel"}]
)
def test_main_window_dashboard_single_cancel_prompt_safe_answer_cancels_nothing(
    dashboard_window, tmp_path: Path, monkeypatch, status, answer
) -> None:
    # One job's Cancel asks "Cancel job 'j0'?"; its safe answer is not a second "Cancel".
    window = dashboard_window
    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", _real_confirm_destructive)
    cancelled: list[list[object]] = []
    monkeypatch.setattr(
        window._jobs, "_on_cancel_from_dashboard", lambda ids: cancelled.append(list(ids))
    )
    _shown_dashboard(window, tmp_path, [status])
    try:
        select_table_rows(window._job_dashboard.table, (0,))

        seen = answer_next_message_box(**answer)
        QTest.mouseClick(run_button(window, 0), Qt.MouseButton.LeftButton)

        assert "missing" not in seen
        assert cancelled == []
        assert seen["text"] == "Cancel job 'j0'?"
        assert sorted(seen["buttons"]) == ["Cancel job", "Don't cancel"]
        assert seen["default"] == "Don't cancel"
        assert seen["escape"] == "Don't cancel"
    finally:
        window.hide()


def test_main_window_dashboard_menu_cancel_of_several_jobs_safe_answer_cancels_nothing(
    dashboard_window, tmp_path: Path, monkeypatch
) -> None:
    window = dashboard_window
    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", _real_confirm_destructive)
    cancelled: list[list[object]] = []
    monkeypatch.setattr(
        window._jobs, "_on_cancel_from_dashboard", lambda ids: cancelled.append(list(ids))
    )
    jobs = _shown_dashboard(window, tmp_path, ["queued", "running"])
    try:
        seen = answer_next_message_box(key=Qt.Key.Key_Escape)
        window._job_dashboard.run_menu_action("cancel", [job.id for job in jobs])

        assert cancelled == []
        assert seen["text"] == "Cancel 2 jobs?"
        assert sorted(seen["buttons"]) == ["Cancel 2 jobs", "Don't cancel"]
        assert seen["default"] == "Don't cancel"
        assert seen["escape"] == "Don't cancel"
    finally:
        window.hide()


def test_main_window_dashboard_resubmit_prompt_keeps_all_selected_as_default(
    dashboard_window, tmp_path: Path, monkeypatch
) -> None:
    # Resubmitting removes and cancels nothing, so Enter still acts on the selection.
    window = dashboard_window
    acted: list[set[object]] = []
    give_jobs_rows(window, monkeypatch)
    monkeypatch.setattr(
        window._jobs, "_on_resubmit_from_dashboard", lambda ids: acted.append(set(ids))
    )
    jobs = _shown_dashboard(window, tmp_path, ["failed", "failed"])
    try:
        select_table_rows(window._job_dashboard.table, (0, 1))

        seen = answer_next_message_box(key=Qt.Key.Key_Return)
        QTest.mouseClick(run_button(window, 0), Qt.MouseButton.LeftButton)

        assert acted == [{job.id for job in jobs}]
        assert seen["default"] == "All 2 selected jobs"
        assert seen["escape"] == "Cancel"
    finally:
        window.hide()


def test_main_window_dashboard_single_row_cancel_button_is_confirmed(
    dashboard_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = dashboard_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "single_cancel.mufinder", "Single")
    job = add_dashboard_job(service, doc, "j0", "running")
    window._document = doc
    acted: list[list[object]] = []
    monkeypatch.setattr(
        window._jobs, "_on_cancel_from_dashboard", lambda ids: acted.append(list(ids))
    )
    prompts: list[tuple[str, ...]] = []
    answers = [False, True]
    monkeypatch.setattr(
        workflow_table_utils,
        "confirm_destructive",
        lambda _parent, *prompt: prompts.append(prompt) or answers.pop(0),
    )
    window._refresh_jobs_table()

    button = run_button(window)
    button.selection_snapshot_rows = (0,)
    button.clicked.emit()
    assert acted == []

    button.selection_snapshot_rows = (0,)
    button.clicked.emit()
    assert acted == [[job.id]]
    assert prompts[0] == ("Cancel job", "Cancel job 'j0'?", "", "Cancel job", "Don't cancel")
    window.close()


def test_main_window_dashboard_dismiss_button_is_confirmed_on_its_own_row(
    dashboard_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = dashboard_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "single_dismiss.mufinder", "Single")
    job = add_dashboard_job(service, doc, "j0", "failed")
    window._document = doc
    acted: list[list[object]] = []
    monkeypatch.setattr(
        window._jobs, "_on_dismiss_from_dashboard", lambda ids: acted.append(list(ids))
    )
    prompts: list[tuple[str, ...]] = []
    answers = [False, True]
    monkeypatch.setattr(
        workflow_table_utils,
        "confirm_destructive",
        lambda _parent, *prompt: prompts.append(prompt) or answers.pop(0),
    )
    window._refresh_jobs_table()

    dismiss_button(window).selection_snapshot_rows = (0,)
    dismiss_button(window).click()
    assert acted == []

    dismiss_button(window).selection_snapshot_rows = (0,)
    dismiss_button(window).click()
    assert acted == [[job.id]]
    assert prompts[0] == (
        "Dismiss job",
        "Dismiss job 'j0' from the dashboard?",
        "The job stays in the project. Show it again with 'Show dismissed'.",
        "Dismiss job",
    )
    window.close()


def test_main_window_dashboard_multi_row_cancel_is_confirmed_by_the_scope_prompt_alone(
    dashboard_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, confirmed_destructive_actions
) -> None:
    window = dashboard_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "multi_cancel.mufinder", "MultiCancel")
    jobs = []
    for label in ("j0", "j1"):
        job = service.add_job(
            doc,
            label=label,
            workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
        )
        job.status = JobStatus.ACTIVE
        job.activity = JobActivity.RUNNING
        jobs.append(job)
    window._document = doc
    cancelled: list[list[object]] = []
    monkeypatch.setattr(
        window._jobs, "_on_cancel_from_dashboard", lambda ids: cancelled.append(list(ids))
    )
    monkeypatch.setattr(
        selection_snapshot_module,
        "ask_selection_scope",
        lambda *a, **kw: SelectionScope.ALL_SELECTED,
    )
    window._refresh_jobs_table()

    button = run_button(window, 0)
    button.selection_snapshot_rows = (0, 1)
    button.clicked.emit()

    assert [set(ids) for ids in cancelled] == [{job.id for job in jobs}]
    assert confirmed_destructive_actions == []
    window.close()


def _dashboard_window_with_statuses(
    tmp_path: Path, name: str, statuses, *, use_main_window: bool = False
):
    window = (
        MainWindow()
        if use_main_window
        else standalone_jobs_controller(tmp_path, create_document=False)
    )
    service = ProjectService()
    doc = service.create_project(tmp_path / f"{name}.mufinder", name)
    jobs = []
    for index, status in enumerate(statuses):
        job = service.add_job(
            doc,
            label=f"j{index}",
            workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
        )
        set_job_state(job, status)
        jobs.append(job)
    window._document = doc
    window._refresh_jobs_table()
    return window, jobs


def _select_dashboard_rows(window, rows) -> None:
    selection_model = window._job_dashboard.table.selectionModel()
    selection_model.clearSelection()
    for row in rows:
        selection_model.select(
            window._job_dashboard.table.model().index(row, 0),
            QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows,
        )


def test_main_window_dashboard_hint_appears_only_for_a_multi_row_selection(
    qapp, tmp_path: Path
) -> None:
    window, _jobs = _dashboard_window_with_statuses(
        tmp_path, "hint", ["failed", "failed", "running"], use_main_window=True
    )
    hint = window._job_dashboard.selection_hint
    dock = window.findChild(QDockWidget, "jobDashboardDock")
    assert window._job_dashboard.table.parent() is dock.widget()
    assert dock.titleBarWidget().isAncestorOf(hint)
    assert hint.isHidden()

    _select_dashboard_rows(window, [0])
    assert hint.isHidden()

    _select_dashboard_rows(window, [0, 1])
    assert not hint.isHidden()
    assert hint.text() == "2 selected \u00b7 row actions apply to all selected"
    prop = workflow_table_utils.MULTI_ROW_TARGET_PROPERTY
    for button_at in (look_button, dismiss_button):
        assert bool(button_at(window, 0).property(prop)) is True
    assert bool(run_button(window, 2).property(prop)) is False

    _select_dashboard_rows(window, [])
    assert hint.isHidden()
    window.close()


def test_main_window_dashboard_menu_acts_on_the_eligible_selected_jobs(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window, (running, failed, cancelled_job) = _dashboard_window_with_statuses(
        tmp_path, "menu", ["running", "failed", "cancelled"]
    )
    give_jobs_rows(window, monkeypatch)
    calls: list[tuple[str, list[object]]] = []
    for kind, handler in (
        ("resubmit", "_on_resubmit_from_dashboard"),
        ("inspect", "_on_inspect_failed_from_dashboard"),
    ):
        monkeypatch.setattr(window._jobs, handler, lambda ids, k=kind: calls.append((k, list(ids))))
    _select_dashboard_rows(window, [0, 1, 2])

    menu = open_context_menu(window, monkeypatch)

    # Entries that apply to only some of the three selected jobs say how many.
    assert [action.text for action in menu.actions] == [
        "Cancel (1 of 3)",
        "Inspect… (1 of 3)",
        "Check now",
        "Resubmit… (2 of 3)",
        "Dismiss (2 of 3)",
        "Open in Cutoff Energy",
    ]
    assert menu.separators_before == [5]
    assert {action.text for action in menu.actions if not action.enabled} == {"Check now"}

    menu.action("Resubmit… (2 of 3)").triggered.emit()
    menu.action("Inspect… (1 of 3)").triggered.emit()
    assert calls == [
        ("resubmit", [failed.id, cancelled_job.id]),
        ("inspect", [failed.id]),
    ]
    window.close()


def test_main_window_dashboard_menu_confirms_cancel_and_dismiss(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window, (running, failed) = _dashboard_window_with_statuses(
        tmp_path, "menu_confirm", ["running", "failed"]
    )
    calls: list[tuple[str, list[object]]] = []
    monkeypatch.setattr(
        window._jobs, "_on_cancel_from_dashboard", lambda ids: calls.append(("cancel", list(ids)))
    )
    monkeypatch.setattr(
        window._jobs, "_on_dismiss_from_dashboard", lambda ids: calls.append(("dismiss", list(ids)))
    )
    prompts: list[tuple[str, ...]] = []
    answers = [False, True, True]
    monkeypatch.setattr(
        workflow_table_utils,
        "confirm_destructive",
        lambda _parent, *prompt: prompts.append(prompt) or answers.pop(0),
    )
    _select_dashboard_rows(window, [0, 1])
    menu = open_context_menu(window, monkeypatch)

    menu.action("Cancel (1 of 2)").triggered.emit()
    assert calls == []
    menu.action("Cancel (1 of 2)").triggered.emit()
    menu.action("Dismiss (1 of 2)").triggered.emit()

    assert calls == [("cancel", [running.id]), ("dismiss", [failed.id])]
    assert prompts[0] == ("Cancel job", "Cancel job 'j0'?", "", "Cancel job", "Don't cancel")
    assert prompts[2][1] == "Dismiss job 'j1' from the dashboard?"
    window.close()


def test_main_window_dashboard_menu_selects_the_clicked_row(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window, _jobs = _dashboard_window_with_statuses(
        tmp_path, "menu_select", ["failed", "failed", "failed"]
    )
    _select_dashboard_rows(window, [0, 1])

    menu = open_context_menu(window, monkeypatch, row=2)

    selected = sorted(
        index.row() for index in window._job_dashboard.table.selectionModel().selectedRows()
    )
    assert selected == [2]
    # Records are not deleted from the dashboard.
    assert not any("Delete" in action.text for action in menu.actions)
    window.close()


def test_main_window_dashboard_menu_opens_a_shared_stage_only(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window, (first, second) = _dashboard_window_with_statuses(
        tmp_path, "menu_open", ["failed", "failed"]
    )
    opened: list[list[object]] = []
    monkeypatch.setattr(
        window, "_on_open_in_stage_from_dashboard", lambda ids: opened.append(list(ids))
    )
    _select_dashboard_rows(window, [0, 1])

    open_context_menu(window, monkeypatch).action("Open in Cutoff Energy").triggered.emit()
    assert opened == [[first.id, second.id]]

    second.workflow_stage = main_window_module.WorkflowStage.UEP
    window._refresh_jobs_table()
    _select_dashboard_rows(window, [0, 1])
    action = open_context_menu(window, monkeypatch).action("Open in stage")
    assert action.enabled is False
    assert action.tooltip
    window.close()


def test_main_window_dashboard_menu_offers_resubmit_only_for_jobs_with_a_row(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window, (with_row, rowless) = _dashboard_window_with_statuses(
        tmp_path, "menu_rows", ["failed", "stopped"]
    )
    monkeypatch.setattr(window._jobs, "can_resubmit", lambda job: job is with_row)
    resubmitted: list[list[object]] = []
    monkeypatch.setattr(
        window._jobs, "_on_resubmit_from_dashboard", lambda ids: resubmitted.append(list(ids))
    )
    _select_dashboard_rows(window, [0, 1])

    open_context_menu(window, monkeypatch).action("Resubmit… (1 of 2)").triggered.emit()

    assert resubmitted == [[with_row.id]]
    assert row_actions(window, 1)[0] == "Resubmit…"
    assert not run_button(window, 1).isEnabled()
    window.close()


@pytest.mark.parametrize(
    ("statuses", "rows", "reason"),
    [
        (["running", "failed"], [0], "The selected job is running."),
        (["queued", "running"], [0, 1], "Every selected job is queued or running."),
        (
            ["failed", "running"],
            [0],
            "The selected job is imported or has no workflow row on show.",
        ),
        (
            ["failed", "stopped"],
            [0, 1],
            "Every selected job is imported or has no workflow row on show.",
        ),
        (
            ["running", "failed"],
            [0, 1],
            "Every selected job is in progress, imported or has no workflow row on show.",
        ),
    ],
)
def test_main_window_dashboard_menu_says_why_resubmit_applies_to_no_selected_job(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, statuses, rows, reason
) -> None:
    window, _jobs = _dashboard_window_with_statuses(tmp_path, "menu_reasons", statuses)
    monkeypatch.setattr(window._jobs, "can_resubmit", lambda _job: False)
    _select_dashboard_rows(window, rows)

    menu = open_context_menu(window, monkeypatch, rows[0])

    action = menu.action("Resubmit…")
    assert (action.enabled, action.tooltip) == (False, reason)
    assert menu.tooltips_visible
    window.close()


def test_main_window_dashboard_menu_resubmit_has_no_reason_while_it_applies(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window, (failed, _running) = _dashboard_window_with_statuses(
        tmp_path, "menu_no_reason", ["failed", "running"]
    )
    monkeypatch.setattr(window._jobs, "can_resubmit", lambda job: job is failed)
    _select_dashboard_rows(window, [0, 1])

    action = open_context_menu(window, monkeypatch).action("Resubmit… (1 of 2)")

    assert (action.enabled, action.tooltip) == (True, "")
    window.close()


_DASHBOARD_SCALE_ROWS = 300


def _add_scaled_dashboard_jobs(service, doc, *, now, count=_DASHBOARD_SCALE_ROWS):
    """Fill ``doc`` with ``count`` cluster jobs: running, queued, failed, stopped, running..."""

    statuses = (
        "running",
        "queued",
        "failed",
        "stopped",
        "running",
    )
    jobs = []
    for index in range(count):
        job = add_dashboard_job(service, doc, f"scaled_{index:03d}", statuses[index % 5])
        job.execution_target = "SCARF"
        job.remote_job_id = str(5_000_000 + index)
        job.num_processes = 64
        job.started_at = now - timedelta(hours=1)
        job.last_checked_at = now - timedelta(minutes=1)
        jobs.append(job)
    return jobs


def _record_dashboard_cell_writes(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, int, int]]:
    """Record every text, brush and tooltip write to a table item as ``(kind, row, column)``."""

    writes: list[tuple[str, int, int]] = []
    for name in ("setText", "setForeground", "setToolTip"):
        original = getattr(QTableWidgetItem, name)

        def recorder(item, value, _original=original, _name=name):
            writes.append((_name, item.row(), item.column()))
            return _original(item, value)

        monkeypatch.setattr(QTableWidgetItem, name, recorder)
    return writes


def _freeze_dashboard_clock(monkeypatch: pytest.MonkeyPatch, moment: datetime) -> None:
    monkeypatch.setattr(job_dashboard_module, "utc_now", lambda: moment)


def _rows_in_jobs_viewport(window) -> set[int]:
    table = window._job_dashboard.table
    viewport = table.viewport().rect()
    return {
        row
        for row in range(table.rowCount())
        if viewport.intersects(table.visualRect(table.model().index(row, 0)))
    }


def test_dashboard_refresh_with_no_job_changes_writes_no_cells(
    dashboard_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At 300 rows a refresh with nothing changed sets no text, brush or tooltip."""

    window = dashboard_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "scaled_refresh.mufinder", "ScaledRefresh")
    now = datetime(2026, 4, 20, 16, 0, 0, tzinfo=UTC)
    _freeze_dashboard_clock(monkeypatch, now)
    _add_scaled_dashboard_jobs(service, doc, now=now)
    window._document = doc
    window._refresh_jobs_table()
    assert window._job_dashboard.table.rowCount() == _DASHBOARD_SCALE_ROWS

    writes = _record_dashboard_cell_writes(monkeypatch)
    window._refresh_jobs_table()

    assert writes == []


def test_dashboard_runtime_tick_writes_only_visible_active_rows_that_changed(
    main_window, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The 1 s tick touches only the runtime cells of running rows in the viewport."""

    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "scaled_tick.mufinder", "ScaledTick")
    now = datetime(2026, 4, 20, 16, 0, 0, tzinfo=UTC)
    _freeze_dashboard_clock(monkeypatch, now)
    _add_scaled_dashboard_jobs(service, doc, now=now)
    window._document = doc
    window._sync_project_panels()
    window.resize(1400, 900)
    window.show()
    try:
        qapp.processEvents()
        window._refresh_jobs_table()
        window._job_tray.set_collapsed(False)
        qapp.processEvents()

        writes = _record_dashboard_cell_writes(monkeypatch)
        window._job_dashboard.refresh_runtime_cells()
        assert writes == [], "an unchanged runtime must not be rewritten"

        job_by_row = {
            row: doc.jobs[
                window._job_dashboard.row_job_id(window._job_dashboard.table.item(row, 0))
            ]
            for row in range(window._job_dashboard.table.rowCount())
        }
        for scroll_to_bottom in (False, True):
            if scroll_to_bottom:
                window._job_dashboard.table.scrollToBottom()
                qapp.processEvents()
            visible = _rows_in_jobs_viewport(window)
            expected = {row for row in visible if job_status_word(job_by_row[row]) == "running"}
            assert expected, "the viewport must show at least one running row"
            assert len(visible) < _DASHBOARD_SCALE_ROWS

            now += timedelta(seconds=1)
            _freeze_dashboard_clock(monkeypatch, now)
            writes.clear()
            window._job_dashboard.refresh_runtime_cells()

            assert {kind for kind, _row, _column in writes} == {"setText"}
            assert {column for _kind, _row, column in writes} == {
                window._job_dashboard.RUNTIME_COLUMN
            }
            assert sorted(row for _kind, row, _column in writes) == sorted(expected)

        assert window._job_dashboard.runtime_timer.isActive() is True
    finally:
        # Hidden, the window closes at teardown without the save prompt.
        window.hide()


def test_dashboard_columns_are_sized_once_not_per_cell(
    dashboard_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No column re-measures itself per cell change; the runtime column still widens."""

    window = dashboard_window
    header = window._job_dashboard.table.horizontalHeader()
    assert all(
        header.sectionResizeMode(column) != QHeaderView.ResizeMode.ResizeToContents
        for column in range(window._job_dashboard.table.columnCount())
    )

    service = ProjectService()
    doc = service.create_project(tmp_path / "runtime_width.mufinder", "RuntimeWidth")
    now = datetime(2026, 4, 20, 16, 0, 0, tzinfo=UTC)
    _freeze_dashboard_clock(monkeypatch, now)
    job = add_dashboard_job(service, doc, "long_runner", "running")
    job.started_at = now - timedelta(hours=9999, minutes=59, seconds=59)
    window._document = doc
    window._refresh_jobs_table()
    runtime_item = window._job_dashboard.table.item(0, window._job_dashboard.RUNTIME_COLUMN)
    assert runtime_item.text() == "9999:59:59"
    width_before = window._job_dashboard.table.columnWidth(window._job_dashboard.RUNTIME_COLUMN)

    _freeze_dashboard_clock(monkeypatch, now + timedelta(seconds=1))
    window._job_dashboard.refresh_runtime_cells()

    assert runtime_item.text() == "10000:00:00"
    width_grown = window._job_dashboard.table.columnWidth(window._job_dashboard.RUNTIME_COLUMN)
    assert width_grown > width_before

    # A refresh that shortens the text fits the column back down.
    job.started_at = now
    window._refresh_jobs_table()

    assert runtime_item.text() == "00:01"
    assert (
        window._job_dashboard.table.columnWidth(window._job_dashboard.RUNTIME_COLUMN) < width_grown
    )


def _standalone_dashboard(doc, *, width: int) -> JobDashboard:
    """A shown Job Dashboard on its own, ``width`` wide, reading ``doc``."""

    dashboard = JobDashboard(
        JobDashboardDeps(
            document=lambda: doc,
            staleness=lambda _job, _now: None,
            job_rows=lambda: SimpleNamespace(
                can_resubmit=lambda _job: True,
                answering_rows_once=nullcontext,
                memory_field=lambda _job: "",
            ),
            dialog_parent=lambda: None,
        ),
        JobProgressMonitor(
            local_output_paths=lambda _job: (), request_remote_progress=lambda _ids: None
        ),
    )
    dashboard.resize(width, 400)
    dashboard.show()
    return dashboard


def _settle() -> None:
    for _ in range(3):
        QCoreApplication.processEvents()


def _content_width(table, column: int) -> int:
    return max(table.horizontalHeader().sectionSizeHint(column), table.sizeHintForColumn(column))


@pytest.mark.parametrize("width", [1280, 1600])
@pytest.mark.parametrize("long_reason", [False, True])
def test_dashboard_columns_fit_their_contents_and_share_the_spare_width(
    designed_text_scale, tmp_path: Path, width: int, long_reason: bool
) -> None:
    service = ProjectService()
    doc = service.create_project(tmp_path / "columns.mufinder", "Columns")
    local = add_dashboard_job(service, doc, "Sweep_1_ecut_300", "failed")
    local.error_message = (
        "SCF did not converge in 100 cycles, " * 8
        if long_reason
        else "SCF did not converge in 100 cycles"
    )
    with_id = add_dashboard_job(service, doc, "Mu-3", "running")
    with_id.execution_target, with_id.remote_job_id = "SCARF", "4127731"
    without_id = add_dashboard_job(service, doc, "F-mu-F start, 2x2x2 cell", "queued")
    without_id.execution_target = "Redwood"
    dashboard = _standalone_dashboard(doc, width=width)
    table = dashboard.table
    try:
        dashboard.refresh()
        _settle()

        headers = [table.horizontalHeaderItem(c).text() for c in range(table.columnCount())]
        assert headers == [
            "Job",
            "Stage",
            "Status",
            "Where",
            "Job ID",
            "Runtime",
            "Cores",
            "Action",
        ]
        cells = [
            (
                table.item(row, dashboard.WHERE_COLUMN).text(),
                table.item(row, dashboard.JOB_ID_COLUMN).text(),
            )
            for row in range(3)
        ]
        assert cells == [("local", ""), ("SCARF", "4127731"), ("Redwood", "")]

        # A column wider than the window scrolls by pixels, so its end can be reached.
        assert table.horizontalScrollMode() == QAbstractItemView.ScrollMode.ScrollPerPixel
        widths = [table.columnWidth(column) for column in range(table.columnCount())]
        # The columns fill the viewport, with nothing to scroll.
        assert sum(widths) == table.viewport().width()
        status = dashboard.STATUS_COLUMN
        for column, column_width in enumerate(widths):
            if column != status or not long_reason:
                assert column_width >= _content_width(table, column), headers[column]
        # Job takes the largest share of the spare width.
        spare = {
            column: widths[column] - _content_width(table, column)
            for column in dashboard.FLEX_COLUMN_WEIGHTS
            if column != status
        }
        assert spare[dashboard.LABEL_COLUMN] > max(
            share for column, share in spare.items() if column != dashboard.LABEL_COLUMN
        )
        if long_reason:
            # A very long reason asks for no more than the cap, and is shortened.
            assert widths[status] < _content_width(table, status)
            assert widths[status] >= dashboard.STATUS_MAXIMUM_WIDTH
    finally:
        dashboard.close()


def test_tab_scrolls_a_row_button_out_of_sight_into_view(designed_text_scale, tmp_path):
    """A narrow dashboard scrolls sideways; Tab to a row's button brings the button into view."""

    service = ProjectService()
    doc = service.create_project(tmp_path / "narrow.mufinder", "Narrow")
    job = add_dashboard_job(service, doc, "x" * 57, "failed")
    job.error_message = "SCF did not converge in 100 cycles, " * 8
    dashboard = _standalone_dashboard(doc, width=900)
    table = dashboard.table
    try:
        dashboard.activateWindow()
        QTest.qWaitForWindowActive(dashboard)
        dashboard.refresh()
        _settle()
        table.setCurrentCell(0, dashboard.LABEL_COLUMN)
        table.setFocus(Qt.FocusReason.OtherFocusReason)
        _settle()
        assert table.horizontalScrollBar().value() == 0

        _press(Qt.Key.Key_Tab)
        _settle()

        cell = table.cellWidget(0, dashboard.ACTION_COLUMN)
        assert QApplication.focusWidget() is cell.row_controls[0]
        assert table.viewport().rect().contains(cell.geometry())
        assert [index.row() for index in table.selectionModel().selectedRows()] == [0]
    finally:
        dashboard.close()


def test_dashboard_measures_each_column_once_per_refresh_and_runtime_ticks_only_runtime(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three hundred rows: a refresh measures a column at most once, a tick only Runtime."""

    measured: list[int] = []
    measure = RowControlsTable.sizeHintForColumn

    def counting(table, column: int) -> int:
        measured.append(column)
        return measure(table, column)

    monkeypatch.setattr(RowControlsTable, "sizeHintForColumn", counting)
    service = ProjectService()
    doc = service.create_project(tmp_path / "many.mufinder", "Many")
    now = datetime(2026, 4, 20, 16, 0, 0, tzinfo=UTC)
    _freeze_dashboard_clock(monkeypatch, now)
    jobs = [add_dashboard_job(service, doc, f"job_{index}", "running") for index in range(300)]
    for index, job in enumerate(jobs):
        job.started_at = now - timedelta(minutes=59, seconds=59 - index % 2)
        if index % 2:
            job.execution_target, job.remote_job_id = "SCARF", str(4127000 + index)
    dashboard = _standalone_dashboard(doc, width=1280)
    try:
        _settle()
        measured.clear()
        dashboard.refresh()
        _settle()
        assert sorted(measured) == list(range(dashboard.table.columnCount()))

        measured.clear()
        dashboard.refresh()
        _settle()
        assert measured == []

        jobs[0].label = "renamed"
        measured.clear()
        dashboard.refresh()
        _settle()
        assert measured == [dashboard.LABEL_COLUMN]

        # A tick that lengthens the runtimes (59:59 → 1:00:00) measures only Runtime.
        _freeze_dashboard_clock(monkeypatch, now + timedelta(seconds=1))
        measured.clear()
        dashboard.refresh_runtime_cells()
        _settle()
        assert measured == [dashboard.RUNTIME_COLUMN]
    finally:
        dashboard.close()


def _dashboard_labels(window) -> list[str]:
    return [
        window._job_dashboard.table.item(row, window._job_dashboard.LABEL_COLUMN).text()
        for row in range(window._job_dashboard.table.rowCount())
    ]


def test_show_dismissed_brings_dismissed_jobs_back_greyed_with_their_actions(
    dashboard_window, tmp_path
):
    window = dashboard_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "show_dismissed.mufinder", "ShowDismissed")
    kept = add_dashboard_job(service, doc, "kept", "failed")
    hidden = orphaned_cluster_job(service, doc)
    service.dismiss_job(hidden)
    window._document = doc
    window._refresh_jobs_table()
    box = window._job_dashboard.show_dismissed_box

    assert box.text() == "Show dismissed"
    assert box.isChecked() is False
    assert _dashboard_labels(window) == [kept.label]

    box.setChecked(True)

    assert sorted(_dashboard_labels(window)) == sorted([kept.label, hidden.label])
    row = _dashboard_labels(window).index(hidden.label)
    label = window._job_dashboard.table.item(row, window._job_dashboard.LABEL_COLUMN)
    assert label.foreground() == muted_text_brush()
    assert label.toolTip().startswith("Dismissed ")
    kept_label = window._job_dashboard.table.item(
        _dashboard_labels(window).index(kept.label), window._job_dashboard.LABEL_COLUMN
    )
    assert kept_label.toolTip() == ""
    # A shown dismissed job keeps every action but Dismiss itself.
    assert window._job_dashboard.action_applies("inspect", hidden) is True
    assert window._job_dashboard.action_applies("dismiss", hidden) is False
    assert window._job_dashboard.action_applies("dismiss", kept) is True

    box.setChecked(False)

    assert _dashboard_labels(window) == [kept.label]
    window.close()


def test_a_dismissed_job_made_active_again_shows_without_show_dismissed(dashboard_window, tmp_path):
    window = dashboard_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "reappeared.mufinder", "Reappeared")
    job = orphaned_cluster_job(service, doc)
    service.dismiss_job(job)
    window._document = doc
    window._refresh_jobs_table()
    assert _dashboard_labels(window) == []

    service.mark_job_active(job, JobActivity.RETRIEVING)
    window._refresh_jobs_table()

    assert _dashboard_labels(window) == [job.label]
    window.close()


def test_show_dismissed_starts_unticked_in_each_project(main_window, tmp_path):
    window = main_window
    service = ProjectService()
    first = service.create_project(tmp_path / "first.mufinder", "First")
    hidden = orphaned_cluster_job(service, first)
    service.dismiss_job(hidden)
    service.save_project(first)
    second = service.create_project(tmp_path / "second.mufinder", "Second")
    other = orphaned_cluster_job(service, second, label="o1")
    service.dismiss_job(other)
    service.save_project(second)

    assert window.open_project(first.project_root)
    window._job_dashboard.show_dismissed_box.setChecked(True)
    assert _dashboard_labels(window) == [hidden.label]

    assert window.open_project(second.project_root)

    assert window._job_dashboard.show_dismissed_box.isChecked() is False
    assert _dashboard_labels(window) == []
    window.close()


def _add_job(service, doc, *, label: str):
    return service.add_job(
        doc,
        label=label,
        workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
        calc_type="castep_convergence_cutoff",
    )


def _status_item(window):
    return window._job_dashboard.table.item(0, window._job_dashboard.STATUS_COLUMN)


def test_format_relative_age_branches(qapp) -> None:
    now = datetime.now(UTC)
    assert JobDashboard.format_relative_age(None, now=now) == "—"
    assert JobDashboard.format_relative_age(now, now=now) == "just now"
    assert JobDashboard.format_relative_age(now - timedelta(minutes=3), now=now) == "3 min ago"
    assert JobDashboard.format_relative_age(now - timedelta(hours=5), now=now) == "5 hr ago"
    assert JobDashboard.format_relative_age(now - timedelta(days=1), now=now) == "1 day ago"
    assert JobDashboard.format_relative_age(now - timedelta(days=3), now=now) == "3 days ago"
    # Naive stamps are treated as UTC (older-build compatibility).
    naive = (now - timedelta(minutes=2)).replace(tzinfo=None)
    assert JobDashboard.format_relative_age(naive, now=now) == "2 min ago"


def test_status_tooltip_is_empty_without_metadata(qapp, tmp_path: Path) -> None:
    window = standalone_jobs_controller(tmp_path, create_document=False)
    service = ProjectService()
    doc = service.create_project(tmp_path / "nometa.mufinder", "NoMeta")
    job = _add_job(service, doc, label="cancelled")
    job.status = JobStatus.ENDED
    job.end_reason = EndReason.CANCELLED
    window._document = doc
    window._refresh_jobs_table()

    assert _status_item(window).toolTip() == ""
    assert _status_item(window).icon().isNull()
    window.close()


def test_status_tooltip_carries_the_last_check(qapp, tmp_path: Path) -> None:
    window = standalone_jobs_controller(tmp_path, create_document=False)
    service = ProjectService()
    doc = service.create_project(tmp_path / "meta.mufinder", "Meta")
    job = _add_job(service, doc, label="running")
    job.status = JobStatus.ACTIVE
    job.activity = JobActivity.RUNNING
    job.execution_target = "scarf"
    job.last_checked_at = datetime.now(UTC) - timedelta(minutes=2)
    job.last_status_source = "scheduler_poll"
    job.last_status_message = "scheduler reports RUNNING"
    window._document = doc
    job.remote_job_id = "4127731"
    # Connected to the job's cluster and checked recently, so the row is NOT stale.
    window._cluster_runner._connected = True
    window._cluster_runner._connected_cluster_name = "scarf"
    window._refresh_jobs_table()

    item = _status_item(window)
    assert item.text() == "running"
    # In words, not the stamp's raw source and the scheduler's state name.
    assert item.toolTip() == (
        "Last checked: 2 min ago, from the cluster's queue\n"
        "The scheduler reported the job as running."
    )
    assert item.icon().isNull()
    window.close()


def test_disconnected_active_cluster_job_gets_the_stale_icon(qapp, tmp_path: Path) -> None:
    window = standalone_jobs_controller(tmp_path, create_document=False)
    service = ProjectService()
    doc = service.create_project(tmp_path / "stale.mufinder", "Stale")
    job = _add_job(service, doc, label="queued")
    job.status = JobStatus.ACTIVE
    job.activity = JobActivity.QUEUED
    job.execution_target = "scarf"
    job.last_checked_at = datetime.now(UTC) - timedelta(minutes=1)
    window._document = doc
    # Cluster runner is NOT connected -> active cluster job is stale.
    window._cluster_runner._connected = False
    window._cluster_runner._connected_cluster_name = None
    window._refresh_jobs_table()

    item = _status_item(window)
    # The state reads as it always does: no amber text, no "stale" in the cell.
    assert item.text() == "queued"
    assert not item.icon().isNull()
    assert "Stale: cluster disconnected" in item.toolTip()

    # The row is updated in place: once the job is no longer stale its cell
    # drops the icon and the stale line.
    job.status = JobStatus.ENDED
    job.end_reason = EndReason.UNKNOWN
    window._refresh_jobs_table()

    assert _status_item(window) is item
    assert item.icon().isNull()
    assert "Stale" not in item.toolTip()
    window.close()


@pytest.mark.parametrize("charge_suffix", ["", " (positive muon)"])
def test_dashboard_blank_job_label_controls_are_named_row_n_and_refresh(
    qapp, tmp_path: Path, charge_suffix, monkeypatch
) -> None:
    window = standalone_jobs_controller(tmp_path, create_document=False)
    try:
        service = ProjectService()
        doc = service.create_project(tmp_path / "blank_job.mufinder", "BlankJob")
        first = _add_job(service, doc, label="First")
        first.status = JobStatus.ACTIVE
        first.activity = JobActivity.RUNNING
        second = _add_job(service, doc, label="")
        if charge_suffix:
            second.workflow_stage = WorkflowStage.MUON_RELAXATION
            second.calc_type = muon_relaxation_calc_type("positive_muon")
        second.status = JobStatus.ACTIVE
        second.activity = JobActivity.RUNNING
        window._document = doc
        window._refresh_jobs_table()

        # Dashboard orders newest-first; locate the blank row and ensure a named row sits above it.
        blank_row = next(
            row
            for row in range(window._job_dashboard.table.rowCount())
            if window._job_dashboard.job_id_at_row(row) == second.id
        )
        if blank_row == 0:
            first.created_at = second.created_at + timedelta(seconds=10)
            window._refresh_jobs_table()
            blank_row = 1

        cell = window._job_dashboard.table.cellWidget(
            blank_row, window._job_dashboard.ACTION_COLUMN
        )
        shown_names = [btn.accessibleName() for btn in cell.row_controls if not btn.isHidden()]
        actions = ["Cancel", "Inspect"] if charge_suffix else ["Cancel"]
        assert shown_names == [f"{action} row 2{charge_suffix}" for action in actions]

        # Removing the first job shifts the blank row to row 1 and refreshes its accessible name.
        doc.jobs.pop(first.id)
        window._refresh_jobs_table()

        cell = window._job_dashboard.table.cellWidget(0, window._job_dashboard.ACTION_COLUMN)
        shown_names = [btn.accessibleName() for btn in cell.row_controls if not btn.isHidden()]
        assert shown_names == [f"{action} row 1{charge_suffix}" for action in actions]
        if charge_suffix:
            prompts = []
            monkeypatch.setattr(
                workflow_table_utils,
                "confirm_destructive",
                lambda _parent, _title, text, *_args: prompts.append(text) or False,
            )
            run_button(window, 0).click()
            window._job_dashboard.run_menu_action("cancel", [second.id])
            window._job_dashboard.table.selectRow(0)
            window._job_dashboard.delete_selected()
            assert len(prompts) == 3
            assert all("row 1 (positive muon)" in text for text in prompts)
            assert second.label == ""
    finally:
        window.close()


def test_dashboard_blank_job_cancel_and_dismiss_confirmations_name_row_n(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = standalone_jobs_controller(tmp_path, create_document=False)
    try:
        service = ProjectService()
        doc = service.create_project(tmp_path / "blank_confirm.mufinder", "BlankConfirm")
        first = _add_job(service, doc, label="First")
        first.status = JobStatus.ACTIVE
        first.activity = JobActivity.RUNNING
        second = _add_job(service, doc, label="")
        second.status = JobStatus.ACTIVE
        second.activity = JobActivity.RUNNING
        first.created_at = second.created_at + timedelta(seconds=10)
        window._document = doc
        window._refresh_jobs_table()

        prompts: list[str] = []
        monkeypatch.setattr(
            workflow_table_utils,
            "confirm_destructive",
            lambda _parent, _title, text, *_args, **_kwargs: prompts.append(text) or False,
        )

        window._job_dashboard.run_menu_action("cancel", [second.id])
        assert prompts == ["Cancel job row 2?"]

        second.status = JobStatus.ENDED
        second.end_reason = EndReason.UNKNOWN
        window._refresh_jobs_table()

        window._job_dashboard.run_menu_action("dismiss", [second.id])
        assert prompts == ["Cancel job row 2?", "Dismiss job row 2 from the dashboard?"]
    finally:
        window.close()


def test_dashboard_status_with_detail_and_dismissed_label_colors_follow_theme(
    restore_app_theme, tmp_path: Path
) -> None:
    qapp = restore_app_theme
    window = standalone_jobs_controller(tmp_path, create_document=False)
    try:
        apply_theme(qapp, THEME_DARK)
        qapp.processEvents()
        service = ProjectService()
        doc = service.create_project(tmp_path / "theme_dashboard.mufinder", "ThemeDashboard")

        failed_job = _add_job(service, doc, label="failed_scf")
        failed_job.status = JobStatus.ENDED
        failed_job.end_reason = EndReason.CASTEP_ERROR
        failed_job.error_message = "SCF did not converge"

        running_job = _add_job(service, doc, label="active_run")
        running_job.status = JobStatus.ACTIVE
        running_job.activity = JobActivity.RUNNING

        dismissed_job = _add_job(service, doc, label="old_stopped")
        dismissed_job.status = JobStatus.ENDED
        dismissed_job.end_reason = EndReason.WALLTIME
        dismissed_job.dismissed_at = datetime(2026, 4, 20, 12, 0, 0, tzinfo=UTC)

        window._document = doc
        window._job_dashboard.show_dismissed_box.setChecked(True)
        window._refresh_jobs_table()
        qapp.processEvents()

        dashboard = window._job_dashboard
        failed_row = job_row(window, failed_job.id)
        running_row = job_row(window, running_job.id)
        dismissed_row = job_row(window, dismissed_job.id)

        failed_status_item = dashboard.table.item(failed_row, dashboard.STATUS_COLUMN)
        assert " · " in failed_status_item.text()

        for mode in (THEME_LIGHT, THEME_DARK):
            apply_theme(qapp, mode)
            qapp.processEvents()

            assert (
                dashboard.table.item(failed_row, dashboard.STATUS_COLUMN)
                .foreground()
                .color()
                .name()
                == status_brush("failed").color().name()
            )
            assert (
                dashboard.table.item(running_row, dashboard.STATUS_COLUMN)
                .foreground()
                .color()
                .name()
                == status_brush("running").color().name()
            )
            assert (
                dashboard.table.item(dismissed_row, dashboard.STATUS_COLUMN)
                .foreground()
                .color()
                .name()
                == status_brush("stopped").color().name()
            )
            assert (
                dashboard.table.item(dismissed_row, dashboard.LABEL_COLUMN)
                .foreground()
                .color()
                .name()
                == muted_text_brush().color().name()
            )
            assert (
                dashboard.table.item(failed_row, dashboard.LABEL_COLUMN).foreground().style()
                == Qt.BrushStyle.NoBrush
            )
            assert (
                dashboard.table.item(running_row, dashboard.LABEL_COLUMN).foreground().style()
                == Qt.BrushStyle.NoBrush
            )
    finally:
        window.close()
