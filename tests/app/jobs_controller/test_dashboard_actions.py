"""Job Dashboard actions carried out by the jobs controller: flushes, the status bar, queue checks and what each action does."""

from __future__ import annotations

from mufinder.services.job_monitoring import (
    CANCEL_NOT_SENT_SOURCE,
    cancel_not_sent_to_cluster,
    job_status_word,
)
from dataclasses import replace
import logging
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QObject, Qt, QTimer
from PySide6.QtWidgets import QDialog, QProgressDialog, QPushButton, QWidget
from PySide6.QtTest import QTest

import mufinder.app.cluster_controller as cluster_controller_module
import mufinder.app.main_window as main_window_module
import mufinder.app.jobs_controller as jobs_controller_module
import mufinder.app.workflow_table_utils as workflow_table_utils
from mufinder.app.cluster_controller import CANCEL_NOT_CONNECTED, CLOSED_BEFORE_SUBMITTING
from mufinder.app import selection_snapshot as selection_snapshot_module
from mufinder.app.selection_snapshot import SelectionScope
from mufinder.app.journal_widget import JournalWidget
from mufinder.castep_setup import CastepSetup
from mufinder.domain.charge_states import muon_relaxation_calc_type
from mufinder.domain.cluster import ClusterConfig
from mufinder.app.convergence_types import ConvergenceConfig
from mufinder.domain.enums import EndReason, JobActivity, JobStatus, WorkflowStage
from mufinder.domain.models import CalculationRun, ProvenanceRecord
from mufinder.domain.text import quote_control
from mufinder.services.job_reconcile import JobEvidence, OutputState, SchedulerState
from mufinder.services.project_service import ProjectService
from mufinder.services.project_summary import job_stage_key, job_stage_name
from mufinder.services.ssh_client import (
    SSHAuthenticationError,
    SSHCredentials,
    SSHUnknownHostKeyError,
    SignInFailure,
)
from tests.support.jobs import make_job, set_job_state
from mufinder.domain.text import plural
from tests.support.cluster_ssh import FakeSSH
from tests.support.qt import pump_until
from mufinder.services.cluster_status import ClusterConnectionTone
from mufinder.services.cluster_runner import ClusterJobRunner
from mufinder.services.scheduler import SchedulerJobInfo, SlurmScheduler
from tests.support.dashboard import (
    job_row,
    look_button,
    row_actions,
    run_button,
)
from tests.support.main_window import (
    add_cluster_input_job,
    open_project_with_host,
    patch_continuation_cluster_dialog,
    select_route,
)
from tests.support.dashboard import add_dashboard_job, orphaned_cluster_job


from tests.app.jobs_controller.conftest import attach_workflow


def _cluster_widgets(window) -> tuple:
    return (
        window._jobs._cluster_connection_label,
        window._jobs._cluster_queue_checked_label,
        window._jobs._cluster_refresh_button,
    )


def _shown(window) -> list[bool]:
    return [not widget.isHidden() for widget in _cluster_widgets(window)]


_COMPLETE_OUTPUT = Path(__file__).parents[2] / "fixtures" / "uep" / "Si2.castep"


def _project_with_job(
    window,
    tmp_path: Path,
    *,
    target: str = "SCARF",
    status: str = "running",
    remote_job_id: str | None = "12345",
):
    service = ProjectService()
    doc = service.create_project(tmp_path / "status_bar.mufinder", "StatusBar")
    job = service.add_job(
        doc,
        label="job",
        workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
        calc_type="castep_convergence_cutoff",
        execution_target=target,
    )
    set_job_state(job, status)
    job.remote_job_id = remote_job_id
    window._document = doc
    window._refresh_jobs_table()
    return job


def _connect_status_bar(window, monkeypatch: pytest.MonkeyPatch, name: str | None) -> None:
    monkeypatch.setattr(
        type(window._cluster_runner), "connected_cluster_name", property(lambda _self: name)
    )
    monkeypatch.setattr(
        type(window._cluster_runner), "is_connected", property(lambda _self: name is not None)
    )
    window._jobs._on_cluster_connection_status_changed(name is not None)


def _ended_with_output_left(window, tmp_path: Path, *, reason: EndReason, dismissed=False):
    job = _project_with_job(window, tmp_path, status="failed", remote_job_id="777")
    job.end_reason = reason
    job.remote_directory = "/remote/job"
    if dismissed:
        ProjectService().dismiss_job(job)
    window._refresh_jobs_table()
    return job


def _connect_to_scarf(window) -> None:
    window._cluster_runner._connected = True
    window._cluster_runner._connected_cluster_name = "SCARF"


class _RefusingScheduler:
    """A scheduler that refuses to cancel the scheduler job IDs in ``refused``.

    Its ``cancel`` runs on the cluster worker thread, as a real scheduler's does.
    """

    def __init__(self, refused: set[str]) -> None:
        self.refused = refused
        self.cancels: list[str] = []

    def cancel(self, _ssh, remote_job_id: str) -> None:
        self.cancels.append(remote_job_id)
        if remote_job_id in self.refused:
            raise RuntimeError(f"scancel: error: Kill job error on job id {remote_job_id}")


def _cluster_jobs_on_scarf(window, service, doc, count: int) -> list:
    jobs = []
    for index in range(count):
        job = add_dashboard_job(service, doc, f"c{index}", JobStatus.DEFINED)
        job.execution_target = "SCARF"
        service.submit_job(job)
        job.remote_job_id = f"41277{index}"
        jobs.append(job)
    window._cluster_runner._connected = True
    window._cluster_runner._connected_cluster_name = "SCARF"
    window._document = doc
    return jobs


# --- Cancel offers to reconnect (issue 382) --------------------------------------------


def _cluster_job(service, doc, label: str, target: str, remote_job_id: str | None = None):
    job = add_dashboard_job(service, doc, label, "running")
    job.execution_target = target
    job.remote_job_id = remote_job_id
    return job


def _cluster(name: str) -> ClusterConfig:
    return ClusterConfig(name=name, hostname=f"{name.lower()}.invalid", auth_method="key")


def _setup_cluster_worker(window, monkeypatch):
    """Install fake cluster-worker hooks on ``window`` (standalone harness or ``MainWindow``)."""

    runner = window._cluster_runner._runner
    state = SimpleNamespace(
        events=[],
        failing=set(),
        dropping=set(),
        questions=[],
        answers=[],
        on_question=None,
        connect_hook=None,
    )
    monkeypatch.setattr(
        jobs_controller_module,
        "load_cluster_configs",
        lambda _settings: [_cluster("SCARF"), _cluster("Redwood"), _cluster("Glamdring")],
    )

    def connect(config, password=None, *, credentials=None):  # on the cluster worker
        state.events.append(("connect", config.name))
        if state.connect_hook is not None:
            state.connect_hook()
        if config.name in state.failing:
            raise RuntimeError(f"{config.name} timed out")
        runner._ssh = FakeSSH()
        runner._scheduler = SlurmScheduler()
        runner._config = config
        runner.connection_status_changed.emit(True)

    def cancel(job_id, remote_job_id, cluster_name):  # on the cluster worker
        # Each cancel names its job's cluster, which is the one connected here.
        assert cluster_name.casefold() == runner._config.name.casefold()
        state.events.append(("cancel", remote_job_id))
        if remote_job_id in state.dropping:
            # The transport dies under the cancel; the runner closes the connection.
            runner.disconnect()
            raise EOFError()
        runner.job_cancelled.emit(job_id)

    def check_jobs(targets, *, refresh=False):  # on the cluster worker
        state.events.append(("check",))

    monkeypatch.setattr(runner, "connect_to_cluster", connect)
    monkeypatch.setattr(runner, "cancel", cancel)
    monkeypatch.setattr(runner, "check_jobs", check_jobs)

    def ask(_parent, title, text, choices, *, default, escape, detail="", **_kwargs):
        state.questions.append(
            SimpleNamespace(
                title=title,
                text=text,
                keys=[key for key, _label in choices],
                labels=[label for _key, label in choices],
                default=default,
                escape=escape,
                detail=detail,
                status=window.statusBar().currentMessage(),
            )
        )
        if state.on_question is not None:
            state.on_question()
        return state.answers.pop(0)

    monkeypatch.setattr(workflow_table_utils, "confirm_choice", ask)
    return state


@pytest.fixture
def cluster_worker(jobs_harness, monkeypatch):
    """The cluster worker's connects, cancels and checks, in the order the worker made them."""

    return _setup_cluster_worker(jobs_harness, monkeypatch)


def _connected_to(window, name: str) -> None:
    window._cluster_runner._connected = True
    window._cluster_runner._connected_cluster_name = name


# --- A cancel asked for while a job is being submitted (issue 388) ----------------------


def _setup_slow_submission(window, tmp_path, cluster_worker, monkeypatch):
    """Install slow-submission cluster fakes on ``window`` (standalone harness or ``MainWindow``)."""

    runner = window._cluster_runner._runner
    service = ProjectService()
    doc = service.create_project(tmp_path / "slow_submission.mufinder", "SlowSubmission")
    window._document = doc
    patch_continuation_cluster_dialog(monkeypatch)
    state = SimpleNamespace(
        doc=doc,
        service=service,
        gate=threading.Event(),
        submitted=[],
        ids={"a": "1001", "b": "4242", "c": "5005"},
        held=None,
        fails=False,
        rejected=set(),
        on_warning=None,
        messages=[],
        warnings=[],
    )
    monkeypatch.setattr(
        window._cluster_runner,
        "remote_job_directory",
        lambda *, working_directory, seed_name: f"{working_directory}/{seed_name}",
    )
    monkeypatch.setattr(runner, "remote_directory_exists", lambda _path: False)

    def submit(**kwargs):  # on the cluster worker
        seed = kwargs["seed_name"]
        state.submitted.append(seed)
        if seed in state.rejected:
            raise RuntimeError("sbatch: error: invalid account")
        if seed == state.held:
            state.gate.wait(5)
            if state.fails:
                raise RuntimeError("sbatch: error: invalid partition")
        return state.ids[seed]

    monkeypatch.setattr(runner, "submit", submit)
    monkeypatch.setattr(
        runner,
        "cancel_scheduler_job",
        lambda remote_job_id: cluster_worker.events.append(("cancel", remote_job_id)),
    )

    def warn(_parent, title, *_args, **_kwargs):
        state.warnings.append(title)
        if state.on_warning is not None:
            state.on_warning(title)

    monkeypatch.setattr(jobs_controller_module, "show_detailed_warning", warn)
    window.statusBar().messageChanged.connect(state.messages.append)

    def run(labels, *, held=None, during=None, release=True, fails=False, **options):
        state.held, state.fails = held, fails
        state.gate.clear()
        # A label given again submits the job it named before.
        known = {job.label: job for job in doc.jobs.values()}
        jobs = {
            label: known.get(label) or add_cluster_input_job(service, doc, label)
            for label in labels
        }

        def on_progress(_batch, _index, _total, label):
            if label == held:
                if during is not None:
                    during(jobs)
                if release:
                    state.gate.set()

        window._cluster_runner.submit_batch_progress.connect(on_progress)
        try:
            window._jobs.submit_jobs_on_cluster(list(jobs.values()), **options)
        finally:
            window._cluster_runner.submit_batch_progress.disconnect(on_progress)
        return jobs

    state.run = run
    return state


@pytest.fixture
def slow_submission(jobs_harness, tmp_path, cluster_worker, monkeypatch):
    state = _setup_slow_submission(jobs_harness, tmp_path, cluster_worker, monkeypatch)
    yield state
    # The held submit never outlives its test.
    state.gate.set()


def _drain_worker(window) -> None:
    """Wait until the cluster worker has done everything queued so far, and apply its results."""

    done = threading.Event()
    window._cluster_runner._async_task.emit(done.set)
    assert pump_until(done.is_set)
    # Results posted while a nested event loop was ending wait for a new event
    # before ``processEvents`` delivers them, so they are sent here.
    QCoreApplication.sendPostedEvents()


def _press_cancel_in_submission_window(window) -> None:
    (dialog,) = [widget for widget in window.findChildren(QProgressDialog) if widget.isVisible()]
    dialog.findChild(QPushButton).click()


def _cancels(cluster_worker) -> list[tuple]:
    return [event for event in cluster_worker.events if event[0] == "cancel"]


class _QuickSubmissionWatchdog(jobs_controller_module.QTimer):
    def setInterval(self, msec: int) -> None:
        super().setInterval(500 if msec == 180_000 else msec)


def _release_once_closing_waits(monkeypatch, window, release: threading.Event) -> None:
    """Set ``release`` when the close starts waiting for the worker, after it stopped the batches."""

    closing_wait = window._closing_wait

    def releasing_wait():
        wait = closing_wait()

        def release_then_wait(stopped: threading.Event, seconds: float) -> bool:
            release.set()
            return wait(stopped, seconds)

        return release_then_wait

    monkeypatch.setattr(window, "_closing_wait", releasing_wait)


class _WindowsShownWhileClosing(QObject):
    """Record each window shown once ``window``'s cluster connection is closing."""

    def __init__(self, window) -> None:
        super().__init__()
        self._window = window
        self.shown: list[str] = []

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API naming
        if (
            event.type() == QEvent.Type.Show
            and isinstance(watched, QWidget)
            and watched.isWindow()
            and self._window._cluster_runner.closing
        ):
            self.shown.append(type(watched).__name__)
        return False


class TestDashboardFlushAndCoalescing:
    def test_dashboard_flush_is_coalesced_across_a_completion_burst(
        self, main_window, tmp_path: Path
    ) -> None:
        window = main_window
        service = ProjectService()
        doc = service.create_project(tmp_path / "autosave_coalesce.mufinder", "AutosaveCoalesce")
        window._document = doc

        save_calls: list[str] = []
        original_save = window._project_service.save_project

        def _save_project(document) -> None:
            save_calls.append("save")
            original_save(document)

        window._project_service.save_project = _save_project

        # A burst of lifecycle autosave requests does not write per request.
        window._request_dashboard_flush(failure_message="x")
        window._request_dashboard_flush(failure_message="x")
        window._request_dashboard_flush(failure_message="x")
        assert save_calls == []

        # The flush (called after a queue poll / by the backstop timer) writes once.
        window._flush_dashboard()
        assert save_calls == ["save"]

        # Nothing pending -> no further writes.
        window._flush_dashboard()
        assert save_calls == ["save"]
        window.close()

    def test_dashboard_flush_builds_the_journal_only_for_new_records(
        self, main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        window = main_window
        service = ProjectService()
        doc = service.create_project(tmp_path / "journal_flush.mufinder", "JournalFlush")
        for minute in range(3):
            service.append_provenance(
                doc,
                ProvenanceRecord(
                    timestamp=datetime(2026, 4, 21, 9, minute, tzinfo=UTC),
                    action="generate_candidates",
                    parameters={"method": "random", "count": 2},
                ),
            )
        window._document = doc
        window._refresh_ui_after_project_change()
        select_route(window, "provenance_log")

        rebuilds: list[str] = []
        cards: list[str] = []
        original_rebuild = JournalWidget._rebuild_view
        original_card = JournalWidget._build_entry_card

        def _rebuild(self: JournalWidget) -> None:
            rebuilds.append("rebuild")
            original_rebuild(self)

        def _card(self: JournalWidget, entry):
            cards.append(entry.title)
            return original_card(self, entry)

        monkeypatch.setattr(JournalWidget, "_rebuild_view", _rebuild)
        monkeypatch.setattr(JournalWidget, "_build_entry_card", _card)

        window._request_dashboard_flush(failure_message="x")
        window._flush_dashboard()

        assert rebuilds == [] and cards == []

        service.append_provenance(
            doc,
            ProvenanceRecord(
                timestamp=datetime(2026, 4, 21, 9, 30, tzinfo=UTC),
                action="generate_candidates",
                parameters={"method": "random", "count": 4},
            ),
        )
        window._request_dashboard_flush(failure_message="x")
        window._flush_dashboard()

        assert rebuilds == []
        assert cards == ["Muon sites generated"]

        # While another page is shown, a flush leaves the journal for its next show.
        select_route(window, "host_structure")
        service.append_provenance(
            doc,
            ProvenanceRecord(
                timestamp=datetime(2026, 4, 21, 9, 45, tzinfo=UTC),
                action="generate_candidates",
                parameters={"method": "random", "count": 6},
            ),
        )
        window._request_dashboard_flush(failure_message="x")
        window._flush_dashboard()

        assert len(cards) == 1

        select_route(window, "provenance_log")

        assert rebuilds == [] and len(cards) == 2

    def test_dashboard_flush_trace_is_logged_after_the_event_loop_pass(
        self, main_window, qapp, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        window = main_window
        window._document = ProjectService().create_project(tmp_path / "trace.mufinder", "Trace")
        caplog.set_level(logging.DEBUG, logger="mufinder.app.main_window")

        window._request_dashboard_flush(failure_message="x")
        window._flush_dashboard()

        assert not [r for r in caplog.records if r.getMessage().startswith("dashboard flush")]

        qapp.processEvents()

        messages = [
            r.getMessage() for r in caplog.records if r.getMessage().startswith("dashboard flush")
        ]
        assert len(messages) == 1
        assert "event loop (deferred deletes, repaint)=" in messages[0]
        assert "dashboard_table=" in messages[0]
        assert "navigator=" in messages[0]

    def test_close_persists_pending_dashboard_flush(self, main_window, tmp_path: Path) -> None:
        # A coalesced flush pending at close must be persisted, not dropped — before
        # autosave coalescing these completions were already written to disk per job.
        window = main_window
        service = ProjectService()
        doc = service.create_project(tmp_path / "close_flush.mufinder", "CloseFlush")
        window._document = doc

        save_calls: list[str] = []
        original_save = window._project_service.save_project

        def _save_project(document) -> None:
            save_calls.append("save")
            original_save(document)

        window._project_service.save_project = _save_project

        window._request_dashboard_flush(failure_message="x")
        assert save_calls == []

        window.close()
        assert save_calls == ["save"]

    def test_cluster_queue_checked_schedules_deferred_flush(
        self, jobs_harness, tmp_path: Path
    ) -> None:
        # _on_cluster_queue_checked used to call _flush_dashboard() directly,
        # bypassing the debounce/rate-limit entirely. It must now route through
        # _request_dashboard_flush like every other lifecycle handler: the queue
        # check drains any already-pending flush, but does not write synchronously.
        window = jobs_harness
        service = ProjectService()
        doc = service.create_project(tmp_path / "queue_flush.mufinder", "QueueFlush")
        window._document = doc

        save_calls: list[str] = []
        original_save = window._project_service.save_project

        def _save_project(document) -> None:
            save_calls.append("save")
            original_save(document)

        window._project_service.save_project = _save_project

        window._request_dashboard_flush(failure_message="x")
        assert save_calls == []

        window._jobs._on_cluster_queue_checked(
            SimpleNamespace(checked_at=None, elapsed_by_job_id={})
        )
        # Not synchronous: the write is still only scheduled.
        assert save_calls == []
        assert window._dashboard_flush_pending is True

        # The metadata stamp landed in the in-memory document regardless of when
        # the flush itself runs.
        window._flush_dashboard()
        assert save_calls == ["save"]
        window.close()

    def test_cluster_queue_checked_with_no_activity_does_not_schedule_flush(
        self, main_window, tmp_path: Path
    ) -> None:
        # A routine queue poll that stamps nothing and has no pending completion
        # must not start scheduling flushes on its own — only actual job activity
        # (via mark_queue_checked stamping a job, or a completion handler already
        # having marked pending) should arm the timer.
        window = main_window
        service = ProjectService()
        doc = service.create_project(tmp_path / "queue_no_activity.mufinder", "QueueNoActivity")
        window._document = doc

        window._jobs._on_cluster_queue_checked(
            SimpleNamespace(checked_at=None, elapsed_by_job_id={})
        )
        assert window._dashboard_flush_pending is False
        assert window._dashboard_flush_timer.isActive() is False
        window.close()

    def test_dashboard_flush_isolated_event_uses_short_debounce(
        self, main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # An isolated lifecycle event (nothing nearby) should still arm the short
        # debounce, not the longer min-flush-interval floor, preserving the
        # existing prompt-flush feel.
        window = main_window
        service = ProjectService()
        doc = service.create_project(tmp_path / "isolated_event.mufinder", "IsolatedEvent")
        window._document = doc

        clock = [1_000.0]
        monkeypatch.setattr(main_window_module.time, "monotonic", lambda: clock[0])

        window._request_dashboard_flush(failure_message="x")
        assert window._dashboard_flush_timer.isActive() is True
        assert window._dashboard_flush_timer.interval() == window._DASHBOARD_FLUSH_DEBOUNCE_MS
        window.close()

    def test_dashboard_flush_stream_is_rate_limited_to_min_interval(
        self, main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A steady stream of requests spaced closer than the min flush interval
        # (but further apart than the debounce) must flush on a bounded ~2s
        # cadence during the stream, not only once the stream stops, and must not
        # have each new request push the deadline further into the future.
        window = main_window
        service = ProjectService()
        doc = service.create_project(tmp_path / "flush_stream.mufinder", "FlushStream")
        window._document = doc

        save_calls: list[str] = []
        original_save = window._project_service.save_project

        def _save_project(document) -> None:
            save_calls.append("save")
            original_save(document)

        window._project_service.save_project = _save_project

        clock = [0.0]
        monkeypatch.setattr(main_window_module.time, "monotonic", lambda: clock[0])

        # First request: isolated so far -> short debounce deadline at t=0.3s.
        window._request_dashboard_flush(failure_message="x")
        first_deadline = window._dashboard_flush_deadline
        assert first_deadline == pytest.approx(0.3)

        # Fire the debounce timer as Qt would once its interval elapses.
        clock[0] = 0.3
        window._dashboard_flush_timer.timeout.emit()
        assert save_calls == ["save"]
        assert window._dashboard_last_flush_at == pytest.approx(0.3)

        # A request 0.5s after the last flush: within the 2s floor, so the
        # deadline should land 2s after the last flush (t=2.3s), not 0.3s later.
        clock[0] = 0.8
        window._request_dashboard_flush(failure_message="x")
        assert window._dashboard_flush_deadline == pytest.approx(2.3)

        # Further requests inside the same armed window must not push the
        # deadline further out.
        clock[0] = 1.3
        window._request_dashboard_flush(failure_message="x")
        assert window._dashboard_flush_deadline == pytest.approx(2.3)

        clock[0] = 1.8
        window._request_dashboard_flush(failure_message="x")
        assert window._dashboard_flush_deadline == pytest.approx(2.3)

        # The armed deadline fires on schedule, bounding the burst to one flush
        # per ~2s rather than starving until the stream ends.
        clock[0] = 2.3
        window._dashboard_flush_timer.timeout.emit()
        assert save_calls == ["save", "save"]
        assert window._dashboard_last_flush_at == pytest.approx(2.3)

        # Trailing request after the stream ends still schedules a guaranteed
        # final flush.
        clock[0] = 2.5
        window._request_dashboard_flush(failure_message="x")
        assert window._dashboard_flush_pending is True
        window._flush_dashboard()
        assert save_calls == ["save", "save", "save"]
        window.close()


class TestClusterStatusBarAndRefresh:
    def test_status_bar_hides_cluster_widgets_with_no_project(self, jobs_harness) -> None:
        assert jobs_harness._document is None
        assert _shown(jobs_harness) == [False, False, False]
        assert jobs_harness._jobs._cluster_refresh_button.isEnabled() is False
        assert "nothing to check" in jobs_harness._jobs._cluster_refresh_button.toolTip()

    def test_status_bar_hides_cluster_widgets_for_a_local_only_project(
        self, jobs_harness, tmp_path: Path
    ) -> None:
        _project_with_job(jobs_harness, tmp_path, target="local")
        assert _shown(jobs_harness) == [False, False, False]

    def test_status_bar_shows_cluster_widgets_for_an_active_cluster_job(
        self, jobs_harness, tmp_path: Path
    ) -> None:
        _project_with_job(jobs_harness, tmp_path)

        assert _shown(jobs_harness) == [True, True, True]
        assert jobs_harness._jobs._cluster_connection_label.text() == "Not connected to SCARF"
        assert jobs_harness._jobs._cluster_queue_checked_label.text() == "Queue last checked: never"
        assert jobs_harness._jobs._cluster_refresh_button.isEnabled() is True

    def test_status_bar_hides_cluster_widgets_when_the_last_cluster_job_ends(
        self, jobs_harness, tmp_path: Path
    ) -> None:
        job = _project_with_job(jobs_harness, tmp_path)
        job.status = JobStatus.COMPLETED
        jobs_harness._refresh_jobs_table()
        assert _shown(jobs_harness) == [False, False, False]

    def test_status_bar_connection_colour_follows_the_state(
        self, jobs_harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        window = jobs_harness
        palette = jobs_controller_module.current_palette()
        label = window._jobs._cluster_connection_label
        monkeypatch.setattr(main_window_module, "show_detailed_warning", lambda *_a, **_k: None)
        monkeypatch.setattr(jobs_controller_module, "show_detailed_warning", lambda *_a, **_k: None)
        _project_with_job(window, tmp_path)

        # Idle: reopened project, nothing has dropped.
        assert label.text() == "Not connected to SCARF"
        assert palette.text_muted in label.styleSheet()

        _connect_status_bar(window, monkeypatch, "SCARF")
        assert label.text() == "Connected to SCARF"
        assert palette.success in label.styleSheet()

        # A deliberate disconnect is not a drop.
        _connect_status_bar(window, monkeypatch, None)
        assert label.text() == "Not connected to SCARF"
        assert palette.text_muted in label.styleSheet()

        # The runner signals the disconnect, then the failed poll.
        _connect_status_bar(window, monkeypatch, "SCARF")
        _connect_status_bar(window, monkeypatch, None)
        window._jobs._on_cluster_poll_failed("Queue polling failed for SCARF: timeout")
        assert label.text() == "Connection to SCARF lost"
        assert palette.danger in label.styleSheet()

        # Reconnecting clears the drop.
        _connect_status_bar(window, monkeypatch, "SCARF")
        assert label.text() == "Connected to SCARF"
        _connect_status_bar(window, monkeypatch, None)
        assert palette.text_muted in label.styleSheet()

    def test_status_bar_opening_a_project_forgets_the_previous_drop_and_check(
        self, jobs_harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        window = jobs_harness
        monkeypatch.setattr(main_window_module, "show_detailed_warning", lambda *_a, **_k: None)
        monkeypatch.setattr(jobs_controller_module, "show_detailed_warning", lambda *_a, **_k: None)
        _project_with_job(window, tmp_path)
        _connect_status_bar(window, monkeypatch, "SCARF")
        window._jobs._on_cluster_queue_checked("12:34:56")
        _connect_status_bar(window, monkeypatch, None)
        window._jobs._on_cluster_poll_failed("Queue polling failed for SCARF: timeout")
        assert window._jobs._cluster_queue_checked_label.text() == "Queue last checked: 12:34:56"

        window._jobs.reset_tracking_for_project_change()
        window._refresh_jobs_table()

        assert window._jobs._cluster_connection_label.text() == "Not connected to SCARF"
        assert window._jobs._cluster_queue_checked_label.text() == "Queue last checked: never"

    def test_status_bar_ignores_a_poll_from_the_previous_project(
        self, jobs_harness, tmp_path: Path
    ) -> None:
        window = jobs_harness
        job = _project_with_job(window, tmp_path)
        previous_project_poll = SimpleNamespace(
            checked_at="12:34:56",
            elapsed_by_job_id={},
            job_ids=(uuid4(),),
        )

        window._jobs._on_cluster_queue_checked(previous_project_poll)
        assert window._jobs._cluster_queue_checked_label.text() == "Queue last checked: never"

        window._jobs._on_cluster_queue_checked(
            SimpleNamespace(
                checked_at="12:35:56",
                elapsed_by_job_id={},
                job_ids=(job.id,),
            )
        )
        assert window._jobs._cluster_queue_checked_label.text() == "Queue last checked: 12:35:56"

    def test_status_bar_refresh_disabled_with_a_tooltip_when_no_job_can_be_polled(
        self, jobs_harness, tmp_path: Path
    ) -> None:
        job = _project_with_job(
            jobs_harness,
            tmp_path,
            status="submitting",
            remote_job_id=None,
        )
        button = jobs_harness._jobs._cluster_refresh_button

        assert _shown(jobs_harness) == [True, True, True]
        assert button.isEnabled() is False
        assert "no active cluster job has a scheduler job ID" in button.toolTip()

        job.remote_job_id = "12345"
        jobs_harness._refresh_jobs_table()
        assert button.isEnabled() is True
        assert "Check the cluster queue now" in button.toolTip()

    def test_status_bar_reports_the_result_of_a_queue_refresh(
        self, jobs_harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        window = jobs_harness
        job = _project_with_job(window, tmp_path)
        _connect_status_bar(window, monkeypatch, "SCARF")
        calls: list[str] = []
        monkeypatch.setattr(
            window._cluster_runner,
            "check_jobs",
            lambda _targets, **_kwargs: calls.append("refresh"),
        )

        # A periodic poll says nothing in the status bar.
        window.statusBar().showMessage("Ready")
        snapshot = SimpleNamespace(
            checked_at="12:34:56",
            elapsed_by_job_id={},
            job_ids=(job.id,),
        )
        window._jobs._on_cluster_queue_checked(snapshot)
        assert window.statusBar().currentMessage() == "Ready"

        window._jobs._cluster_refresh_button.click()
        assert calls == ["refresh"]
        # A periodic poll that ends before the refresh's own pass is not its answer.
        window._jobs._on_cluster_queue_checked(snapshot)
        assert window.statusBar().currentMessage() == "Ready"
        refreshed = SimpleNamespace(**vars(snapshot), refresh=True)
        window._jobs._on_cluster_queue_checked(refreshed)
        assert window.statusBar().currentMessage() == "Refreshed queue: checked 1 job at 12:34:56"

        window.statusBar().showMessage("Ready")
        window._jobs._on_cluster_queue_checked(refreshed)
        assert window.statusBar().currentMessage() == "Ready"

    def test_status_bar_refresh_reconnects_when_connected_to_another_cluster(
        self, jobs_harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        window = jobs_harness
        _project_with_job(window, tmp_path)
        _connect_status_bar(window, monkeypatch, "PSI")
        assert window._jobs._cluster_connection_label.text() == "Not connected to SCARF"

        scarf = ClusterConfig(
            name="SCARF",
            hostname="ui1.scarf.rl.ac.uk",
            username="alice",
            auth_method="key",
            key_path="",
            default_working_directory="/work4/isis/alice",
            queue_system="SLURM",
            cores_per_node=24,
            default_walltime="12:00:00",
            template_script_path="builtin:scarf-slurm",
        )
        monkeypatch.setattr(main_window_module, "load_cluster_configs", lambda _settings: [scarf])
        monkeypatch.setattr(
            jobs_controller_module, "load_cluster_configs", lambda _settings: [scarf]
        )
        connected: list[str] = []
        monkeypatch.setattr(
            window._cluster_runner._runner,
            "connect_to_cluster",
            lambda config, password=None: connected.append(config.name),
        )
        polls: list[str] = []
        monkeypatch.setattr(
            window._cluster_runner, "check_jobs", lambda _targets, **_kwargs: polls.append("poll")
        )

        window._jobs._cluster_refresh_button.click()

        assert connected == ["SCARF"]
        assert polls == ["poll"]

    @pytest.mark.parametrize("dismissed", [False, True])
    def test_status_bar_shows_cluster_widgets_for_an_ended_job_with_output_left(
        self, jobs_harness, tmp_path: Path, dismissed: bool
    ) -> None:
        _ended_with_output_left(
            jobs_harness, tmp_path, reason=EndReason.OUTPUT_UNAVAILABLE, dismissed=dismissed
        )

        assert _shown(jobs_harness) == [True, True, True]
        assert jobs_harness._jobs._cluster_connection_label.text() == "Not connected to SCARF"
        assert jobs_harness._jobs._cluster_refresh_button.isEnabled() is True

    @pytest.mark.parametrize("status", ["completed", "judged"])
    def test_status_bar_hides_cluster_widgets_with_no_output_left_to_fetch(
        self, jobs_harness, tmp_path: Path, status: str
    ) -> None:
        if status == "completed":
            job = _project_with_job(jobs_harness, tmp_path, status="completed")
            job.remote_directory = "/remote/job"
        else:
            job = _ended_with_output_left(jobs_harness, tmp_path, reason=EndReason.CASTEP_ERROR)
            job.last_status_source = "retrieval"
        jobs_harness._refresh_jobs_table()

        assert _shown(jobs_harness) == [False, False, False]

    def test_status_bar_never_warns_of_a_lost_connection_for_ended_jobs_only(
        self, jobs_harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        window = jobs_harness
        _ended_with_output_left(window, tmp_path, reason=EndReason.OUTPUT_UNAVAILABLE)
        window._jobs._cluster_last_connected_name = "SCARF"
        monkeypatch.setattr(jobs_controller_module, "show_detailed_warning", lambda *a, **k: None)

        window._jobs._on_cluster_poll_failed("Queue polling failed for SCARF: boom")

        assert window._jobs._cluster_connection_label.text() == "Not connected to SCARF"
        assert window._jobs._cluster_status_tone is ClusterConnectionTone.NEUTRAL

    def test_status_bar_refresh_reconnects_to_an_ended_jobs_cluster_and_completes_it(
        self, jobs_harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        window = jobs_harness
        job = _ended_with_output_left(window, tmp_path, reason=EndReason.OUTPUT_UNAVAILABLE)
        job.submitted_at = datetime.now(UTC)
        (tmp_path / job.label).mkdir()
        execution = window._job_execution
        monkeypatch.setattr(execution, "_job_output_directory", lambda j: tmp_path / j.label)
        monkeypatch.setattr(execution, "_job_seed_name", lambda j: j.label)
        scarf = ClusterConfig(name="SCARF", hostname="scarf.invalid", auth_method="key")
        monkeypatch.setattr(
            jobs_controller_module, "load_cluster_configs", lambda _settings: [scarf]
        )

        ssh = FakeSSH()
        ssh.remote_files[f"/remote/job/{job.label}.castep"] = _COMPLETE_OUTPUT.read_bytes()

        class _Scheduler(SlurmScheduler):
            def status(self, _ssh, job_ids):
                return {}

            def history(self, _ssh, job_ids):
                return {i: SchedulerJobInfo(job_id=i, state="COMPLETED") for i in job_ids}

        runner = window._cluster_runner._runner
        connected: list[str] = []

        def connect(config, password=None):  # runs on the cluster worker thread
            connected.append(config.name)
            runner._ssh = ssh
            runner._scheduler = _Scheduler()
            runner._config = config
            runner.connection_status_changed.emit(True)

        monkeypatch.setattr(runner, "connect_to_cluster", connect)
        assert not window._cluster_runner.is_connected

        window._jobs._cluster_refresh_button.click()

        assert connected == ["SCARF"]
        assert pump_until(lambda: job.status == JobStatus.COMPLETED, timeout=5.0)
        # Nothing is left for a refresh to change, so the widgets go.
        window._jobs.sync_cluster_status_widgets()
        assert _shown(window) == [False, False, False]

    def test_status_bar_names_clusters_a_refresh_could_not_reach_before_the_warning(
        self, jobs_harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        window = jobs_harness
        _project_with_job(window, tmp_path)
        second = ProjectService().add_job(
            window._document,
            label="psi_job",
            workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
            execution_target="PSI",
        )
        second.status = JobStatus.ACTIVE
        second.activity = JobActivity.RUNNING
        second.remote_job_id = "678"

        # SCARF is configured but refuses the connection; PSI is not configured.
        scarf = ClusterConfig(
            name="SCARF",
            hostname="ui1.scarf.rl.ac.uk",
            username="alice",
            auth_method="key",
            key_path="",
            default_working_directory="/work4/isis/alice",
            queue_system="SLURM",
            cores_per_node=24,
            default_walltime="12:00:00",
            template_script_path="builtin:scarf-slurm",
        )
        monkeypatch.setattr(main_window_module, "load_cluster_configs", lambda _settings: [scarf])
        monkeypatch.setattr(
            jobs_controller_module, "load_cluster_configs", lambda _settings: [scarf]
        )

        def _refuse(config, password=None):
            raise ConnectionError(f"{config.name} refused the connection")

        monkeypatch.setattr(window._cluster_runner._runner, "connect_to_cluster", _refuse)

        shown_during_warning: list[str] = []
        monkeypatch.setattr(
            main_window_module,
            "show_detailed_warning",
            lambda *_a, **_k: shown_during_warning.append(window.statusBar().currentMessage()),
        )
        monkeypatch.setattr(
            jobs_controller_module,
            "show_detailed_warning",
            lambda *_a, **_k: shown_during_warning.append(window.statusBar().currentMessage()),
        )

        window._jobs._on_refresh_cluster_queue()

        assert shown_during_warning == ["Failed to check queue on SCARF, PSI"]
        assert window.statusBar().currentMessage() == "Failed to check queue on SCARF, PSI"

    def test_status_bar_reports_a_failed_queue_refresh(
        self, jobs_harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        window = jobs_harness
        monkeypatch.setattr(main_window_module, "show_detailed_warning", lambda *_a, **_k: None)
        monkeypatch.setattr(jobs_controller_module, "show_detailed_warning", lambda *_a, **_k: None)
        _project_with_job(window, tmp_path)
        _connect_status_bar(window, monkeypatch, "SCARF")
        monkeypatch.setattr(window._cluster_runner, "check_jobs", lambda _targets, **_kwargs: None)

        window._jobs._cluster_refresh_button.click()
        _connect_status_bar(window, monkeypatch, None)
        window._jobs._on_cluster_poll_failed("Queue polling failed for SCARF: timeout")

        assert window.statusBar().currentMessage() == "Failed to check queue on SCARF"

    def test_main_window_cluster_queue_checked_formats_timezone_aware_times_locally(
        self,
        jobs_harness,
    ) -> None:
        window = jobs_harness

        class _LocalTime:
            def strftime(self, _format: str) -> str:
                return "12:34:56"

        class _AwareTime:
            tzinfo = object()

            def astimezone(self):
                return _LocalTime()

            def strftime(self, _format: str) -> str:
                return "11:34:56"

        window._jobs._on_cluster_queue_checked(_AwareTime())

        assert "12:34:56" in window._jobs._cluster_queue_checked_label.text()
        window.close()

    def test_main_window_cluster_queue_checked_uses_snapshot_timestamp(self, jobs_harness) -> None:
        window = jobs_harness

        snapshot = SimpleNamespace(
            checked_at=datetime(2026, 4, 16, 12, 34, 56, tzinfo=UTC),
            elapsed_by_job_id={},
        )

        window._jobs._on_cluster_queue_checked(snapshot)

        expected = snapshot.checked_at.astimezone().strftime("%H:%M:%S")
        assert window._jobs._cluster_queue_checked_label.text() == f"Queue last checked: {expected}"
        window.close()

    def test_main_window_cluster_queue_checked_unknown_object_stays_compact(
        self, jobs_harness
    ) -> None:
        window = jobs_harness

        window._jobs._on_cluster_queue_checked(
            SimpleNamespace(checked_at=object(), elapsed_by_job_id={})
        )

        assert window._jobs._cluster_queue_checked_label.text() == "Queue last checked: unknown"
        window.close()

    def test_main_window_page_navigation_does_not_recompute_stage_seals(
        self, main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        window = main_window
        service = ProjectService()
        doc = service.create_project(tmp_path / "nav_icons.mufinder", "NavIcons")
        window._document = doc
        window._refresh_ui_after_project_change()

        # Switching pages cannot change workflow completion, so navigation must not
        # re-run the (job/result-scanning) completion checks.
        calls = 0
        original = window._project_navigator.refresh

        def _counting(*args, **kwargs) -> bool:
            nonlocal calls
            calls += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(window._project_navigator, "refresh", _counting)

        select_route(window, "muon_candidates")

        assert window._main_stack.currentWidget() is window._muon_generation_view
        assert calls == 0

        window.close()

    def test_main_window_disconnected_refresh_attempts_active_cluster_targets(
        self,
        jobs_harness,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        window = jobs_harness
        service = ProjectService()
        doc = service.create_project(
            tmp_path / "cluster_refresh_reconnect.mufinder", "ClusterRefresh"
        )

        redwood_job = service.add_job(
            doc,
            label="redwood_job",
            workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
            execution_target="Redwood",
        )
        redwood_job.status = JobStatus.ACTIVE
        redwood_job.activity = JobActivity.RUNNING

        scarf_job = service.add_job(
            doc,
            label="scarf_job",
            workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
            execution_target="SCARF",
        )
        scarf_job.status = JobStatus.ACTIVE
        scarf_job.activity = JobActivity.QUEUED

        window._document = doc

        redwood = ClusterConfig(
            name="Redwood",
            hostname="glamdring.physics.ox.ac.uk",
            username="alice",
            auth_method="key",
            key_path="",
            default_working_directory="/mnt/redwoodfs/alice",
            queue_system="ADDQUEUE",
            cores_per_node=32,
            default_walltime="",
            template_script_path="",
        )
        scarf = ClusterConfig(
            name="SCARF",
            hostname="ui1.scarf.rl.ac.uk",
            username="alice",
            auth_method="key",
            key_path="",
            default_working_directory="/work4/isis/alice",
            queue_system="SLURM",
            cores_per_node=24,
            default_walltime="12:00:00",
            template_script_path="builtin:scarf-slurm",
        )

        monkeypatch.setattr(
            main_window_module, "load_cluster_configs", lambda _settings: [redwood, scarf]
        )
        monkeypatch.setattr(
            jobs_controller_module, "load_cluster_configs", lambda _settings: [redwood, scarf]
        )

        connect_calls: list[str] = []
        refresh_calls: list[str] = []

        def _connect(config, password=None):
            _ = password
            connect_calls.append(config.name)
            window._cluster_runner._connected = True
            window._cluster_runner._connected_cluster_name = config.name

        monkeypatch.setattr(window._cluster_runner._runner, "connect_to_cluster", _connect)
        monkeypatch.setattr(
            window._cluster_runner,
            "check_jobs",
            lambda _targets, **_kwargs: refresh_calls.append("refresh"),
        )

        warnings: list[str] = []
        monkeypatch.setattr(
            main_window_module.QMessageBox,
            "warning",
            lambda _parent, title, *_args, **_kwargs: warnings.append(title),
        )

        window._jobs._on_refresh_cluster_queue()

        assert connect_calls == ["Redwood", "SCARF"]
        assert refresh_calls == ["refresh", "refresh"]
        assert warnings == []
        window.close()

    def test_main_window_disconnected_refresh_prompts_password_for_password_cluster(
        self,
        jobs_harness,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        window = jobs_harness
        service = ProjectService()
        doc = service.create_project(
            tmp_path / "cluster_refresh_password_prompt.mufinder", "ClusterRefreshPwd"
        )

        redwood_job = service.add_job(
            doc,
            label="redwood_job",
            workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
            execution_target="Redwood",
        )
        redwood_job.status = JobStatus.ACTIVE
        redwood_job.activity = JobActivity.QUEUED
        window._document = doc

        redwood = ClusterConfig(
            name="Redwood",
            hostname="glamdring.physics.ox.ac.uk",
            username="alice",
            auth_method="password",
            key_path="",
            default_working_directory="/mnt/redwoodfs/alice",
            queue_system="ADDQUEUE",
            cores_per_node=32,
            default_walltime="",
            template_script_path="",
        )
        monkeypatch.setattr(main_window_module, "load_cluster_configs", lambda _settings: [redwood])
        monkeypatch.setattr(
            jobs_controller_module, "load_cluster_configs", lambda _settings: [redwood]
        )

        connect_calls: list[tuple[str, str | None]] = []

        def _connect(config, password=None):
            connect_calls.append((config.name, password))
            if password is None:
                raise RuntimeError("Password is required for password authentication.")
            window._cluster_runner._connected = True
            window._cluster_runner._connected_cluster_name = config.name

        refresh_calls: list[str] = []
        monkeypatch.setattr(window._cluster_runner._runner, "connect_to_cluster", _connect)
        monkeypatch.setattr(
            window._cluster_runner,
            "check_jobs",
            lambda _targets, **_kwargs: refresh_calls.append("refresh"),
        )
        monkeypatch.setattr(
            jobs_controller_module,
            "prompt_for_cluster_credentials",
            lambda *_args, **_kwargs: SSHCredentials(target_secret="secret"),
        )

        warnings: list[str] = []
        monkeypatch.setattr(
            main_window_module.QMessageBox,
            "warning",
            lambda _parent, title, *_args, **_kwargs: warnings.append(title),
        )

        window._jobs._on_refresh_cluster_queue()

        assert connect_calls == [("Redwood", None), ("Redwood", "secret")]
        assert refresh_calls == ["refresh"]
        assert warnings == []
        window.close()

    @pytest.mark.parametrize(
        ("first_error", "prompts"),
        [
            (
                SSHAuthenticationError("SSH key authentication failed: private key is encrypted"),
                True,
            ),
            # An encrypted PEM key: Paramiko's error is not an authentication failure.
            (
                SSHAuthenticationError(
                    "SSH authentication failed: encountered RSA key, expected OPENSSH key",
                    reason=SignInFailure.PASSPHRASE_NEEDED,
                    secret_may_help=True,
                ),
                True,
            ),
            # A passphrase cannot help with a missing key file, so none is asked for.
            (
                SSHAuthenticationError(
                    "SSH authentication failed: No such file or directory",
                    reason=SignInFailure.KEY_UNREADABLE,
                    secret_may_help=False,
                ),
                False,
            ),
        ],
        ids=["encrypted", "encrypted-pem", "missing-key-file"],
    )
    def test_main_window_disconnected_refresh_prompts_passphrase_for_key_cluster(
        self,
        jobs_harness,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        first_error: SSHAuthenticationError,
        prompts: bool,
    ) -> None:
        window = jobs_harness
        service = ProjectService()
        doc = service.create_project(
            tmp_path / "cluster_refresh_key_prompt.mufinder", "ClusterRefreshKey"
        )

        redwood_job = service.add_job(
            doc,
            label="redwood_job",
            workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
            execution_target="Redwood",
        )
        redwood_job.status = JobStatus.ACTIVE
        redwood_job.activity = JobActivity.QUEUED
        window._document = doc

        redwood = ClusterConfig(
            name="Redwood",
            hostname="glamdring.physics.ox.ac.uk",
            username="alice",
            auth_method="key",
            key_path="/Users/alice/.ssh/id_ed25519",
            default_working_directory="/mnt/redwoodfs/alice",
            queue_system="ADDQUEUE",
            cores_per_node=32,
            default_walltime="",
            template_script_path="",
        )
        monkeypatch.setattr(main_window_module, "load_cluster_configs", lambda _settings: [redwood])
        monkeypatch.setattr(
            jobs_controller_module, "load_cluster_configs", lambda _settings: [redwood]
        )

        connect_calls: list[tuple[str, str | None]] = []

        def _connect(config, password=None):
            connect_calls.append((config.name, password))
            if password is None:
                raise first_error
            window._cluster_runner._connected = True
            window._cluster_runner._connected_cluster_name = config.name

        refresh_calls: list[str] = []
        monkeypatch.setattr(window._cluster_runner._runner, "connect_to_cluster", _connect)
        monkeypatch.setattr(
            window._cluster_runner,
            "check_jobs",
            lambda _targets, **_kwargs: refresh_calls.append("refresh"),
        )
        monkeypatch.setattr(
            jobs_controller_module,
            "prompt_for_cluster_credentials",
            lambda *_args, **_kwargs: SSHCredentials(target_secret="secret-passphrase"),
        )

        warnings: list[str] = []
        monkeypatch.setattr(
            main_window_module.QMessageBox,
            "warning",
            lambda _parent, title, *_args, **_kwargs: warnings.append(title),
        )

        monkeypatch.setattr(
            jobs_controller_module,
            "show_detailed_warning",
            lambda _parent, title, *_args, **_kwargs: warnings.append(title),
        )

        window._jobs._on_refresh_cluster_queue()

        if prompts:
            assert connect_calls == [("Redwood", None), ("Redwood", "secret-passphrase")]
            assert refresh_calls == ["refresh"]
            assert warnings == []
        else:
            assert connect_calls == [("Redwood", None)]
            assert refresh_calls == []
            assert warnings == ["Queue refresh failed"]
        window.close()

    def test_main_window_cluster_poll_failed_shows_detailed_warning(
        self, jobs_harness, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        window = jobs_harness

        warnings: list[str] = []
        monkeypatch.setattr(
            main_window_module,
            "show_detailed_warning",
            lambda _parent, title, _message, *_args, **_kwargs: warnings.append(title),
        )
        monkeypatch.setattr(
            jobs_controller_module,
            "show_detailed_warning",
            lambda _parent, title, _message, *_args, **_kwargs: warnings.append(title),
        )

        window._jobs._on_cluster_poll_failed("Queue polling failed for alpha: timeout")

        assert warnings == ["Queue polling failed"]
        window.close()


class TestDashboardActionsAndNavigation:
    def test_main_window_cancel_jobs_only_active_states(
        self, jobs_harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        window = jobs_harness
        service = ProjectService()
        doc = service.create_project(tmp_path / "cancel_local.mufinder", "CancelLocal")
        active_job = service.add_job(
            doc,
            label="job_running",
            workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
        )
        inactive_job = service.add_job(
            doc,
            label="job_defined",
            workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
        )
        active_job.status = JobStatus.ACTIVE
        active_job.activity = JobActivity.RUNNING
        inactive_job.status = JobStatus.DEFINED
        window._document = doc

        cancelled_ids: list[object] = []
        monkeypatch.setattr(
            window._local_runner, "cancel", lambda job_id: cancelled_ids.append(job_id)
        )

        window._jobs.cancel_jobs([active_job, inactive_job])

        assert cancelled_ids == [active_job.id]
        window.close()

    def test_main_window_run_lookup_prefers_active_mapping(
        self, jobs_harness, tmp_path: Path
    ) -> None:
        window = jobs_harness
        service = ProjectService()
        doc = service.create_project(tmp_path / "run_lookup.mufinder", "RunLookup")
        job = service.add_job(
            doc,
            label="job_a",
            workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
        )
        run_1 = CalculationRun(job_id=job.id, run_index=1)
        run_2 = CalculationRun(job_id=job.id, run_index=2)
        doc.runs[run_1.id] = run_1
        doc.runs[run_2.id] = run_2
        window._document = doc

        window._active_run_by_job[job.id] = run_1.id
        assert window._run_for_job(job.id) is run_1

        window._active_run_by_job.clear()
        assert window._run_for_job(job.id) is run_2
        window.close()

    def test_main_window_dashboard_cancel_applies_to_snapshot_rows(
        self, jobs_harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """When the clicked row is in a multi-row snapshot, prompt and apply to all selected rows."""
        from mufinder.app.selection_snapshot import SelectionSnapshotPushButton

        window = jobs_harness
        service = ProjectService()
        doc = service.create_project(tmp_path / "snap_cancel.mufinder", "SnapCancel")
        job0 = service.add_job(
            doc,
            label="j0",
            workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
        )
        job1 = service.add_job(
            doc,
            label="j1",
            workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
        )
        job0.status = JobStatus.ACTIVE
        job0.activity = JobActivity.RUNNING
        job1.status = JobStatus.ACTIVE
        job1.activity = JobActivity.RUNNING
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

        cancel_btn = run_button(window, 0)
        assert isinstance(cancel_btn, SelectionSnapshotPushButton)
        cancel_btn.selection_snapshot_rows = (0, 1)
        cancel_btn.clicked.emit()

        assert len(cancelled) == 1
        assert set(cancelled[0]) == {job0.id, job1.id}
        window.close()

    def test_main_window_dashboard_cancel_single_row_no_prompt(
        self, jobs_harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mufinder.app.selection_snapshot import SelectionSnapshotPushButton

        window = jobs_harness
        service = ProjectService()
        doc = service.create_project(tmp_path / "snap_cancel_single.mufinder", "SnapCancelSingle")
        job0 = service.add_job(
            doc,
            label="j0",
            workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
        )
        job0.status = JobStatus.ACTIVE
        job0.activity = JobActivity.RUNNING
        window._document = doc
        cancelled: list[list[object]] = []
        monkeypatch.setattr(
            window._jobs, "_on_cancel_from_dashboard", lambda ids: cancelled.append(list(ids))
        )
        prompted: list[bool] = []
        monkeypatch.setattr(
            selection_snapshot_module,
            "ask_selection_scope",
            lambda *a, **kw: prompted.append(True) or SelectionScope.ALL_SELECTED,
        )
        window._refresh_jobs_table()

        cancel_btn = run_button(window, 0)
        assert isinstance(cancel_btn, SelectionSnapshotPushButton)
        cancel_btn.selection_snapshot_rows = (0,)
        cancel_btn.clicked.emit()

        assert cancelled == [[job0.id]]
        assert prompted == []
        window.close()

    def test_main_window_dashboard_cancel_unselected_row_no_prompt(
        self, jobs_harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mufinder.app.selection_snapshot import SelectionSnapshotPushButton

        window = jobs_harness
        service = ProjectService()
        doc = service.create_project(tmp_path / "snap_cancel_unsel.mufinder", "SnapCancelUnsel")
        job0 = service.add_job(
            doc,
            label="j0",
            workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
        )
        job1 = service.add_job(
            doc,
            label="j1",
            workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
        )
        job0.status = JobStatus.ACTIVE
        job0.activity = JobActivity.RUNNING
        job1.status = JobStatus.ACTIVE
        job1.activity = JobActivity.RUNNING
        window._document = doc
        cancelled: list[list[object]] = []
        monkeypatch.setattr(
            window._jobs, "_on_cancel_from_dashboard", lambda ids: cancelled.append(list(ids))
        )
        prompted: list[bool] = []
        monkeypatch.setattr(
            selection_snapshot_module,
            "ask_selection_scope",
            lambda *a, **kw: prompted.append(True) or SelectionScope.ALL_SELECTED,
        )
        window._refresh_jobs_table()

        # Snapshot only contains row 0; click Cancel on row 1 (not in snapshot)
        cancel_btn = run_button(window, 1)
        assert isinstance(cancel_btn, SelectionSnapshotPushButton)
        cancel_btn.selection_snapshot_rows = (0,)
        cancel_btn.clicked.emit()

        assert cancelled == [[job1.id]]
        assert prompted == []
        window.close()

    def test_main_window_dashboard_handlers_no_document_are_noops(self, jobs_harness) -> None:
        window = jobs_harness

        window._jobs._on_submit_local_from_dashboard([uuid4()])
        window._jobs._on_resubmit_from_dashboard([uuid4()])
        window._jobs._on_cancel_from_dashboard([uuid4()])
        window._jobs._on_inspect_failed_from_dashboard([uuid4()])

        window.close()

    def test_main_window_dashboard_handlers_forward_selected_jobs(
        self, jobs_harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        window = jobs_harness
        attach_workflow(window, "cutoff")
        service = ProjectService()
        doc = service.create_project(tmp_path / "dashboard_forward.mufinder", "DashboardForward")
        job = service.add_job(
            doc,
            label="job_dash",
            workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
        )
        window._document = doc

        submitted: list[list[object]] = []
        cancelled: list[list[object]] = []
        inspected: list[list[object]] = []
        monkeypatch.setattr(
            window._jobs, "submit_jobs_locally", lambda jobs: submitted.append(jobs)
        )
        monkeypatch.setattr(window._jobs, "cancel_jobs", lambda jobs: cancelled.append(jobs))
        monkeypatch.setattr(
            window._jobs, "inspect_failed_jobs", lambda jobs: inspected.append(jobs)
        )

        window._jobs._on_submit_local_from_dashboard([job.id])
        window._jobs._on_cancel_from_dashboard([job.id])
        window._jobs._on_inspect_failed_from_dashboard([job.id])

        assert submitted == [[job]]
        assert cancelled == [[job]]
        assert inspected == [[job]]

        job.status = JobStatus.ENDED
        job.end_reason = EndReason.CANCELLED
        routed: list[tuple[list[object], dict[str, object]]] = []
        monkeypatch.setattr(
            window._convergence_controller,
            "key_for_job",
            lambda job_id: 300.0 if job_id == job.id else None,
        )
        monkeypatch.setattr(
            window._convergence_controller,
            "run_rows",
            lambda keys, **kwargs: routed.append((list(keys), kwargs)),
        )
        # Resubmit checks for a CASTEP executable before the row asks anything.
        monkeypatch.setattr(
            jobs_controller_module,
            "load_castep_setup",
            lambda _settings: CastepSetup(executable_path="/opt/castep", mpirun_path=""),
        )
        window._jobs._on_resubmit_from_dashboard([job.id])

        # Resubmit is the row's Run: the owning controller runs the job's row.
        assert routed == [([300.0], {"target": "local"})]
        window.close()

    def test_resubmit_runs_no_further_workflow_once_the_window_is_closing(
        self, jobs_harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        window = jobs_harness
        attach_workflow(window, "cutoff")
        attach_workflow(window, "kpoint")
        service = ProjectService()
        doc = service.create_project(tmp_path / "resubmit_closing.mufinder", "ResubmitClosing")
        jobs = [
            service.add_job(doc, label=label, workflow_stage=stage, calc_type=calc_type)
            for label, stage, calc_type in (
                ("ecut", WorkflowStage.CONVERGENCE_CUTOFF, "castep_convergence_cutoff"),
                ("kpt", WorkflowStage.CONVERGENCE_KPOINT, "castep_convergence_kpoint"),
            )
        ]
        for job in jobs:
            job.status = JobStatus.ENDED
            job.end_reason = EndReason.CANCELLED
        window._document = doc
        cutoff, kpoint = window._convergence_controller, window._kpoint_convergence_controller
        rows = {jobs[0].id: (cutoff, 300.0), jobs[1].id: (kpoint, "4x4x4")}
        monkeypatch.setattr(window._jobs, "_row_for_job", lambda job: rows.get(job.id))
        monkeypatch.setattr(
            jobs_controller_module,
            "load_castep_setup",
            lambda _settings: CastepSetup(executable_path="/opt/castep", mpirun_path=""),
        )
        closing = False
        monkeypatch.setattr(
            type(window._cluster_runner), "closing", property(lambda _self: closing)
        )
        ran: list[object] = []

        def run_cutoff(keys, **_kwargs) -> bool:
            nonlocal closing
            ran.append(cutoff)
            closing = True  # The window starts closing during the first group.
            return True

        monkeypatch.setattr(cutoff, "run_rows", run_cutoff)
        monkeypatch.setattr(kpoint, "run_rows", lambda keys, **_kwargs: ran.append(kpoint))

        window._jobs._on_resubmit_from_dashboard([job.id for job in jobs])

        assert ran == [cutoff]

    def test_dashboard_double_click_shows_the_stage_with_the_row_selected(
        self, main_window, qapp, tmp_path: Path
    ) -> None:
        window = main_window
        service, doc, _host = open_project_with_host(window, tmp_path)
        window._convergence_view.configure_requested.emit(
            ConvergenceConfig(
                sweep_values=(300.0, 400.0),
                shared_params={"task": "SINGLEPOINT"},
                overrides={},
                name_prefix="cutoff_convergence",
            )
        )
        job = add_dashboard_job(service, doc, "conv_ecut_400", "failed")
        definition = window._convergence_controller.active_definition()
        definition.parameters["job_ids_by_cutoff"]["400"] = str(job.id)
        window._refresh_ui_after_project_change()
        window._job_tray.set_collapsed(False)
        window._set_active_route("host_structure")
        window.resize(1400, 900)
        window.show()
        try:
            qapp.processEvents()
            table = window._job_dashboard.table
            rect = table.visualRect(
                table.model().index(job_row(window, job.id), window._job_dashboard.LABEL_COLUMN)
            )
            QTest.mouseClick(table.viewport(), Qt.MouseButton.LeftButton, pos=rect.center())
            QTest.mouseDClick(table.viewport(), Qt.MouseButton.LeftButton, pos=rect.center())
            qapp.processEvents()

            assert window._project_navigator.active_route() == "convergence_cutoff"
            assert window._convergence_view._selected_keys() == (400.0,)
        finally:
            window.hide()

    def test_dashboard_open_finds_a_convergence_row_while_the_sweep_lists_an_added_value(
        self, main_window, tmp_path: Path
    ) -> None:
        window = main_window
        service, doc, _host = open_project_with_host(window, tmp_path)
        window._convergence_view.set_form_state(
            {"name_prefix": "extended", "cutoff_energies": [300.0, 400.0]}
        )
        window._convergence_view.configure_requested.emit(window._convergence_view.build_config())
        job = add_dashboard_job(service, doc, "extended_ecut_400", "failed")
        definition = window._convergence_controller.active_definition()
        definition.parameters["job_ids_by_cutoff"]["400"] = str(job.id)
        window._convergence_view.set_form_state(
            {"name_prefix": "extended", "cutoff_energies": [300.0, 400.0, 500.0]}
        )

        window._on_open_in_stage_from_dashboard([job.id])

        assert window._convergence_view._selected_keys() == (400.0,)

    def test_dashboard_open_finds_a_convergence_row_after_the_prefix_changed(
        self, main_window, tmp_path: Path
    ) -> None:
        window = main_window
        service, doc, _host = open_project_with_host(window, tmp_path)
        window._convergence_view.set_form_state(
            {"name_prefix": "before", "cutoff_energies": [300.0, 400.0]}
        )
        window._convergence_view.configure_requested.emit(window._convergence_view.build_config())
        job = add_dashboard_job(service, doc, "before_ecut_400", "failed")
        definition = window._convergence_controller.active_definition()
        definition.parameters["job_ids_by_cutoff"]["400"] = str(job.id)
        window._convergence_view.set_form_state(
            {"name_prefix": "after", "cutoff_energies": [300.0, 400.0]}
        )

        window._on_open_in_stage_from_dashboard([job.id])

        assert window._convergence_view._selected_keys() == (400.0,)

    @pytest.mark.parametrize(
        "stage",
        [
            main_window_module.WorkflowStage.MAGNETIC_FIELD,
            main_window_module.WorkflowStage.CONVERGENCE_KPOINT,
        ],
    )
    def test_dashboard_open_shows_the_page_and_says_when_the_job_has_no_row(
        self, main_window, tmp_path: Path, stage
    ) -> None:
        window = main_window
        service, doc, _host = open_project_with_host(window, tmp_path)
        job = service.add_job(doc, label="orphan", workflow_stage=stage, calc_type="castep")
        job.status = JobStatus.ENDED
        job.end_reason = EndReason.UNKNOWN

        window._on_open_in_stage_from_dashboard([job.id])

        assert window._project_navigator.active_route() == job_stage_key(stage)
        name = job_stage_name(stage)
        assert window.statusBar().currentMessage() == f"orphan has no row on {name} now"

    def test_dashboard_open_clears_an_earlier_no_row_message(
        self, main_window, tmp_path: Path
    ) -> None:
        window = main_window
        service, doc, _host = open_project_with_host(window, tmp_path)
        window._convergence_view.configure_requested.emit(
            ConvergenceConfig(
                sweep_values=(300.0, 400.0),
                shared_params={"task": "SINGLEPOINT"},
                overrides={},
                name_prefix="cleared",
            )
        )
        with_row = add_dashboard_job(service, doc, "cleared_ecut_400", "failed")
        definition = window._convergence_controller.active_definition()
        definition.parameters["job_ids_by_cutoff"]["400"] = str(with_row.id)
        orphan = service.add_job(
            doc,
            label="orphan",
            workflow_stage=main_window_module.WorkflowStage.MAGNETIC_FIELD,
            calc_type="castep",
        )
        orphan.status = JobStatus.ENDED
        orphan.end_reason = EndReason.UNKNOWN
        window._refresh_ui_after_project_change()

        window._on_open_in_stage_from_dashboard([orphan.id])
        assert "orphan has no row" in window.statusBar().currentMessage()

        window._on_open_in_stage_from_dashboard([with_row.id])

        assert window._convergence_view._selected_keys() == (400.0,)
        assert window.statusBar().currentMessage() == ""

    def test_every_workflow_page_can_select_a_job_row(self, main_window, tmp_path: Path) -> None:
        """Each stage with a job table hands back a controller and a view that can find rows."""

        window = main_window
        open_project_with_host(window, tmp_path)
        for stage in main_window_module.WorkflowStage:
            page = window._job_stage_page(stage)
            assert window._project_navigator.has_route(job_stage_key(stage))
            if page is None:
                assert stage in {
                    main_window_module.WorkflowStage.MUON_GENERATION,
                    main_window_module.WorkflowStage.SITE_ANALYSIS,
                    main_window_module.WorkflowStage.MAGNETIC_FIELD,
                }
                continue
            controller, view = page
            assert controller.key_for_job(uuid4()) is None
            assert view.select_rows_for_keys(["no such row"]) is False

    @pytest.mark.parametrize("open_before_showing", [False, True])
    def test_an_empty_dashboard_opens_as_its_strip(
        self, main_window, qapp, tmp_path: Path, open_before_showing: bool
    ) -> None:
        # The dock stays hidden until a project opens, which may be after the first show.
        window = main_window
        root = ProjectService().create_project(tmp_path / "height.mufinder", "Height").project_root
        window.resize(1400, 1000)
        if open_before_showing:
            assert window.open_project(root)
        window.show()
        try:
            qapp.processEvents()
            if not open_before_showing:
                assert window.open_project(root)

            dock = window._job_tray.dock
            strip = dock.minimumSizeHint().height()
            # The tray is placed on a later pass of the event loop, once the show is laid out.
            for _attempt in range(100):
                if dock.isVisible() and dock.height() == strip:
                    break
                QTest.qWait(20)
            # With no jobs to list, only the strip shows.
            assert dock.height() == strip
            assert window._job_dashboard.table.isHidden()
        finally:
            window.hide()

    def test_dismiss_flush_preserves_typing_and_saves_the_typed_value(
        self, project_with_host, monkeypatch, qapp
    ) -> None:
        window, service, document = project_with_host
        host = document.structures[document.project.host_structure_id]
        job = service.add_job(
            document,
            label="failed",
            workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
        )
        job.status = JobStatus.ENDED
        job.end_reason = EndReason.UNKNOWN
        select_route(window, "host_structure")
        edit = window._host_structure_view._propagation_x
        window.show()
        window.activateWindow()
        edit.setFocus()
        qapp.processEvents()
        assert edit.hasFocus()
        edit.selectAll()
        QTest.keyClicks(edit, "00.1")
        cursor = edit.cursorPosition()
        monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *a, **kw: True)
        window._jobs._on_dismiss_from_dashboard([job.id])
        window._flush_dashboard()
        assert job.dismissed_at is not None
        assert edit.text() == "00.1"
        assert edit.cursorPosition() == cursor
        assert edit.hasFocus()
        QTest.keyClicks(edit, "2")
        QTest.keyClick(edit, Qt.Key.Key_Tab)
        assert edit.text() == "00.12"
        window._save_project()
        loaded = service.load_project(document.project_root)
        assert host.properties["propagation_vector"][0] == 0.12
        assert loaded.structures[host.id].properties["propagation_vector"][0] == 0.12

    def test_host_refresh_updates_an_idle_field(self, project_with_host) -> None:
        window, _service, document = project_with_host
        host = document.structures[document.project.host_structure_id]
        host.properties["propagation_vector"] = [0.25, 0.0, 0.0]
        window._refresh_host_structure_view()
        assert window._host_structure_view._propagation_x.text() == "0.25"

    def test_reopening_the_same_project_replaces_unfinished_host_text(
        self, project_with_host, qapp
    ):
        window, _service, document = project_with_host
        root = document.project_root
        window._save_project()
        select_route(window, "host_structure")
        window.show()
        window.activateWindow()
        edit = window._host_structure_view._propagation_x
        edit.setFocus()
        qapp.processEvents()
        edit.selectAll()
        QTest.keyClicks(edit, "-")
        assert edit.text() == "-"
        assert window.open_project(root)
        assert edit.text() == "0"
        assert not edit.isModified()

    @pytest.mark.parametrize("leave_focus", [False, True])
    def test_energy_barrier_draft_limit_survives_a_dashboard_flush(
        self, project_with_host, qapp, leave_focus
    ):
        window, _service, _document = project_with_host
        select_route(window, "energy_barriers")
        view = window._energy_barriers_view
        window.show()
        view.open_add_hops_dialog()
        dialog = view.add_hops_dialog()
        edit = dialog._max_length_input
        dialog.activateWindow()
        edit.setFocus()
        qapp.processEvents()
        QTest.keyClicks(edit, "2.5")
        if leave_focus:
            QTest.keyClick(edit, Qt.Key.Key_Tab)
        window._request_dashboard_flush(failure_message="Autosave failed")
        window._flush_dashboard()
        assert edit.text() == "2.5"
        dialog.reject()

    def test_rapid_second_dismiss_refreshes_immediately_without_spurious_dialog(
        self, jobs_harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Dismissing refreshes the table synchronously so a rapid second click never hits a stale row."""

        from PySide6.QtWidgets import QMessageBox

        from tests.support.dashboard import dismiss_button

        harness = jobs_harness
        service = ProjectService()
        doc = service.create_project(tmp_path / "rapid_dismiss.mufinder", "RapidDismiss")
        harness._document = doc
        first = add_dashboard_job(service, doc, "j0", "failed")
        second = add_dashboard_job(service, doc, "j1", "failed")
        harness._job_dashboard.refresh()

        monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_k: True)
        info_calls: list[tuple[str, str]] = []
        monkeypatch.setattr(
            QMessageBox,
            "information",
            lambda _parent, title, text, *_a, **_k: info_calls.append((title, text)),
        )

        # First click: even before the coalesced flush fires, row 0 is already removed.
        btn0 = dismiss_button(harness._job_dashboard, 0)
        btn0.click()
        assert first.dismissed_at is not None
        assert harness._dashboard_flush_pending
        assert harness._job_dashboard.table.rowCount() == 1
        assert harness._job_dashboard.job_id_at_row(0) == second.id

        # A stale click delivered to the already-dismissed job does nothing and shows no dialog.
        harness._job_dashboard.dispatch_action(btn0, first.id, "dismiss")
        assert info_calls == []

        # An immediate second click on row 0 dismisses the next job cleanly.
        dismiss_button(harness._job_dashboard, 0).click()
        assert second.dismissed_at is not None
        assert harness._job_dashboard.table.rowCount() == 0
        assert info_calls == []

        # With Show dismissed checked, dismissing a row hides its Dismiss button right away.
        third = add_dashboard_job(service, doc, "j2", "failed")
        harness._job_dashboard.show_dismissed_box.setChecked(True)
        harness._job_dashboard.refresh()
        row = job_row(harness._job_dashboard, third.id)
        btn2 = dismiss_button(harness._job_dashboard, row)
        assert not btn2.isHidden()
        btn2.click()
        assert third.dismissed_at is not None
        assert btn2.isHidden()
        assert info_calls == []
        harness.close()


class TestDashboardCancellationAndChecks:
    def test_dashboard_offers_retrieval_for_a_cluster_job_mufinder_lost_track_of(
        self, jobs_harness, tmp_path
    ):
        window = jobs_harness
        service = ProjectService()
        doc = service.create_project(tmp_path / "orphaned.mufinder", "Orphaned")
        orphaned_cluster_job(service, doc)
        window._document = doc
        _connect_to_scarf(window)

        window._refresh_jobs_table()

        assert row_actions(window) == ("Resubmit…", "Check now", "✕")
        window.close()

    def test_dismissing_a_job_with_unretrieved_output_says_so(
        self, jobs_harness, tmp_path, monkeypatch
    ):
        window = jobs_harness
        service = ProjectService()
        doc = service.create_project(tmp_path / "dismiss_orphan.mufinder", "DismissOrphan")
        job = orphaned_cluster_job(service, doc)
        window._document = doc
        window._refresh_jobs_table()
        prompts: list[tuple[str, ...]] = []
        monkeypatch.setattr(
            workflow_table_utils,
            "confirm_destructive",
            lambda _parent, *prompt, **_k: prompts.append(prompt) or False,
        )

        window._job_dashboard.run_menu_action("dismiss", [job.id])

        assert prompts == [
            (
                "Dismiss job",
                "Dismiss job 'o0' from the dashboard?",
                f"The job stays in the project. Show it again with {quote_control('Show dismissed')}.\n\n"
                "Its result is not in the project yet. Dismissing does not fetch it from SCARF; "
                f"use {quote_control('Check now')} or {quote_control('Refresh queue')} first to keep it.",
                "Dismiss job",
            )
        ]
        assert job.dismissed_at is None
        window.close()

    def test_cancelling_a_cluster_job_with_no_scheduler_id_cancels_it_in_the_project(
        self, jobs_harness, tmp_path
    ):
        # The scheduler cannot be asked to cancel a job it gave no ID for, so the
        # row would otherwise stay active with no way out.
        window = jobs_harness
        service = ProjectService()
        doc = service.create_project(tmp_path / "cancel_untracked.mufinder", "CancelUntracked")
        job = add_dashboard_job(service, doc, "u0", JobStatus.DEFINED)
        job.execution_target = "SCARF"
        service.submit_job(job)
        job.submitted_at = datetime.now(UTC) - timedelta(minutes=10)
        window._document = doc
        window._refresh_jobs_table()

        window._jobs.cancel_jobs([job])

        assert job_status_word(job) == "cancelled"
        assert window.statusBar().currentMessage() == (
            "Cancelled 1 job in the project; SCARF was not contacted for jobs it could not be "
            "asked about"
        )
        window.close()

    def test_cancel_reports_jobs_the_cluster_was_and_was_not_asked_about_separately(
        self, jobs_harness, tmp_path, monkeypatch
    ):
        window = jobs_harness
        service = ProjectService()
        doc = service.create_project(tmp_path / "cancel_mixed.mufinder", "CancelMixed")
        old = datetime.now(UTC) - timedelta(minutes=10)
        jobs = []
        for label in ("m0", "m1", "u0"):
            job = add_dashboard_job(service, doc, label, JobStatus.DEFINED)
            job.execution_target = "SCARF"
            service.submit_job(job)
            job.submitted_at = old
            jobs.append(job)
        for index, job in enumerate(jobs[:2]):
            job.remote_job_id = f"41277{index}"
        window._cluster_runner._connected = True
        window._cluster_runner._connected_cluster_name = "SCARF"
        window._document = doc
        requested: list[tuple] = []
        monkeypatch.setattr(window._cluster_runner, "cancel", requested.extend)

        window._jobs.cancel_jobs(jobs)

        assert window.statusBar().currentMessage() == (
            "Cancellation requested for 2 jobs; cancelled 1 job in the project (SCARF was not "
            "contacted for jobs it could not be asked about)"
        )
        assert requested == [(jobs[0].id, "412770", "SCARF"), (jobs[1].id, "412771", "SCARF")]
        window.close()

    @pytest.mark.parametrize(
        ("count", "refused", "connected", "failed"),
        [
            pytest.param(1, {"412770"}, True, [0], id="one-refused"),
            pytest.param(3, {"412770", "412772"}, True, [0, 2], id="some-of-several-refused"),
            pytest.param(2, set(), False, [0, 1], id="connection-dropped"),
        ],
    )
    def test_a_cancel_the_scheduler_refuses_warns_once_and_leaves_the_job_active(
        self, jobs_harness, tmp_path, monkeypatch, count, refused, connected, failed
    ):
        # Issue 377: the cancel is made on the cluster worker, whose failure went unreported.
        window = jobs_harness
        service = ProjectService()
        doc = service.create_project(tmp_path / "cancel_refused.mufinder", "CancelRefused")
        jobs = _cluster_jobs_on_scarf(window, service, doc, count)
        runner = window._cluster_runner._runner
        scheduler = _RefusingScheduler(refused)
        runner._ssh, runner._scheduler, runner._config = FakeSSH(), scheduler, _cluster("SCARF")
        runner._ssh.is_connected = connected
        warnings: list[tuple] = []
        monkeypatch.setattr(
            jobs_controller_module,
            "show_detailed_warning",
            lambda _parent, title, summary, checks=(), details=None: warnings.append(
                (
                    title,
                    summary,
                    tuple(checks),
                    details,
                    window.statusBar().currentMessage(),
                    _cluster_widgets(window)[0].text(),
                )
            ),
        )

        window._jobs.cancel_jobs(jobs)

        requested = f"Cancellation requested for {plural(count, 'job')}"
        assert window.statusBar().currentMessage() == requested
        assert pump_until(lambda: bool(warnings))
        assert not pump_until(lambda: len(warnings) > 1, timeout=0.2)
        title, summary, checks, details, status, connection = warnings[0]
        assert title == "Cluster cancellation failed"
        for index in failed:
            assert f"'c{index}' (scheduler job 41277{index})" in summary
        assert details
        assert checks
        # The status bar no longer says the cancel went ahead.
        lost = "" if connected else ": the connection was lost"
        assert status == f"Could not cancel {plural(len(failed), 'job')} on SCARF{lost}"
        assert window.statusBar().currentMessage() == status
        # Issue 382: a dropped connection shows as lost, before the warning says so;
        # a refusal leaves the connection open.
        assert window._cluster_runner.is_connected == connected
        assert ("Connection to SCARF lost" in connection) != connected
        assert ("The connection to SCARF was lost" in summary) != connected
        for index, job in enumerate(jobs):
            if index in failed:
                # It may still be running, so it stays active and Cancel is offered again.
                assert job.status == JobStatus.ACTIVE
            else:
                assert job_status_word(job) == "cancelled"
        assert scheduler.cancels == ([job.remote_job_id for job in jobs] if connected else [])
        window.close()

    def test_a_cancel_meant_for_another_cluster_is_named_by_that_cluster(
        self, jobs_harness, tmp_path, monkeypatch
    ):
        # The failure names the cluster the cancel was meant for, also once its job has
        # left the project (another project opened meanwhile), never the connected one.
        window = jobs_harness
        service = ProjectService()
        doc = service.create_project(tmp_path / "other_project.mufinder", "OtherProject")
        window._document = doc
        _connected_to(window, "Redwood")
        warnings: list[tuple] = []
        monkeypatch.setattr(
            jobs_controller_module,
            "show_detailed_warning",
            lambda _parent, title, summary, checks=(), details=None: warnings.append(summary),
        )

        window._cluster_runner.cancels_failed.emit(
            [(uuid4(), "412770", "Not connected to SCARF", CANCEL_NOT_CONNECTED, "SCARF")]
        )

        assert warnings == [
            "MuFinder is not connected to SCARF, so a job (scheduler job 412770) was not "
            "cancelled. If it is still queued or running, it carries on."
        ]
        assert window.statusBar().currentMessage() == (
            "Could not cancel 1 job on SCARF: MuFinder is not connected to SCARF"
        )
        window.close()

    def test_cancel_cancels_local_jobs_before_the_cluster_ones(
        self, jobs_harness, tmp_path, monkeypatch
    ):
        # Issue 111: a killed local job's freed slot must not start a queued local job
        # still to be cancelled, so every local job is cancelled before a cluster
        # cancel can report back.
        window = jobs_harness
        service = ProjectService()
        doc = service.create_project(tmp_path / "cancel_order.mufinder", "CancelOrder")
        (cluster_job,) = _cluster_jobs_on_scarf(window, service, doc, 1)
        local_jobs = [add_dashboard_job(service, doc, label, "running") for label in "ab"]
        events: list[str] = []
        monkeypatch.setattr(
            window._cluster_runner, "cancel", lambda requests: events.append(f"cluster {requests}")
        )
        labels = {job.id: job.label for job in local_jobs}
        monkeypatch.setattr(
            window._local_runner, "cancel", lambda job_id: events.append(f"local {labels[job_id]}")
        )

        window._jobs.cancel_jobs([local_jobs[0], cluster_job, local_jobs[1]])

        assert events == ["local a", "local b", f"cluster {[(cluster_job.id, '412770', 'SCARF')]}"]
        window.close()

    @pytest.mark.parametrize(
        "answer, charged",
        [("keep", False), ("project", False), ("reconnect", False), ("keep", True)],
    )
    def test_cancel_offers_to_reconnect_to_a_jobs_cluster_that_is_not_connected(
        self, jobs_harness, tmp_path, cluster_worker, answer, charged
    ):
        window = jobs_harness
        service = ProjectService()
        doc = service.create_project(tmp_path / "offer.mufinder", "Offer")
        job = _cluster_job(service, doc, "c0", "SCARF", "412770")
        if charged:
            job.workflow_stage = WorkflowStage.MUON_RELAXATION
            job.calc_type = muon_relaxation_calc_type("muonium")
            job.label = "Site <1>"
        window._document = doc
        cluster_worker.answers = [answer]

        window._jobs.cancel_jobs([job])

        (question,) = cluster_worker.questions
        assert question.title == "Cluster not connected"
        if charged:
            assert "Mu" in question.text
            assert "Site &lt;1&gt; (muonium)" in question.text
        else:
            assert question.text == "SCARF is not connected. Reconnect to cancel 'c0' there?"
        assert question.labels == ["Reconnect and cancel", "Cancel in project only", "Don't cancel"]
        # The safe choice changes nothing: no connection, no cancel the cluster never got.
        assert question.default == question.escape == "keep"
        if answer == "keep":
            assert cluster_worker.events == []
            assert job.status == JobStatus.ACTIVE
            assert not cancel_not_sent_to_cluster(job)
            assert window.statusBar().currentMessage() == "Did not cancel 1 job on SCARF"
        elif answer == "project":
            assert cluster_worker.events == []
            assert cancel_not_sent_to_cluster(job)
            assert window.statusBar().currentMessage() == (
                "Cancelled 1 job in the project; SCARF was not contacted for jobs it could not be "
                "asked about"
            )
        else:
            assert window.statusBar().currentMessage() == "Cancellation requested for 1 job"
            assert pump_until(lambda: job.status == JobStatus.ENDED)
            assert cluster_worker.events == [("connect", "SCARF"), ("cancel", "412770")]
            assert job_status_word(job) == "cancelled" and not cancel_not_sent_to_cluster(job)
            assert window._cluster_runner.connected_cluster_name == "SCARF"
        window.close()

    @pytest.mark.parametrize("then", ["project", "reconnect", "keep"])
    def test_a_reconnect_that_fails_asks_again_with_why(
        self, jobs_harness, tmp_path, cluster_worker, monkeypatch, then
    ):
        window = jobs_harness
        service = ProjectService()
        doc = service.create_project(tmp_path / "offer_failed.mufinder", "OfferFailed")
        jobs = [_cluster_job(service, doc, f"c{i}", "SCARF", f"41277{i}") for i in range(2)]
        window._document = doc
        cluster_worker.failing = {"SCARF"}
        cluster_worker.answers = ["reconnect", then]
        warnings: list[str] = []
        monkeypatch.setattr(
            jobs_controller_module,
            "show_detailed_warning",
            lambda _p, title, *_a, **_k: warnings.append(title),
        )

        def connect_on_retry():
            if len(cluster_worker.questions) == 2:
                cluster_worker.failing.clear()

        cluster_worker.connect_hook = connect_on_retry

        window._jobs.cancel_jobs(jobs)

        first, second = cluster_worker.questions
        assert first.text == "SCARF is not connected. Reconnect to cancel 2 jobs there?"
        # The failure is in the question itself, so the project-only choice is still there.
        assert warnings == []
        assert second.text == "Could not connect to SCARF.\n\n2 jobs on SCARF were not cancelled."
        assert second.keys == ["reconnect", "project", "keep"]
        if then == "project":
            assert cluster_worker.events == [("connect", "SCARF")]
            assert all(cancel_not_sent_to_cluster(job) for job in jobs)
        elif then == "keep":
            assert cluster_worker.events == [("connect", "SCARF")]
            assert all(job.status == JobStatus.ACTIVE for job in jobs)
            assert window.statusBar().currentMessage() == "Did not cancel 2 jobs on SCARF"
        else:
            assert pump_until(lambda: all(job.status == JobStatus.ENDED for job in jobs))
            assert cluster_worker.events == [
                ("connect", "SCARF"),
                ("connect", "SCARF"),
                ("cancel", "412770"),
                ("cancel", "412771"),
            ]
        window.close()

    def test_cancel_reconnects_cluster_by_cluster_after_the_connected_one(
        self, jobs_harness, tmp_path, cluster_worker, monkeypatch
    ):
        # One question for every cluster that is not connected; each cluster's cancels
        # reach it on the worker before the next connect closes its connection.
        window = jobs_harness
        service = ProjectService()
        doc = service.create_project(tmp_path / "offer_several.mufinder", "OfferSeveral")
        local = add_dashboard_job(service, doc, "a", "running")
        on_scarf = _cluster_job(service, doc, "s0", "SCARF", "100")
        on_redwood = [_cluster_job(service, doc, f"r{i}", "Redwood", f"20{i}") for i in range(2)]
        on_glamdring = _cluster_job(service, doc, "g0", "Glamdring", "300")
        no_id = _cluster_job(service, doc, "n0", "Redwood")
        window._document = doc
        runner = window._cluster_runner._runner
        runner._ssh, runner._scheduler, runner._config = (
            FakeSSH(),
            SlurmScheduler(),
            _cluster("SCARF"),
        )
        _connected_to(window, "SCARF")
        gui: list[str] = []
        monkeypatch.setattr(window._local_runner, "cancel", lambda _job_id: gui.append("local a"))
        cluster_worker.on_question = lambda: gui.append("question")
        cluster_worker.answers = ["reconnect"]
        reconnect = window._jobs._reconnect_to_cluster

        def minute_check_falls_due(target):
            # Neither this nor the check a new connection starts runs ahead of its cancels.
            window._jobs.check_jobs()
            return reconnect(target)

        monkeypatch.setattr(window._jobs, "_reconnect_to_cluster", minute_check_falls_due)

        window._jobs.cancel_and_dismiss(
            [on_redwood[0].id, local.id, on_glamdring.id, on_scarf.id, no_id.id, on_redwood[1].id],
            [],
        )

        # Local jobs are cancelled before anything runs an event loop.
        assert gui == ["local a", "question"]
        (question,) = cluster_worker.questions
        assert question.text == (
            "Redwood and Glamdring are not connected. Reconnect to cancel 3 jobs there "
            "(2 on Redwood and 1 on Glamdring)?"
        )
        # The status bar says what each job came to, before the worker's answers arrive.
        assert window.statusBar().currentMessage() == (
            "Cancellation requested for 5 jobs; cancelled 1 job in the project (Redwood was not "
            "contacted for jobs it could not be asked about)"
        )
        assert pump_until(lambda: len(cluster_worker.events) == 6)
        assert cluster_worker.events == [
            ("cancel", "100"),
            ("connect", "Redwood"),
            ("cancel", "200"),
            ("cancel", "201"),
            ("connect", "Glamdring"),
            ("cancel", "300"),
        ]
        assert not pump_until(lambda: len(cluster_worker.events) > 6, timeout=0.2)
        assert cancel_not_sent_to_cluster(no_id)
        window.close()

    def test_a_cancel_never_reaches_a_cluster_connected_after_it_was_asked_for(
        self, jobs_harness, tmp_path, cluster_worker, monkeypatch
    ):
        # Review of #382: Reconnect and cancel for a Redwood job waits behind long work
        # on the worker and times out, and the user answers Don't cancel. While SCARF
        # still shows connected, a SCARF job is cancelled; Redwood's connect then runs
        # before that cancel, and the SCARF job's scheduler job ID may name another job
        # on Redwood. Real controller and runner, on the worker thread.
        window = jobs_harness
        service = ProjectService()
        doc = service.create_project(tmp_path / "late_connect.mufinder", "LateConnect")
        on_redwood = _cluster_job(service, doc, "r0", "Redwood", "500")
        on_scarf = _cluster_job(service, doc, "s0", "SCARF", "412770")
        window._document = doc
        runner = window._cluster_runner._runner
        runner._ssh, runner._scheduler, runner._config = (
            FakeSSH(),
            SlurmScheduler(),
            _cluster("SCARF"),
        )
        _connected_to(window, "SCARF")
        monkeypatch.setattr(runner, "cancel", ClusterJobRunner.cancel.__get__(runner))
        sent: list[tuple[str | None, str]] = []
        monkeypatch.setattr(
            SlurmScheduler,
            "cancel",
            lambda _self, _ssh, job_id: sent.append((runner.connected_cluster_name, job_id)),
        )
        warnings: list[tuple] = []
        monkeypatch.setattr(
            jobs_controller_module,
            "show_detailed_warning",
            lambda _parent, title, summary, checks=(), details=None: warnings.append(
                (title, summary, tuple(checks), _cluster_widgets(window)[0].text())
            ),
        )

        class _QuickWatchdog(jobs_controller_module.QTimer):
            # The three-minute wait for a connection runs out at once.
            def setInterval(self, msec: int) -> None:
                super().setInterval(50 if msec == 180_000 else msec)

        long_work = threading.Event()
        window._cluster_runner._async_task.emit(lambda: long_work.wait(10))
        cluster_worker.answers = ["reconnect", "keep"]
        try:
            with monkeypatch.context() as quick:
                quick.setattr(jobs_controller_module, "QTimer", _QuickWatchdog)
                window._jobs.cancel_jobs([on_redwood])

            assert cluster_worker.questions[1].text.startswith("Could not connect to Redwood")
            assert window._cluster_runner.connected_cluster_name == "SCARF"
            window._jobs.cancel_jobs([on_scarf])
        finally:
            # The worker is never left blocked for the next test, whatever failed here.
            long_work.set()

        assert pump_until(lambda: bool(warnings))
        assert not pump_until(lambda: len(warnings) > 1, timeout=0.2)
        # The late connection is followed by its usual check, as any connection is.
        assert cluster_worker.events[0] == ("connect", "Redwood")
        # Nothing reached any scheduler: not Redwood's, under the SCARF job's ID.
        assert sent == []
        title, summary, checks, connection = warnings[0]
        assert title == "Cluster cancellation failed"
        assert summary == (
            "MuFinder is not connected to SCARF, so 's0' (scheduler job 412770) was not "
            "cancelled. If it is still queued or running, it carries on."
        )
        assert checks[0] == (
            "Use 'Cancel' in the Job Dashboard again: it offers to reconnect to SCARF first."
        )
        assert window.statusBar().currentMessage() == (
            "Could not cancel 1 job on SCARF: MuFinder is not connected to SCARF"
        )
        # Neither cluster reads as lost: Redwood is connected, SCARF was left in order.
        assert "lost" not in connection
        assert window._cluster_runner.connected_cluster_name == "Redwood"
        assert on_scarf.status == JobStatus.ACTIVE and not cancel_not_sent_to_cluster(on_scarf)
        assert on_redwood.status == JobStatus.ACTIVE

        # The advice works: Cancel again offers to reconnect, then cancels on SCARF.
        cluster_worker.answers = ["reconnect"]
        window._jobs.cancel_jobs([on_scarf])

        assert pump_until(lambda: on_scarf.status == JobStatus.ENDED)
        assert sent == [("SCARF", "412770")]
        window.close()

    @pytest.mark.parametrize("asks", ["nothing", "password", "host_key"])
    def test_closing_the_window_while_cancel_connects_asks_and_cancels_nothing_more(
        self, jobs_harness, tmp_path, cluster_worker, monkeypatch, asks
    ):
        # The window closes while Cancel's reconnect is connecting: the connection is
        # closed under it and fails, and nothing more is asked (no question, password or
        # host key), connected to or cancelled.
        window = jobs_harness
        service = ProjectService()
        doc = service.create_project(tmp_path / "close_connecting.mufinder", "CloseConnecting")
        on_redwood = _cluster_job(service, doc, "r0", "Redwood", "500")
        on_glamdring = _cluster_job(service, doc, "g0", "Glamdring", "300")
        window._document = doc
        redwood = _cluster("Redwood")
        if asks == "password":
            redwood = replace(redwood, auth_method="password")
        monkeypatch.setattr(
            jobs_controller_module,
            "load_cluster_configs",
            lambda _settings: [redwood, _cluster("Glamdring")],
        )
        prompts: list[str] = []
        monkeypatch.setattr(
            jobs_controller_module,
            "prompt_for_cluster_credentials",
            lambda _parent, config: prompts.append(f"credentials {config.name}"),
        )
        monkeypatch.setattr(
            jobs_controller_module,
            "prompt_to_trust_host_key",
            lambda _parent, config, _error: prompts.append(f"host key {config.name}"),
        )
        closing = window._cluster_runner._tasks.closing
        connecting = threading.Event()

        def connect_until_closed():
            # Connecting while the window closes; closing ends the connection attempt.
            connecting.set()
            if closing.wait(10) and asks == "host_key":
                raise SSHUnknownHostKeyError(
                    hostname="redwood.invalid",
                    port=22,
                    algorithm="ssh-ed25519",
                    fingerprint_sha256="SHA256:test",
                    key_base64="AAAA",
                )
            cluster_worker.failing.add("Redwood")

        # Closes only once the worker is inside the connect, as when the user closes the
        # window while its progress shows; stopped whatever happens, so it outlives no test.
        poll = QTimer()
        poll.setInterval(10)

        def close_once_connecting():
            if connecting.is_set():
                poll.stop()
                window.close()

        poll.timeout.connect(close_once_connecting)
        cluster_worker.connect_hook = connect_until_closed
        cluster_worker.answers = ["reconnect", "keep"]
        poll.start()
        try:
            window._jobs.cancel_jobs([on_redwood, on_glamdring])
        finally:
            poll.stop()

        assert len(cluster_worker.questions) == 1
        assert prompts == []
        assert cluster_worker.events == [("connect", "Redwood")]
        for job in (on_redwood, on_glamdring):
            assert job.status == JobStatus.ACTIVE and not cancel_not_sent_to_cluster(job)

    def test_closing_the_window_at_cancels_credentials_prompt_connects_nothing_more(
        self, jobs_harness, tmp_path, cluster_worker, monkeypatch
    ):
        # The window closes while the password is asked for: the reconnect does not try again.
        window = jobs_harness
        service = ProjectService()
        doc = service.create_project(tmp_path / "close_at_prompt.mufinder", "CloseAtPrompt")
        job = _cluster_job(service, doc, "r0", "Redwood", "500")
        window._document = doc
        redwood = replace(_cluster("Redwood"), auth_method="password")
        monkeypatch.setattr(jobs_controller_module, "load_cluster_configs", lambda _s: [redwood])
        cluster_worker.failing.add("Redwood")
        cluster_worker.answers = ["reconnect", "keep"]

        def close_while_asking(_parent, _config):
            window.close()
            cluster_worker.failing.discard("Redwood")
            return SSHCredentials()

        monkeypatch.setattr(
            jobs_controller_module, "prompt_for_cluster_credentials", close_while_asking
        )

        window._jobs.cancel_jobs([job])

        assert cluster_worker.events == [("connect", "Redwood")]
        assert len(cluster_worker.questions) == 1
        assert job.status == JobStatus.ACTIVE and not cancel_not_sent_to_cluster(job)

    def test_no_cluster_check_is_queued_while_cancel_asks_again(
        self, jobs_harness, tmp_path, cluster_worker, monkeypatch
    ):
        # A connection that completes after its wait timed out, while the question is
        # asked again, starts no check, and the minute's check leaves cluster jobs alone.
        window = jobs_harness
        service = ProjectService()
        doc = service.create_project(tmp_path / "late_check.mufinder", "LateCheck")
        job = _cluster_job(service, doc, "r0", "Redwood", "500")
        window._document = doc

        class _QuickWatchdog(jobs_controller_module.QTimer):
            def setInterval(self, msec: int) -> None:
                super().setInterval(50 if msec == 180_000 else msec)

        long_work = threading.Event()
        window._cluster_runner._async_task.emit(lambda: long_work.wait(10))
        seen_while_asked: list[tuple] = []

        def while_asked_again():
            if len(cluster_worker.questions) == 2:
                long_work.set()
                assert pump_until(
                    lambda: window._cluster_runner.connected_cluster_name == "Redwood"
                )
                window._jobs.check_jobs()
                # Anything queued meanwhile has reached the worker by now.
                done = threading.Event()
                window._cluster_runner._async_task.emit(done.set)
                assert pump_until(done.is_set)
                seen_while_asked.extend(cluster_worker.events)

        cluster_worker.on_question = while_asked_again
        cluster_worker.answers = ["reconnect", "keep"]
        try:
            with monkeypatch.context() as quick:
                quick.setattr(jobs_controller_module, "QTimer", _QuickWatchdog)
                window._jobs.cancel_jobs([job])
        finally:
            long_work.set()

        assert seen_while_asked == [("connect", "Redwood")]
        assert job.status == JobStatus.ACTIVE
        window.close()

    @pytest.mark.parametrize(
        ("change", "answer"),
        [
            ("ended", "reconnect"),
            ("removed", "reconnect"),
            ("connected", "reconnect"),
            # The cluster is not contacted, as answered, though it came back.
            ("connected", "project"),
            ("project replaced", "reconnect"),
        ],
    )
    def test_cancel_looks_at_each_job_again_after_its_question(
        self, jobs_harness, tmp_path, cluster_worker, change, answer
    ):
        window = jobs_harness
        service = ProjectService()
        doc = service.create_project(tmp_path / "offer_changed.mufinder", "OfferChanged")
        job = _cluster_job(service, doc, "c0", "SCARF", "412770")
        window._document = doc
        runner = window._cluster_runner._runner

        def meanwhile():
            if change == "ended":
                set_job_state(job, "failed")
            elif change == "removed":
                del doc.jobs[job.id]
            elif change == "connected":
                runner._ssh, runner._scheduler = FakeSSH(), SlurmScheduler()
                runner._config = _cluster("SCARF")
                _connected_to(window, "SCARF")
            else:
                window._document = service.create_project(tmp_path / "other.mufinder", "Other")

        cluster_worker.on_question = meanwhile
        cluster_worker.answers = [answer]

        window._jobs.cancel_jobs([job])

        if answer == "project":
            assert not pump_until(lambda: bool(cluster_worker.events), timeout=0.2)
            assert cancel_not_sent_to_cluster(job)
        elif change == "connected":
            # Its cluster came back: cancelled there, without connecting again.
            assert pump_until(lambda: bool(cluster_worker.events))
            assert cluster_worker.events == [("cancel", "412770")]
        else:
            assert not pump_until(lambda: bool(cluster_worker.events), timeout=0.2)
            assert not cancel_not_sent_to_cluster(job)
        window.close()

    def test_a_cancel_that_fails_while_cancel_asks_is_reported_with_its_answer(
        self, jobs_harness, tmp_path, cluster_worker, monkeypatch
    ):
        window = jobs_harness
        service = ProjectService()
        doc = service.create_project(tmp_path / "offer_held.mufinder", "OfferHeld")
        on_scarf = _cluster_job(service, doc, "s0", "SCARF", "100")
        on_redwood = _cluster_job(service, doc, "r0", "Redwood", "200")
        window._document = doc
        runner = window._cluster_runner._runner
        runner._ssh, runner._scheduler, runner._config = (
            FakeSSH(),
            SlurmScheduler(),
            _cluster("SCARF"),
        )
        _connected_to(window, "SCARF")
        cluster_worker.dropping = {"100"}
        warnings: list[str] = []
        monkeypatch.setattr(
            jobs_controller_module,
            "show_detailed_warning",
            lambda _p, _title, summary, *_a, **_k: warnings.append(summary),
        )
        # The connected cluster's cancel fails while the question is open.
        cluster_worker.on_question = lambda: pump_until(lambda: bool(warnings))
        cluster_worker.answers = ["keep"]

        window._jobs.cancel_jobs([on_scarf, on_redwood])

        assert warnings and warnings[0].startswith("The connection to SCARF was lost")
        assert window.statusBar().currentMessage() == (
            "Cancellation requested for 1 job; did not cancel 1 job on Redwood; could not cancel "
            "1 job on SCARF: the connection was lost"
        )
        assert on_scarf.status == on_redwood.status == JobStatus.ACTIVE
        assert "Connection to SCARF lost" in _cluster_widgets(window)[0].text()
        window.close()

    def test_a_finished_cluster_job_whose_result_cannot_be_recorded_fails_with_the_reason(
        self, jobs_harness, tmp_path, monkeypatch
    ):
        # If recording the result raises, the job fails with the reason instead of
        # staying active.
        window = jobs_harness
        service = ProjectService()
        doc = service.create_project(tmp_path / "record_fails.mufinder", "RecordFails")
        job = add_dashboard_job(service, doc, "f0", JobStatus.DEFINED)
        # The retrieval must have an owned destination before recording can fail.
        (doc.project_root / "files" / job.workflow_stage.value / job.label).mkdir(parents=True)
        job.execution_target = "SCARF"
        job.remote_job_id = "4127731"
        job.remote_directory = "/remote/f0"
        service.submit_job(job)
        service.mark_job_active(job, JobActivity.RUNNING)
        service.mark_job_active(job, JobActivity.RETRIEVING)
        window._document = doc
        window._refresh_jobs_table()

        def _raise(*_args, **_kwargs):
            raise RuntimeError("unexpected output layout")

        monkeypatch.setattr(jobs_controller_module, "merge_controller_result", _raise)

        window._jobs._on_cluster_job_checked(
            job.id,
            JobEvidence(
                checked_at=datetime.now(UTC),
                scheduler=SchedulerState.COMPLETED,
                output=OutputState.COMPLETE,
                parsed=jobs_controller_module.CastepResult(completed=True, total_energy=-1.0),
                remote_job_id="4127731",
                remote_directory="/remote/f0",
            ),
        )

        assert job_status_word(job) == "failed"
        assert job.error_message == (
            "The job's output was retrieved, but MuFinder could not record the result: "
            "unexpected output layout"
        )
        assert doc.results == {}
        assert all(run.result_id is None for run in doc.runs.values())
        # The cluster wrapper must not report the opposite outcome afterwards.
        assert window.statusBar().currentMessage() == "Could not record the result of f0"
        window.close()

    def test_an_error_after_a_job_completed_keeps_its_result(
        self, jobs_harness, tmp_path, monkeypatch
    ):
        # Whatever raises once the result is stored must not strip it from a
        # completed job.
        window = jobs_harness
        service = ProjectService()
        doc = service.create_project(tmp_path / "late_error.mufinder", "LateError")
        job = add_dashboard_job(service, doc, "c0", JobStatus.DEFINED)
        service.submit_job(job)
        service.mark_job_active(job, JobActivity.RUNNING)
        window._document = doc

        def _raise(*_args, **_kwargs):
            raise RuntimeError("flush failed")

        monkeypatch.setattr(window, "_request_dashboard_flush", _raise)

        window._jobs._on_local_job_finished(
            job.id, jobs_controller_module.CastepResult(completed=True, total_energy=-1.0)
        )

        assert job.status == JobStatus.COMPLETED
        assert len(doc.results) == 1
        window.close()

    def test_dashboard_check_now_stays_on_the_row_whether_or_not_the_cluster_is_connected(
        self, jobs_harness, tmp_path
    ):
        # Pressing it on a closed connection connects first, so it never goes away.
        window = jobs_harness
        service = ProjectService()
        doc = service.create_project(tmp_path / "connects.mufinder", "Connects")
        orphaned_cluster_job(service, doc)
        window._document = doc
        window._refresh_jobs_table()
        assert row_actions(window) == ("Resubmit…", "Check now", "✕")

        _connect_to_scarf(window)
        window._jobs._on_cluster_connection_status_changed(True)
        assert row_actions(window) == ("Resubmit…", "Check now", "✕")

        window._cluster_runner._connected = False
        window._jobs._on_cluster_connection_status_changed(False)
        assert row_actions(window) == ("Resubmit…", "Check now", "✕")
        window.close()

    def test_dashboard_check_now_connects_to_the_jobs_cluster_first_and_completes_it(
        self, jobs_harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        window = jobs_harness
        job = _ended_with_output_left(window, tmp_path, reason=EndReason.OUTPUT_UNAVAILABLE)
        job.submitted_at = datetime.now(UTC)
        (tmp_path / job.label).mkdir()
        execution = window._job_execution
        monkeypatch.setattr(execution, "_job_output_directory", lambda j: tmp_path / j.label)
        monkeypatch.setattr(execution, "_job_seed_name", lambda j: j.label)
        scarf = ClusterConfig(name="SCARF", hostname="scarf.invalid", auth_method="key")
        monkeypatch.setattr(
            jobs_controller_module, "load_cluster_configs", lambda _settings: [scarf]
        )

        ssh = FakeSSH()
        ssh.remote_files[f"/remote/job/{job.label}.castep"] = _COMPLETE_OUTPUT.read_bytes()

        class _Scheduler(SlurmScheduler):
            def status(self, _ssh, job_ids):
                return {}

            def history(self, _ssh, job_ids):
                return {i: SchedulerJobInfo(job_id=i, state="COMPLETED") for i in job_ids}

        runner = window._cluster_runner._runner
        connected: list[str] = []

        def connect(config, password=None):  # runs on the cluster worker thread
            connected.append(config.name)
            runner._ssh = ssh
            runner._scheduler = _Scheduler()
            runner._config = config
            runner.connection_status_changed.emit(True)

        monkeypatch.setattr(runner, "connect_to_cluster", connect)
        assert not window._cluster_runner.is_connected
        assert row_actions(window)[1] == "Check now"

        look_button(window).click()

        assert connected == ["SCARF"]
        assert pump_until(lambda: job.status == JobStatus.COMPLETED, timeout=5.0)

    def test_dashboard_check_now_that_cannot_connect_says_why_and_checks_nothing(
        self, jobs_harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        window = jobs_harness
        job = _ended_with_output_left(window, tmp_path, reason=EndReason.INTERRUPTED)
        # SCARF is not configured, so there is nothing to connect to.
        monkeypatch.setattr(jobs_controller_module, "load_cluster_configs", lambda _settings: [])
        warnings: list[tuple[str, str, tuple[str, ...]]] = []
        monkeypatch.setattr(
            jobs_controller_module,
            "show_detailed_warning",
            lambda _parent, title, text, checks, _details: warnings.append((title, text, checks)),
        )
        infos: list[str] = []
        monkeypatch.setattr(
            jobs_controller_module.QMessageBox,
            "information",
            lambda _parent, title, *_args, **_kwargs: infos.append(title),
        )
        checks: list[object] = []
        monkeypatch.setattr(
            window._cluster_runner, "check_jobs", lambda targets, **_kwargs: checks.append(targets)
        )

        look_button(window).click()

        assert warnings == [
            (
                "Check now failed",
                "SCARF is not set up.",
                ("Add it in Setup > HPC clusters.",),
            )
        ]
        assert infos == []
        assert checks == []
        assert window.statusBar().currentMessage() == "Failed to connect to SCARF"
        assert job_status_word(job) == "stopped"

    @pytest.mark.parametrize("backend", ["submit_jobs_locally", "submit_jobs_on_cluster"])
    def test_a_run_again_plan_needs_the_accept_step_that_applies_it(
        self, jobs_harness, backend: str
    ) -> None:
        from mufinder.app.workflow_submission import RunAgainPlan

        with pytest.raises(ValueError, match="on_accepted"):
            getattr(jobs_harness._jobs, backend)([make_job()], run_again=RunAgainPlan())

    def test_dashboard_only_sync_does_not_rebuild_downstream_workflow_pages(
        self, main_window, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Toggling Show dismissed or cluster disconnect skips downstream source-table rebuilds."""

        window = main_window
        open_project_with_host(window, tmp_path)

        downstream_calls: list[str] = []
        lightweight_calls: list[str] = []

        for name, controller in (
            ("hyperfine", window._hyperfine_coupling_controller),
            ("quantum", window._quantum_corrections_controller),
            ("energy_barriers", window._energy_barriers_controller),
        ):
            original = controller.refresh_view
            monkeypatch.setattr(
                controller,
                "refresh_view",
                lambda _name=name, _orig=original, **kwargs: (
                    downstream_calls.append(_name),
                    _orig(**kwargs),
                )[1],
            )

        original_cutoff = window._convergence_controller.refresh_view
        monkeypatch.setattr(
            window._convergence_controller,
            "refresh_view",
            lambda: (lightweight_calls.append("cutoff"), original_cutoff())[1],
        )

        window._job_dashboard.show_dismissed_toggled.emit(True)
        window._cluster_runner.connection_status_changed.emit(False)

        assert lightweight_calls == ["cutoff", "cutoff"]
        assert downstream_calls == []

        # Full dashboard flush still refreshes each downstream workflow with its own trace stage.
        traced_stages: list[str] = []
        original_log = window._log_dashboard_flush_trace

        def _capture_trace(trace, handed_back):
            traced_stages.extend(stage.name for stage in trace.stages)
            original_log(trace, handed_back)

        monkeypatch.setattr(window, "_log_dashboard_flush_trace", _capture_trace)
        window._request_dashboard_flush(failure_message="autosave failed")
        window._flush_dashboard()
        qapp.processEvents()

        assert downstream_calls == ["hyperfine", "quantum", "energy_barriers"]
        assert {
            "refresh_hyperfine_coupling",
            "refresh_quantum_corrections",
            "refresh_energy_barriers",
        } <= set(traced_stages)


class TestSlowSubmissionAndProjectOpen:
    @pytest.mark.parametrize("labels", [("a",), ("a", "b", "c")])
    def test_a_submission_nobody_cancels_sends_no_cancel(
        self, jobs_harness, slow_submission, cluster_worker, labels
    ):
        # The submission window closes when the batch ends; that is no Cancel.
        jobs = slow_submission.run(labels)
        _drain_worker(jobs_harness)

        assert _cancels(cluster_worker) == []
        assert slow_submission.submitted == list(labels)
        assert [job_status_word(job) for job in jobs.values()] == ["queued"] * len(labels)
        assert slow_submission.messages[-1] == (f"Submitted {plural(len(labels), 'job')}")

    @pytest.mark.parametrize(
        "cancels",
        [("window",), ("dashboard",), ("window", "dashboard"), ("dashboard", "dashboard")],
    )
    def test_a_cancel_asked_for_while_a_job_is_submitted_is_sent_once_it_has_a_job_id(
        self, jobs_harness, slow_submission, cluster_worker, cancels
    ):
        # Job b is being submitted when Cancel is pressed: in the submission window,
        # on the Job Dashboard, or both. Its submission is recorded, then cancelled
        # on the scheduler with the job ID it got, once however often it was asked.
        window = jobs_harness

        def cancel(jobs):
            for route in cancels:
                if route == "window":
                    _press_cancel_in_submission_window(window)
                else:
                    window._jobs.cancel_jobs([jobs["b"]])

        jobs = slow_submission.run(("a", "b", "c"), held="b", during=cancel)
        _drain_worker(window)

        assert _cancels(cluster_worker) == [("cancel", "4242")]
        assert job_status_word(jobs["b"]) == "cancelled"
        assert not cancel_not_sent_to_cluster(jobs["b"])
        assert jobs["b"].remote_job_id == "4242"
        # A job submitted before stays submitted.
        assert job_status_word(jobs["a"]) == "queued"
        if "window" in cancels:
            # The window's Cancel also stops the jobs not started yet.
            assert slow_submission.submitted == ["a", "b"]
            assert job_status_word(jobs["c"]) == "cancelled"
            submitted = 2
        else:
            assert slow_submission.submitted == ["a", "b", "c"]
            assert job_status_word(jobs["c"]) == "queued"
            assert "Cancellation requested for 1 job" in slow_submission.messages
            submitted = 3
        # Never only "Submitted": the cancel asked for is named until the scheduler confirms it.
        assert f"Submitted {submitted} jobs; cancelling 1" in slow_submission.messages
        assert slow_submission.messages[-1] == "Cancelled cluster job b"
        assert slow_submission.warnings == []

    @pytest.mark.parametrize("cancel", ["confirmed", "connection lost"])
    def test_a_cancel_reaches_the_cluster_while_the_submission_failure_is_shown(
        self, jobs_harness, slow_submission, cluster_worker, cancel
    ):
        # Job a is rejected and b's cancel was asked for while it was submitted. The
        # cancel does not wait for the failure warning to be dismissed. Its answer,
        # arriving while the warning is open, is recorded and shown after the
        # submission's summary, once.
        window = jobs_harness
        seen: list[tuple] = []

        def while_warning_open(title):
            if title == "Cluster submission failed":
                _drain_worker(window)
                b = next(job for job in slow_submission.doc.jobs.values() if job.label == "b")
                seen.append((_cancels(cluster_worker), job_status_word(b)))

        if cancel == "connection lost":
            cluster_worker.dropping = {"4242"}
        slow_submission.rejected = {"a"}
        slow_submission.on_warning = while_warning_open
        jobs = slow_submission.run(
            ("a", "b"), held="b", during=lambda jobs: window._jobs.cancel_jobs([jobs["b"]])
        )
        _drain_worker(window)

        confirmed = cancel == "confirmed"
        assert seen == [([("cancel", "4242")], "cancelled" if confirmed else "queued")]
        assert _cancels(cluster_worker) == [("cancel", "4242")]
        summary = "Submitted 1 job; cancelling 1"
        if not confirmed:
            # It may still run, so it stays active; the failure is reported once.
            assert slow_submission.warnings == [
                "Cluster submission failed",
                "Cluster cancellation failed",
            ]
            assert slow_submission.messages[-2:] == [
                summary,
                "Could not cancel 1 job on alpha: the connection was lost",
            ]
            assert job_status_word(jobs["b"]) == "queued"
            return
        assert slow_submission.warnings == ["Cluster submission failed"]
        assert slow_submission.messages[-2:] == [summary, "Cancelled cluster job b"]
        assert window._dashboard_flush_pending
        window._flush_dashboard()
        reopened = slow_submission.service.load_project(slow_submission.doc.project_root)
        saved = reopened.jobs[jobs["b"].id]
        assert job_status_word(saved) == "cancelled" and saved.remote_job_id == "4242"
        # The journal records the submission, then the cancel.
        b_id = jobs["b"].id
        events = [
            record.action
            for record in reopened.provenance
            if record.job_id == b_id or str(b_id) in str(record.parameters)
        ]
        assert events == ["submit_jobs", "job_cancelled"]

    def test_a_cancel_asked_for_while_a_submission_fails_is_dropped(
        self, jobs_harness, slow_submission, cluster_worker
    ):
        # Nothing reached the scheduler, so nothing is cancelled; the failure is reported
        # as usual, and the same job submitted again is not cancelled by the old request.
        window = jobs_harness
        jobs = slow_submission.run(
            ("b",), held="b", fails=True, during=lambda jobs: window._jobs.cancel_jobs([jobs["b"]])
        )
        _drain_worker(window)

        assert slow_submission.warnings == ["Cluster submission failed"]
        assert job_status_word(jobs["b"]) == "failed"
        assert jobs["b"].end_reason == EndReason.SUBMISSION

        slow_submission.run(("b",), eligible_statuses={JobStatus.ENDED})
        _drain_worker(window)

        assert slow_submission.submitted == ["b", "b"]
        assert job_status_word(jobs["b"]) == "queued"
        assert jobs["b"].remote_job_id == "4242"
        assert _cancels(cluster_worker) == []

    def test_a_cancel_asked_for_before_the_submission_window_gives_up_is_sent_once(
        self, jobs_harness, slow_submission, cluster_worker, monkeypatch
    ):
        # The window gives the batch up while b is held, after b's cancel was asked
        # for: b is cancelled in the project as for any batch given up on, and the
        # scheduler job it gets after all is cancelled once.
        window = jobs_harness

        class _QuickWatchdog(jobs_controller_module.QTimer):
            def setInterval(self, msec: int) -> None:
                super().setInterval(500 if msec == 180_000 else msec)

        monkeypatch.setattr(jobs_controller_module, "QTimer", _QuickWatchdog)
        jobs = slow_submission.run(
            ("a", "b"),
            held="b",
            release=False,
            during=lambda jobs: window._jobs.cancel_jobs([jobs["b"]]),
        )
        # The window gave up while b was still held: b is cancelled in the project.
        assert not slow_submission.gate.is_set()
        assert job_status_word(jobs["b"]) == "cancelled"
        assert slow_submission.warnings == ["Cluster submission failed"]
        slow_submission.gate.set()
        _drain_worker(window)

        assert _cancels(cluster_worker) == [("cancel", "4242")]
        assert job_status_word(jobs["b"]) == "cancelled"
        assert not cancel_not_sent_to_cluster(jobs["b"])
        assert job_status_word(jobs["a"]) == "queued"

    @pytest.mark.parametrize("ending", ["refused", "timed out", "cancelled"])
    def test_a_submission_that_sends_no_job_is_saved_as_it_ended(
        self, jobs_harness, slow_submission, monkeypatch, ending
    ):
        # No job reached the scheduler, but each one ended: the project on disk says
        # so at once, as the dashboard and the Journal do.
        window = jobs_harness
        options: dict = {}
        if ending == "refused":
            slow_submission.rejected = {"a", "b"}
        elif ending == "timed out":
            monkeypatch.setattr(jobs_controller_module, "QTimer", _QuickSubmissionWatchdog)
            options = {"held": "a", "release": False}
        else:
            # Cancel stops b; a, being sent, is refused.
            options = {
                "held": "a",
                "fails": True,
                "during": lambda _jobs: _press_cancel_in_submission_window(window),
            }
        for label in ("a", "b"):
            add_cluster_input_job(slow_submission.service, slow_submission.doc, label)
        slow_submission.service.save_project(slow_submission.doc)
        jobs = slow_submission.run(("a", "b"), **options)

        reopened = slow_submission.service.load_project(slow_submission.doc.project_root)
        saved = {label: reopened.jobs[job.id] for label, job in jobs.items()}
        assert {label: (job.status, job.end_reason) for label, job in saved.items()} == {
            label: (job.status, job.end_reason) for label, job in jobs.items()
        }
        assert all(job.status is JobStatus.ENDED for job in jobs.values())
        slow_submission.gate.set()
        _drain_worker(window)

    def test_a_submission_that_changes_no_job_writes_nothing(
        self, jobs_harness, slow_submission, monkeypatch
    ):
        # Every job is skipped because its remote directory exists: nothing is saved.
        window = jobs_harness
        runner = window._cluster_runner._runner
        monkeypatch.setattr(runner, "remote_directory_exists", lambda _path: True)
        monkeypatch.setattr(
            window._jobs, "_prompt_remote_directory_overwrite", lambda *_args: "no_to_all"
        )
        skipped: list[str] = []
        monkeypatch.setattr(
            jobs_controller_module.QMessageBox,
            "information",
            lambda _parent, title, *_args: skipped.append(title),
        )
        saves: list = []
        save = window._project_service.save_project
        monkeypatch.setattr(
            window._project_service, "save_project", lambda doc: (saves.append(doc), save(doc))
        )
        jobs = slow_submission.run(("a", "b"))

        assert skipped == ["Cluster submission skipped"]
        assert slow_submission.submitted == []
        assert all(job.status is JobStatus.DEFINED for job in jobs.values())
        assert saves == []

    @pytest.mark.parametrize("project", ["closed", "replaced"])
    def test_a_cancel_asked_for_while_submitting_is_sent_after_the_project_went(
        self, jobs_harness, slow_submission, cluster_worker, tmp_path, project
    ):
        # The user asked for the cancel, so it is still sent once the job has its ID.
        window = jobs_harness
        other = (
            ProjectService().create_project(tmp_path / "other.mufinder", "Other")
            if project == "replaced"
            else None
        )

        def cancel_then_leave(jobs):
            window._jobs.cancel_jobs([jobs["b"]])
            window._document = other

        slow_submission.run(("b",), held="b", during=cancel_then_leave)
        _drain_worker(window)

        assert _cancels(cluster_worker) == [("cancel", "4242")]
        assert slow_submission.warnings == []

    @pytest.mark.parametrize(
        ("route", "cancel_outcome"),
        [
            ("window", "confirmed"),
            ("dashboard", "confirmed"),
            ("window", "failed"),
            ("window", "timed-out"),
        ],
    )
    def test_closing_the_window_while_a_cancel_waits_for_the_job_id_opens_nothing(
        self,
        jobs_harness,
        slow_submission,
        cluster_worker,
        monkeypatch,
        route: str,
        cancel_outcome: str,
    ):
        # Issue 428: closing after Cancel sends the accepted job's cancel on the
        # still-open worker within SHUTDOWN_GRACE_SECONDS before disconnecting,
        # stamps mark_cancel_not_sent if that cancel fails or times out, and saves
        # any unsent job that was already cancelled as cancelled rather than failed.
        window = jobs_harness
        opened: list[str] = []
        requested: list = []
        send = window._cluster_runner.cancel
        monkeypatch.setattr(
            window._cluster_runner,
            "cancel",
            lambda requests: (requested.extend(requests), send(requests)),
        )
        monkeypatch.setattr(
            jobs_controller_module.QMessageBox,
            "warning",
            lambda _parent, title, *_args, **_kwargs: opened.append(title),
        )
        if cancel_outcome == "failed":
            cluster_worker.dropping.add("4242")
        elif cancel_outcome == "timed-out":
            monkeypatch.setattr(cluster_controller_module, "SHUTDOWN_GRACE_SECONDS", 0.2)
            monkeypatch.setattr(cluster_controller_module, "SHUTDOWN_ABORT_SECONDS", 0.3)
            cancel_release = threading.Event()
            runner = window._cluster_runner._runner

            def stuck_cancel(_job_id, remote_job_id, _cluster_name):
                cluster_worker.events.append(("cancel", remote_job_id))
                cancel_release.wait(5.0)
                raise ConnectionError("the SSH connection was closed")

            monkeypatch.setattr(runner, "cancel", stuck_cancel)
            monkeypatch.setattr(runner, "abort_connection", cancel_release.set)

        def cancel_then_close(jobs):
            if route == "window":
                _press_cancel_in_submission_window(window)
            else:
                window._jobs.cancel_jobs([jobs["b"]])
            # The submit answers while the window waits for the worker to stop.
            threading.Timer(0.05, slow_submission.gate.set).start()
            window.close()

        jobs = slow_submission.run(
            ("a", "b", "c"), held="b", release=False, during=cancel_then_close
        )

        assert window._cluster_runner.closing
        # Nothing is handed to the stopped worker after close.
        assert requested == []
        assert _cancels(cluster_worker) == [("cancel", "4242")]
        assert opened == [] and slow_submission.warnings == []
        reopened = slow_submission.service.load_project(slow_submission.doc.project_root)
        saved_a, saved_b, saved_c = (reopened.jobs[jobs[label].id] for label in ("a", "b", "c"))
        assert (job_status_word(saved_a), saved_a.remote_job_id) == ("queued", "1001")
        assert (saved_b.status, saved_b.end_reason, saved_b.remote_job_id) == (
            JobStatus.ENDED,
            EndReason.CANCELLED,
            "4242",
        )
        if cancel_outcome == "confirmed":
            assert not cancel_not_sent_to_cluster(saved_b)
        else:
            assert cancel_not_sent_to_cluster(saved_b)
            assert saved_b.last_status_source == CANCEL_NOT_SENT_SOURCE
        if route == "window":
            assert (saved_c.status, saved_c.end_reason, saved_c.error_message) == (
                JobStatus.ENDED,
                EndReason.CANCELLED,
                None,
            )
        else:
            assert (saved_c.status, saved_c.end_reason, saved_c.error_message) == (
                JobStatus.ENDED,
                EndReason.SUBMISSION,
                CLOSED_BEFORE_SUBMITTING,
            )
        b_id = jobs["b"].id
        b_events = [
            record.action
            for record in reopened.provenance
            if record.job_id == b_id or str(b_id) in str(record.parameters)
        ]
        assert b_events == ["submit_jobs", "job_cancelled"]
        submit_records = [r for r in reopened.provenance if r.action == "submit_jobs"]
        assert len(submit_records) == 1
        submitted_by_id = {entry["job_id"]: entry for entry in submit_records[0].parameters["jobs"]}
        assert submitted_by_id[str(b_id)]["remote_job_id"] == "4242"

    @pytest.mark.parametrize("trouble", ["never started", "rejected", "connecting"])
    def test_closing_during_a_submission_opens_nothing_more_and_the_application_quits(
        self, main_window, tmp_path, qapp, monkeypatch, trouble
    ):
        # A window shown after the close would cancel the application's quit on its
        # last window, and the process would run on with no window (#411). What each
        # job became is on its record instead: a failure is its ended state.
        window = main_window
        cluster_worker = _setup_cluster_worker(window, monkeypatch)
        slow_submission = _setup_slow_submission(window, tmp_path, cluster_worker, monkeypatch)
        # The save question is answered Save; nothing else may open.
        monkeypatch.setattr(window, "_answer_for_saving_on_close", lambda: "save")
        opened: list[str] = []
        for name in ("warning", "information", "critical"):
            monkeypatch.setattr(
                jobs_controller_module.QMessageBox,
                name,
                lambda _parent, title, *_args, **_kwargs: opened.append(title),
            )
        if trouble == "rejected":
            slow_submission.rejected.add("a")
        # A warning shows a window, as the real one does, without waiting on it.
        warnings_shown: list[QDialog] = []
        slow_submission.on_warning = lambda _title: (
            warnings_shown.append(QDialog(window)),
            warnings_shown[-1].show(),
        )
        watcher = _WindowsShownWhileClosing(window)
        submitted: list[dict] = []

        # The held submit, or connect, answers while the window waits for the worker.
        _release_once_closing_waits(monkeypatch, window, slow_submission.gate)
        connecting = threading.Event()
        if trouble == "connecting":

            def hold_the_connect() -> None:  # on the cluster worker
                connecting.set()
                slow_submission.gate.wait(5)

            cluster_worker.connect_hook = hold_the_connect

        def close_when_connecting() -> None:
            if connecting.is_set():
                watch.stop()
                window.close()

        watch = QTimer()
        watch.setInterval(10)
        watch.timeout.connect(close_when_connecting)

        def submit() -> None:
            during = None if trouble == "connecting" else (lambda _jobs: window.close())
            submitted.append(
                slow_submission.run(("a", "b", "c"), held="b", release=False, during=during)
            )

        gives_up = QTimer()
        gives_up.setSingleShot(True)
        gives_up.timeout.connect(lambda: qapp.exit(7))
        window.show()
        qapp.installEventFilter(watcher)
        qapp.setQuitOnLastWindowClosed(True)
        try:
            QTimer.singleShot(0, submit)
            watch.start()
            gives_up.start(10_000)
            code = qapp.exec()
        finally:
            watch.stop()
            gives_up.stop()
            qapp.setQuitOnLastWindowClosed(False)
            qapp.removeEventFilter(watcher)
            slow_submission.gate.set()
            for dialog in warnings_shown:
                dialog.close()

        assert code == 0  # The application quit on its own.
        assert watcher.shown == [] and opened == [] and slow_submission.warnings == []
        (jobs,) = submitted
        reopened = slow_submission.service.load_project(slow_submission.doc.project_root)
        a, b, c = (reopened.jobs[jobs[label].id] for label in ("a", "b", "c"))
        if trouble == "connecting":
            # Nothing was checked, written or sent after the close.
            assert slow_submission.submitted == []
            assert {job.status for job in (a, b, c)} == {JobStatus.DEFINED}
            return
        if trouble == "rejected":
            assert (a.status, a.end_reason) == (JobStatus.ENDED, EndReason.SUBMISSION)
            assert "invalid account" in (a.error_message or "")
        else:
            assert (job_status_word(a), a.remote_job_id) == ("queued", "1001")
        assert (job_status_word(b), b.remote_job_id) == ("queued", "4242")
        assert (c.status, c.end_reason, c.error_message) == (
            JobStatus.ENDED,
            EndReason.SUBMISSION,
            CLOSED_BEFORE_SUBMITTING,
        )

    def test_closing_during_the_first_charge_state_of_a_muon_submission_sends_no_second(
        self, main_window, monkeypatch, tmp_path
    ):
        # A muon submission over both charge states sends each as its own group.
        # Closed during the first, the second is neither asked about nor sent (#411).
        from tests.app.workflow_controllers.test_muon_relaxation import (
            _muon_two_row_submission_fixture,
        )

        window = main_window
        cluster_worker = _setup_cluster_worker(window, monkeypatch)
        slow_submission = _setup_slow_submission(window, tmp_path, cluster_worker, monkeypatch)
        service = slow_submission.service
        document, _definition, _deps, _root = _muon_two_row_submission_fixture(
            service, tmp_path / "muon"
        )
        service.save_project(document)
        window._document = document
        monkeypatch.setattr(window, "_answer_for_saving_on_close", lambda: "save")
        dialogs: list[object] = []
        fake_dialog = jobs_controller_module.ClusterSubmissionDialog

        def cluster_dialog(**kwargs):
            dialogs.append(kwargs["job_labels"])
            return fake_dialog(**kwargs)

        monkeypatch.setattr(jobs_controller_module, "ClusterSubmissionDialog", cluster_dialog)
        gate = threading.Event()
        sent: list[str] = []

        def submit(**kwargs):  # on the cluster worker
            sent.append(kwargs["seed_name"])
            gate.wait(5)
            return "7001"

        monkeypatch.setattr(window._cluster_runner._runner, "submit", submit)

        _release_once_closing_waits(monkeypatch, window, gate)

        def close_while_sending(_batch, _index, _total, _label) -> None:
            window.close()

        window._cluster_runner.submit_batch_progress.connect(close_while_sending)
        try:
            window._muon_relaxation_controller.submit(
                ["positivemuon:Site 1", "muonium:Site 2"], target="cluster"
            )
        finally:
            window._cluster_runner.submit_batch_progress.disconnect(close_while_sending)
            gate.set()

        assert len(dialogs) == 1 and len(sent) == 1
        assert slow_submission.warnings == []
        reopened = service.load_project(document.project_root)
        by_calc = {job.calc_type: job for job in reopened.jobs.values()}
        first = by_calc["castep_positivemuon_relaxation"]
        assert (job_status_word(first), first.remote_job_id) == ("queued", "7001")
        # The second charge state was never accepted: no job of it was sent.
        second = by_calc.get("castep_muonium_relaxation")
        assert second is None or (second.status, second.remote_job_id) == (JobStatus.DEFINED, None)

    def test_opening_a_project_redraws_job_dashboard_once_and_batches_pristine_rows(
        self, main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Opening a project redraws the Job Dashboard once and refreshes built Pristine rows once."""

        from mufinder.app.job_dashboard import JobDashboard
        from mufinder.app.relaxation_widget import PristineRelaxationWidget
        from mufinder.domain.models import Structure

        service = ProjectService()
        doc = service.create_project(tmp_path / "open_counts.mufinder", "OpenCounts")
        host = Structure(
            label="Host",
            lattice_vectors=[[5.43, 0.0, 0.0], [0.0, 5.43, 0.0], [0.0, 0.0, 5.43]],
            species=["Si", "Si"],
            fractional_positions=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        )
        service.add_structure(doc, host)
        n_rows = 15
        rows = []
        job_ids_by_label: dict[str, str] = {}
        for index in range(1, n_rows + 1):
            label = f"relax_{index}"
            rows.append(
                {
                    "label": label,
                    "fix_all_cell": False,
                    "supercell_matrix": None,
                    "params": {},
                    "added_advanced": [],
                }
            )
            job = service.add_job(
                doc,
                label=f"pristine_relax_{label}",
                workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
                calc_type="castep_pristine_relaxation",
                execution_target="local",
            )
            set_job_state(job, "failed")
            job_ids_by_label[label] = str(job.id)
        definition = service.register_pristine_relaxation_definition(
            doc,
            input_structure_id=host.id,
            parameters={
                "name_prefix": "pristine_relax",
                "rows": [
                    {
                        "label": row["label"],
                        "fix_all_cell": False,
                        "supercell_matrix": None,
                        "parameter_values": {},
                        "added_advanced": [],
                    }
                    for row in rows
                ],
            },
            output_directory=doc.project_root / "files" / "pristine_relaxation",
        )
        definition.parameters["job_ids_by_label"] = job_ids_by_label
        doc.ui_state["active_pristine_relaxation_definition_id"] = str(definition.id)
        doc.ui_state["pristine_relaxation_form"] = {"name_prefix": "pristine_relax", "rows": rows}
        service.save_project(doc)

        window = main_window
        dashboard_refreshes = 0
        real_refresh = JobDashboard.refresh

        def counted_refresh(self):
            nonlocal dashboard_refreshes
            dashboard_refreshes += 1
            return real_refresh(self)

        monkeypatch.setattr(JobDashboard, "refresh", counted_refresh)

        # First open (Pristine Relaxation page stays lazy/unbuilt): Job Dashboard redraws once.
        assert window.open_project(doc.project_root)
        assert dashboard_refreshes == 1

        # Visit Pristine Relaxation so the page is built, then re-open the project.
        window.show_page("pristine_relaxation")
        view = window._pages.pristine_relaxation
        assert view is not None

        dashboard_refreshes = 0
        widget_counts = {"refresh_row": 0, "batch_button": 0, "prefix_warning": 0}
        real_refresh_row = PristineRelaxationWidget._refresh_row
        real_batch_btn = PristineRelaxationWidget._refresh_batch_button_state
        real_prefix_warn = PristineRelaxationWidget._refresh_name_prefix_warning

        def counted_refresh_row(self, *args, **kwargs):
            widget_counts["refresh_row"] += 1
            return real_refresh_row(self, *args, **kwargs)

        def counted_batch_btn(self, *args, **kwargs):
            if self._batch_depth == 0:
                widget_counts["batch_button"] += 1
            return real_batch_btn(self, *args, **kwargs)

        def counted_prefix_warn(self, *args, **kwargs):
            widget_counts["prefix_warning"] += 1
            return real_prefix_warn(self, *args, **kwargs)

        monkeypatch.setattr(PristineRelaxationWidget, "_refresh_row", counted_refresh_row)
        monkeypatch.setattr(
            PristineRelaxationWidget, "_refresh_batch_button_state", counted_batch_btn
        )
        monkeypatch.setattr(
            PristineRelaxationWidget, "_refresh_name_prefix_warning", counted_prefix_warn
        )

        assert window.open_project(doc.project_root)
        assert dashboard_refreshes == 1
        assert view._table.rowCount() == n_rows
        assert widget_counts == {"refresh_row": n_rows, "batch_button": 1, "prefix_warning": 1}
        window.close()
