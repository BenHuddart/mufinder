"""A removed row's queued or running job keeps its record until its cancellation is confirmed.

Each test removes a row with a queued or running job from a page that removes
rows through the shared procedure (a convergence sweep, Pristine Relaxation,
Energy Barriers) in a ``MainWindow``. The row and its folder go at once; the
job's record stays on the Job Dashboard, bound to no row, until the runner or
the scheduler confirms the cancellation, and then it goes. The runners are
replaced at their edge only: a cancel is recorded, and the confirmation is the
signal the real runner emits.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

import pytest

from mufinder.app import workflow_table_utils
from mufinder.app.cluster_controller import CANCEL_REFUSED
from mufinder.app.cluster_ui_utils import WarningText
from mufinder.app.main_window import MainWindow
from mufinder.castep_io.output_parser import CastepResult
from mufinder.domain.enums import EndReason, JobActivity, JobStatus, WorkflowStage
from mufinder.domain.models import CalculationRun, Job, utc_now
from mufinder.services.job_monitoring import cancel_not_sent_to_cluster
from mufinder.services.cluster_runner import QueueCheckSnapshot
from mufinder.services.job_execution_controller import PreparedClusterSubmission
from mufinder.services.job_reconcile import JobEvidence, OutputState, SchedulerState
from mufinder.services.project_document import DEFINITION_JOB_MAPPINGS
from mufinder.services.project_service import ProjectService

from tests.support.controllers import accept_submission, pristine_sync_definition
from tests.support.convergence_sweeps import click_remove, finish_sweep, sweep_page
from tests.support.dashboard import (
    dismiss_button,
    job_row,
    look_button,
    row_actions,
    run_button,
)
from tests.support.energy_barriers import add_band, seed_energy_barriers_document
from tests.support.jobs import set_job_state
from tests.support.main_window import flush_dashboard, open_project_with_host, select_route

#: The pages the rule is checked on: both convergence sweeps, Pristine Relaxation
#: and Energy Barriers.
PAGES = ("cutoff", "kpoint", "pristine", "energy_barriers")
#: One page of each kind, for the cases that do not depend on the page.
SOME_PAGES = ("cutoff", "pristine", "energy_barriers")

CLUSTER = "SCARF"
REMOTE_DIR = "/remote/work/removed"


@dataclass
class RemovedRow:
    """A page row with a job, ready to be removed."""

    window: MainWindow
    job: Job
    folder: Path
    remove: Callable[[], None]
    on_page: Callable[[], bool]


def _answer_file_questions(
    monkeypatch: pytest.MonkeyPatch, answer: str = "delete", offer: str = "project"
) -> list[str]:
    """Answer each file question with ``answer`` and Cancel's offer to reconnect with ``offer``.

    Returns the titles of the questions asked, in order.
    """

    asked: list[str] = []

    def choose(_parent, title: str, *_args, **_kwargs) -> str:
        asked.append(title)
        return offer if title == "Cluster not connected" else answer

    monkeypatch.setattr(workflow_table_utils, "confirm_choice", choose)
    return asked


def _with_files(folder: Path, seed: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{seed}.cell").write_text("cell", encoding="utf-8")
    return folder


def _sweep_row(window: MainWindow, tmp_path: Path, kind: str) -> RemovedRow:
    open_project_with_host(window, tmp_path)
    page = sweep_page(window, kind)
    jobs = finish_sweep(window, page)
    key = page.finished[0]
    job = jobs[key]
    folder = window._document.project_root / "files" / page.controller.output_folder / job.label
    view = page.view

    def on_page() -> bool:
        rows = range(view._table.rowCount())
        return key in [view._key_at_row(row, strict=False) for row in rows]

    return RemovedRow(
        window, job, _with_files(folder, job.label), lambda: click_remove(page, key), on_page
    )


def _pristine_row(window: MainWindow, tmp_path: Path) -> RemovedRow:
    service, doc, host = open_project_with_host(window, tmp_path)
    definition = pristine_sync_definition(service, doc, host, rows=("row_1",))
    doc.ui_state[window._ACTIVE_PRISTINE_RELAXATION_DEFINITION_KEY] = str(definition.id)
    job = service.add_job(
        doc,
        label="pristine_relax_row_1",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        calc_type="castep_pristine_relaxation",
    )
    definition.parameters["job_ids_by_label"] = {"row_1": str(job.id)}
    folder = doc.project_root / "files" / "pristine_relaxation" / job.label
    view = window._pristine_relaxation_view
    view.set_form_state({"name_prefix": "pristine_relax", "rows": [{"label": "row_1"}]})

    def on_page() -> bool:
        return "row_1" in [row["label"] for row in view.collect_state()["rows"]]

    return RemovedRow(
        window,
        job,
        _with_files(folder, job.label),
        lambda: view._table.cellWidget(0, view._REMOVE_COLUMN).click(),
        on_page,
    )


def _energy_barriers_row(window: MainWindow, tmp_path: Path) -> RemovedRow:
    service = ProjectService()
    doc, definition, _source, _output_root = seed_energy_barriers_document(
        service, tmp_path, paths=2
    )
    band, _result = add_band(service, doc)
    definition.parameters["job_ids_by_label"]["source-key"] = str(band.id)
    service.save_project(doc)
    assert window.open_project(doc.project_root)
    job = window._document.jobs[band.id]
    select_route(window, "energy_barriers")
    folder = window._job_output_directory(job)
    assert folder is not None
    view = window._energy_barriers_view

    def remove() -> None:
        view._sources_table.selectRow(0)
        view._remove_sources_button.click()

    def on_page() -> bool:
        return "source-key" in [row.key for row in view._source_rows]

    return RemovedRow(window, job, _with_files(folder, job.label), remove, on_page)


def _row(
    window: MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    page: str,
    *,
    state: str = "running",
    target: str = "local",
    remote_job_id: str | None = None,
) -> RemovedRow:
    """A row of ``page`` whose job is in ``state`` on ``target``, its file question answered."""

    if page in {"cutoff", "kpoint"}:
        row = _sweep_row(window, tmp_path, page)
    elif page == "pristine":
        row = _pristine_row(window, tmp_path)
    else:
        row = _energy_barriers_row(window, tmp_path)
    # No process owns the job, so the periodic check must not stop it meanwhile.
    window._jobs.check_timer.stop()
    job = row.job
    set_job_state(job, state)
    job.execution_target = target
    if target != "local":
        job.remote_job_id = remote_job_id
        job.remote_directory = REMOTE_DIR
    if page == "pristine":
        window._pristine_relaxation_controller.refresh_view()
    window._refresh_jobs_table()
    _answer_file_questions(monkeypatch)
    assert row.on_page()
    return row


def _local_cancels(
    window: MainWindow, monkeypatch: pytest.MonkeyPatch, *, at_once: bool
) -> list[UUID]:
    """Record each local cancel; with ``at_once`` the runner reports it at once, as for a queued job."""

    asked: list[UUID] = []

    def cancel(job_id: UUID) -> None:
        asked.append(job_id)
        if at_once:
            window._local_runner.job_cancelled.emit(job_id)

    monkeypatch.setattr(window._local_runner, "cancel", cancel)
    return asked


def _connect(window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> tuple[list, list]:
    """Connect to the cluster; return the cancels and the check targets sent to its worker."""

    cancels: list[tuple[UUID, str, str]] = []
    targets: list = []
    runner = window._cluster_runner
    monkeypatch.setattr(runner, "cancel", cancels.extend)
    monkeypatch.setattr(
        runner,
        "check_jobs",
        lambda batch, *, skip_if_busy=False, refresh=False: targets.extend(batch) or True,
    )
    runner._connected = True
    runner._connected_cluster_name = CLUSTER
    return cancels, targets


def _bound(window: MainWindow, job: Job) -> bool:
    """Whether any definition's job mapping binds ``job``."""

    return any(
        str(value) == str(job.id)
        for definition in window._document.calculations.values()
        for name in DEFINITION_JOB_MAPPINGS
        if isinstance(mapping := definition.parameters.get(name), dict)
        for value in mapping.values()
    )


def _on_dashboard(window: MainWindow, job: Job) -> bool:
    flush_dashboard(window)
    try:
        job_row(window, job.id)
    except AssertionError:
        return False
    return True


def _evidence(
    job: Job, scheduler: SchedulerState, output=OutputState.NOT_LOOKED, **fields
) -> JobEvidence:
    return JobEvidence(
        checked_at=utc_now(),
        scheduler=scheduler,
        output=output,
        remote_job_id=job.remote_job_id or "",
        remote_directory=job.remote_directory or "",
        **fields,
    )


def _assert_waiting(row: RemovedRow) -> None:
    """The row and its folder went; the job's record stayed, active, bound to nothing."""

    window, job = row.window, row.job
    assert not row.on_page()
    assert not row.folder.exists()
    assert window._document.jobs.get(job.id) is job
    assert job.status == JobStatus.ACTIVE
    assert not _bound(window, job)
    assert _on_dashboard(window, job)
    assert run_button(window, job_row(window, job.id)).text() == "Cancel"


# -- Local jobs ---------------------------------------------------------------------------


@pytest.mark.parametrize("page", PAGES)
def test_a_running_local_jobs_record_waits_for_its_cancel_to_be_confirmed(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, page: str
) -> None:
    row = _row(main_window, tmp_path, monkeypatch, page)
    job = row.job
    cancels = _local_cancels(main_window, monkeypatch, at_once=False)

    row.remove()

    assert cancels == [job.id]
    _assert_waiting(row)
    assert job.activity == JobActivity.RUNNING

    # The process ends and the runner reports the cancel: the record goes.
    main_window._local_runner.job_cancelled.emit(job.id)

    assert job.id not in main_window._document.jobs
    assert not _on_dashboard(main_window, job)


@pytest.mark.parametrize("page", SOME_PAGES)
def test_a_queued_local_job_goes_at_once(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, page: str
) -> None:
    row = _row(main_window, tmp_path, monkeypatch, page, state="queued")
    cancels = _local_cancels(main_window, monkeypatch, at_once=True)

    row.remove()

    assert cancels == [row.job.id]
    assert not row.on_page()
    assert not row.folder.exists()
    assert row.job.id not in main_window._document.jobs
    assert not _on_dashboard(main_window, row.job)


@pytest.mark.parametrize("page", SOME_PAGES)
def test_complete_output_for_a_waiting_local_job_ends_it_cancelled_and_deletes_it(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, page: str
) -> None:
    row = _row(main_window, tmp_path, monkeypatch, page)
    job = row.job
    _local_cancels(main_window, monkeypatch, at_once=False)
    row.remove()
    results_before = set(main_window._document.results)
    journal_before = len(main_window._document.provenance)

    main_window._local_runner.job_finished.emit(
        job.id, CastepResult(completed=True, total_energy=-12.5), None
    )

    assert job.id not in main_window._document.jobs
    assert job.status == JobStatus.ENDED
    assert job.end_reason == EndReason.CANCELLED
    assert set(main_window._document.results) <= results_before
    assert not any(
        record.action == "job_completed"
        for record in main_window._document.provenance[journal_before:]
    )


def test_a_waiting_local_job_whose_process_fails_ends_cancelled_and_goes(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The killed process exits with an error: the cancel the user asked for, not a failure.
    row = _row(main_window, tmp_path, monkeypatch, "pristine")
    _local_cancels(main_window, monkeypatch, at_once=False)
    row.remove()
    journal_before = len(main_window._document.provenance)

    main_window._local_runner.job_failed.emit(row.job.id, "Process exited with code 137.")

    assert row.job.id not in main_window._document.jobs
    assert row.job.end_reason == EndReason.CANCELLED
    assert [record.action for record in main_window._document.provenance[journal_before:]] == [
        "job_cancelled"
    ]


@pytest.mark.parametrize("page", SOME_PAGES)
def test_a_waiting_local_job_the_runner_lost_goes_at_the_next_check(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, page: str
) -> None:
    row = _row(main_window, tmp_path, monkeypatch, page)
    _local_cancels(main_window, monkeypatch, at_once=False)
    row.remove()

    # The runner holds no process for it: the check stops it, which settles it.
    main_window._jobs.check_jobs()

    assert row.job.id not in main_window._document.jobs


# -- Cluster jobs -------------------------------------------------------------------------


@pytest.mark.parametrize("page", SOME_PAGES)
def test_a_cluster_jobs_record_waits_for_the_schedulers_cancel(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, page: str
) -> None:
    row = _row(main_window, tmp_path, monkeypatch, page, target=CLUSTER, remote_job_id="4242")
    job = row.job
    cancels, targets = _connect(main_window, monkeypatch)

    row.remove()

    assert cancels == [(job.id, "4242", CLUSTER)]
    _assert_waiting(row)
    # A check asks the scheduler only: the removed folder is never downloaded into.
    main_window._job_execution.check_cluster_jobs()
    assert [(target.job_id, target.read_output) for target in targets] == [(job.id, False)]

    main_window._cluster_runner.job_cancelled.emit(job.id)

    assert job.id not in main_window._document.jobs
    assert not _on_dashboard(main_window, job)


def test_a_waiting_cluster_job_whose_cancel_failed_is_named_and_can_be_cancelled_again(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = _row(main_window, tmp_path, monkeypatch, "cutoff", target=CLUSTER, remote_job_id="4242")
    cancels, _targets = _connect(main_window, monkeypatch)
    warnings: list[str] = []
    monkeypatch.setattr(
        "mufinder.app.jobs_controller.show_detailed_warning",
        lambda _parent, _title, summary, *_args, **_kwargs: warnings.append(summary),
    )
    row.remove()

    main_window._cluster_runner.cancels_failed.emit(
        [(row.job.id, "4242", "scancel failed", CANCEL_REFUSED, CLUSTER)]
    )

    # Its row has gone, so the warning names it and says it may still be running.
    assert warnings == [
        f"Could not cancel '{row.job.label}' (scheduler job 4242) on {CLUSTER}. If it is "
        "still queued or running, it carries on."
    ]
    _assert_waiting(row)
    main_window._jobs.cancel_jobs([row.job])
    assert cancels == [(row.job.id, "4242", CLUSTER)] * 2


@pytest.mark.parametrize(
    "scheduler",
    [
        SchedulerState.CANCELLED,
        SchedulerState.COMPLETED,
        SchedulerState.FAILED,
        SchedulerState.TIMED_OUT,
    ],
)
def test_a_check_that_finds_a_waiting_cluster_job_not_running_deletes_it(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scheduler: SchedulerState
) -> None:
    row = _row(main_window, tmp_path, monkeypatch, "cutoff", target=CLUSTER, remote_job_id="4242")
    _connect(main_window, monkeypatch)
    row.remove()
    results_before = set(main_window._document.results)

    main_window._cluster_runner.job_checked.emit(row.job.id, _evidence(row.job, scheduler))

    assert row.job.id not in main_window._document.jobs
    assert row.job.status == JobStatus.ENDED and row.job.end_reason == EndReason.CANCELLED
    assert set(main_window._document.results) <= results_before


# Listed nowhere is no answer for an active job: a failed accounting lookup reads the same.
@pytest.mark.parametrize(
    "scheduler", [SchedulerState.PENDING, SchedulerState.RUNNING, SchedulerState.NOT_LISTED]
)
def test_a_check_that_finds_a_waiting_cluster_job_still_listed_keeps_it(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scheduler: SchedulerState
) -> None:
    row = _row(main_window, tmp_path, monkeypatch, "pristine", target=CLUSTER, remote_job_id="4242")
    _connect(main_window, monkeypatch)
    row.remove()

    main_window._cluster_runner.job_checked.emit(row.job.id, _evidence(row.job, scheduler))

    _assert_waiting(row)


def test_complete_output_for_a_waiting_cluster_job_ends_it_cancelled_and_deletes_it(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = _row(
        main_window, tmp_path, monkeypatch, "energy_barriers", target=CLUSTER, remote_job_id="4242"
    )
    _connect(main_window, monkeypatch)
    row.remove()
    results_before = set(main_window._document.results)

    main_window._cluster_runner.job_checked.emit(
        row.job.id,
        _evidence(
            row.job,
            SchedulerState.COMPLETED,
            OutputState.COMPLETE,
            parsed=CastepResult(completed=True, total_energy=-3.0),
        ),
    )

    assert row.job.id not in main_window._document.jobs
    assert row.job.status == JobStatus.ENDED and row.job.end_reason == EndReason.CANCELLED
    assert set(main_window._document.results) <= results_before


@pytest.mark.parametrize("page", SOME_PAGES)
@pytest.mark.parametrize("remote_job_id", ["4242", None], ids=["not-connected", "no-job-id"])
def test_a_cluster_job_that_cannot_be_contacted_is_cancelled_awaiting_a_check(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, page: str, remote_job_id
) -> None:
    row = _row(
        main_window, tmp_path, monkeypatch, page, target=CLUSTER, remote_job_id=remote_job_id
    )
    job = row.job
    if remote_job_id is None:
        # Connected, but there is no scheduler job ID to cancel.
        cancels, _targets = _connect(main_window, monkeypatch)
    else:
        cancels = []

    row.remove()

    assert cancels == []
    assert not row.on_page()
    assert not row.folder.exists()
    assert main_window._document.jobs.get(job.id) is job
    assert not _bound(main_window, job)
    assert cancel_not_sent_to_cluster(job)
    assert _on_dashboard(main_window, job)
    actions = row_actions(main_window, job_row(main_window, job.id))
    assert actions[1:] == ("Check now", "✕")


@pytest.mark.parametrize("answer", ["4242", "error"])
def test_a_row_removed_while_its_job_is_submitted_waits_for_the_submission(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answer: str
) -> None:
    # Issue 388: the job has no scheduler job ID yet, so its cancel waits for one and
    # its record waits with it. A failed submission leaves nothing to cancel.
    row = _row(main_window, tmp_path, monkeypatch, "cutoff", state="submitting", target=CLUSTER)
    job = row.job
    cancels, _targets = _connect(main_window, monkeypatch)
    controller = main_window._cluster_runner
    gate = threading.Event()

    def held_submit(**_kwargs) -> str:  # on the cluster worker
        gate.wait(5)
        if answer == "error":
            raise RuntimeError("sbatch: error: invalid partition")
        return answer

    seen: list[tuple] = []

    def remove_while_submitting(_batch, _index, _total, _label) -> None:
        # Exceptions here do not reach pytest, so what it sees is asserted below.
        try:
            row.remove()
            seen.append((list(cancels), job.status, main_window._document.jobs.get(job.id)))
        finally:
            gate.set()

    monkeypatch.setattr(controller._runner, "submit", held_submit)
    controller.submit_batch_progress.connect(remove_while_submitting)
    run = CalculationRun(job_id=job.id, run_index=1, status=JobStatus.ACTIVE)
    try:
        _submitted, _failed, requests = main_window._jobs._run_cluster_submit_batch(
            [{"job_id": job.id, "label": job.label, "submit_kwargs": {}}],
            {job.id: PreparedClusterSubmission(job, run, {})},
        )
    finally:
        controller.submit_batch_progress.disconnect(remove_while_submitting)
        gate.set()

    # Removed while submitting: no cancel yet, and the record waits.
    assert seen == [([], JobStatus.ACTIVE, job)]
    if answer == "error":
        assert requests == []
        assert job.id not in main_window._document.jobs
        # Its deletion is saved with the next autosave, as a confirmed cancel's is.
        assert main_window._dashboard_flush_pending
        main_window._flush_dashboard()
        reopened = ProjectService().load_project(main_window._document.project_root)
        assert job.id not in reopened.jobs
        return
    assert requests == [(job.id, "4242", CLUSTER)]
    assert job.remote_job_id == "4242"
    _assert_waiting(row)
    main_window._cluster_runner.job_cancelled.emit(job.id)
    assert job.id not in main_window._document.jobs


REMOVAL_NOTE = (
    "The row is removed whichever you choose. If you don't cancel, the job stays active in "
    "the Job Dashboard."
)


@pytest.mark.parametrize("page", SOME_PAGES)
@pytest.mark.parametrize(
    "offers", [("keep",), ("reconnect",), ("fail", "keep")], ids=["keep", "reconnect", "fail"]
)
def test_removing_a_row_offers_to_reconnect_once_its_questions_are_answered(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, page: str, offers: tuple
) -> None:
    # Issue 382: the row goes either way, as confirmed; the job waits on the
    # dashboard until its cancel is confirmed, as after a cancel that failed.
    # The question says so, also when asked again after a failed connection.
    row = _row(main_window, tmp_path, monkeypatch, page, target=CLUSTER, remote_job_id="4242")
    asked: list[tuple[str, str]] = []
    answers = list(offers)

    def choose(_parent, title: str, *_args, detail: str = "", **_kwargs) -> str:
        asked.append((title, detail))
        if title != "Cluster not connected":
            return "delete"
        answer = answers.pop(0)
        return "reconnect" if answer == "fail" else answer

    monkeypatch.setattr(workflow_table_utils, "confirm_choice", choose)
    reconnected: dict[str, list] = {}

    def reconnect(target: str) -> tuple[str, WarningText | None]:
        if offers[0] == "fail":
            return target, WarningText("Could not connect to SCARF.", ("Check VPN.",), "timed out")
        reconnected["cancels"], _targets = _connect(main_window, monkeypatch)
        return target, None

    monkeypatch.setattr(main_window._jobs, "_reconnect_to_cluster", reconnect)

    row.remove()

    # Asked after the removal's own questions, saying the row goes whatever the answer.
    offered = [detail for title, detail in asked if title == "Cluster not connected"]
    assert asked[-1][0] == "Cluster not connected"
    assert len(offered) == len(offers)
    assert all(detail.endswith("\n\n" + REMOVAL_NOTE) for detail in offered)
    _assert_waiting(row)
    assert not cancel_not_sent_to_cluster(row.job)
    status = main_window.statusBar().currentMessage()
    if offers[-1] == "keep":
        assert reconnected == {}
        # The status says the job was left active, not only that the row went.
        assert "; left 1 job active in the Job Dashboard" in status
    else:
        assert "left" not in status
        assert reconnected["cancels"] == [(row.job.id, "4242", CLUSTER)]
        main_window._cluster_runner.job_cancelled.emit(row.job.id)
        assert row.job.id not in main_window._document.jobs


@pytest.mark.parametrize("page", SOME_PAGES)
def test_a_removal_whose_reconnect_the_closing_window_ends_changes_nothing(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, page: str
) -> None:
    # The window closes while the removal's reconnect connects: the removal stops
    # before anything changes, so it neither saves over a Don't save nor removes files.
    row = _row(main_window, tmp_path, monkeypatch, page, target=CLUSTER, remote_job_id="4242")
    asked = _answer_file_questions(monkeypatch, offer="reconnect")
    saved: list[object] = []
    monkeypatch.setattr(main_window._project_service, "save_project", saved.append)

    def reconnect(target: str) -> tuple[str, WarningText]:
        # As closing the window does: the connection is closed under the connect.
        monkeypatch.setattr(main_window._cluster_runner, "_closing", True)
        return target, WarningText("Could not connect to SCARF.", (), "closed while connecting")

    monkeypatch.setattr(main_window._jobs, "_reconnect_to_cluster", reconnect)

    row.remove()

    assert asked.count("Cluster not connected") == 1
    assert row.on_page()
    assert row.folder.exists()
    assert main_window._document.jobs.get(row.job.id) is row.job
    assert row.job.status == JobStatus.ACTIVE
    assert not cancel_not_sent_to_cluster(row.job)
    assert saved == []


@pytest.mark.parametrize(
    "scheduler", [SchedulerState.CANCELLED, SchedulerState.COMPLETED, SchedulerState.FAILED]
)
def test_check_now_that_settles_an_uncontacted_job_as_not_running_deletes_it(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scheduler: SchedulerState
) -> None:
    row = _row(main_window, tmp_path, monkeypatch, "cutoff", target=CLUSTER, remote_job_id="4242")
    job = row.job
    row.remove()
    _cancels, targets = _connect(main_window, monkeypatch)
    assert _on_dashboard(main_window, job)

    look_button(main_window, job_row(main_window, job.id)).click()

    assert [(target.job_id, target.on_request, target.read_output) for target in targets] == [
        (job.id, True, False)
    ]
    main_window._cluster_runner.job_checked.emit(job.id, _evidence(job, scheduler, on_request=True))
    assert job.id not in main_window._document.jobs
    assert not _on_dashboard(main_window, job)


def test_check_now_that_finds_an_uncontacted_job_running_makes_it_active_with_cancel(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = _row(main_window, tmp_path, monkeypatch, "pristine", target=CLUSTER, remote_job_id="4242")
    job = row.job
    row.remove()
    cancels, _targets = _connect(main_window, monkeypatch)

    main_window._cluster_runner.job_checked.emit(
        job.id, _evidence(job, SchedulerState.RUNNING, on_request=True)
    )

    _assert_waiting(row)
    assert job.activity == JobActivity.RUNNING

    # Cancel on the dashboard now reaches the scheduler; its answer deletes the record.
    run_button(main_window, job_row(main_window, job.id)).click()
    assert cancels == [(job.id, "4242", CLUSTER)]
    assert job.id in main_window._document.jobs
    main_window._cluster_runner.job_cancelled.emit(job.id)
    assert job.id not in main_window._document.jobs


def test_a_refresh_whose_jobs_all_went_still_answers_the_button(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = _row(main_window, tmp_path, monkeypatch, "cutoff", target=CLUSTER, remote_job_id="4242")
    _connect(main_window, monkeypatch)
    row.remove()
    checked_at = utc_now()

    main_window._cluster_runner.job_checked.emit(
        row.job.id, _evidence(row.job, SchedulerState.CANCELLED, on_request=True)
    )
    assert row.job.id not in main_window._document.jobs
    main_window._cluster_runner.queue_checked.emit(
        QueueCheckSnapshot(
            checked_at=checked_at, elapsed_by_job_id={}, job_ids=(row.job.id,), refresh=True
        )
    )

    label = main_window._jobs._cluster_queue_checked_label.text()
    assert label == f"Queue last checked: {checked_at.astimezone().strftime('%H:%M:%S')}"


def test_complete_output_a_check_finds_for_an_uncontacted_job_deletes_it(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A folder read begun before the row went: its run finished, nothing is left to cancel.
    row = _row(main_window, tmp_path, monkeypatch, "cutoff", target=CLUSTER, remote_job_id=None)
    _connect(main_window, monkeypatch)
    row.remove()
    assert cancel_not_sent_to_cluster(row.job)
    results_before = set(main_window._document.results)

    main_window._cluster_runner.job_checked.emit(
        row.job.id,
        _evidence(
            row.job,
            SchedulerState.NO_JOB_ID,
            OutputState.COMPLETE,
            parsed=CastepResult(completed=True, total_energy=-3.0),
            on_request=True,
        ),
    )

    assert row.job.id not in main_window._document.jobs
    assert set(main_window._document.results) <= results_before


@pytest.mark.parametrize("page", SOME_PAGES)
def test_a_job_an_earlier_cancel_left_awaiting_its_cluster_waits_too(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, page: str
) -> None:
    # Cancelled in the project only before its row went: it may still be running there.
    row = _row(main_window, tmp_path, monkeypatch, page, target=CLUSTER, remote_job_id="4242")
    main_window._jobs.cancel_jobs([row.job])
    assert cancel_not_sent_to_cluster(row.job)

    row.remove()

    assert not row.on_page()
    assert main_window._document.jobs.get(row.job.id) is row.job
    assert not _bound(main_window, row.job)
    assert _on_dashboard(main_window, row.job)
    assert row_actions(main_window, job_row(main_window, row.job.id))[1:] == ("Check now", "✕")


def test_listed_nowhere_keeps_an_uncontacted_job_waiting(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = _row(main_window, tmp_path, monkeypatch, "cutoff", target=CLUSTER, remote_job_id="4242")
    row.remove()
    _connect(main_window, monkeypatch)

    main_window._cluster_runner.job_checked.emit(
        row.job.id, _evidence(row.job, SchedulerState.NOT_LISTED, on_request=True)
    )

    assert main_window._document.jobs.get(row.job.id) is row.job
    assert cancel_not_sent_to_cluster(row.job)


def test_a_check_the_scheduler_does_not_answer_keeps_an_uncontacted_job(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = _row(main_window, tmp_path, monkeypatch, "cutoff", target=CLUSTER, remote_job_id="4242")
    row.remove()
    _connect(main_window, monkeypatch)

    main_window._cluster_runner.job_checked.emit(
        row.job.id, _evidence(row.job, SchedulerState.UNAVAILABLE, on_request=True)
    )

    assert main_window._document.jobs.get(row.job.id) is row.job
    assert cancel_not_sent_to_cluster(row.job)


def test_dismissing_an_uncontacted_job_hides_it_and_keeps_its_record(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = _row(
        main_window, tmp_path, monkeypatch, "energy_barriers", target=CLUSTER, remote_job_id="4242"
    )
    row.remove()
    assert _on_dashboard(main_window, row.job)

    dismiss_button(main_window, job_row(main_window, row.job.id)).click()

    assert main_window._document.jobs.get(row.job.id) is row.job
    assert row.job.dismissed_at is not None
    assert not _on_dashboard(main_window, row.job)


# -- The row added again ------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["cutoff", "kpoint"])
def test_a_row_added_again_runs_in_a_folder_of_its_own(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    # The kept record finds its folder by its name, so the new job must not take it.
    row = _row(main_window, tmp_path, monkeypatch, kind)
    _local_cancels(main_window, monkeypatch, at_once=False)
    row.remove()
    page = sweep_page(main_window, kind)
    key = page.finished[0]
    monkeypatch.setattr(page.view, "prompt_new_key", lambda: key)
    page.view._add_button.click()
    (added,) = page.view._rows_for_keys((key,))
    page.view._table.clearSelection()
    page.view._table.selectRow(added)
    given: list[Job] = []
    monkeypatch.setattr(
        main_window._jobs,
        "submit_jobs_locally",
        lambda run, **kwargs: given.extend(run) or accept_submission(run, kwargs),
    )

    page.view._run_local_button.click()

    (new_job,) = given
    assert new_job.label != row.job.label
    folder = main_window._job_output_directory(new_job)
    assert folder is not None and folder.name == new_job.label
    assert main_window._job_file_cleanup.awaits_removal(row.job.id)
    assert main_window._job_output_directory(row.job) is None


# -- After a reopen -----------------------------------------------------------------------


def test_after_a_reopen_an_unconfirmed_record_stays_until_checked_or_dismissed(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = _row(main_window, tmp_path, monkeypatch, "pristine", target=CLUSTER, remote_job_id="4242")
    row.remove()
    root = main_window._document.project_root
    ProjectService().save_project(main_window._document)

    assert main_window.open_project(root)
    main_window._jobs.check_timer.stop()
    document = main_window._document
    job = document.jobs[row.job.id]
    assert cancel_not_sent_to_cluster(job)
    assert not _bound(main_window, job)
    assert _on_dashboard(main_window, job)
    assert row_actions(main_window, job_row(main_window, job.id))[1:] == ("Check now", "✕")

    # Checked: its folder is gone, so Check now asks the scheduler only, and the
    # answer settles it as an ordinary cancelled job, kept.
    _cancels, targets = _connect(main_window, monkeypatch)
    _on_dashboard(main_window, job)
    look_button(main_window, job_row(main_window, job.id)).click()
    assert [(target.job_id, target.on_request, target.read_output) for target in targets] == [
        (job.id, True, False)
    ]
    main_window._cluster_runner.job_checked.emit(
        job.id, _evidence(job, SchedulerState.NOT_LISTED, on_request=True)
    )
    assert document.jobs.get(job.id) is job
    assert not cancel_not_sent_to_cluster(job)
    assert job.end_reason == EndReason.CANCELLED

    # Dismissed: hidden, its record kept.
    assert _on_dashboard(main_window, job)
    dismiss_button(main_window, job_row(main_window, job.id)).click()
    assert document.jobs.get(job.id) is job
    assert not _on_dashboard(main_window, job)
