"""Tests for the per-workflow controller base class.

The base :class:`WorkflowJobController` is exercised through a *fake* controller
so that the template-method ``submit`` flow, the no-ready path, the grouped
submission override, and the ``merge_controller_result`` result-dispatch hook are
proven independently of any concrete workflow. The module-level helpers in
``mufinder.app.workflow_controllers.base`` (``dedupe_jobs``,
``apply_row_parameters_to_form_state``) are tested here too.
"""

from __future__ import annotations

from mufinder.services.job_monitoring import job_status_word
import dataclasses
import os
from pathlib import Path
from uuid import uuid4

import pytest

from mufinder.castep_io.output_parser import CastepResult
from mufinder.domain.enums import EndReason, JobActivity, JobStatus, WorkflowStage
from mufinder.domain.text import quote_control
from mufinder.domain.models import (
    CalculationDefinition,
    CalculationRun,
    Job,
    Structure,
    utc_now,
)
from mufinder.services.job_artifacts import ParsedJobArtifacts
from mufinder.services.project_service import ProjectService
from mufinder.workflow.merge import resolve_job
from mufinder.workflow.types import JobPatch, JobSpec
from mufinder.workflow import structure_to_spec

from mufinder.app.workflow_controllers.base import (
    ControllerResult,
    WorkflowControllerContext,
    WorkflowJobController,
    dedupe_jobs,
    merge_controller_result,
    validate_controller_artifacts,
)

from tests.support.jobs import leave_output_on_cluster, make_job, set_job_state
from mufinder.app.workflow_submission import RunAgainPlan
from tests.support.controllers import (
    FakeRowState,
    RecordingBackend,
    completed_castep_result,
    make_context,
    no_artifacts,
    start_again_by_reset,
    window_handles,
)


# --------------------------------------------------------------------------- #
# Fake controller
# --------------------------------------------------------------------------- #


class _FakeController(WorkflowJobController):
    """Fake controller exercising the base template method + result hook."""

    calc_types = frozenset({"fake_calc"})
    no_ready_message = "No ready fake rows."

    def __init__(
        self,
        context: WorkflowControllerContext,
        *,
        states: dict[str, FakeRowState],
        existing: dict[str, Job] | None = None,
        materialized: dict[str, Job] | None = None,
        group_by_size: bool = False,
        pre_submit_ok: bool = True,
        build_result_payload: dict[str, object] | None = None,
    ) -> None:
        super().__init__(context)
        self._states = states
        self._existing = existing or {}
        self._materialized = materialized or {}
        self._group_by_size = group_by_size
        self._pre_submit_ok = pre_submit_ok
        self._build_result_payload = build_result_payload
        self.refreshed = 0
        self.plan_calls: list[list[object]] = []
        self.write_calls: list[list[object]] = []

    def normalize(self, value: object) -> str:
        return str(value)

    def build_states(self) -> dict[str, FakeRowState]:
        return self._states

    def jobs_for_keys(self, keys: list[object]) -> list[Job]:
        return [self._existing[k] for k in keys if k in self._existing]

    def plan_jobs(self, keys: list[object]) -> list[Job]:
        self.plan_calls.append(list(keys))
        return [self._materialized[k] for k in keys if k in self._materialized]

    def write_jobs(self, keys, *, going, run_again_ids=()) -> list[Job]:
        self.write_calls.append(list(keys))
        return [job for k in keys if (job := self._materialized.get(k)) and job.id in going]

    def pre_submit_check(self, keys: list[object]) -> bool:
        return self._pre_submit_ok

    def submission_groups(self, jobs: list[Job]):
        if not self._group_by_size:
            return super().submission_groups(jobs)
        # Split into per-job groups, each carrying an index kwarg, to prove the
        # override path forwards extra kwargs to the backend.
        return [([job], {"index": i}) for i, job in enumerate(jobs)]

    def build_result(
        self,
        job: Job,
        parsed: CastepResult,
        run: CalculationRun,
        artifacts: ParsedJobArtifacts,
    ) -> ControllerResult:
        if self._build_result_payload is None:
            return super().build_result(job, parsed, run, artifacts)
        return ControllerResult(
            payload=dict(self._build_result_payload),
            output_files=["extra.out"],
            warnings=["controller warning"],
        )

    def refresh_view(self) -> None:
        self.refreshed += 1


# --------------------------------------------------------------------------- #
# Base template-method: submit()
# --------------------------------------------------------------------------- #


def test_submit_local_dispatches_planned_jobs_to_local_backend(tmp_path: Path) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "p.mufinder", "P")
    existing = make_job("existing", service=service, document=document, calc_type="fake_calc")
    fresh = make_job("fresh", service=service, document=document, calc_type="fake_calc")

    local = RecordingBackend()
    cluster = RecordingBackend()
    context = make_context(local_backend=local, cluster_backend=cluster)
    controller = _FakeController(
        context,
        states={"a": FakeRowState("ready"), "b": FakeRowState("ready")},
        existing={"a": existing},
        materialized={"b": fresh},
    )

    controller.submit(["a", "b"], target="local")

    assert cluster.calls == []
    assert len(local.calls) == 1
    submitted_jobs, extras = local.calls[0]
    assert [j.id for j in submitted_jobs] == [existing.id, fresh.id]
    assert list(extras) == ["on_accepted"]


@pytest.mark.parametrize(
    ("target", "local_checkpoint", "remote_directory", "decided"),
    [
        # An earlier job of the row left its checkpoint in the folder.
        ("local", True, "", True),
        ("local", False, "", False),
        # Only the .cell and .param are uploaded, and a new job gets a new remote folder.
        ("cluster", True, "", False),
        # Made ready to continue in its own remote folder.
        ("cluster", False, "/remote/work/ready", True),
    ],
)
def test_a_ready_job_that_would_resume_from_a_checkpoint_is_decided_on(
    tmp_path: Path, target: str, local_checkpoint: bool, remote_directory: str, decided: bool
) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "p.mufinder", "P")
    ready = make_job(
        "ready",
        service=service,
        document=document,
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        calc_type="castep_pristine_relaxation",
    )
    ready.remote_directory = remote_directory or None
    folder = tmp_path / "ready"
    folder.mkdir()
    if local_checkpoint:
        (folder / "ready.check").write_bytes(b"checkpoint")
    prepared: list[list[Job]] = []

    def _prepare(jobs, **_where):
        prepared.append(list(jobs))
        return RunAgainPlan()

    context = make_context(
        prepare_jobs_for_resubmission=_prepare, job_output_directory=lambda _job: folder
    )
    controller = _FakeController(
        context, states={"a": FakeRowState("ready")}, existing={"a": ready}
    )

    controller.submit(["a"], target=target)

    assert prepared == ([[ready]] if decided else [])


def test_submit_cluster_dispatches_to_cluster_backend(tmp_path: Path) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "p.mufinder", "P")
    fresh = make_job("fresh", service=service, document=document, calc_type="fake_calc")

    local = RecordingBackend()
    cluster = RecordingBackend()
    context = make_context(local_backend=local, cluster_backend=cluster)
    controller = _FakeController(
        context,
        states={"b": FakeRowState("ready")},
        materialized={"b": fresh},
    )

    controller.submit(["b"], target="cluster")

    assert local.calls == []
    assert [j.id for j in cluster.calls[0][0]] == [fresh.id]


def test_submit_shows_info_when_no_ready_jobs(tmp_path: Path) -> None:
    service = ProjectService()
    service.create_project(tmp_path / "p.mufinder", "P")
    local = RecordingBackend()
    infos: list[tuple[str, str]] = []
    context = make_context(local_backend=local, infos=infos)
    controller = _FakeController(
        context,
        # No 'ready' rows and no jobs → empty plan.
        states={"a": FakeRowState("failed")},
    )

    controller.submit(["a"], target="local")

    assert local.calls == []
    assert infos == [("No ready jobs", "No ready fake rows.")]


def test_submit_pre_submit_check_short_circuits(tmp_path: Path) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "p.mufinder", "P")
    fresh = make_job("fresh", service=service, document=document, calc_type="fake_calc")
    local = RecordingBackend()
    infos: list[tuple[str, str]] = []
    context = make_context(local_backend=local, infos=infos)
    controller = _FakeController(
        context,
        states={"b": FakeRowState("ready")},
        materialized={"b": fresh},
        pre_submit_ok=False,
    )

    controller.submit(["b"], target="local")

    assert local.calls == []
    assert infos == []  # pre-submit refusal is silent (no "no ready jobs")


def test_submit_grouped_override_forwards_extra_kwargs(tmp_path: Path) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "p.mufinder", "P")
    job_a = make_job("a", service=service, document=document, calc_type="fake_calc")
    job_b = make_job("b", service=service, document=document, calc_type="fake_calc")
    local = RecordingBackend()
    context = make_context(local_backend=local)
    controller = _FakeController(
        context,
        states={"a": FakeRowState("ready"), "b": FakeRowState("ready")},
        materialized={"a": job_a, "b": job_b},
        group_by_size=True,
    )

    controller.submit(["a", "b"], target="local")

    assert [[j.id for j in jobs] for jobs, _ in local.calls] == [[job_a.id], [job_b.id]]
    assert [
        {name: value for name, value in extras.items() if name != "on_accepted"}
        for _, extras in local.calls
    ] == [{"index": 0}, {"index": 1}]


def test_submit_resets_dismissed_job_before_dispatch(tmp_path: Path) -> None:
    """A dismissed ended job is handed to the reset hook, then submitted.

    Its row reads "failed", which is submittable, but the job itself is still
    ended, so without the pre-dispatch reset it would be dropped by the
    ``{DEFINED}`` gate in the submit backends. The reset also clears the
    dismissal, so the resubmitted job shows on the dashboard again.
    """

    service = ProjectService()
    document = service.create_project(tmp_path / "p.mufinder", "P")
    dismissed = make_job("dismissed", service=service, document=document, calc_type="fake_calc")
    service.submit_job(dismissed)
    service.end_job(dismissed, EndReason.UNKNOWN, "boom")
    service.dismiss_job(dismissed)

    prepared: list[list[Job]] = []
    start_again = start_again_by_reset(service)

    def _prepare(jobs, **_where):
        prepared.append(list(jobs))
        return start_again(jobs)

    local = RecordingBackend()
    context = make_context(
        local_backend=local,
        prepare_jobs_for_resubmission=_prepare,
    )
    controller = _FakeController(
        context,
        states={"a": FakeRowState("failed")},
        existing={"a": dismissed},
        # The row keeps its bound job: materialize reuses it, it does not mint
        # a second job for the same row.
        materialized={"a": dismissed},
    )

    controller.submit(["a"], target="local")

    assert [[job.id for job in jobs] for jobs in prepared] == [[dismissed.id]]
    assert [[job.id for job in jobs] for jobs, _ in local.calls] == [[dismissed.id]]
    assert dismissed.status is JobStatus.DEFINED
    assert dismissed.dismissed_at is None
    assert len(document.jobs) == 1
    # The row is planned before the dialog and its inputs written once accepted.
    assert (controller.plan_calls, controller.write_calls) == ([["a"]], [["a"]])
    assert isinstance(local.calls[0][1]["run_again"], RunAgainPlan)


def test_a_cancelled_submission_dialog_leaves_an_ended_job_as_it_was(tmp_path: Path) -> None:
    """The run-again plan is applied only once the backend accepts the submission.

    A backend whose dialog is cancelled never applies it: the job stays ended,
    and its inputs are not rebuilt.
    """

    service = ProjectService()
    document = service.create_project(tmp_path / "p.mufinder", "P")
    failed = make_job("failed", service=service, document=document, calc_type="fake_calc")
    service.submit_job(failed)
    service.end_job(failed, EndReason.UNKNOWN, "boom")

    local = RecordingBackend(accept=False)
    controller = _FakeController(
        make_context(local_backend=local, project_service=service),
        states={"a": FakeRowState("failed")},
        existing={"a": failed},
        materialized={"a": failed},
    )

    controller.submit(["a"], target="local")

    ((jobs, extras),) = local.calls
    assert jobs == [failed]
    assert extras["run_again"].start_again_job_ids == {failed.id}
    assert job_status_word(failed) == "failed"
    assert (controller.plan_calls, controller.write_calls) == ([["a"]], [])


def test_submit_aborts_when_resubmission_preparation_is_cancelled(tmp_path: Path) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "p.mufinder", "P")
    dismissed = make_job("dismissed", service=service, document=document, calc_type="fake_calc")
    service.submit_job(dismissed)
    service.end_job(dismissed, EndReason.UNKNOWN, "boom")
    service.dismiss_job(dismissed)

    local = RecordingBackend()
    infos: list[tuple[str, str]] = []
    context = make_context(
        local_backend=local,
        infos=infos,
        prepare_jobs_for_resubmission=lambda _jobs, **_where: None,
    )
    controller = _FakeController(
        context,
        states={"a": FakeRowState("failed")},
        existing={"a": dismissed},
    )

    controller.submit(["a"], target="local")

    assert local.calls == []
    assert infos == []  # a cancelled cleanup prompt is a silent abort
    assert job_status_word(dismissed) == "failed"
    assert dismissed.dismissed_at is not None
    # Nothing is written after an abort.
    assert (controller.plan_calls, controller.write_calls) == ([["a"]], [])


def test_submit_resets_every_ended_job_dismissed_or_not(tmp_path: Path) -> None:
    """Dismissal does not decide whether a row can be resubmitted: the job's state does.

    ``submission_plan`` calls ``jobs_for_values`` over *every* selected key, so
    the plan holds both ended jobs, and both go to the one reset prompt before
    they are submitted once each.
    """

    service = ProjectService()
    document = service.create_project(tmp_path / "p.mufinder", "P")
    dismissed = make_job("dismissed", service=service, document=document, calc_type="fake_calc")
    service.submit_job(dismissed)
    service.end_job(dismissed, EndReason.UNKNOWN, "boom")
    service.dismiss_job(dismissed)
    still_failed = make_job(
        "still-failed", service=service, document=document, calc_type="fake_calc"
    )
    service.submit_job(still_failed)
    service.end_job(still_failed, EndReason.WALLTIME, "walltime")

    prepared: list[list[Job]] = []
    start_again = start_again_by_reset(service)

    def _prepare(jobs, **_where):
        prepared.append(list(jobs))
        return start_again(jobs)

    local = RecordingBackend()
    context = make_context(local_backend=local, prepare_jobs_for_resubmission=_prepare)
    controller = _FakeController(
        context,
        states={"a": FakeRowState("failed"), "b": FakeRowState("stopped")},
        existing={"a": dismissed, "b": still_failed},
        materialized={"a": dismissed, "b": still_failed},
    )

    controller.submit(["a", "b"], target="local")

    assert [[job.id for job in jobs] for jobs in prepared] == [[dismissed.id, still_failed.id]]
    assert [[job.id for job in jobs] for jobs, _ in local.calls] == [
        [dismissed.id, still_failed.id]
    ]
    assert len(document.jobs) == 2
    assert dismissed.dismissed_at is None


def test_submit_reports_rows_left_out_of_a_mixed_selection(tmp_path: Path) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "p.mufinder", "P")
    ready_job = make_job("ready", service=service, document=document, calc_type="fake_calc")
    running_job = make_job("running", service=service, document=document, calc_type="fake_calc")
    running_job.status = JobStatus.ACTIVE
    running_job.activity = JobActivity.RUNNING
    local = RecordingBackend()
    cluster = RecordingBackend()
    context = make_context(local_backend=local, cluster_backend=cluster)
    controller = _FakeController(
        context,
        # "a" is ready, "b" has a running job, "c" is not ready and has no job.
        states={
            "a": FakeRowState("ready"),
            "b": FakeRowState("running"),
            "c": FakeRowState("completed"),
        },
        existing={"b": running_job},
        materialized={"a": ready_job},
    )

    controller.submit(["a", "b", "c"], target="local")
    controller.submit(["a", "b", "c"], target="cluster")

    (_jobs, local_extras), (_cluster_jobs, cluster_extras) = local.calls[0], cluster.calls[0]
    assert local_extras["success_message"](1) == ("Submitted 1 job; skipped 2 rows")
    assert cluster_extras["success_message"](1, "hpc") == ("Submitted 1 job; skipped 2 rows")


def test_submit_reports_a_single_skipped_row_in_the_singular(tmp_path: Path) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "p.mufinder", "P")
    ready_job = make_job("ready", service=service, document=document, calc_type="fake_calc")
    local = RecordingBackend()
    controller = _FakeController(
        make_context(local_backend=local),
        states={"a": FakeRowState("ready"), "b": FakeRowState("completed")},
        materialized={"a": ready_job},
    )

    controller.submit(["a", "b"], target="local")

    assert local.calls[0][1]["success_message"](1) == ("Submitted 1 job; skipped 1 row")


def test_submit_skipped_report_goes_on_the_last_group_only(tmp_path: Path) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "p.mufinder", "P")
    job_a = make_job("a", service=service, document=document, calc_type="fake_calc")
    job_b = make_job("b", service=service, document=document, calc_type="fake_calc")
    local = RecordingBackend()
    controller = _FakeController(
        make_context(local_backend=local),
        states={
            "a": FakeRowState("ready"),
            "b": FakeRowState("ready"),
            "c": FakeRowState("completed"),
        },
        materialized={"a": job_a, "b": job_b},
        group_by_size=True,
    )

    controller.submit(["a", "b", "c"], target="local")

    first_extras, last_extras = (extras for _jobs, extras in local.calls)
    assert set(first_extras) == {"index", "on_accepted"}
    assert set(last_extras) == {"index", "success_message", "on_accepted"}


def test_default_submission_groups_is_single_group() -> None:
    context = make_context()
    controller = _FakeController(context, states={})
    jobs: list[Job] = []
    assert controller.submission_groups(jobs) == [([], {})]


def test_default_is_ready_uses_workflow_row_predicate() -> None:
    context = make_context()
    controller = _FakeController(context, states={})
    # Base default accepts the wider workflow-row status set.
    assert controller.is_ready({"k": FakeRowState("not generated")}, "k") is True
    assert controller.is_ready({"k": FakeRowState("failed")}, "k") is True
    assert controller.is_ready({"k": FakeRowState("completed")}, "k") is False


class _CountingRowsController(_FakeController):
    """A fake whose row states leave every job out, as an edited row's state does."""

    def __init__(self, context: WorkflowControllerContext, rows: int) -> None:
        self.jobs = {f"r{index}": make_job(f"r{index}") for index in range(rows)}
        super().__init__(
            context,
            states={key: FakeRowState("ready") for key in self.jobs},
            existing=self.jobs,
        )
        self.reads: list[list[object]] = []

    def jobs_for_keys(self, keys: list[object]) -> list[Job]:
        self.reads.append(list(keys))
        return super().jobs_for_keys(keys)


@pytest.mark.parametrize("asked", [["r0"], ["r5"], ["r0", "r3", "r5", "r1"]])
def test_row_lookups_in_a_block_read_each_row_at_most_once(asked: list[str]) -> None:
    """In ``answering_rows_once`` a job its row's state leaves out costs no more row reads.

    Every row is read at most once per block, and only up to the row holding the
    job asked about; the answers are those given outside a block.
    """

    controller = _CountingRowsController(make_context(), rows=6)
    jobs = [controller.jobs[key] for key in asked]
    outside = [controller.key_for_job(job.id) for job in jobs]
    controller.reads.clear()

    with controller.answering_rows_once():
        inside = [controller.key_for_job(job.id) for job in jobs]

    assert inside == outside == asked
    per_row = [keys for keys in controller.reads if len(keys) == 1]
    assert len(per_row) == len({str(key[0]) for key in per_row})
    assert len(per_row) == max(int(key[1:]) for key in asked) + 1
    controller.reads.clear()
    controller.key_for_job(jobs[0].id)
    assert len(controller.reads) == int(asked[0][1:]) + 1, "no read outlives the block"


class _StagedFakeController(_FakeController):
    stage = WorkflowStage.UEP
    active_key = "active_fake_definition_id"


def test_base_definition_lookups_read_the_context_document(tmp_path: Path) -> None:
    from datetime import UTC, datetime

    from mufinder.domain.models import CalculationDefinition

    service = ProjectService()
    document = service.create_project(tmp_path / "p.mufinder", "P")
    older = CalculationDefinition(
        workflow_stage=WorkflowStage.UEP, created_at=datetime(2025, 1, 1, tzinfo=UTC)
    )
    newer = CalculationDefinition(
        workflow_stage=WorkflowStage.UEP, created_at=datetime(2025, 1, 2, tzinfo=UTC)
    )
    for definition in (older, newer):
        document.calculations[definition.id] = definition
    job = service.add_job(
        document, label="row", workflow_stage=WorkflowStage.UEP, calc_type="fake_calc"
    )
    older.parameters["job_ids_by_label"] = {"row": str(job.id)}
    controller = _StagedFakeController(make_context(document=document), states={})

    assert controller.definitions() == [newer, older]
    assert controller.active_definition() is newer
    document.ui_state["active_fake_definition_id"] = str(older.id)
    assert controller.active_definition() is older
    assert controller.job_for_key(older, "row") is job
    assert controller.job_for_key(older, "row", calc_type="other_calc") is None
    assert controller.job_for_key(newer, "row") is None


def test_base_definitions_keep_creation_order_when_the_clock_ties(
    tmp_path: Path, monkeypatch
) -> None:
    from datetime import UTC, datetime

    from mufinder.domain import models
    from mufinder.domain.models import Structure

    class _FrozenClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 1, 1, tzinfo=tz or UTC)

    # A frozen clock gives every definition registered in this loop the same reading.
    monkeypatch.setattr(models, "datetime", _FrozenClock)
    service = ProjectService()
    document = service.create_project(tmp_path / "p.mufinder", "P")
    host = Structure(
        label="host",
        lattice_vectors=[[3.0, 0, 0], [0, 3.0, 0], [0, 0, 3.0]],
        species=["Fe"],
        fractional_positions=[[0, 0, 0]],
    )
    service.add_structure(document, host)
    created = [
        service.register_uep_definition(
            document,
            input_structure_id=host.id,
            parameters={"row": index},
            output_directory=tmp_path / "uep",
        )
        for index in range(4)
    ]
    newest_first = [definition.id for definition in reversed(created)]

    controller = _StagedFakeController(make_context(document=document), states={})
    assert [definition.id for definition in controller.definitions()] == newest_first

    service.save_project(document)
    reloaded = service.load_project(document.project_root)
    controller = _StagedFakeController(make_context(document=reloaded), states={})
    assert [definition.id for definition in controller.definitions()] == newest_first


def test_base_definitions_sharing_a_timestamp_are_ordered_by_id_whatever_the_load_order(
    tmp_path: Path,
) -> None:
    from datetime import UTC, datetime
    from uuid import UUID

    from mufinder.domain.models import CalculationDefinition

    instant = datetime(2025, 1, 1, tzinfo=UTC)
    orders = []
    for ids in ((1, 2, 3), (3, 1, 2)):
        document = ProjectService().create_project(tmp_path / f"p{ids[0]}.mufinder", "P")
        for value in ids:
            definition = CalculationDefinition(
                id=UUID(int=value), workflow_stage=WorkflowStage.UEP, created_at=instant
            )
            document.calculations[definition.id] = definition
        controller = _StagedFakeController(make_context(document=document), states={})
        orders.append([definition.id.int for definition in controller.definitions()])

    assert orders == [[3, 2, 1], [3, 2, 1]]


def test_base_definition_lookups_without_a_document_or_stage(tmp_path: Path) -> None:
    staged = _StagedFakeController(make_context(document=None), states={})
    assert staged.definitions() == []
    assert staged.active_definition() is None
    assert staged.job_for_key(None, "row") is None

    document = ProjectService().create_project(tmp_path / "p.mufinder", "P")
    unstaged = _FakeController(make_context(document=document), states={})
    assert unstaged.definitions() == []
    assert unstaged.active_definition() is None


# --------------------------------------------------------------------------- #
# Base result dispatch: merge_controller_result
# --------------------------------------------------------------------------- #


def test_merge_controller_result_no_matching_controller_is_noop(tmp_path: Path) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "p.mufinder", "P")
    job = make_job("j", service=service, document=document, calc_type="unhandled_calc")
    run = CalculationRun(job_id=job.id)
    controllers = [_FakeController(make_context(), states={})]

    payload = {"total_energy": -1.0}
    merged = merge_controller_result(
        controllers,
        job,
        completed_castep_result(),
        run,
        no_artifacts(),
        payload=payload,
        output_files=["seed.castep"],
        derived_structure_ids=[],
        warnings=["parse warning"],
    )

    assert merged == ({"total_energy": -1.0}, ["seed.castep"], [], ["parse warning"])
    # The caller's inputs were not mutated.
    assert payload == {"total_energy": -1.0}


def test_merge_controller_result_empty_result_is_noop(tmp_path: Path) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "p.mufinder", "P")
    job = make_job("j", service=service, document=document, calc_type="fake_calc")
    run = CalculationRun(job_id=job.id)
    # Fake controller with no build_result payload returns the empty default.
    controllers = [_FakeController(make_context(), states={})]

    merged_payload, files, structures, warnings = merge_controller_result(
        controllers,
        job,
        completed_castep_result(),
        run,
        no_artifacts(),
        payload={"total_energy": -1.0},
        output_files=["seed.castep"],
        derived_structure_ids=[],
        warnings=["parse warning"],
    )

    assert merged_payload == {"total_energy": -1.0}
    assert files == ["seed.castep"]
    assert structures == []
    assert warnings == ["parse warning"]


def test_merge_controller_result_additively_merges_matching_controller(tmp_path: Path) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "p.mufinder", "P")
    job = make_job("j", service=service, document=document, calc_type="fake_calc")
    run = CalculationRun(job_id=job.id)
    controller = _FakeController(
        make_context(),
        states={},
        build_result_payload={"custom_metric": 42, "total_energy": -2.0},
    )

    merged_payload, files, structures, warnings = merge_controller_result(
        [controller],
        job,
        completed_castep_result(),
        run,
        no_artifacts(),
        payload={"total_energy": -1.0, "completed": True},
        output_files=["seed.castep"],
        derived_structure_ids=[],
        warnings=["parse warning"],
    )

    # Controller payload updates over the base; files/warnings are appended.
    assert merged_payload == {"total_energy": -2.0, "completed": True, "custom_metric": 42}
    assert files == ["seed.castep", "extra.out"]
    assert structures == []
    assert warnings == ["parse warning", "controller warning"]


def test_merge_controller_result_selects_first_handling_controller(tmp_path: Path) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "p.mufinder", "P")
    job = make_job("j", service=service, document=document, calc_type="fake_calc")
    run = CalculationRun(job_id=job.id)

    class _OtherController(_FakeController):
        calc_types = frozenset({"other_calc"})

    other = _OtherController(make_context(), states={}, build_result_payload={"x": 1})
    handler = _FakeController(make_context(), states={}, build_result_payload={"custom_metric": 7})

    merged_payload, *_ = merge_controller_result(
        [other, handler],
        job,
        completed_castep_result(),
        run,
        no_artifacts(),
        payload={},
        output_files=[],
        derived_structure_ids=[],
        warnings=[],
    )

    assert merged_payload == {"custom_metric": 7}


def test_validate_controller_artifacts_asks_the_owning_controller(tmp_path: Path) -> None:
    """Dispatch uses the same owner lookup as merge_controller_result: no owner
    and the base default both accept the completion, and an override's message
    is returned verbatim."""

    service = ProjectService()
    document = service.create_project(tmp_path / "p.mufinder", "P")
    job = make_job("j", service=service, document=document, calc_type="fake_calc")
    run = CalculationRun(job_id=job.id)

    class _RejectingController(_FakeController):
        def validate_artifacts(self, job, parsed, run, artifacts):
            return f"rejected {job.label}"

    default = _FakeController(make_context(), states={})
    rejecting = _RejectingController(make_context(), states={})
    unhandled = make_job("u", service=service, document=document, calc_type="unhandled_calc")

    assert (
        validate_controller_artifacts(
            [default], job, completed_castep_result(), run, no_artifacts()
        )
        is None
    )
    assert (
        validate_controller_artifacts(
            [rejecting], unhandled, completed_castep_result(), run, no_artifacts()
        )
        is None
    )
    # The first handling controller wins, exactly as for result dispatch.
    assert (
        validate_controller_artifacts(
            [rejecting, default], job, completed_castep_result(), run, no_artifacts()
        )
        == "rejected j"
    )
    assert (
        validate_controller_artifacts(
            [default, rejecting], job, completed_castep_result(), run, no_artifacts()
        )
        is None
    )


def test_dedupe_jobs_keeps_the_first_of_each_job_in_order() -> None:
    first = make_job("a")
    second = make_job("b")

    assert dedupe_jobs([first, second, first, second]) == [first, second]
    assert dedupe_jobs([]) == []


def test_apply_row_parameters_to_form_state_updates_one_row_and_its_alias() -> None:
    from mufinder.app.workflow_controllers.base import (
        apply_row_parameters_to_form_state,
    )

    state = {
        "name_prefix": "pristine_relax",
        "rows": [
            {"label": "row1", "params": {"a": 1}, "parameter_values": {"a": 1}},
            {"label": "row2", "params": {"a": 2}},
            "not a row",
        ],
    }

    updated = apply_row_parameters_to_form_state(
        state,
        row_matches=lambda row: row.get("label") == "row1",
        parameter_values={"a": 9},
        added_advanced=["extra"],
        parameter_key="params",
    )

    assert updated is not None
    assert updated["rows"][0]["params"] == {"a": 9}
    # Both spellings move together: the deserializer prefers "parameter_values",
    # so a stale alias would win.
    assert updated["rows"][0]["parameter_values"] == {"a": 9}
    assert updated["rows"][0]["added_advanced"] == ["extra"]
    assert updated["rows"][1] == {"label": "row2", "params": {"a": 2}}
    assert updated["rows"][2] == "not a row"
    # The input is untouched.
    assert state["rows"][0]["params"] == {"a": 1}
    assert "added_advanced" not in state["rows"][0]

    # No matching row, and malformed states, are reported as "not mirrored".
    assert (
        apply_row_parameters_to_form_state(
            state,
            row_matches=lambda _row: False,
            parameter_values={"a": 9},
            added_advanced=None,
            parameter_key="params",
        )
        is None
    )
    for malformed in ([], {"rows": "nope"}):
        assert (
            apply_row_parameters_to_form_state(
                malformed,
                row_matches=lambda _row: True,
                parameter_values={"a": 9},
                added_advanced=None,
                parameter_key="params",
            )
            is None
        )


def _folder_job(document, service, label: str) -> Job:
    return service.add_job(
        document, label=label, workflow_stage=WorkflowStage.UEP, calc_type="castep_uep"
    )


def _spec(name: str) -> JobSpec:
    structure = structure_to_spec(
        Structure(
            label="Host",
            lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
            species=["Si"],
            fractional_positions=[[0.0, 0.0, 0.0]],
        )
    )
    return resolve_job(
        name=name,
        base_structure=structure,
        workflow_stage=WorkflowStage.UEP,
        patch=JobPatch(label_suffix=name, structure=structure),
    )


def _folder_controller(tmp_path: Path, *jobs: str):
    service = ProjectService()
    document = service.create_project(tmp_path / "p.mufinder", "P")
    root = document.project_root / "files" / "uep"
    made = {label: _folder_job(document, service, label) for label in jobs}
    for label in jobs:
        (root / label).mkdir(parents=True)
    context = make_context(
        document=document,
        project_service=service,
        job_output_directory=lambda job: root / job.label,
    )
    return _FakeController(context, states={}), document, root, made


def _planned_folder(controller, spec, root: Path, key: str) -> str:
    """Plan row ``key``'s new job and return the name of the folder it is planned in."""

    job = controller.plan_new_job(spec, root, key, calc_type="uep", definition=None)
    return controller.planned_job(job.id).folder.name


@pytest.mark.skipif(os.name == "nt", reason="Legacy backslashes on POSIX")
@pytest.mark.parametrize("existing", [False, True])
def test_an_ambiguous_output_prevents_the_entire_write_batch(
    tmp_path: Path, existing: bool
) -> None:
    controller, document, root, jobs = _folder_controller(tmp_path, "x")
    raw = r"files\uep"
    (document.project_root / raw).mkdir()
    definition = CalculationDefinition(
        parameters={"output_directory": raw, "job_ids_by_label": {"x": str(jobs["x"].id)}}
    )
    document.calculations[definition.id] = definition
    safe = root.parent / "safe"
    sentinel = root / "x" / "x.cell"
    sentinel.write_text("original")
    name = "x" if existing else "new"
    with pytest.raises(OSError, match="ambiguous"):
        controller.write_inputs([(_spec("y"), safe), (_spec(name), root)])
    assert not safe.exists()
    assert not (root / "new").exists()
    assert sentinel.read_text() == "original"


@pytest.mark.skipif(os.name == "nt", reason="Legacy backslashes on POSIX")
def test_writing_a_missing_alternate_cannot_invalidate_a_literal_output(tmp_path: Path) -> None:
    controller, document, root, _jobs = _folder_controller(tmp_path)
    raw = r"files\uep"
    literal = document.project_root / raw
    literal.mkdir()
    definition = CalculationDefinition(parameters={"output_directory": raw})
    document.calculations[definition.id] = definition
    with pytest.raises(OSError, match="ambiguous"):
        controller.write_inputs([(_spec("x"), root)])
    assert not root.exists()
    controller.write_inputs([(_spec("x"), literal)])
    assert (literal / "x" / "x.cell").is_file()


def test_a_new_job_keeps_its_name_when_nothing_is_in_its_folder(tmp_path: Path) -> None:
    controller, _document, root, _jobs = _folder_controller(tmp_path)
    assert _planned_folder(controller, _spec("x"), root, "x") == "x"
    assert not (root / "x").exists()


def test_a_new_job_keeps_its_name_when_no_job_uses_the_folder(tmp_path: Path) -> None:
    controller, _document, root, _jobs = _folder_controller(tmp_path)
    (root / "x").mkdir(parents=True)
    assert _planned_folder(controller, _spec("x"), root, "x") == "x"


def test_a_new_job_takes_the_next_free_name_when_another_job_uses_the_folder(
    tmp_path: Path,
) -> None:
    controller, _document, root, _jobs = _folder_controller(tmp_path, "x", "x_2")
    assert _planned_folder(controller, _spec("x"), root, "x") == "x_3"


def test_plan_new_job_snapshots_folder_ownership_once_per_submission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    controller, _document, root, _jobs = _folder_controller(tmp_path, "x", "x_2")
    cleanup = controller._context.job_file_cleanup
    folder_scans = 0
    unbound_scans = 0
    orig_folders = cleanup._folders_in_use
    orig_unbound = cleanup.unbound_job_names

    def _counted_folders():
        nonlocal folder_scans
        folder_scans += 1
        return orig_folders()

    def _counted_unbound(stage, *, bound=None):
        nonlocal unbound_scans
        unbound_scans += 1
        return orig_unbound(stage, bound=bound)

    monkeypatch.setattr(cleanup, "_folders_in_use", _counted_folders)
    monkeypatch.setattr(cleanup, "unbound_job_names", _counted_unbound)

    # An explicit seed skips folder-ownership and unbound-name scans altogether.
    explicit = controller.plan_new_job(
        _spec("x"), root, "explicit", calc_type="uep", definition=None, seed="explicit_seed"
    )
    assert controller.planned_job(explicit.id).folder.name == "explicit_seed"
    assert (folder_scans, unbound_scans) == (0, 0)

    # Planning a batch of new rows scans once and still avoids claimed and earlier planned names.
    planned_names = [
        _planned_folder(controller, _spec("x"), root, f"row_{index}") for index in range(5)
    ]
    assert planned_names == ["x_3", "x_4", "x_5", "x_6", "x_7"]
    assert (folder_scans, unbound_scans) == (1, 1)

    # Clearing planned state drops the snapshot so the next submission scans afresh.
    controller.clear_planned()
    assert _planned_folder(controller, _spec("x"), root, "next_row") == "x_3"
    assert (folder_scans, unbound_scans) == (2, 2)


@pytest.mark.usefixtures("folder_symlinks")
def test_plan_new_job_avoids_symlink_alias_collision_within_one_batch(tmp_path: Path) -> None:
    controller, _document, root, _jobs = _folder_controller(tmp_path)
    (root / "real").mkdir(parents=True)
    (root / "alias").symlink_to(root / "real", target_is_directory=True)

    first = _planned_folder(controller, _spec("alias"), root, "row_a")
    second = _planned_folder(controller, _spec("real"), root, "row_b")

    assert first == "alias"
    assert second == "real_2"
    assert (root / first).resolve() != (root / second).resolve()

    # Reverse order with a dangling symlink also avoids colliding on the resolved target.
    controller.clear_planned()
    (root / "dangling").symlink_to(root / "future_target", target_is_directory=True)
    planned_target = _planned_folder(controller, _spec("future_target"), root, "row_c")
    planned_alias = _planned_folder(controller, _spec("dangling"), root, "row_d")

    assert planned_target == "future_target"
    assert planned_alias == "dangling_2"


def test_a_defined_job_is_rewritten_in_its_own_folder(tmp_path: Path) -> None:
    controller, _document, root, jobs = _folder_controller(tmp_path, "x_2")
    written = controller.collect_row_writes(
        [("row", _spec("x"), jobs["x_2"])], root, going={jobs["x_2"].id}
    )
    assert [(spec.name, folder) for spec, folder in written.writes] == [("x_2", root)]


def test_a_defined_job_in_another_jobs_folder_is_not_rewritten(tmp_path: Path) -> None:
    controller, _document, root, jobs = _folder_controller(tmp_path, "x", "y")
    written = controller.collect_row_writes(
        [("row", _spec("y"), jobs["y"])],
        root,
        going={jobs["y"].id},
        rewrite_names=lambda _job, _spec: ("x",),
    )
    assert written.writes == []
    assert written.jobs == [jobs["y"]]


def test_a_rows_earlier_job_shares_its_folder_in_every_definition(tmp_path: Path) -> None:
    controller, document, _root, jobs = _folder_controller(tmp_path, "x", "y", "z")
    for label, row in (("x", "row"), ("y", "row"), ("z", "other")):
        definition = CalculationDefinition(
            workflow_stage=WorkflowStage.UEP,
            calc_type="uep",
            parameters={"job_ids_by_label": {row: str(jobs[label].id)}},
        )
        document.calculations[definition.id] = definition
    controller.stage = WorkflowStage.UEP
    assert controller.folder_sharers(jobs["x"]) == {jobs["x"].id, jobs["y"].id}


@pytest.mark.parametrize("naive", [False, True])
def test_the_last_run_in_a_folder_is_the_rows_job_that_ran_there_most_recently(
    tmp_path: Path, naive: bool
) -> None:
    """Not a job of the row in another folder, nor one that never ran; a continuation counts."""

    from datetime import UTC, datetime, timedelta

    controller, document, _root, jobs = _folder_controller(tmp_path, "x", "y")
    service = controller._context.project_service
    ran, ready, unrun = (_folder_job(document, service, "x") for _ in range(3))
    elsewhere = jobs["y"]
    start = datetime(2026, 1, 1, tzinfo=UTC)
    for job, minute in ((jobs["x"], 0), (ran, 1), (elsewhere, 5)):
        service.submit_job(job)
        service.end_job(job, EndReason.WALLTIME, "walltime reached")
        job.submitted_at = start + timedelta(minutes=minute)
        job.completed_at = job.submitted_at + timedelta(seconds=30)
    # Made ready to continue: no submission time, but its run, the latest, is recorded.
    started = start + timedelta(minutes=2)
    if naive:
        # An older project's stamp, without a time zone, beside aware ones.
        started = started.replace(tzinfo=None)
    document.runs[uuid4()] = CalculationRun(job_id=ready.id, started_at=started)
    # One row, configured five times.
    for job in (jobs["x"], ran, ready, unrun, elsewhere):
        definition = CalculationDefinition(
            workflow_stage=WorkflowStage.UEP,
            calc_type="uep",
            parameters={"job_ids_by_label": {"row": str(job.id)}},
        )
        document.calculations[definition.id] = definition
    controller.stage = WorkflowStage.UEP

    assert controller.last_run_in_folder(jobs["x"]) is ready
    document.runs.clear()
    assert controller.last_run_in_folder(jobs["x"]) is ran
    assert controller.last_run_in_folder(elsewhere) is elsewhere
    # The row bound to its first job again, which runs after the later ones.
    jobs["x"].submitted_at = start + timedelta(minutes=3)
    assert controller.last_run_in_folder(ran) is jobs["x"]
    # A run whose start was never seen still counts by its end.
    document.runs[uuid4()] = CalculationRun(
        job_id=ready.id, completed_at=start + timedelta(minutes=4)
    )
    assert controller.last_run_in_folder(ran) is ready


def test_a_rows_earlier_job_still_running_does_not_share_its_folder(tmp_path: Path) -> None:
    controller, document, root, jobs = _folder_controller(tmp_path, "x")
    jobs["x"].status = JobStatus.ACTIVE
    jobs["x"].activity = JobActivity.RUNNING
    definition = CalculationDefinition(
        workflow_stage=WorkflowStage.UEP,
        calc_type="uep",
        parameters={"job_ids_by_label": {"row": str(jobs["x"].id)}},
    )
    document.calculations[definition.id] = definition
    controller.stage = WorkflowStage.UEP

    assert _planned_folder(controller, _spec("x"), root, "row") == "x_2"


def test_submit_starts_only_the_jobs_free_to_start_and_resets_none_of_the_others(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "p.mufinder", "P")
    defined = make_job(status=JobStatus.DEFINED, label="defined")
    refused = make_job(
        status="failed",
        label="refused",
        dismissed_at=utc_now(),
    )
    local = RecordingBackend()
    prepared: list[list[Job]] = []
    context = dataclasses.replace(
        make_context(
            document=document,
            project_service=service,
            local_backend=local,
            prepare_jobs_for_resubmission=lambda jobs, **_where: (
                prepared.append(list(jobs)) or RunAgainPlan()
            ),
        ),
        jobs_free_to_start=lambda jobs: [job for job in jobs if job is not refused],
    )
    controller = _FakeController(
        context,
        states={"a": FakeRowState("ready"), "b": FakeRowState("ready")},
        existing={"a": defined, "b": refused},
    )

    controller.submit(["a", "b"], target="local")

    assert prepared == []
    assert [jobs for jobs, _extras in local.calls] == [[defined]]
    assert job_status_word(refused) == "failed"


# --------------------------------------------------------------------------- #
# Row removal: remove_keys
# --------------------------------------------------------------------------- #


class _RemovalWindow:
    """The window side of a row removal (the context's window handles), recording every call.

    ``prompt_job_file_disposition`` answers ``answer``; ``cancel_jobs`` records
    each job it is asked to cancel with whether its record was still in the
    project then.
    """

    def __init__(self, document, answer: str | None = "delete") -> None:
        self._document = document
        self.answer = answer
        self.questions: list[dict[str, object]] = []
        self.cancelled: list[tuple[str, bool]] = []
        self.warnings: list[tuple[str, str]] = []
        self.reports: list[str] = []
        self.dashboard_refreshes = 0

    def prompt_job_file_disposition(self, **question: object) -> str | None:
        self.questions.append(question)
        return self.answer

    def cancel_jobs(self, jobs: list[Job], *, removing_rows: int = 0) -> None:
        self.cancelled.extend((job.label, job.id in self._document.jobs) for job in jobs)

    def show_warning(self, title: str, text: str) -> None:
        self.warnings.append((title, text))

    def refresh_jobs_table(self) -> None:
        self.dashboard_refreshes += 1

    def report_cleanup_outcome(self, status: str, _outcome) -> None:
        self.reports.append(status)


class _RemovalController(WorkflowJobController):
    """A page whose rows are labelled by their job, one job and folder each."""

    row_noun = "point"
    removed_entry_noun = ("point", "points")

    def __init__(self, context: WorkflowControllerContext, jobs: dict[str, Job]) -> None:
        super().__init__(context)
        self._jobs = jobs
        self.rows = list(jobs)
        self.refreshed = 0

    def removal_items(self, keys):
        return [
            self._context.job_file_cleanup.plan_item([self._jobs[key]], key=key) for key in keys
        ]

    def drop_removed_rows(self, removed):
        gone = {item.key for item in removed}
        self.rows = [row for row in self.rows if row not in gone]

    def refresh_view(self) -> None:
        self.refreshed += 1


def _removal_page(tmp_path: Path, *labels: str, answer: str | None = "delete"):
    controller, document, root, jobs = _folder_controller(tmp_path, *labels)
    for label in labels:
        (root / label / f"{label}.castep").write_text("output")
    window = _RemovalWindow(document, answer)
    page = _RemovalController(
        dataclasses.replace(controller._context, **window_handles(window)), jobs
    )
    return page, window, document, root, jobs


def test_a_row_removal_cancelled_at_a_file_question_changes_nothing(tmp_path: Path) -> None:
    page, window, document, root, jobs = _removal_page(tmp_path, "a", "b", answer=None)
    set_job_state(jobs["a"], "running")

    page.remove_keys(["a", "b"])

    assert len(window.questions) == 1
    assert window.questions[0]["include_apply_all"] is True
    assert window.cancelled == []
    assert all(job.id in document.jobs for job in jobs.values())
    assert job_status_word(jobs["a"]) == "running"
    assert (root / "a").is_dir() and (root / "b").is_dir()
    assert page.rows == ["a", "b"]
    assert (window.reports, window.dashboard_refreshes, page.refreshed) == ([], 0, 0)


def test_a_row_removal_asks_every_question_before_anything_changes(tmp_path: Path) -> None:
    page, window, document, root, jobs = _removal_page(tmp_path, "a", "b")
    answers = iter(["delete", None])
    window.prompt_job_file_disposition = lambda **question: (
        window.questions.append(question) or next(answers)
    )

    page.remove_keys(["a", "b"])

    assert [question["text"] for question in window.questions] == [
        "Point a (1 of 2 being removed) has associated files in a.",
        "Point b (2 of 2 being removed) has associated files in b.",
    ]
    assert window.questions[0]["title"] == "Remove point with files"
    assert (root / "a").is_dir() and jobs["a"].id in document.jobs
    assert page.rows == ["a", "b"]


def test_a_row_removal_cancels_an_active_job_before_its_record_goes(tmp_path: Path) -> None:
    page, window, document, root, jobs = _removal_page(tmp_path, "a", "b")
    set_job_state(jobs["a"], "running")
    set_job_state(jobs["b"], "completed")

    page.remove_keys(["a", "b"])

    assert window.cancelled == [("a", True)]
    # The cancel is not confirmed yet: the running job's record waits for it.
    cleanup = page._context.job_file_cleanup
    assert jobs["a"].id in document.jobs and cleanup.awaits_removal(jobs["a"].id)
    assert jobs["b"].id not in document.jobs
    assert not (root / "a").exists() and not (root / "b").exists()
    assert page.rows == []

    set_job_state(jobs["a"], "cancelled")
    assert cleanup.settle_removal(jobs["a"].id)
    assert jobs["a"].id not in document.jobs


def test_a_row_whose_files_cannot_be_updated_stays_and_the_others_go(
    tmp_path: Path, monkeypatch
) -> None:
    page, window, document, root, jobs = _removal_page(tmp_path, "a", "b", "c")
    cleanup = page._context.job_file_cleanup
    delete_path = cleanup.delete_path

    def fail_on_b(path: Path) -> None:
        if path.name == "b":
            raise PermissionError("locked")
        delete_path(path)

    monkeypatch.setattr(cleanup, "delete_path", fail_on_b)

    page.remove_keys(["a", "b", "c"])

    assert page.rows == ["b"]
    assert jobs["b"].id in document.jobs and (root / "b").is_dir()
    assert jobs["a"].id not in document.jobs and jobs["c"].id not in document.jobs
    assert [title for title, _text in window.warnings] == ["File cleanup failed"]
    assert window.warnings[0][1].startswith("Could not update files for point b:")
    assert window.reports == ["Removed 2 points"]
    assert (window.dashboard_refreshes, page.refreshed) == (1, 1)


_STRANDED_NOTE = (
    "The {result} of {count} being removed {verb} not in the project yet. Removing does not "
    f"fetch {{them}} from SCARF; use {quote_control('Check now')} or "
    f"{quote_control('Refresh queue')} first to keep {{them}}."
)


@pytest.mark.parametrize(
    ("stranded", "keys", "expected"),
    [
        ((), ["a", "b"], ""),
        (("a",), ["b"], ""),
        (
            ("a",),
            ["a"],
            _STRANDED_NOTE.format(count="1 job", result="result", verb="is", them="it"),
        ),
        (
            ("a",),
            ["a", "b"],
            _STRANDED_NOTE.format(count="1 job", result="result", verb="is", them="it"),
        ),
        (
            ("a", "b"),
            ["a", "b"],
            _STRANDED_NOTE.format(count="2 jobs", result="results", verb="are", them="them"),
        ),
    ],
)
def test_the_removal_note_warns_of_output_left_on_a_cluster(
    tmp_path: Path, stranded: tuple[str, ...], keys: list[str], expected: str
) -> None:
    page, _window, _document, _root, jobs = _removal_page(tmp_path, "a", "b")
    for label, job in jobs.items():
        if label in stranded:
            leave_output_on_cluster(job)
        else:
            set_job_state(job, "completed")

    assert page.removal_note(keys) == expected


def test_the_removal_status_counts_the_rows_that_went(tmp_path: Path) -> None:
    page, window, _document, _root, _jobs = _removal_page(tmp_path, "a", "b")

    page.remove_keys(["a"])

    assert window.questions[0]["include_apply_all"] is False
    assert window.reports == ["Removed 1 point"]
    assert page.rows == ["b"]


class _SavingRemovalController(_RemovalController):
    """A page that saves the project once its removed rows have gone."""

    removal_autosave_failure = "Points were removed, but autosave failed."

    def drop_removed_rows(self, removed):
        super().drop_removed_rows(removed)
        self.autosave_after_removal()


@pytest.mark.parametrize(
    ("saved", "shown"),
    [
        (False, ["Removed 1 point; autosave failed"]),
        (None, ["Removed 1 point"]),
    ],
    ids=["save-fails", "save-works"],
)
def test_a_removal_whose_save_fails_says_so_in_its_status(
    tmp_path: Path, saved: bool | None, shown: list[str]
) -> None:
    page, _window, _document, _root, jobs = _removal_page(tmp_path, "a", "b")
    messages: list[str] = []
    page = _SavingRemovalController(
        dataclasses.replace(
            page._context,
            persist_ui_state=lambda *, failure_message: saved,
            status_message=messages.append,
            report_cleanup_outcome=lambda status, _outcome: messages.append(status),
        ),
        jobs,
    )

    page.remove_keys(["a"])

    # The removal's status replaces the save's failure message, so it says the save failed.
    assert messages == shown
    assert page.rows == ["b"]


def test_rows_the_page_drops_alongside_count_in_the_question_and_the_status(
    tmp_path: Path,
) -> None:
    page, window, _document, _root, _jobs = _removal_page(tmp_path, "a", "b")

    page.remove_keys(["a"], rows_alongside=2)

    assert [question["text"] for question in window.questions] == [
        "Point a (1 of 3 being removed) has associated files in a."
    ]
    # One folder to ask about.
    assert window.questions[0]["include_apply_all"] is False
    assert window.questions[0]["keep_text"] == (
        "or 'Cancel' to keep every point being removed, with its job and files."
    )
    assert window.reports == ["Removed 3 points"]


def test_a_key_given_for_each_of_two_rows_goes_once_and_counts_both(
    tmp_path: Path,
) -> None:
    page, window, document, _root, jobs = _removal_page(tmp_path, "a", "b")

    page.remove_keys(["a", "a", "b"])

    assert [question["text"] for question in window.questions] == [
        "Point a (1 of 3 being removed) has associated files in a.",
        "Point b (3 of 3 being removed) has associated files in b.",
    ]
    assert not any(job.id in document.jobs for job in jobs.values())
    assert window.reports == ["Removed 3 points"]


def test_a_repeated_key_whose_row_stays_is_not_counted(tmp_path: Path, monkeypatch) -> None:
    page, window, _document, _root, _jobs = _removal_page(tmp_path, "a", "b")
    cleanup = page._context.job_file_cleanup
    delete_path = cleanup.delete_path

    def fail_on_a(path: Path) -> None:
        if path.name == "a":
            raise OSError("busy")
        delete_path(path)

    monkeypatch.setattr(cleanup, "delete_path", fail_on_a)

    page.remove_keys(["a", "a", "b"])

    assert page.rows == ["a"]
    assert window.reports == ["Removed 1 point"]


def test_rows_alongside_are_not_counted_when_no_row_went(tmp_path: Path, monkeypatch) -> None:
    page, window, _document, _root, _jobs = _removal_page(tmp_path, "a", "b")
    cleanup = page._context.job_file_cleanup

    def _held(_path: Path) -> None:
        raise OSError("busy")

    monkeypatch.setattr(cleanup, "delete_path", _held)

    page.remove_keys(["a"], rows_alongside=2)

    assert page.rows == ["a", "b"]
    assert window.reports == []


@pytest.mark.skipif(
    os.name == "nt" or os.geteuid() == 0, reason="folder modes do not stop deletion here"
)
def test_a_row_whose_folder_cannot_be_updated_keeps_its_running_job(tmp_path: Path) -> None:
    page, window, document, root, jobs = _removal_page(tmp_path, "a", "b")
    set_job_state(jobs["a"], "running")
    set_job_state(jobs["b"], "running")
    (root / "a").chmod(0o555)
    try:
        page.remove_keys(["a", "b"])
    finally:
        (root / "a").chmod(0o755)

    # Checked before its job was cancelled; the other row still goes.
    assert window.cancelled == [("b", True)]
    assert job_status_word(jobs["a"]) == "running"
    assert jobs["a"].id in document.jobs and (root / "a" / "a.castep").exists()
    assert window.warnings == [
        ("File cleanup failed", "Could not update files for point a:\npermission denied")
    ]
    assert page.rows == ["a"]
    assert window.reports == ["Removed 1 point"]


def test_without_a_project_the_rows_just_leave_the_page(tmp_path: Path) -> None:
    page, window, _document, _root, _jobs = _removal_page(tmp_path, "a")
    page._context = dataclasses.replace(page._context, document=lambda: None)

    page.remove_keys(["a"])

    assert page.rows == []
    assert (window.questions, window.reports, page.refreshed) == ([], [], 0)


def test_submit_refuses_overlong_planned_job_name_with_clear_warning(tmp_path: Path) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "p.mufinder", "P")
    host = Structure(
        label="Host",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(document, host)
    spec = resolve_job(
        name="x" * 260,
        base_structure=structure_to_spec(host),
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        patch=JobPatch(label_suffix="row"),
    )
    warnings: list[tuple[str, str]] = []
    backend = RecordingBackend()
    context = dataclasses.replace(
        make_context(document=document, project_service=service, local_backend=backend),
        show_warning=lambda title, text: warnings.append((title, text)),
    )

    class _OverlongPlanController(_FakeController):
        planned_calc_type = "fake_calc"

        def describe_rows(self, keys, *, also=()):
            del keys, also
            return None, tmp_path / "files" / "pristine_relaxation", [("row", spec, None)]

        def plan_jobs(self, keys):
            return WorkflowJobController.plan_jobs(self, keys)

    controller = _OverlongPlanController(context, states={"row": FakeRowState("ready")})
    controller.submit(["row"], target="local")

    assert backend.calls == []
    assert controller.planned_jobs() == ()
    assert len(warnings) == 1
    assert warnings[0][0] == "Job name too long"
    assert "128-character limit" in warnings[0][1]


@pytest.fixture(params=["ENAMETOOLONG", "WinError 206"])
def path_too_long_error(request) -> OSError:
    import errno

    if request.param == "WinError 206":
        error = FileNotFoundError(errno.ENOENT, "The filename or extension is too long")
        error.winerror = 206
        return error
    return OSError(errno.ENAMETOOLONG, "File name too long")


def test_submit_turns_enametoolong_oserror_into_job_name_warning(
    path_too_long_error: OSError,
) -> None:

    warnings: list[tuple[str, str]] = []
    errors: list[tuple[str, BaseException]] = []
    context = dataclasses.replace(
        make_context(),
        show_warning=lambda title, text: warnings.append((title, text)),
        report_action_error=lambda action, exc: errors.append((action, exc)),
    )
    controller = _FakeController(context, states={"row": FakeRowState("ready")})

    def raise_enametoolong(_keys):
        raise path_too_long_error

    controller.plan_jobs = raise_enametoolong  # type: ignore[method-assign]
    controller.submit(["row"], target="local")

    assert errors == []
    assert len(warnings) == 1
    assert warnings[0][0] == "Job name too long"
    assert "file system" in warnings[0][1]


def test_submit_and_remove_keys_report_unexpected_errors_and_stay_usable(tmp_path: Path) -> None:
    errors: list[tuple[str, BaseException]] = []
    backend = RecordingBackend()
    job = make_job(label="row")
    context = dataclasses.replace(
        make_context(local_backend=backend),
        report_action_error=lambda action, exc: errors.append((action, exc)),
    )
    controller = _FakeController(
        context,
        states={"row": FakeRowState("ready")},
        materialized={"row": job},
    )

    original_plan = controller.plan_jobs
    failed_once = {"done": False}

    def flaky_plan(keys):
        if not failed_once["done"]:
            failed_once["done"] = True
            raise RuntimeError("unexpected submit boom")
        return original_plan(keys)

    controller.plan_jobs = flaky_plan  # type: ignore[method-assign]
    controller.submit(["row"], target="cluster")
    assert len(errors) == 1
    assert errors[0][0] == "submitting cluster jobs"
    assert isinstance(errors[0][1], RuntimeError)

    # Next submission still works cleanly.
    controller.submit(["row"], target="local")
    assert len(backend.calls) == 1

    # remove_keys also reports unexpected errors without propagating.
    page, _window, _document, _root, _jobs = _removal_page(tmp_path, "a")
    page._context = dataclasses.replace(
        page._context,
        report_action_error=lambda action, exc: errors.append((action, exc)),
    )
    page.removal_items = lambda _keys: (_ for _ in ()).throw(RuntimeError("unexpected remove boom"))  # type: ignore[method-assign]
    page.remove_keys(["a"])
    assert errors[-1][0] == "removing rows"
    assert isinstance(errors[-1][1], RuntimeError)


def test_accept_submission_turns_enametoolong_into_job_name_warning_and_rolls_back(
    tmp_path: Path,
    path_too_long_error: OSError,
) -> None:
    warnings: list[tuple[str, str]] = []
    infos: list[tuple[str, str]] = []
    job = make_job(label="row")
    context = dataclasses.replace(
        make_context(),
        show_warning=lambda title, text: warnings.append((title, text)),
        show_info=lambda title, text: infos.append((title, text)),
    )
    created_folder = tmp_path / "new_job_folder"
    existing = tmp_path / "previous.castep"
    existing.write_bytes(b"keep")

    class _WriteEnametoolongController(_FakeController):
        def write_jobs(self, keys, *, going=(), run_again_ids=()):
            del keys, going, run_again_ids
            created_folder.mkdir()
            self._made_folders.append(created_folder)
            raise path_too_long_error

    controller = _WriteEnametoolongController(context, states={})
    accepted = controller.accept_submission(
        ["row"],
        None,
        [job],
        {job.id},
        lambda _jobs: pytest.fail("A failed write must not clear previous output"),
    )

    assert accepted is None
    assert not created_folder.exists()
    assert existing.read_bytes() == b"keep"
    assert infos == []
    assert len(warnings) == 1
    assert warnings[0][0] == "Job name too long"
    assert "file system" in warnings[0][1]


def test_submit_and_remove_keys_ignore_blocking_call_cancelled(tmp_path: Path) -> None:
    from mufinder.app.blocking_call import BlockingCallCancelled

    errors: list[tuple[str, BaseException]] = []
    context = dataclasses.replace(
        make_context(),
        report_action_error=lambda action, exc: errors.append((action, exc)),
    )
    controller = _FakeController(context, states={"row": FakeRowState("ready")})
    controller.plan_jobs = lambda _keys: (_ for _ in ()).throw(BlockingCallCancelled())  # type: ignore[method-assign]
    controller.submit(["row"], target="local")
    assert errors == []

    page, _window, _document, _root, _jobs = _removal_page(tmp_path, "a")
    page._context = dataclasses.replace(
        page._context,
        report_action_error=lambda action, exc: errors.append((action, exc)),
    )
    page.removal_items = lambda _keys: (_ for _ in ()).throw(BlockingCallCancelled())  # type: ignore[method-assign]
    page.remove_keys(["a"])
    assert errors == []


# --------------------------------------------------------------------------- #
# Uniform lifecycle hooks (route, refresh, clear, dialogs, farming, continue)
# --------------------------------------------------------------------------- #


def test_base_lifecycle_hook_defaults_are_safe_noops() -> None:
    controller = WorkflowJobController(make_context())
    job = make_job("j", calc_type="fake_calc")

    assert controller.route is None
    assert controller.refresh_view() is None
    assert controller.clear_runtime_state() is None
    assert controller.close_dialogs() is None
    assert controller.task_farming_for_job(job) is None
    assert controller.row_is_continuable("row_1") is False
    assert controller.continue_job("row_1", {"cut_off_energy": 500}) is None


def test_controller_route_derives_from_stage_spec_and_controller_for_stage_matches() -> None:
    from mufinder.app.workflow_controllers.base import controller_for_stage
    from mufinder.domain.workflows import stage_spec

    class _UepLikeController(WorkflowJobController):
        stage = WorkflowStage.UEP

    class _QuantumLikeController(WorkflowJobController):
        stage = WorkflowStage.QUANTUM_CORRECTIONS

    uep = _UepLikeController(make_context())
    quantum = _QuantumLikeController(make_context())
    unstaged = WorkflowJobController(make_context())

    assert uep.route == stage_spec(WorkflowStage.UEP).route_key == "uep"
    assert quantum.route == stage_spec(WorkflowStage.QUANTUM_CORRECTIONS).route_key
    assert unstaged.route is None

    controllers = [unstaged, uep, quantum]
    assert controller_for_stage(controllers, WorkflowStage.UEP) is uep
    assert controller_for_stage(controllers, WorkflowStage.QUANTUM_CORRECTIONS) is quantum
    assert controller_for_stage(controllers, WorkflowStage.PRISTINE_RELAXATION) is None


def test_default_clear_runtime_state_delegates_to_refresh_view() -> None:
    controller = _FakeController(make_context(), states={})
    assert controller.refreshed == 0

    controller.clear_runtime_state()
    assert controller.refreshed == 1


def test_row_task_farming_reads_planned_and_bound_row_settings(tmp_path: Path) -> None:
    from mufinder.domain.workflows import QUANTUM_PHONON_CALC_TYPE

    service = ProjectService()
    document = service.create_project(tmp_path / "farm.mufinder", "Farm")
    definition = CalculationDefinition(
        workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
        calc_type="castep_quantum_phonon_set",
        parameters={
            "configuration": {
                "row_settings": {
                    "row_farmed": {"parameter_values": {}, "added_advanced": [], "num_farms": 4},
                    "row_single": {"parameter_values": {}, "added_advanced": [], "num_farms": 1},
                }
            }
        },
    )
    farmed_job = make_job(
        "farmed",
        service=service,
        document=document,
        workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
        calc_type=QUANTUM_PHONON_CALC_TYPE,
    )
    single_job = make_job(
        "single",
        service=service,
        document=document,
        workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
        calc_type=QUANTUM_PHONON_CALC_TYPE,
    )
    unmapped_job = make_job(
        "unmapped",
        service=service,
        document=document,
        workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
        calc_type=QUANTUM_PHONON_CALC_TYPE,
    )

    class _FarmingController(WorkflowJobController):
        stage = WorkflowStage.QUANTUM_CORRECTIONS
        calc_types = frozenset({QUANTUM_PHONON_CALC_TYPE})

        def task_farming_for_job(self, job: Job) -> tuple[bool, int | None] | None:
            def _lookup(target: Job):
                if target.id == farmed_job.id:
                    return definition, "row_farmed"
                if target.id == single_job.id:
                    return definition, "row_single"
                return None, None

            return self.row_task_farming(job, _lookup)

    controller = _FarmingController(make_context(document=document, project_service=service))
    assert controller.task_farming_for_job(farmed_job) == (True, 4)
    assert controller.task_farming_for_job(single_job) == (False, None)
    assert controller.task_farming_for_job(unmapped_job) == (False, None)

    # A planned job resolves from its active submission plan before any definition mapping exists.
    host = Structure(
        label="Host",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    spec = resolve_job(
        name="planned_phonon",
        base_structure=structure_to_spec(host),
        workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
        patch=JobPatch(label_suffix="row_farmed"),
    )
    planned = controller.plan_new_job(
        spec,
        tmp_path / "files" / "quantum",
        "row_farmed",
        calc_type=QUANTUM_PHONON_CALC_TYPE,
        definition=definition,
    )
    assert controller.task_farming_for_job(planned) == (True, 4)
    controller.clear_planned()
    assert controller.task_farming_for_job(planned) == (False, None)


def test_concrete_controllers_expose_lifecycle_hooks(main_window) -> None:
    from mufinder.domain.workflows import (
        QUANTUM_SINGLEPOINT_CALC_TYPE,
        TRANSITION_STATE_SEARCH_CALC_TYPE,
        stage_spec,
    )

    window = main_window
    assert len(window._workflow_controllers) == 8
    for controller in window._workflow_controllers:
        assert controller.stage is not None
        assert controller.route == stage_spec(controller.stage).route_key
        assert window._page_registry.has_static_route(controller.route)

    downstream = {
        WorkflowStage.HYPERFINE_COUPLING,
        WorkflowStage.QUANTUM_CORRECTIONS,
        WorkflowStage.ENERGY_BARRIERS,
    }
    for controller in window._workflow_controllers:
        assert controller.refreshes_on_dashboard_sync is (controller.stage not in downstream)

    # Legacy non-farmed calc types stay unfarmed on farm-aware controllers.
    legacy_sp = make_job(
        "sp",
        workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
        calc_type=QUANTUM_SINGLEPOINT_CALC_TYPE,
    )
    legacy_tss = make_job(
        "tss",
        workflow_stage=WorkflowStage.ENERGY_BARRIERS,
        calc_type=TRANSITION_STATE_SEARCH_CALC_TYPE,
    )
    assert window._quantum_corrections_controller.task_farming_for_job(legacy_sp) is None
    assert window._energy_barriers_controller.task_farming_for_job(legacy_tss) is None

    # close_dialogs delegates to close_analysis_dialogs on UEP and Quantum Corrections.
    closed: list[str] = []
    window._uep_controller.close_analysis_dialogs = lambda: closed.append("uep")  # type: ignore[method-assign]
    window._quantum_corrections_controller.close_analysis_dialogs = (  # type: ignore[method-assign]
        lambda: closed.append("quantum")
    )
    for controller in window._workflow_controllers:
        controller.close_dialogs()
    assert closed == ["uep", "quantum"]


@pytest.mark.parametrize(
    ("change", "via_run_rows", "expected_title", "expected_text"),
    [
        (
            "row_removed",
            True,
            "Jobs not resubmitted",
            "'job_2' was not resubmitted because its row was removed.",
        ),
        (
            "row_removed",
            False,
            "Jobs not started",
            "'job_2' was not started because its row was removed.",
        ),
        (
            "job_running",
            True,
            "Jobs not resubmitted",
            "'job_2' was not resubmitted because it is already running.",
        ),
        (
            "job_completed",
            True,
            "Jobs not resubmitted",
            "'job_2' was not resubmitted because it has already completed.",
        ),
        (
            "mixed",
            True,
            "Jobs not resubmitted",
            "2 jobs were not resubmitted because their rows or jobs changed:\n\n"
            "- job_2: its row was removed\n"
            "- job_3: it is already queued",
        ),
    ],
)
def test_multi_group_submit_reports_plain_refusal_when_later_group_row_changed(
    tmp_path: Path,
    change: str,
    via_run_rows: bool,
    expected_title: str,
    expected_text: str,
) -> None:
    """When a later submission group's row changes during group 0, state plainly what happened."""

    service = ProjectService()
    document = service.create_project(tmp_path / f"changed_{change}.mufinder", "Changed")
    j1 = service.add_job(
        document, label="job_1", workflow_stage=WorkflowStage.MUON_RELAXATION, calc_type="c1"
    )
    j2 = service.add_job(
        document, label="job_2", workflow_stage=WorkflowStage.MUON_RELAXATION, calc_type="c2"
    )
    j3 = service.add_job(
        document, label="job_3", workflow_stage=WorkflowStage.MUON_RELAXATION, calc_type="c2"
    )
    for job in (j1, j2, j3):
        set_job_state(job, "failed")

    rows: dict[str, Job] = {"r1": j1, "r2": j2}
    if change == "mixed":
        rows["r3"] = j3
    submitted_groups: list[list[str]] = []
    infos: list[tuple[str, str]] = []

    def mutate_during_group_0(jobs: list[Job], **_kwargs: object) -> int:
        submitted_groups.append([job.label for job in jobs])
        if len(submitted_groups) == 1:
            if change == "row_removed":
                rows.pop("r2", None)
                document.jobs.pop(j2.id, None)
            elif change == "job_running":
                set_job_state(j2, "running")
            elif change == "job_completed":
                set_job_state(j2, "completed")
            elif change == "mixed":
                rows.pop("r2", None)
                document.jobs.pop(j2.id, None)
                set_job_state(j3, "queued")
        return len(jobs)

    class _TwoGroupController(WorkflowJobController):
        calc_types = frozenset({"c1", "c2"})

        def normalize(self, value: object) -> str:
            return str(value)

        def build_states(self) -> dict[str, FakeRowState]:
            return {key: FakeRowState("failed", job_id=job.id) for key, job in rows.items()}

        def jobs_for_keys(self, keys: list[object]) -> list[Job]:
            return [rows[str(key)] for key in keys if str(key) in rows]

        def plan_jobs(self, keys: list[object]) -> list[Job]:
            del keys
            return []

        def store_shown_configuration(self, keys: object) -> bool:
            del keys
            return True

        def submission_groups(self, jobs: list[Job]) -> list[tuple[list[Job], dict[str, object]]]:
            first = [job for job in jobs if job.calc_type == "c1"]
            second = [job for job in jobs if job.calc_type == "c2"]
            return [(g, {}) for g in (first, second) if g]

    context = make_context(
        document=document,
        project_service=service,
        local_backend=mutate_during_group_0,
        infos=infos,
        prepare_jobs_for_resubmission=lambda jobs, **_where: RunAgainPlan(
            start_again_job_ids=frozenset(job.id for job in jobs)
        ),
    )
    controller = _TwoGroupController(context)
    keys = list(rows)
    if via_run_rows:
        controller.run_rows(keys, target="local")
    else:
        controller.submit(keys, target="local")

    assert submitted_groups == [["job_1"]]
    assert infos == [(expected_title, expected_text)]
    if change == "job_completed":
        assert j2.status == JobStatus.COMPLETED


@pytest.mark.parametrize("during_notice", ["surviving_completes", "project_switches"])
def test_multi_group_submit_rechecks_surviving_jobs_after_refusal_notice_closes(
    tmp_path: Path, during_notice: str
) -> None:
    """Surviving jobs are re-validated after a refusal notice's nested event loop closes."""

    service = ProjectService()
    document = service.create_project(tmp_path / f"recheck_{during_notice}.mufinder", "Recheck")
    other_doc = service.create_project(tmp_path / f"other_{during_notice}.mufinder", "Other")
    active_doc = [document]
    j1 = service.add_job(
        document, label="job_1", workflow_stage=WorkflowStage.MUON_RELAXATION, calc_type="c1"
    )
    j2 = service.add_job(
        document, label="job_2", workflow_stage=WorkflowStage.MUON_RELAXATION, calc_type="c2"
    )
    j3 = service.add_job(
        document, label="job_3", workflow_stage=WorkflowStage.MUON_RELAXATION, calc_type="c2"
    )
    for job in (j1, j2, j3):
        set_job_state(job, "failed")
    rows = {"r1": j1, "r2": j2, "r3": j3}
    submitted_groups: list[list[str]] = []
    infos: list[tuple[str, str]] = []

    def backend(jobs: list[Job], **_kwargs: object) -> int:
        submitted_groups.append([job.label for job in jobs])
        if len(submitted_groups) == 1:
            set_job_state(j2, "completed")
        return len(jobs)

    def show_info(title: str, text: str) -> None:
        infos.append((title, text))
        if len(infos) == 1:
            if during_notice == "surviving_completes":
                set_job_state(j3, "completed")
            else:
                active_doc[0] = other_doc

    class _TwoGroupController(WorkflowJobController):
        calc_types = frozenset({"c1", "c2"})

        def normalize(self, value: object) -> str:
            return str(value)

        def build_states(self) -> dict[str, FakeRowState]:
            return {key: FakeRowState("failed", job_id=job.id) for key, job in rows.items()}

        def jobs_for_keys(self, keys: list[object]) -> list[Job]:
            return [rows[str(key)] for key in keys if str(key) in rows]

        def plan_jobs(self, keys: list[object]) -> list[Job]:
            del keys
            return []

        def store_shown_configuration(self, keys: object) -> bool:
            del keys
            return True

        def submission_groups(self, jobs: list[Job]) -> list[tuple[list[Job], dict[str, object]]]:
            first = [job for job in jobs if job.calc_type == "c1"]
            second = [job for job in jobs if job.calc_type == "c2"]
            return [(g, {}) for g in (first, second) if g]

    base_ctx = make_context(
        document=document,
        project_service=service,
        local_backend=backend,
        prepare_jobs_for_resubmission=lambda jobs, **_where: RunAgainPlan(
            start_again_job_ids=frozenset(job.id for job in jobs)
        ),
    )
    context = dataclasses.replace(base_ctx, document=lambda: active_doc[0], show_info=show_info)
    controller = _TwoGroupController(context)
    controller.run_rows(["r1", "r2", "r3"], target="local")

    assert submitted_groups == [["job_1"]]
    if during_notice == "surviving_completes":
        assert j3.status == JobStatus.COMPLETED
        assert infos == [
            (
                "Jobs not resubmitted",
                "'job_2' was not resubmitted because it has already completed.",
            ),
            (
                "Jobs not resubmitted",
                "'job_3' was not resubmitted because it has already completed.",
            ),
        ]
    else:
        assert infos == [
            (
                "Jobs not resubmitted",
                "'job_2' was not resubmitted because it has already completed.",
            ),
        ]


@pytest.mark.parametrize(
    ("change", "expected_text"),
    [
        (
            "not_converged",
            "'planned_2' was not started because its row has already completed.",
        ),
        (
            "bound_another_job",
            "'planned_2' was not started because its row already has another job.",
        ),
    ],
)
def test_multi_group_submit_rejects_planned_row_that_becomes_not_converged_or_bound(
    tmp_path: Path, change: str, expected_text: str
) -> None:
    """A planned later-group row that becomes locked (not converged) or bound is not dispatched."""

    service = ProjectService()
    document = service.create_project(tmp_path / f"planned_{change}.mufinder", "Planned")
    host = Structure(
        label="Host",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    states: dict[str, FakeRowState] = {
        "r1": FakeRowState("ready"),
        "r2": FakeRowState("ready"),
    }
    bound: dict[str, Job] = {}
    submitted_groups: list[list[str]] = []
    infos: list[tuple[str, str]] = []

    def backend(jobs: list[Job], **_kwargs: object) -> int:
        submitted_groups.append([job.label for job in jobs])
        if len(submitted_groups) == 1:
            existing = service.add_job(
                document,
                label="existing_r2",
                workflow_stage=WorkflowStage.MUON_RELAXATION,
                calc_type="c2",
            )
            bound["r2"] = existing
            if change == "not_converged":
                set_job_state(existing, "completed")
                states["r2"] = FakeRowState("not converged", job_id=existing.id)
            else:
                set_job_state(existing, "failed")
                states["r2"] = FakeRowState("failed", job_id=existing.id)
        return len(jobs)

    class _PlannedTwoGroupController(WorkflowJobController):
        calc_types = frozenset({"c1", "c2"})

        def normalize(self, value: object) -> str:
            return str(value)

        def build_states(self) -> dict[str, FakeRowState]:
            return dict(states)

        def jobs_for_keys(self, keys: list[object]) -> list[Job]:
            return [bound[str(key)] for key in keys if str(key) in bound]

        def plan_jobs(self, keys: list[object]) -> list[Job]:
            planned: list[Job] = []
            for key in keys:
                name = "planned_1" if str(key) == "r1" else "planned_2"
                calc = "c1" if str(key) == "r1" else "c2"
                structure = structure_to_spec(host)
                spec = resolve_job(
                    name=name,
                    base_structure=structure,
                    workflow_stage=WorkflowStage.MUON_RELAXATION,
                    patch=JobPatch(label_suffix=str(key), structure=structure),
                )
                planned.append(
                    self.plan_new_job(
                        spec,
                        tmp_path / "files" / "muon_relaxation",
                        str(key),
                        calc_type=calc,
                        definition=None,
                    )
                )
            return planned

        def submission_groups(self, jobs: list[Job]) -> list[tuple[list[Job], dict[str, object]]]:
            first = [job for job in jobs if job.calc_type == "c1"]
            second = [job for job in jobs if job.calc_type == "c2"]
            return [(g, {}) for g in (first, second) if g]

    errors: list[tuple[str, BaseException]] = []
    context = dataclasses.replace(
        make_context(
            document=document,
            project_service=service,
            local_backend=backend,
            infos=infos,
        ),
        report_action_error=lambda action, exc: errors.append((action, exc)),
    )
    controller = _PlannedTwoGroupController(context)
    controller.submit(["r1", "r2"], target="local")

    assert errors == []
    assert submitted_groups == [["planned_1"]]
    assert infos == [("Jobs not started", expected_text)]


@pytest.mark.parametrize(
    "scenario",
    ["all_unbound", "one_bound_in_state", "one_bound_hidden_from_state"],
)
def test_multi_group_submit_batches_planned_row_binding_checks(
    tmp_path: Path, scenario: str
) -> None:
    """Re-checking a later planned group queries ``jobs_for_keys`` in bulk, not once per row."""

    service = ProjectService()
    document = service.create_project(tmp_path / f"batch_{scenario}.mufinder", "BatchPlanned")
    host = Structure(
        label="Host",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    later_keys = [f"r{i}" for i in range(2, 7)]
    states: dict[str, FakeRowState] = {
        "r1": FakeRowState("ready"),
        **{key: FakeRowState("ready") for key in later_keys},
    }
    bound: dict[str, Job] = {}
    submitted_groups: list[list[str]] = []
    infos: list[tuple[str, str]] = []
    revalidation_lookups: list[list[str]] = []
    counting_revalidation = False

    def backend(jobs: list[Job], **_kwargs: object) -> int:
        nonlocal counting_revalidation
        submitted_groups.append([job.label for job in jobs])
        if len(submitted_groups) == 1:
            counting_revalidation = True
            if scenario != "all_unbound":
                existing = service.add_job(
                    document,
                    label="existing_r3",
                    workflow_stage=WorkflowStage.MUON_RELAXATION,
                    calc_type="c2",
                )
                set_job_state(existing, "failed")
                bound["r3"] = existing
                if scenario == "one_bound_in_state":
                    states["r3"] = FakeRowState("failed", job_id=existing.id)
        return len(jobs)

    class _BatchedPlannedController(WorkflowJobController):
        calc_types = frozenset({"c1", "c2"})

        def normalize(self, value: object) -> str:
            return str(value)

        def build_states(self) -> dict[str, FakeRowState]:
            return dict(states)

        def jobs_for_keys(self, keys: list[object]) -> list[Job]:
            if counting_revalidation:
                revalidation_lookups.append([str(key) for key in keys])
            return [bound[str(key)] for key in keys if str(key) in bound]

        def plan_jobs(self, keys: list[object]) -> list[Job]:
            planned: list[Job] = []
            structure = structure_to_spec(host)
            for key in keys:
                key_str = str(key)
                calc = "c1" if key_str == "r1" else "c2"
                spec = resolve_job(
                    name=f"planned_{key_str}",
                    base_structure=structure,
                    workflow_stage=WorkflowStage.MUON_RELAXATION,
                    patch=JobPatch(label_suffix=key_str, structure=structure),
                )
                planned.append(
                    self.plan_new_job(
                        spec,
                        tmp_path / "files" / "muon_relaxation",
                        key_str,
                        calc_type=calc,
                        definition=None,
                    )
                )
            return planned

        def submission_groups(self, jobs: list[Job]) -> list[tuple[list[Job], dict[str, object]]]:
            first = [job for job in jobs if job.calc_type == "c1"]
            second = [job for job in jobs if job.calc_type == "c2"]
            return [(g, {}) for g in (first, second) if g]

    errors: list[tuple[str, BaseException]] = []
    context = dataclasses.replace(
        make_context(
            document=document,
            project_service=service,
            local_backend=backend,
            infos=infos,
        ),
        report_action_error=lambda action, exc: errors.append((action, exc)),
    )
    controller = _BatchedPlannedController(context)
    controller.submit(["r1", *later_keys], target="local")

    assert errors == []
    if scenario == "all_unbound":
        assert revalidation_lookups == [later_keys]
        assert submitted_groups == [["planned_r1"], [f"planned_{key}" for key in later_keys]]
        assert infos == []
    elif scenario == "one_bound_in_state":
        expected_remaining = [key for key in later_keys if key != "r3"]
        # One bulk lookup on the initial revalidation pass, plus one bulk recheck after the notice.
        assert revalidation_lookups == [expected_remaining, expected_remaining]
        assert submitted_groups == [
            ["planned_r1"],
            [f"planned_{key}" for key in expected_remaining],
        ]
        assert infos == [
            (
                "Jobs not started",
                "'planned_r3' was not started because its row already has another job.",
            )
        ]
    else:
        expected_remaining = [key for key in later_keys if key != "r3"]
        assert submitted_groups == [
            ["planned_r1"],
            [f"planned_{key}" for key in expected_remaining],
        ]
        assert infos == [
            (
                "Jobs not started",
                "'planned_r3' was not started because its row already has another job.",
            )
        ]
