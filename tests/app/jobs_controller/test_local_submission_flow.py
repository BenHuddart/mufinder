"""Submitting jobs locally through the jobs controller and handling local-runner events."""

from __future__ import annotations

from mufinder.services.job_monitoring import job_status_word
from pathlib import Path
from types import SimpleNamespace

import pytest

import mufinder.app.main_window as main_window_module
import mufinder.app.jobs_controller as jobs_controller_module
from mufinder.castep_io.output_parser import CastepResult
from mufinder.castep_setup import CastepSetup
from mufinder.domain.enums import EndReason, JobActivity, JobStatus
from mufinder.domain.models import CalculationDefinition, CalculationRun, Job, Structure
from mufinder.services.project_service import ProjectService


def _register_neb_job(
    harness,
    tmp_path: Path,
    *,
    name: str,
    label: str = "barrier_siteA_to_siteB_neb",
    num_farms: int | None = None,
    two_atoms: bool = False,
):
    from mufinder.app.workflow_controllers.energy_barriers import (
        EnergyBarriersController,
        EnergyBarriersDeps,
    )
    from mufinder.domain.enums import WorkflowStage
    from mufinder.workflow.energy_barriers import NUDGED_ELASTIC_BAND_CALC_TYPE

    controller = EnergyBarriersController(
        harness.workflow_context(),
        EnergyBarriersDeps(
            handle_structure_host_mismatch=lambda _err: False,
            handle_site_host_mismatch=lambda _err: False,
            show_warning=lambda _t, _m: None,
            dialog_parent=lambda: harness,
        ),
        view_getter=lambda: None,
    )
    harness._workflow_controllers.append(controller)

    service = ProjectService()
    doc = service.create_project(tmp_path / f"{name}.mufinder", name)
    harness._document = doc
    host = Structure(
        label="host",
        origin="import",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "Si"] if two_atoms else ["Si"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]] if two_atoms else [[0.0, 0.0, 0.0]],
    )
    doc.structures[host.id] = host
    doc.project.host_structure_id = host.id
    job = service.add_job(
        doc,
        label=label,
        workflow_stage=WorkflowStage.ENERGY_BARRIERS,
        calc_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
    )
    params: dict[str, object] = {"method": "NEB"}
    if num_farms is not None:
        params["row_settings"] = {
            "source-key": {
                "parameter_values": {},
                "added_advanced": [],
                "num_farms": num_farms,
            }
        }
    service.register_nudged_elastic_band_definition(
        doc,
        input_structure_ids=[host.id],
        input_site_ids=[],
        parameters=params,
        output_directory=doc.project_root / "files" / "energy_barriers_neb",
        job_ids_by_label={"source-key": str(job.id)},
    )
    return doc, job


class TestLocalSubmissionDispatch:
    def test_main_window_submit_jobs_locally_creates_run_and_calls_runner(
        self, jobs_harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        window = jobs_harness
        service = ProjectService()
        doc = service.create_project(tmp_path / "local_submit_ui.mufinder", "LocalSubmit")

        host = Structure(
            label="Host",
            lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
            species=["Si", "Si"],
            fractional_positions=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        )
        service.add_structure(doc, host)
        doc.project.host_structure_id = host.id

        job = service.add_job(
            doc,
            label="conv_ecut_300",
            workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
        )
        output_dir = doc.project_root / "files" / "convergence_cutoff"
        (output_dir / job.label).mkdir(parents=True, exist_ok=True)

        service.register_convergence_cutoff_definition(
            doc,
            host_structure_id=host.id,
            parameters={
                "name_prefix": "conv",
                "sweep_values": [300.0],
                "shared_params": {"task": "SINGLEPOINT"},
                "overrides": [],
            },
            output_directory=output_dir,
            job_ids_by_cutoff={main_window_module.MainWindow._cutoff_key(300.0): str(job.id)},
        )

        window._document = doc

        monkeypatch.setattr(
            jobs_controller_module,
            "load_castep_setup",
            lambda _settings: CastepSetup(executable_path="/usr/bin/castep", mpirun_path=""),
        )

        class _FakeDialog:
            DialogCode = SimpleNamespace(Accepted=1)

            def __init__(self, **_kwargs) -> None:
                pass

            def exec(self) -> int:
                return 1

            def config(self):
                return SimpleNamespace(num_cores=1, parallel=False, max_concurrent=1)

        monkeypatch.setattr(jobs_controller_module, "LocalSubmissionDialog", _FakeDialog)

        submit_calls: list[dict[str, object]] = []
        monkeypatch.setattr(
            window._local_runner,
            "submit",
            lambda **kwargs: submit_calls.append(kwargs),
        )

        window._jobs.submit_jobs_locally([job])

        assert job_status_word(job) == "submitting"
        assert len(submit_calls) == 1
        assert submit_calls[0]["seed_name"] == job.label
        assert submit_calls[0]["job_dir"] == output_dir / job.label
        assert job.num_processes == 1
        runs = [run for run in doc.runs.values() if run.job_id == job.id]
        assert len(runs) == 1
        assert doc.provenance[-1].action == "submit_jobs"
        assert doc.provenance[-1].parameters["job_labels"] == [job.label]
        # Without mpirun the dialog pins one core; that is not remembered.
        assert "local_submission_cores" not in doc.ui_state

        window.close()

    def test_main_window_submit_jobs_locally_uses_definition_output_for_non_convergence_stage(
        self, jobs_harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        window = jobs_harness
        service = ProjectService()
        doc = service.create_project(
            tmp_path / "local_submit_generic.mufinder", "LocalSubmitGeneric"
        )

        host = Structure(
            label="Host",
            lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
            species=["Si", "Si"],
            fractional_positions=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        )
        service.add_structure(doc, host)
        doc.project.host_structure_id = host.id

        job = service.add_job(
            doc,
            label="muon_relax_site_1",
            workflow_stage=main_window_module.WorkflowStage.MUON_RELAXATION,
            calc_type="castep_geom_opt",
        )
        output_root = doc.project_root / "files" / "muon_relaxation"
        (output_root / job.label).mkdir(parents=True, exist_ok=True)

        definition = CalculationDefinition(
            workflow_stage=main_window_module.WorkflowStage.MUON_RELAXATION,
            calc_type="castep_geom_opt",
            parameters={
                "output_directory": str(output_root.relative_to(doc.project_root)),
                "job_labels": [job.label],
            },
            input_structure_ids=[host.id],
        )
        doc.calculations[definition.id] = definition

        window._document = doc

        monkeypatch.setattr(
            jobs_controller_module,
            "load_castep_setup",
            lambda _settings: CastepSetup(executable_path="/usr/bin/castep", mpirun_path=""),
        )

        class _FakeDialog:
            DialogCode = SimpleNamespace(Accepted=1)

            def __init__(self, **_kwargs) -> None:
                pass

            def exec(self) -> int:
                return 1

            def config(self):
                return SimpleNamespace(num_cores=1, parallel=False, max_concurrent=1)

        monkeypatch.setattr(jobs_controller_module, "LocalSubmissionDialog", _FakeDialog)

        submit_calls: list[dict[str, object]] = []
        monkeypatch.setattr(
            window._local_runner, "submit", lambda **kwargs: submit_calls.append(kwargs)
        )

        window._jobs.submit_jobs_locally([job])

        assert len(submit_calls) == 1
        assert submit_calls[0]["job_dir"] == output_root / job.label
        window.close()

    def test_main_window_submit_jobs_locally_resets_execution_target_after_cluster_reset(
        self, jobs_harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        window = jobs_harness
        service = ProjectService()
        doc = service.create_project(
            tmp_path / "local_submit_resets_target.mufinder", "LocalSubmitResetsTarget"
        )

        job = service.add_job(
            doc,
            label="conv_ecut_300",
            workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
            execution_target="my-cluster",
        )
        output_dir = doc.project_root / "files" / "convergence_cutoff" / job.label
        output_dir.mkdir(parents=True, exist_ok=True)
        job.status = JobStatus.ENDED
        job.end_reason = EndReason.UNKNOWN
        job.remote_job_id = "12345"
        job.remote_directory = "/remote/conv_ecut_300"
        service.reset_failed_job(job)
        window._document = doc

        monkeypatch.setattr(
            jobs_controller_module,
            "load_castep_setup",
            lambda _settings: CastepSetup(executable_path="/usr/bin/castep", mpirun_path=""),
        )

        class _FakeDialog:
            DialogCode = SimpleNamespace(Accepted=1)

            def __init__(self, **_kwargs) -> None:
                pass

            def exec(self) -> int:
                return self.DialogCode.Accepted

            def config(self):
                return SimpleNamespace(parallel=False, max_concurrent=1, num_cores=1)

        monkeypatch.setattr(jobs_controller_module, "LocalSubmissionDialog", _FakeDialog)
        monkeypatch.setattr(window._local_runner, "submit", lambda **kwargs: None)

        window._jobs.submit_jobs_locally([job])

        assert job.execution_target == "local"
        assert doc.provenance[-1].parameters["execution_target"] == "local"
        window.close()

    def test_main_window_submit_jobs_locally_warns_if_castep_unconfigured(
        self, jobs_harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answered_choices
    ) -> None:
        window = jobs_harness
        service = ProjectService()
        doc = service.create_project(tmp_path / "submit_warn_no_exec.mufinder", "WarnNoExec")
        job = service.add_job(
            doc,
            label="job_a",
            workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
        )
        window._document = doc

        monkeypatch.setattr(
            jobs_controller_module,
            "load_castep_setup",
            lambda _settings: CastepSetup(executable_path="", mpirun_path=""),
        )

        monkeypatch.setattr(
            jobs_controller_module,
            "LocalSubmissionDialog",
            lambda **_kwargs: pytest.fail("No submission dialog without an executable"),
        )

        window._jobs.submit_jobs_locally([job])

        (prompt,) = answered_choices
        assert prompt["title"] == "CASTEP executable missing"
        assert prompt["choices"] == [("setup", "Open Setup > CASTEP…"), ("cancel", "Cancel")]
        assert (prompt["default"], prompt["escape"]) == ("cancel", "cancel")
        window.close()

    def test_main_window_submit_from_dashboard_dispatches_local_and_cluster(
        self, jobs_harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        window = jobs_harness
        service = ProjectService()
        doc = service.create_project(
            tmp_path / "submit_dashboard_mix.mufinder", "SubmitDashboardMix"
        )

        local_job = service.add_job(
            doc,
            label="local_job",
            workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
            execution_target="local",
        )
        cluster_job = service.add_job(
            doc,
            label="cluster_job",
            workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
            execution_target="alpha",
        )
        window._document = doc

        local_calls: list[list[Job]] = []
        cluster_calls: list[tuple[list[Job], str | None]] = []
        monkeypatch.setattr(
            window._jobs, "submit_jobs_locally", lambda jobs: local_calls.append(jobs)
        )
        monkeypatch.setattr(
            window._jobs,
            "submit_jobs_on_cluster",
            lambda jobs, default_cluster_name=None: cluster_calls.append(
                (jobs, default_cluster_name)
            ),
        )

        window._jobs._on_submit_from_dashboard([local_job.id, cluster_job.id])

        assert local_calls == [[local_job]]
        assert cluster_calls == [([cluster_job], "alpha")]
        window.close()

    def test_main_window_submit_jobs_locally_warns_missing_output_paths(
        self, jobs_harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        window = jobs_harness
        service = ProjectService()
        doc = service.create_project(
            tmp_path / "submit_missing_output.mufinder", "SubmitMissingOutput"
        )
        job = service.add_job(
            doc,
            label="job_a",
            workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
        )
        window._document = doc

        monkeypatch.setattr(
            jobs_controller_module,
            "load_castep_setup",
            lambda _settings: CastepSetup(executable_path="/usr/bin/castep", mpirun_path=""),
        )

        class _FakeDialog:
            DialogCode = SimpleNamespace(Accepted=1)

            def __init__(self, **_kwargs) -> None:
                pass

            def exec(self) -> int:
                return 1

            def config(self):
                return SimpleNamespace(num_cores=1, parallel=False, max_concurrent=1)

        monkeypatch.setattr(jobs_controller_module, "LocalSubmissionDialog", _FakeDialog)

        warnings: list[str] = []
        monkeypatch.setattr(
            main_window_module.QMessageBox,
            "warning",
            lambda _parent, title, _message: warnings.append(title),
        )

        window._jobs.submit_jobs_locally([job])

        assert "Missing job directories" in warnings
        window.close()


class TestLocalRunnerLifecycleAndDialogs:
    def test_main_window_local_status_handlers_update_job_and_run(
        self, jobs_harness, tmp_path: Path
    ) -> None:
        window = jobs_harness
        service = ProjectService()
        doc = service.create_project(tmp_path / "local_statuses.mufinder", "LocalStatuses")
        job = service.add_job(
            doc,
            label="job_state",
            workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
        )
        run = CalculationRun(job_id=job.id, run_index=1, status=JobStatus.ACTIVE)
        doc.runs[run.id] = run
        window._document = doc
        window._active_run_by_job[job.id] = run.id
        job.status = JobStatus.ACTIVE
        job.activity = JobActivity.SUBMITTING

        window._jobs._on_local_job_status_changed(job.id, "queued")
        assert job_status_word(job) == "queued"
        assert run.status == JobStatus.ACTIVE

        window._jobs._on_local_job_started(job.id)
        assert job_status_word(job) == "running"
        assert run.status == JobStatus.ACTIVE
        assert run.started_at is not None

        window._jobs._on_local_job_failed(job.id, "boom")
        assert job_status_word(job) == "failed"
        assert run.status == JobStatus.ENDED
        assert doc.provenance[-1].action == "job_failed"

        job.status = JobStatus.ACTIVE
        job.activity = JobActivity.RUNNING
        run.status = JobStatus.ACTIVE
        window._jobs._on_local_job_cancelled(job.id)
        assert job_status_word(job) == "cancelled"
        assert run.status == JobStatus.ENDED
        assert doc.provenance[-1].action == "job_cancelled"
        window.close()

    def test_main_window_local_finish_creates_result_and_completes_job(
        self, jobs_harness, tmp_path: Path
    ) -> None:
        window = jobs_harness
        service = ProjectService()
        doc = service.create_project(tmp_path / "local_finish.mufinder", "LocalFinish")
        job = service.add_job(
            doc,
            label="job_finish",
            workflow_stage=main_window_module.WorkflowStage.MUON_RELAXATION,
            calc_type="castep_geom_opt",
        )
        job.status = JobStatus.ACTIVE
        job.activity = JobActivity.RUNNING
        run = CalculationRun(job_id=job.id, run_index=1, status=JobStatus.ACTIVE)
        doc.runs[run.id] = run
        window._document = doc
        window._active_run_by_job[job.id] = run.id

        output_dir = doc.project_root / "files" / "muon_relaxation" / job.label
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / f"{job.label}.cell").write_text("cell", encoding="utf-8")
        (output_dir / f"{job.label}.param").write_text("param", encoding="utf-8")
        (output_dir / f"{job.label}.castep").write_text("castep", encoding="utf-8")

        parsed = CastepResult(
            completed=True,
            total_energy=-10.5,
            warnings=("warning",),
            geom_converged=True,
        )
        window._jobs._on_local_job_finished(job.id, parsed)

        assert job.status == JobStatus.COMPLETED
        assert run.status == JobStatus.COMPLETED
        assert run.result_id is not None
        result = doc.results[run.result_id]
        assert result.data["total_energy"] == -10.5
        assert any(path.endswith(f"{job.label}.castep") for path in result.output_files)
        assert window._job_dashboard.table.rowCount() == 0
        assert doc.provenance[-1].action == "job_completed"
        window.close()

    def test_main_window_close_invokes_runner_shutdown(
        self, jobs_harness, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        window = jobs_harness
        called: list[bool] = []
        monkeypatch.setattr(window._local_runner, "shutdown", lambda: called.append(True))

        window.close()

        assert called == [True]

    def test_main_window_submit_jobs_locally_handles_no_eligible_defined_jobs(
        self, jobs_harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        window = jobs_harness
        service = ProjectService()
        doc = service.create_project(tmp_path / "submit_no_defined.mufinder", "SubmitNoDefined")
        job = service.add_job(
            doc,
            label="job_done",
            workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
        )
        job.status = JobStatus.COMPLETED
        window._document = doc

        infos: list[str] = []
        monkeypatch.setattr(
            main_window_module.QMessageBox,
            "information",
            lambda _parent, title, _message: infos.append(title),
        )

        window._jobs.submit_jobs_locally([job])

        assert infos == ["No eligible jobs"]
        window.close()

    def test_main_window_submit_jobs_locally_dialog_rejected(
        self, jobs_harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        window = jobs_harness
        service = ProjectService()
        doc = service.create_project(
            tmp_path / "submit_dialog_reject.mufinder", "SubmitDialogReject"
        )
        job = service.add_job(
            doc,
            label="job_a",
            workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
        )
        (doc.project_root / "files" / "convergence_cutoff" / job.label).mkdir(
            parents=True, exist_ok=True
        )
        window._document = doc

        monkeypatch.setattr(
            jobs_controller_module,
            "load_castep_setup",
            lambda _settings: CastepSetup(executable_path="/usr/bin/castep", mpirun_path=""),
        )

        class _FakeDialog:
            DialogCode = SimpleNamespace(Accepted=1)

            def __init__(self, **_kwargs) -> None:
                pass

            def exec(self) -> int:
                return 0

        monkeypatch.setattr(jobs_controller_module, "LocalSubmissionDialog", _FakeDialog)

        submit_calls: list[dict[str, object]] = []
        monkeypatch.setattr(
            window._local_runner, "submit", lambda **kwargs: submit_calls.append(kwargs)
        )

        window._jobs.submit_jobs_locally([job])

        assert submit_calls == []
        assert job.status == JobStatus.DEFINED
        window.close()

    def test_main_window_local_submission_remembers_cores_per_project(
        self, jobs_harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        window = jobs_harness
        service = ProjectService()
        doc = service.create_project(tmp_path / "remember_cores.mufinder", "RememberCores")
        host = Structure(
            label="Host",
            lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
            species=["Si", "Si"],
            fractional_positions=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        )
        service.add_structure(doc, host)
        doc.project.host_structure_id = host.id
        output_dir = doc.project_root / "files" / "convergence_cutoff"
        jobs = []
        for cutoff in (300, 400):
            job = service.add_job(
                doc,
                label=f"conv_ecut_{cutoff}",
                workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
                calc_type="castep_convergence_cutoff",
            )
            (output_dir / job.label).mkdir(parents=True, exist_ok=True)
            jobs.append(job)
        service.register_convergence_cutoff_definition(
            doc,
            host_structure_id=host.id,
            parameters={
                "name_prefix": "conv",
                "sweep_values": [300.0, 400.0],
                "shared_params": {"task": "SINGLEPOINT"},
                "overrides": [],
            },
            output_directory=output_dir,
            job_ids_by_cutoff={
                main_window_module.MainWindow._cutoff_key(300.0): str(jobs[0].id),
                main_window_module.MainWindow._cutoff_key(400.0): str(jobs[1].id),
            },
        )
        window._document = doc
        monkeypatch.setattr(
            jobs_controller_module,
            "load_castep_setup",
            lambda _settings: CastepSetup(
                executable_path="/usr/bin/castep", mpirun_path="/bin/mpirun"
            ),
        )

        dialog_kwargs: list[dict[str, object]] = []

        class _FakeDialog:
            DialogCode = SimpleNamespace(Accepted=1)

            def __init__(self, **kwargs) -> None:
                dialog_kwargs.append(kwargs)

            def exec(self) -> int:
                return 1

            def config(self):
                return SimpleNamespace(num_cores=6, parallel=False, max_concurrent=1)

        monkeypatch.setattr(jobs_controller_module, "LocalSubmissionDialog", _FakeDialog)
        submit_calls: list[dict[str, object]] = []
        monkeypatch.setattr(
            window._local_runner, "submit", lambda **kwargs: submit_calls.append(kwargs)
        )

        window._jobs.submit_jobs_locally([jobs[0]])

        assert dialog_kwargs[0]["stage_title"] == "Cutoff Energy"
        assert dialog_kwargs[0]["initial_cores"] is None
        assert len(submit_calls) == 1

        # The count is saved with the project, so it survives reopening it.
        reloaded = ProjectService().load_project(doc.project_root)
        window._document = reloaded
        window._jobs.submit_jobs_locally([reloaded.jobs[jobs[1].id]])

        assert dialog_kwargs[1]["initial_cores"] == 6
        window.close()

    def test_main_window_submit_jobs_locally_refreshes_energy_barriers_view(
        self, main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tests.support.energy_barriers import seed_energy_barriers_document
        from tests.support.main_window import select_route

        window = main_window
        service = ProjectService()
        doc, _definition, _source, _output_root = seed_energy_barriers_document(service, tmp_path)
        service.save_project(doc)
        assert window.open_project(doc.project_root)
        doc = window._document
        select_route(window, "energy_barriers")
        (job,) = window._energy_barriers_controller.materialize(["source-key"])
        window._energy_barriers_controller.refresh_view()

        view = window._energy_barriers_view
        assert view is not None
        assert [row.status for row in view._source_rows] == ["ready"]

        monkeypatch.setattr(
            jobs_controller_module,
            "load_castep_setup",
            lambda _settings: CastepSetup(executable_path="/usr/bin/castep", mpirun_path=""),
        )

        class _FakeDialog:
            DialogCode = SimpleNamespace(Accepted=1)

            def __init__(self, **_kwargs) -> None:
                pass

            def exec(self) -> int:
                return 1

            def config(self):
                return SimpleNamespace(num_cores=1, parallel=False, max_concurrent=1)

        monkeypatch.setattr(jobs_controller_module, "LocalSubmissionDialog", _FakeDialog)
        monkeypatch.setattr(window._local_runner, "submit", lambda **kwargs: None)

        window._jobs.submit_jobs_locally([job])

        assert job_status_word(job) == "submitting"
        assert [row.status for row in view._source_rows] == ["submitting"]
        window.close()


class TestNebTaskFarming:
    def test_task_farming_dispatch_covers_farmed_and_unfarmed_neb_jobs(
        self, jobs_harness, tmp_path: Path
    ) -> None:
        """``_task_farming_for_job`` resolves NEB jobs so runners read ``<seed>_farm001.*``."""

        _doc, farmed = _register_neb_job(jobs_harness, tmp_path, name="FarmDispatch", num_farms=3)
        assert jobs_harness._jobs._task_farming_for_job(farmed) == (True, 3)
        assert jobs_harness._jobs._farm_counts_for_jobs([farmed]) == {
            "barrier_siteA_to_siteB_neb": 3
        }

        _doc2, unfarmed = _register_neb_job(jobs_harness, tmp_path, name="FarmOff", num_farms=None)
        assert jobs_harness._jobs._task_farming_for_job(unfarmed) == (False, None)
        assert jobs_harness._jobs._farm_counts_for_jobs([unfarmed]) == {}

    def test_neb_submit_passes_farm_settings_to_local_runner(
        self, jobs_harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        doc, job = _register_neb_job(jobs_harness, tmp_path, name="FarmSubmit", num_farms=4)
        output_dir = doc.project_root / "files" / "energy_barriers_neb" / job.label
        output_dir.mkdir(parents=True, exist_ok=True)

        submit_calls: list[dict[str, object]] = []
        monkeypatch.setattr(
            jobs_harness._local_runner,
            "submit",
            lambda **kwargs: submit_calls.append(kwargs),
        )

        jobs_harness._job_execution.submit_local_jobs(
            [job],
            num_cores=8,
            max_concurrent=1,
            castep_executable="/bin/castep",
            mpirun_path="/bin/mpirun",
            eligible_statuses={JobStatus.DEFINED},
            task_farming_for_job=jobs_harness._jobs._task_farming_for_job,
            retrieve_flags_for_job=jobs_harness._jobs._cluster_retrieve_flags,
        )

        assert len(submit_calls) == 1
        assert submit_calls[0]["task_farming_enabled"] is True
        assert submit_calls[0]["num_farms"] == 4
        assert submit_calls[0]["retrieve_ts"] is True

    def test_fallback_collection_reads_farmed_ts(
        self, jobs_harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import mufinder.services.job_artifacts as job_artifacts_module
        from mufinder.castep_io.ts_parser import TransitionStateImage, TransitionStatePath
        from mufinder.workflow.energy_barriers import NUDGED_ELASTIC_BAND_CALC_TYPE

        doc, job = _register_neb_job(
            jobs_harness,
            tmp_path,
            name="FarmedFallback",
            label="barrier_siteA_to_siteB_farmed_neb",
            num_farms=3,
            two_atoms=True,
        )
        output_dir = jobs_harness._job_output_directory(job)
        assert output_dir is not None
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / f"{output_dir.name}_farm001.ts").write_text("placeholder", encoding="utf-8")

        def _fake_parse(_path):
            return TransitionStatePath(
                images=(
                    TransitionStateImage(
                        label="REA",
                        iteration=1,
                        reaction_coordinate=0.0,
                        energy=-1.0,
                        lattice_vectors=((5.0, 0.0, 0.0), (0.0, 5.0, 0.0), (0.0, 0.0, 5.0)),
                        species=("Si", "Si"),
                        cartesian_positions=((0.0, 0.0, 0.0), (2.5, 2.5, 2.5)),
                        forces=((0.0, 0.0, 0.0),) * 2,
                    ),
                    TransitionStateImage(
                        label="TST",
                        iteration=1,
                        reaction_coordinate=0.5,
                        energy=-0.8,
                        lattice_vectors=((5.0, 0.0, 0.0), (0.0, 5.0, 0.0), (0.0, 0.0, 5.0)),
                        species=("Si", "Si"),
                        cartesian_positions=((0.0, 0.0, 0.0), (2.5, 2.5, 2.5)),
                        forces=((0.0, 0.0, 0.0),) * 2,
                    ),
                )
            )

        monkeypatch.setattr(job_artifacts_module, "parse_transition_state_file", _fake_parse)

        jobs_harness._jobs._on_local_job_finished(
            job.id, jobs_controller_module.CastepResult(completed=True, total_energy=-1.0)
        )

        assert job_status_word(job) != "failed"
        stored = next(iter(doc.results.values()))
        assert stored.result_type == NUDGED_ELASTIC_BAND_CALC_TYPE
        assert stored.data["num_images"] == 2
        assert stored.data["transition_state_file"].endswith("_farm001.ts")

    def test_missing_farmed_ts_names_the_farmed_file(
        self, jobs_harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _doc, job = _register_neb_job(
            jobs_harness,
            tmp_path,
            name="FarmedMissing",
            label="barrier_siteA_to_siteB_farmed_neb",
            num_farms=2,
            two_atoms=True,
        )
        output_dir = jobs_harness._job_output_directory(job)
        assert output_dir is not None
        output_dir.mkdir(parents=True, exist_ok=True)

        failures: list[str] = []
        monkeypatch.setattr(
            jobs_harness._jobs,
            "_on_local_job_failed",
            lambda _job_id, message: failures.append(message),
        )

        jobs_harness._jobs._on_local_job_finished(
            job.id, jobs_controller_module.CastepResult(completed=True, total_energy=-1.0)
        )

        assert len(failures) == 1
        assert "_farm001.ts" in failures[0]
