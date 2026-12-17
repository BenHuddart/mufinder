"""Tests for :class:`ConvergenceKpointController`.

The controller is tested against a real ``ProjectService`` document with fake
submit backends, pinning the ``job_ids_by_grid`` mapping, its legacy lookups and
its definition maintenance.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mufinder.domain.enums import JobActivity, JobStatus, WorkflowStage
from mufinder.domain.models import Structure
from mufinder.services.convergence_defaults import (
    CONVERGENCE_OVERVIEW_SNAPSHOTS_KEY,
    KPOINT_EXAMINER_STATE_KEY,
)
from mufinder.services.job_file_cleanup import JobFileCleanup
from mufinder.services.project_service import ProjectDocument, ProjectService

from mufinder.app.convergence_types import ConvergenceConfig, SweepPointRunState
from mufinder.app.workflow_controllers.base import WorkflowControllerContext
from mufinder.app.workflow_controllers.convergence_kpoint import (
    ConvergenceKpointController,
    ConvergenceKpointDeps,
)
from mufinder.app.workflow_config_codecs import deserialize_convergence_config
from mufinder.app.workflow_submission import WorkflowSubmissionCoordinator

from tests.support.jobs import make_job
from tests.support.controllers import (
    RecordingBackend,
    RecordingSweepWindow,
    make_context,
    muon_host_document,
    window_handles,
)


# --------------------------------------------------------------------------- #
# ConvergenceKpointController
# --------------------------------------------------------------------------- #


class _FakeKpointView:
    """Minimal KPointConvergenceWidget stand-in for controller tests."""

    def __init__(self, form_state: dict | None = None) -> None:
        self._form_state = form_state or {}
        self.runtime_states: list[dict] = []
        self.simulation_cell_options: list[dict] = []
        self.species_options: list[tuple[str, ...]] = []
        self.generation_contexts: list[dict] = []

    def collect_state(self) -> dict:
        return self._form_state

    def set_runtime_states(self, states) -> None:
        self.runtime_states.append(dict(states))

    def set_simulation_cell_options(self, **options) -> None:
        self.simulation_cell_options.append(options)

    def set_parameter_species_options(self, species_options) -> None:
        self.species_options.append(tuple(species_options))

    def set_sweeps(self, sweeps, shown, *, states=None, reset=False) -> None:
        self.sweeps = (list(sweeps), shown)

    def set_form_state(self, state: dict) -> None:
        self._form_state = dict(state)

    def shown_sweep_name(self) -> str:
        return str(self._form_state.get("name_prefix", "Sweep 1"))

    def shown_rows_state(self) -> dict:
        return dict(self._form_state)

    def remove_keys(self, keys, *, sweep_id=None) -> None:
        self.removed_keys = list(keys)

    def build_config(self, *, ran_with: bool = True):
        return None

    def set_generation_context(self, **context) -> None:
        self.generation_contexts.append(context)


def _grid_key(grid: tuple[int, int, int]) -> str:
    return f"{int(grid[0])}x{int(grid[1])}x{int(grid[2])}"


def _stub_kpoint_deps() -> ConvergenceKpointDeps:
    """Deps whose helpers all report 'nothing found' — for tests that never
    reach the definition-backed paths."""

    return ConvergenceKpointDeps(
        deserialize_convergence_config=lambda _payload: None,
        grid_key=_grid_key,
        max_stress_for_job=lambda _job_id: None,
        **RecordingSweepWindow().deps(),
    )


def _kpoint_context_and_deps(
    service: ProjectService,
    document: ProjectDocument,
    *,
    local_backend: RecordingBackend,
    cluster_backend: RecordingBackend,
) -> tuple[WorkflowControllerContext, ConvergenceKpointDeps]:
    """Shared context + kpoint deps wired with fake helpers.

    The kpoint-specific helpers below mirror the (unchanged) MainWindow versions
    closely enough to drive materialize/build_states without a MainWindow.
    """

    next(iter(document.calculations.values()), None)

    def deserialize(payload):
        return document.ui_state.get("_test_config")

    context = WorkflowControllerContext(
        document=lambda: document,
        project_service=service,
        job_execution=None,  # type: ignore[arg-type]
        submission_coordinator=WorkflowSubmissionCoordinator(),
        submit_jobs_locally=local_backend,
        submit_jobs_on_cluster=cluster_backend,
        prepare_jobs_for_resubmission=lambda _jobs, **_where: True,
        show_info=lambda *_: None,
        request_dashboard_flush=lambda **_: None,
        persist_ui_state=lambda **_: None,
        status_message=lambda _m: None,
        set_submitted_rows=lambda _keys: None,
        jobs_free_to_start=lambda jobs: jobs,
        definition_output_directory=lambda d: (
            document.project_root / "files" / "convergence_kpoint"
        ),
        job_output_directory=lambda _job: None,
        job_seed_name=lambda job: job.label,
        job_file_cleanup=JobFileCleanup(
            document_getter=lambda: document,
            job_output_directory=lambda _job: None,
            job_seed_name=lambda job: job.label,
        ),
        run_for_job=lambda _job_id: None,
        total_energy_for_job=lambda _job_id: None,
        max_force_for_job=lambda _job_id: None,
        **window_handles(None),
    )
    deps = ConvergenceKpointDeps(
        deserialize_convergence_config=deserialize,
        grid_key=_grid_key,
        max_stress_for_job=lambda _job_id: None,
        **RecordingSweepWindow().deps(),
    )
    return context, deps


def _seed_kpoint_document(service: ProjectService, document: ProjectDocument):
    from mufinder.app.convergence_types import ConvergenceConfig
    from mufinder.domain.models import Structure

    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(document, host)
    document.project.host_structure_id = host.id

    config = ConvergenceConfig(
        name_prefix="kconv",
        sweep_parameter="kpoint_mp_grid",
        sweep_values=((2, 2, 2),),
        shared_params={"task": "SINGLEPOINT"},
    )
    definition = service.register_convergence_kpoint_definition(
        document,
        input_structure_id=host.id,
        parameters={
            "name_prefix": "kconv",
            "sweep_parameter": "kpoint_mp_grid",
            "sweep_values": [[2, 2, 2]],
            "shared_params": {"task": "SINGLEPOINT"},
            "overrides": [],
        },
        output_directory=document.project_root / "files" / "convergence_kpoint",
    )
    document.ui_state["_test_config"] = config
    # Persist the form so the controller's form_snapshot agrees with the active definition.
    document.ui_state["kpoint_convergence_form"] = {
        "name_prefix": "kconv",
        "kpoint_grids": [[2, 2, 2]],
    }
    return definition, config


def test_kpoint_controller_materialize_writes_job_ids_by_grid(tmp_path: Path) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "kconv.mufinder", "KConv")
    definition, _config = _seed_kpoint_document(service, document)

    local = RecordingBackend()
    cluster = RecordingBackend()
    view = _FakeKpointView()
    context, deps = _kpoint_context_and_deps(
        service, document, local_backend=local, cluster_backend=cluster
    )
    controller = ConvergenceKpointController(context, deps, view)

    jobs = controller.materialize([(2, 2, 2)])

    assert len(jobs) == 1
    job = jobs[0]
    assert job.calc_type == "castep_convergence_kpoint"
    mapping = definition.parameters["job_ids_by_grid"]
    assert mapping[_grid_key((2, 2, 2))] == str(job.id)
    # Rendered inputs were written.
    root = document.project_root / "files" / "convergence_kpoint" / job.label
    assert (root / f"{job.label}.cell").exists()
    assert (root / f"{job.label}.param").exists()


def test_kpoint_controller_materialize_rewrites_inputs_for_defined_job(
    tmp_path: Path,
) -> None:
    """Same invariant as the cutoff variant: defined jobs get fresh inputs."""

    service = ProjectService()
    document = service.create_project(tmp_path / "kconv.mufinder", "KConv")
    _seed_kpoint_document(service, document)

    context, deps = _kpoint_context_and_deps(
        service, document, local_backend=RecordingBackend(), cluster_backend=RecordingBackend()
    )
    controller = ConvergenceKpointController(context, deps, _FakeKpointView())

    (job,) = controller.materialize([(2, 2, 2)])
    param_path = (
        document.project_root / "files" / "convergence_kpoint" / job.label / f"{job.label}.param"
    )
    param_path.write_text("STALE")

    again = controller.materialize([(2, 2, 2)])

    assert [j.id for j in again] == [job.id]
    assert len(document.jobs) == 1
    assert param_path.read_text() != "STALE"


def test_kpoint_controller_materialize_keeps_non_defined_job_inputs(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "kconv.mufinder", "KConv")
    _seed_kpoint_document(service, document)

    context, deps = _kpoint_context_and_deps(
        service, document, local_backend=RecordingBackend(), cluster_backend=RecordingBackend()
    )
    controller = ConvergenceKpointController(context, deps, _FakeKpointView())

    (job,) = controller.materialize([(2, 2, 2)])
    job.status = JobStatus.ACTIVE
    job.activity = JobActivity.RUNNING
    param_path = (
        document.project_root / "files" / "convergence_kpoint" / job.label / f"{job.label}.param"
    )
    param_path.write_text("STALE")

    again = controller.materialize([(2, 2, 2)])

    assert [j.id for j in again] == [job.id]
    assert param_path.read_text() == "STALE"


def test_kpoint_controller_submit_local_reaches_local_backend(tmp_path: Path) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "kconv.mufinder", "KConv")
    _seed_kpoint_document(service, document)

    local = RecordingBackend()
    cluster = RecordingBackend()
    view = _FakeKpointView()
    context, deps = _kpoint_context_and_deps(
        service, document, local_backend=local, cluster_backend=cluster
    )
    controller = ConvergenceKpointController(context, deps, view)

    controller.submit([(2, 2, 2)], target="local")

    assert cluster.calls == []
    assert len(local.calls) == 1
    submitted, extras = local.calls[0]
    # The new rows' jobs are created once the backend accepts the submission.
    assert list(extras) == ["on_accepted"]
    assert len(submitted) == 1
    assert submitted[0].calc_type == "castep_convergence_kpoint"


def test_kpoint_controller_submit_cluster_reaches_cluster_backend(tmp_path: Path) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "kconv.mufinder", "KConv")
    _seed_kpoint_document(service, document)

    local = RecordingBackend()
    cluster = RecordingBackend()
    view = _FakeKpointView()
    context, deps = _kpoint_context_and_deps(
        service, document, local_backend=local, cluster_backend=cluster
    )
    controller = ConvergenceKpointController(context, deps, view)

    controller.submit([(2, 2, 2)], target="cluster")

    assert local.calls == []
    assert len(cluster.calls) == 1
    assert cluster.calls[0][0][0].calc_type == "castep_convergence_kpoint"


def test_kpoint_controller_uses_shared_ready_predicate() -> None:
    controller = ConvergenceKpointController(make_context(), _stub_kpoint_deps(), _FakeKpointView())
    from mufinder.app.convergence_types import SweepPointRunState

    for ready_status in ("ready", "defined", "not generated"):
        states = {(2, 2, 2): SweepPointRunState(status=ready_status)}
        assert controller.is_ready(states, (2, 2, 2)) is True
    states = {(2, 2, 2): SweepPointRunState(status="running")}
    assert controller.is_ready(states, (2, 2, 2)) is False


def test_kpoint_controller_refresh_view_without_document_clears_rows() -> None:
    view = _FakeKpointView()
    controller = ConvergenceKpointController(make_context(document=None), _stub_kpoint_deps(), view)

    controller.refresh_view()

    assert view.runtime_states == [{}]


def test_kpoint_controller_build_states_reflects_form_ready_grids(tmp_path: Path) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "kconv.mufinder", "KConv")
    _seed_kpoint_document(service, document)
    context, deps = _kpoint_context_and_deps(
        service, document, local_backend=RecordingBackend(), cluster_backend=RecordingBackend()
    )
    controller = ConvergenceKpointController(context, deps, _FakeKpointView())

    states = controller.build_states()

    assert (2, 2, 2) in states
    assert states[(2, 2, 2)].status == "ready"


def test_kpoint_controller_handles_only_its_calc_type(tmp_path: Path) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "kconv.mufinder", "KConv")
    controller = ConvergenceKpointController(
        make_context(document=document), _stub_kpoint_deps(), _FakeKpointView()
    )
    handled = make_job(
        "j", service=service, document=document, calc_type="castep_convergence_kpoint"
    )
    other = make_job("k", service=service, document=document, calc_type="castep_convergence_cutoff")
    assert controller.handles_job(handled) is True
    assert controller.handles_job(other) is False


def test_kpoint_controller_form_snapshot_reads_the_live_widget_first(tmp_path: Path) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "kconv.mufinder", "KConv")
    _seed_kpoint_document(service, document)
    context, deps = _kpoint_context_and_deps(
        service, document, local_backend=RecordingBackend(), cluster_backend=RecordingBackend()
    )
    # The persisted form lists (2, 2, 2) only; the widget has since gained a grid.
    view = _FakeKpointView(
        form_state={"name_prefix": "kconv", "kpoint_grids": [[2, 2, 2], [3, 3, 3]]}
    )
    controller = ConvergenceKpointController(context, deps, view)

    assert controller.form_snapshot() == ("kconv", ((2, 2, 2), (3, 3, 3)))
    assert set(controller.build_states()) == {(2, 2, 2), (3, 3, 3)}

    # An empty widget falls back to the persisted form.
    controller = ConvergenceKpointController(context, deps, _FakeKpointView())
    assert controller.form_snapshot() == ("kconv", ((2, 2, 2),))


def test_kpoint_controller_finds_a_legacy_definitions_job_by_label(tmp_path: Path) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "kconv.mufinder", "KConv")
    definition, _config = _seed_kpoint_document(service, document)
    context, deps = _kpoint_context_and_deps(
        service, document, local_backend=RecordingBackend(), cluster_backend=RecordingBackend()
    )
    controller = ConvergenceKpointController(context, deps, _FakeKpointView())
    (job,) = controller.materialize([(2, 2, 2)])

    # A definition written before job_ids_by_grid existed.
    del definition.parameters["job_ids_by_grid"]

    assert controller.job_for_sweep_key(definition, (2, 2, 2)) is job
    assert controller.job_for_sweep_key(definition, (3, 3, 3)) is None


def _kpoint_sync_definition(service, document, host, *, overrides, job_ids_by_grid=None):
    return service.register_convergence_kpoint_definition(
        document,
        input_structure_id=host.id,
        parameters={
            "name_prefix": "kconv",
            "sweep_parameter": "kpoint_mp_grid",
            "sweep_values": [[2, 2, 2], [3, 3, 3]],
            "shared_params": {"task": "SINGLEPOINT"},
            "overrides": overrides,
        },
        output_directory=document.project_root / "files" / "convergence_kpoint",
        job_ids_by_grid=job_ids_by_grid,
    )


def test_kpoint_controller_removing_every_grid_keeps_the_definition(tmp_path: Path) -> None:
    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    definition = _kpoint_sync_definition(
        service, document, host, overrides=[], job_ids_by_grid={"2x2x2": "1", "3x3x3": "2"}
    )
    controller = ConvergenceKpointController(
        make_context(document=document), _stub_kpoint_deps(), _FakeKpointView()
    )

    assert controller.remove_key_from_definition(definition, (2, 2, 2)) is False
    assert controller.remove_key_from_definition(definition, (3, 3, 3)) is False

    assert definition.parameters["configuration"]["sweep_values"] == []
    assert definition.parameters["job_ids_by_grid"] == {}
    assert definition.id in document.calculations


# --------------------------------------------------------------------------- #
# Examine and adopt
# --------------------------------------------------------------------------- #


def _examine_controller(
    document: ProjectDocument | None,
    window: RecordingSweepWindow,
    *,
    service: ProjectService | None = None,
    statuses: list[str] | None = None,
    persisted: list[str] | None = None,
) -> ConvergenceKpointController:
    deps = ConvergenceKpointDeps(
        deserialize_convergence_config=deserialize_convergence_config,
        grid_key=_grid_key,
        max_stress_for_job=lambda _job_id: None,
        **window.deps(),
    )
    context = make_context(
        window=window,
        document=document,
        project_service=service,
        statuses=statuses,
        persisted=persisted,
    )
    return ConvergenceKpointController(context, deps, _FakeKpointView())


def _kpoint_adopt_document(
    service: ProjectService, tmp_path: Path, *, supercell: bool = False
) -> tuple[ProjectDocument, Structure]:
    """A host with a k-point sweep on it, or on a 2x1x1 supercell; returns the sweep's cell."""

    document = service.create_project(tmp_path / "kpoint_adopt.mufinder", "KPointAdopt")
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "Si"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
    )
    service.add_structure(document, host)
    document.project.host_structure_id = host.id
    cell = host
    if supercell:
        cell = Structure(
            label="2x1x1",
            lattice_vectors=[[10.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
            species=["Si", "Si", "Si", "Si"],
            fractional_positions=[
                [0.0, 0.0, 0.0],
                [0.125, 0.25, 0.25],
                [0.5, 0.0, 0.0],
                [0.625, 0.25, 0.25],
            ],
            parent_structure_id=host.id,
        )
        service.add_structure(document, cell)
    definition = service.register_convergence_kpoint_definition(
        document,
        input_structure_id=cell.id,
        parameters={
            "name_prefix": "kconv",
            "sweep_parameter": "kpoint_mp_grid",
            "sweep_values": [[2, 2, 2]],
            "shared_params": {"task": "SINGLEPOINT"},
            "overrides": [],
        },
        output_directory=document.project_root / "files" / "convergence_kpoint",
    )
    document.ui_state[ConvergenceKpointController.active_key] = str(definition.id)
    return document, cell


def test_kpoint_examine_keys_points_by_count_with_their_grids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = ProjectService()
    document, host = _kpoint_adopt_document(service, tmp_path)
    document.ui_state[KPOINT_EXAMINER_STATE_KEY] = "invalid"
    window = RecordingSweepWindow(examiner_state={"cached": True})
    controller = _examine_controller(document, window, service=service)
    states = {
        (2, 2, 2): SweepPointRunState(status="completed", total_energy=-10.0, max_force=0.2),
        (3, 3, 3): SweepPointRunState(status="completed", total_energy=-10.02, max_force=0.15),
    }
    monkeypatch.setattr(controller, "build_states", lambda: states)

    controller.examine()

    ((points, options),) = window.examiner_calls
    assert points == {8.0: states[(2, 2, 2)], 27.0: states[(3, 3, 3)]}
    assert options == {
        "num_atoms": 2,
        "initial_state": {},
        "sweep_kind": "kpoint",
        "point_grids": {8.0: (2, 2, 2), 27.0: (3, 3, 3)},
        "lattice_vectors": host.lattice_vectors,
        "notes": [],
        "differing_parameters": (),
    }
    assert document.ui_state[KPOINT_EXAMINER_STATE_KEY] == {
        "cached": True,
        "sweep_id": str(controller.active_definition().id),
    }


def test_kpoint_examine_compares_the_parameters_of_the_grids_it_examines_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = ProjectService()
    document, _host = _kpoint_adopt_document(service, tmp_path)
    window = RecordingSweepWindow()
    controller = _examine_controller(document, window, service=service)

    def _state(energy: float, max_scf_cycles: int) -> SweepPointRunState:
        return SweepPointRunState(
            status="completed",
            total_energy=energy,
            max_force=0.1,
            parameters={"kpoint_mp_grid": [1, 1, 1], "max_scf_cycles": max_scf_cycles},
        )

    # 1 x 2 x 4 has 2 x 2 x 2's k-point count and is left out, so its own
    # MAX_SCF_CYCLES is not compared; the grids themselves always differ.
    states = {
        (2, 2, 2): _state(-10.0, 100),
        (1, 2, 4): _state(-10.0, 30),
        (3, 3, 3): _state(-10.02, 100),
    }
    monkeypatch.setattr(controller, "build_states", lambda: states)

    controller.examine()
    ((points, options),) = window.examiner_calls
    assert points == {8.0: states[(2, 2, 2)], 27.0: states[(3, 3, 3)]}
    assert options["differing_parameters"] == ()

    states[(3, 3, 3)] = _state(-10.02, 200)
    controller.examine()
    assert window.examiner_calls[-1][1]["differing_parameters"] == ("MAX_SCF_CYCLES",)


def test_kpoint_examiner_state_is_kept_in_ui_state_without_saving(tmp_path: Path) -> None:
    service = ProjectService()
    root = tmp_path / "kpoint_examiner_state.mufinder"
    document = service.create_project(root, "KPointExaminerState")
    persisted: list[str] = []
    controller = _examine_controller(
        document, RecordingSweepWindow(), service=service, persisted=persisted
    )

    controller.store_examiner_state(
        {"results_text": "Recommended grid: 2 x 2 x 2", "plot_data": {"cutoffs": [8.0, 27.0]}}
    )

    assert persisted == []
    service.save_project(document)
    loaded = service.load_project(root)
    assert loaded.ui_state[KPOINT_EXAMINER_STATE_KEY]["results_text"] == (
        "Recommended grid: 2 x 2 x 2"
    )
    assert loaded.ui_state[KPOINT_EXAMINER_STATE_KEY]["plot_data"]["cutoffs"] == [8.0, 27.0]


def test_kpoint_adopt_sets_the_grid_with_its_lattice_and_pins_the_snapshot(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, host = _kpoint_adopt_document(service, tmp_path)
    document.ui_state[KPOINT_EXAMINER_STATE_KEY] = {
        "plot_data": {
            "cutoffs": [8.0, 27.0],
            "energies": [-10.0, -10.01],
            "forces": [0.10, 0.04],
            "energy_threshold": 0.001,
            "force_threshold": 0.05,
        }
    }
    window = RecordingSweepWindow()
    statuses: list[str] = []
    persisted: list[str] = []
    controller = _examine_controller(
        document, window, service=service, statuses=statuses, persisted=persisted
    )

    controller.adopt(
        (2, 2, 2), "converged", 0.001, 0.05, point_grids={8.0: (2, 2, 2), 27.0: (3, 3, 3)}
    )

    assert document.project.recommended_kpoint_grid == (2, 2, 2)
    assert document.project.recommended_kpoint_method == "converged"
    assert document.project.recommended_kpoint_energy_threshold == pytest.approx(0.001)
    assert document.project.recommended_kpoint_force_threshold == pytest.approx(0.05)
    assert document.project.recommended_kpoint_cell_id == str(host.id)
    # The grid is stored with the lattice it was converged on, so later
    # workflows can rescale it to their own cell.
    assert document.project.recommended_kpoint_lattice == host.lattice_vectors
    snapshot = document.ui_state[CONVERGENCE_OVERVIEW_SNAPSHOTS_KEY]["kpoint"]
    assert snapshot["host_structure_id"] == str(host.id)
    assert snapshot["simulation_cell_structure_id"] == str(host.id)
    assert snapshot["default_value"] == [2, 2, 2]
    # The snapshot stores the examined grids as the labels the overview shows.
    assert snapshot["point_labels"] == {"8.0": "Grid: 2 x 2 x 2", "27.0": "Grid: 3 x 3 x 3"}
    assert document.provenance[-1].action == "set_recommended_kpoint_grid"
    assert window.refreshes == 1
    assert persisted == ["Could not persist k-point convergence overview snapshot to disk"]
    assert statuses == ["Project default k-point grid set to 2x2x2"]


def test_kpoint_examiner_and_adoption_use_the_sweep_supercell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A sweep run on a supercell is normalized and adopted against that supercell.

    The examiner's per-atom energies need the supercell's atom count and its
    spacings the supercell's lattice; the adopted grid must be stored with the
    supercell lattice, or later workflows would apply it unscaled to other cells.
    """

    service = ProjectService()
    document, supercell = _kpoint_adopt_document(service, tmp_path, supercell=True)
    window = RecordingSweepWindow()
    controller = _examine_controller(document, window, service=service)
    states = {
        (1, 2, 2): SweepPointRunState(status="completed", total_energy=-20.0, max_force=0.2),
        (2, 4, 4): SweepPointRunState(status="completed", total_energy=-20.02, max_force=0.1),
    }
    monkeypatch.setattr(controller, "build_states", lambda: states)

    controller.examine()

    ((_points, options),) = window.examiner_calls
    assert options["num_atoms"] == 4
    assert options["lattice_vectors"] == supercell.lattice_vectors

    assert window.on_adopted is not None
    window.on_adopted((2, 4, 4), "converged", 0.001, 0.05, None)

    assert document.project.recommended_kpoint_grid == (2, 4, 4)
    assert document.project.recommended_kpoint_cell_id == str(supercell.id)
    assert document.project.recommended_kpoint_lattice == supercell.lattice_vectors


def test_kpoint_examiner_points_keep_one_grid_per_count_and_explain_the_rest() -> None:
    """Grids sharing a k-point count cannot share the examiner's axis."""

    lattice = [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 6.0]]
    completed = SweepPointRunState(status="completed", total_energy=-10.0, max_force=0.1)
    pending = SweepPointRunState(status="ready")
    states = {
        (2, 2, 4): completed,  # oversamples the long axis
        (4, 2, 2): completed,  # more uniform for this cell
        (2, 2, 2): completed,
        (2, 2, 1): pending,  # same count as (1, 2, 2) below, but has no result
        (4, 1, 1): completed,
    }

    counts, grids, notes = ConvergenceKpointController.examiner_points(states, lattice)

    assert grids[16.0] == (4, 2, 2)
    assert counts[16.0] is states[(4, 2, 2)]
    assert grids[8.0] == (2, 2, 2)
    # A completed grid is kept over a uniform one with nothing to examine.
    assert grids[4.0] == (4, 1, 1)
    assert len(notes) == 2
    # Each note gives the reason that actually decided which grid was kept.
    assert any(
        note.startswith(
            "2 x 2 x 4 left out: same k-point count (16) as 4 x 2 x 2, which is examined instead "
            "because it samples the cell most uniformly."
        )
        for note in notes
    )
    assert any(
        note.startswith(
            "2 x 2 x 1 left out: same k-point count (4) as 4 x 1 x 1, which is examined instead "
            "because it is the only one with a completed result."
        )
        for note in notes
    )


# --------------------------------------------------------------------------- #
# Simulation cell
# --------------------------------------------------------------------------- #


def _kpoint_cell_controller(
    document: ProjectDocument | None,
    window: RecordingSweepWindow,
    *,
    service: ProjectService | None = None,
    statuses: list[str] | None = None,
) -> tuple[ConvergenceKpointController, _FakeKpointView]:
    view = _FakeKpointView()
    deps = ConvergenceKpointDeps(
        deserialize_convergence_config=deserialize_convergence_config,
        grid_key=_grid_key,
        max_stress_for_job=lambda _job_id: None,
        **window.deps(),
    )
    context = make_context(
        window=window, document=document, project_service=service, statuses=statuses
    )
    return ConvergenceKpointController(context, deps, view), view


def test_kpoint_refresh_simulation_cell_without_a_project_clears_the_generation_context() -> None:
    controller, view = _kpoint_cell_controller(None, RecordingSweepWindow())

    controller.refresh_simulation_cell()

    (options,) = view.simulation_cell_options
    assert options["enabled"] is False
    assert options["summary"] == "Load a host structure to choose a simulation cell."
    assert view.species_options == [()]
    assert view.generation_contexts == [{"lattice_vectors": None}]


def test_kpoint_refresh_simulation_cell_gives_the_widget_the_sweep_cell(tmp_path: Path) -> None:
    service = ProjectService()
    document, cell = _kpoint_adopt_document(service, tmp_path)
    controller, view = _kpoint_cell_controller(document, RecordingSweepWindow(), service=service)

    controller.refresh_simulation_cell()

    assert view.simulation_cell_options[-1]["enabled"] is True
    assert view.species_options == [("Si",)]
    assert view.generation_contexts == [{"lattice_vectors": cell.lattice_vectors}]


def test_kpoint_create_simulation_cell_selects_for_the_kpoint_stage(tmp_path: Path) -> None:
    service = ProjectService()
    document, host = _kpoint_adopt_document(service, tmp_path)
    asset = service.create_workflow_supercell_asset(
        document,
        workflow_stage=WorkflowStage.CONVERGENCE_KPOINT,
        host_structure_id=host.id,
        matrix=[[2, 0, 0], [0, 2, 0], [0, 0, 1]],
        label="Shared 2x2x1",
        reuse_existing=False,
    )
    window = RecordingSweepWindow(editor_selection=asset.id)
    statuses: list[str] = []
    controller, view = _kpoint_cell_controller(document, window, service=service, statuses=statuses)

    controller.create_simulation_cell()

    ((stage, _matrix),) = window.editor_calls
    assert stage is WorkflowStage.CONVERGENCE_KPOINT
    selection = document.ui_state["workflow_supercells"]["convergence_kpoint"]
    assert selection["structure_id"] == str(asset.id)
    assert view.generation_contexts[-1]["lattice_vectors"] == asset.lattice_vectors
    assert statuses == ["Selected k-point simulation cell 'Shared 2x2x1'"]


def test_kpoint_simulation_cell_selection_and_unit_cell_use_the_kpoint_stage(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, host = _kpoint_adopt_document(service, tmp_path)
    asset = service.create_workflow_supercell_asset(
        document,
        workflow_stage=WorkflowStage.CONVERGENCE_KPOINT,
        host_structure_id=host.id,
        matrix=[[2, 0, 0], [0, 1, 0], [0, 0, 1]],
        label="Saved 2x1x1",
        reuse_existing=False,
    )
    statuses: list[str] = []
    controller, _view = _kpoint_cell_controller(
        document, RecordingSweepWindow(), service=service, statuses=statuses
    )

    controller.select_simulation_cell(str(asset.id))

    selection = document.ui_state["workflow_supercells"]["convergence_kpoint"]
    assert selection["mode"] == "saved_supercell"
    assert statuses == ["Selected k-point simulation cell 'Saved 2x1x1'"]
    assert "convergence_cutoff" not in document.ui_state["workflow_supercells"]

    controller.use_unit_cell()

    assert document.ui_state["workflow_supercells"]["convergence_kpoint"]["mode"] == "unit_cell"


# --------------------------------------------------------------------------- #
# Configure
# --------------------------------------------------------------------------- #


def _kpoint_config(*grids: tuple[int, int, int]) -> ConvergenceConfig:
    return ConvergenceConfig(
        sweep_parameter="kpoint_mp_grid",
        sweep_values=grids,
        shared_params={"task": "SINGLEPOINT"},
        overrides={},
        name_prefix="kconv",
    )


def _kpoint_configure_controller(
    document: ProjectDocument | None,
    window: RecordingSweepWindow,
    *,
    service: ProjectService | None = None,
    statuses: list[str] | None = None,
) -> ConvergenceKpointController:
    deps = ConvergenceKpointDeps(
        deserialize_convergence_config=deserialize_convergence_config,
        grid_key=_grid_key,
        max_stress_for_job=lambda _job_id: None,
        **window.deps(),
    )
    context = make_context(
        window=window, document=document, project_service=service, statuses=statuses
    )
    return ConvergenceKpointController(context, deps, _FakeKpointView())


def _kpoint_host_document(service: ProjectService, tmp_path: Path) -> ProjectDocument:
    document = service.create_project(tmp_path / "kpoint_configure.mufinder", "KPointConfigure")
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(document, host)
    document.project.host_structure_id = host.id
    return document


def test_kpoint_configure_without_a_host_structure_names_the_kpoint_sweep(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "no_host.mufinder", "NoHost")
    window = RecordingSweepWindow()
    controller = _kpoint_configure_controller(document, window, service=service)

    controller.configure(_kpoint_config((2, 2, 2)))

    assert window.warnings == [
        ("No host structure", "Load a host structure before generating k-point convergence jobs.")
    ]
    assert document.calculations == {}


def test_kpoint_configure_registers_an_active_definition_without_creating_jobs(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document = _kpoint_host_document(service, tmp_path)
    window = RecordingSweepWindow()
    statuses: list[str] = []
    controller = _kpoint_configure_controller(document, window, service=service, statuses=statuses)

    controller.configure(_kpoint_config((2, 2, 2), (3, 3, 2)))

    (definition,) = document.calculations.values()
    assert definition.workflow_stage == WorkflowStage.CONVERGENCE_KPOINT
    assert definition.parameters["configuration"]["sweep_values"] == [[2, 2, 2], [3, 3, 2]]
    assert definition.parameters["job_ids_by_grid"] == {}
    assert definition.parameters["output_directory"] == "files/convergence_kpoint"
    assert document.ui_state[controller.active_key] == str(definition.id)
    assert document.jobs == {}
    # The first sweep stored comes on show, so the Job Dashboard follows its rows.
    assert window.window_refreshes == ["jobs_table", "job_dashboard", "journal_view"]
    assert statuses == ["Configured 2 k-point jobs; input files will be generated on submission"]


def test_kpoint_configure_updates_the_sweep_in_place_keeping_its_jobs(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document = _kpoint_host_document(service, tmp_path)
    statuses: list[str] = []
    controller = _kpoint_configure_controller(
        document, RecordingSweepWindow(), service=service, statuses=statuses
    )
    config = _kpoint_config((2, 2, 2), (3, 3, 3))
    controller.configure(config)
    (first,) = document.calculations.values()
    job = service.add_job(
        document,
        label="kconv_kpt_2x2x2",
        workflow_stage=WorkflowStage.CONVERGENCE_KPOINT,
        calc_type="castep_convergence_kpoint",
    )
    first.parameters["job_ids_by_grid"]["2x2x2"] = str(job.id)

    controller.configure(_kpoint_config((2, 2, 2), (4, 4, 4)))

    assert list(document.calculations.values()) == [first]
    assert document.ui_state[controller.active_key] == str(first.id)
    assert first.parameters["job_ids_by_grid"] == {"2x2x2": str(job.id)}
    assert first.parameters["configuration"]["sweep_values"] == [[2, 2, 2], [4, 4, 4]]
    assert statuses[-1] == "Configured 2 k-point jobs; input files will be generated on submission"


def test_kpoint_configure_keeps_the_active_definition_for_an_unchanged_configuration(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document = _kpoint_host_document(service, tmp_path)
    statuses: list[str] = []
    controller = _kpoint_configure_controller(
        document, RecordingSweepWindow(), service=service, statuses=statuses
    )
    config = _kpoint_config((2, 2, 2), (3, 3, 3))
    controller.configure(config)
    (first,) = document.calculations.values()
    records = len(document.provenance)

    controller.configure(config)

    assert list(document.calculations.values()) == [first]
    assert len(document.provenance) == records
    assert document.ui_state[controller.active_key] == str(first.id)
    assert statuses[-1] == "Using existing k-point setup with 2 k-point jobs"
