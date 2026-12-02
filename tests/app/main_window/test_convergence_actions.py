"""Cutoff-energy convergence actions in the main window."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

import mufinder.app.main_window as main_window_module
from mufinder.app.convergence_types import ConvergenceConfig, SweepPointRunState
from mufinder.app.main_window import MainWindow
from mufinder.app.workflow_config_codecs import deserialize_convergence_config
from mufinder.castep_io.types import BlockSection, ValueWithUnit
from mufinder.domain.enums import EndReason, JobActivity, JobStatus, WorkflowStage
from mufinder.domain.models import CalculationRun, Job, Result, Structure
from mufinder.services.job_paths import definition_output_directory
from mufinder.services.convergence_defaults import (
    CONVERGENCE_OVERVIEW_SNAPSHOTS_KEY,
    CUTOFF_EXAMINER_STATE_KEY,
)
from mufinder.services.project_service import (
    ProjectService,
    SiteHostMismatch,
    StructureHostMismatch,
)
from tests.support.controllers import accept_submission
from tests.support.convergence_sweeps import run_row, sweep_page
from tests.support.main_window import open_project_with_host, select_route
from tests.support.structures import host_structure


def test_convergence_configured_registers_snapshot(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    service = ProjectService()
    window._document = service.create_project(tmp_path / "conv_ui.mufinder", "ConvUI")

    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "Si"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
    )
    window._project_service.add_structure(window._document, host)
    window._document.project.host_structure_id = host.id

    config = ConvergenceConfig(
        sweep_values=(300.0, 360.0),
        shared_params={"task": "SINGLEPOINT", "xc_functional": "PBE"},
        overrides={},
        name_prefix="conv",
    )
    refreshes: list[str] = []
    monkeypatch.setattr(window, "_refresh_jobs_table", lambda: refreshes.append("jobs_table"))
    monkeypatch.setattr(window, "_refresh_journal_view", lambda: refreshes.append("journal_view"))

    window._convergence_view.configure_requested.emit(config)

    assert len(window._document.jobs) == 0
    assert len(window._document.calculations) == 1
    definition = next(iter(window._document.calculations.values()))
    assert definition.parameters["configuration"]["sweep_values"] == [300.0, 360.0]
    assert definition.parameters["job_ids_by_cutoff"] == {}
    assert refreshes == ["jobs_table", "journal_view"]
    assert window.statusBar().currentMessage() == (
        "Configured 2 cutoff jobs; input files will be generated on submission"
    )
    window.close()


def test_convergence_simulation_cell_create_requested_handles_missing_context(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    infos: list[str] = []
    warnings: list[str] = []
    monkeypatch.setattr(
        main_window_module.QMessageBox,
        "information",
        lambda _parent, title, _message: infos.append(title),
    )
    monkeypatch.setattr(
        main_window_module.QMessageBox,
        "warning",
        lambda _parent, title, _message: warnings.append(title),
    )

    window._convergence_view.simulation_cell_create_requested.emit()

    service = ProjectService()
    window._document = service.create_project(
        tmp_path / "conv_supercell_missing_host.mufinder", "ConvNoHost"
    )
    window._convergence_view.simulation_cell_create_requested.emit()

    assert infos == ["No project"]
    assert warnings == ["No host structure"]
    window.close()


def test_convergence_manage_supercells_selects_returned_asset(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(
        tmp_path / "conv_supercell_editor_select.mufinder", "ConvEditorSelect"
    )
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    asset = service.create_workflow_supercell_asset(
        doc,
        workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
        host_structure_id=host.id,
        matrix=[[2, 0, 0], [0, 2, 0], [0, 0, 1]],
        label="Shared 2x2x1",
        reuse_existing=False,
    )
    window._document = doc

    class _FakeDialog:
        def selected_structure_id(self):
            return asset.id

    monkeypatch.setattr(window, "_open_supercell_editor", lambda **_kwargs: _FakeDialog())

    window._convergence_view.simulation_cell_create_requested.emit()

    assert doc.ui_state["workflow_supercells"]["convergence_cutoff"]["structure_id"] == str(
        asset.id
    )
    window.close()


def test_kpoint_manage_supercells_selects_returned_asset(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    warnings: list[str] = []
    monkeypatch.setattr(
        main_window_module.QMessageBox,
        "warning",
        lambda _parent, _title, message: warnings.append(message),
    )
    service = ProjectService()
    doc = service.create_project(
        tmp_path / "kpoint_supercell_editor_select.mufinder", "KpointEditorSelect"
    )
    window._document = doc
    window._kpoint_convergence_view.simulation_cell_create_requested.emit()
    assert warnings == ["Load a host structure before creating a saved supercell."]

    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    asset = service.create_workflow_supercell_asset(
        doc,
        workflow_stage=WorkflowStage.CONVERGENCE_KPOINT,
        host_structure_id=host.id,
        matrix=[[2, 0, 0], [0, 2, 0], [0, 0, 1]],
        label="Shared 2x2x1",
        reuse_existing=False,
    )
    opened: list[dict[str, object]] = []

    class _FakeDialog:
        def selected_structure_id(self):
            return asset.id

    def fake_open(**kwargs):
        opened.append(kwargs)
        return _FakeDialog()

    monkeypatch.setattr(window, "_open_supercell_editor", fake_open)

    window._kpoint_convergence_view.simulation_cell_create_requested.emit()

    assert opened[0]["workflow_stage"] is WorkflowStage.CONVERGENCE_KPOINT
    assert doc.ui_state["workflow_supercells"]["convergence_kpoint"]["structure_id"] == str(
        asset.id
    )
    assert window.statusBar().currentMessage() == "Selected k-point simulation cell 'Shared 2x2x1'"
    window.close()


@pytest.mark.parametrize(
    ("view_name", "stage"),
    [
        ("_convergence_view", WorkflowStage.CONVERGENCE_CUTOFF),
        ("_kpoint_convergence_view", WorkflowStage.CONVERGENCE_KPOINT),
    ],
)
def test_simulation_cell_selector_signals_reach_each_sweep_controller(
    main_window, tmp_path: Path, view_name: str, stage: WorkflowStage
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "cell_signals.mufinder", "CellSignals")
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    asset = service.create_workflow_supercell_asset(
        doc,
        workflow_stage=stage,
        host_structure_id=host.id,
        matrix=[[2, 0, 0], [0, 1, 0], [0, 0, 1]],
        reuse_existing=False,
    )
    window._document = doc
    view = getattr(window, view_name)

    view.simulation_cell_selection_requested.emit(str(asset.id))

    assert doc.ui_state["workflow_supercells"][stage.value]["structure_id"] == str(asset.id)
    assert view._simulation_cell_combo.isEnabled()

    view.simulation_cell_use_unit_cell_requested.emit()

    assert doc.ui_state["workflow_supercells"][stage.value]["mode"] == "unit_cell"
    window.close()


def test_convergence_configured_uses_selected_saved_supercell(main_window, tmp_path: Path) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "conv_saved_supercell.mufinder", "ConvSavedSupercell")
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    asset = service.create_workflow_supercell_asset(
        doc,
        workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
        host_structure_id=host.id,
        matrix=[[2, 0, 0], [0, 1, 0], [0, 0, 1]],
        reuse_existing=False,
    )
    service.use_workflow_supercell_asset(
        doc,
        workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
        asset_structure_id=asset.id,
    )
    window._document = doc

    config = ConvergenceConfig(
        sweep_values=(300.0,),
        shared_params={"task": "SINGLEPOINT"},
        overrides={},
        name_prefix="conv",
    )

    window._convergence_view.configure_requested.emit(config)

    definition = next(iter(doc.calculations.values()))
    assert definition.input_structure_ids == [asset.id]
    assert definition.parameters["simulation_cell_mode"] == "saved_supercell"
    assert definition.parameters["supercell_source_workflow"] == "convergence_cutoff"
    window.close()


def test_convergence_configured_reuses_matching_definition(main_window, tmp_path: Path) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "conv_reuse_definition.mufinder", "ConvReuseDefinition")
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    window._document = doc

    config = ConvergenceConfig(
        sweep_values=(300.0, 400.0),
        shared_params={"task": "SINGLEPOINT"},
        overrides={},
        name_prefix="conv",
    )

    window._convergence_view.configure_requested.emit(config)
    definition = next(iter(doc.calculations.values()))
    job = service.add_job(
        doc,
        label="conv_ecut_300",
        workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
        calc_type="castep_convergence_cutoff",
    )
    definition.parameters["job_ids_by_cutoff"]["300"] = str(job.id)

    window._convergence_view.configure_requested.emit(config)

    definitions = [
        candidate
        for candidate in doc.calculations.values()
        if candidate.workflow_stage == WorkflowStage.CONVERGENCE_CUTOFF
    ]
    assert definitions == [definition]
    assert doc.ui_state[window._ACTIVE_CONVERGENCE_DEFINITION_KEY] == str(definition.id)
    assert definition.parameters["job_ids_by_cutoff"] == {"300": str(job.id)}
    window.close()


def test_materialize_convergence_jobs_writes_saved_supercell_structure(
    main_window, tmp_path: Path
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(
        tmp_path / "conv_materialize_supercell.mufinder", "ConvMaterializeSupercell"
    )
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    asset = service.create_workflow_supercell_asset(
        doc,
        workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
        host_structure_id=host.id,
        matrix=[[2, 0, 0], [0, 1, 0], [0, 0, 1]],
        reuse_existing=False,
    )
    definition = service.register_convergence_cutoff_definition(
        doc,
        input_structure_id=asset.id,
        parameters={
            "sweep_values": [300.0],
            "shared_params": {"task": "SINGLEPOINT"},
            "overrides": [],
            "name_prefix": "conv",
        },
        output_directory=doc.project_root / "files" / "convergence_cutoff",
        simulation_cell_mode="saved_supercell",
        supercell_source_workflow="convergence_cutoff",
    )
    doc.ui_state[window._ACTIVE_CONVERGENCE_DEFINITION_KEY] = str(definition.id)
    window._document = doc

    jobs = window._convergence_controller.materialize([300.0])

    assert len(jobs) == 1
    cell_path = (
        doc.project_root / "files" / "convergence_cutoff" / "conv_ecut_300" / "conv_ecut_300.cell"
    )
    cell_text = cell_path.read_text(encoding="utf-8")
    assert "10 0 0" in cell_text
    assert cell_text.count("Si ") >= 2
    window.close()


def test_submit_convergence_ignores_stale_same_label_jobs_for_ready_cutoffs(
    main_window,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "conv_stale_same_label.mufinder", "ConvStaleSameLabel")
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    definition = service.register_convergence_cutoff_definition(
        doc,
        input_structure_id=host.id,
        parameters={
            "sweep_values": [300.0, 1300.0, 1400.0],
            "shared_params": {"task": "SINGLEPOINT"},
            "overrides": [],
            "name_prefix": "cutoff_convergence",
        },
        output_directory=doc.project_root / "files" / "convergence_cutoff",
    )
    doc.ui_state[window._ACTIVE_CONVERGENCE_DEFINITION_KEY] = str(definition.id)
    window._document = doc

    stale_300 = service.add_job(
        doc,
        label="cutoff_convergence_ecut_300",
        workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
        calc_type="castep_convergence_cutoff",
    )
    stale_1400 = service.add_job(
        doc,
        label="cutoff_convergence_ecut_1400",
        workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
        calc_type="castep_convergence_cutoff",
    )

    submitted: list[list[Job]] = []
    # Stands for an accepted submission, which creates the jobs.
    monkeypatch.setattr(
        window._jobs,
        "submit_jobs_on_cluster",
        lambda jobs, **kwargs: (accept_submission(jobs, kwargs), submitted.append(jobs)),
    )

    window._convergence_controller.submit([300.0, 1300.0, 1400.0], target="cluster")

    assert len(submitted) == 1
    assert [job.label for job in submitted[0]] == [
        "cutoff_convergence_ecut_300",
        "cutoff_convergence_ecut_1300",
        "cutoff_convergence_ecut_1400",
    ]
    assert stale_300 not in submitted[0]
    assert stale_1400 not in submitted[0]
    assert len(doc.jobs) == 5
    window.close()


def test_opening_a_project_carries_equivalent_bindings_into_rows_without_a_job(
    main_window,
    tmp_path: Path,
) -> None:
    """An older build copied bindings between equivalent sweeps on every read.

    Opening the project adds them to the sweep on show, for the rows it binds no
    job for; a row it binds keeps its own job, even a lower-ranked one.
    """

    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "conv_merge_equivalent.mufinder", "ConvMergeEquivalent")
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id

    parameters = {
        "sweep_values": [300.0, 400.0, 1400.0],
        "shared_params": {"task": "SINGLEPOINT"},
        "overrides": [],
        "name_prefix": "cutoff_convergence",
    }
    output_directory = doc.project_root / "files" / "convergence_cutoff"
    older = service.register_convergence_cutoff_definition(
        doc,
        input_structure_id=host.id,
        parameters=parameters,
        output_directory=output_directory,
    )
    active = service.register_convergence_cutoff_definition(
        doc,
        input_structure_id=host.id,
        parameters=parameters,
        output_directory=output_directory,
    )

    running_300 = service.add_job(
        doc,
        label="cutoff_convergence_ecut_300",
        workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
        calc_type="castep_convergence_cutoff",
    )
    running_300.status = JobStatus.ACTIVE
    running_300.activity = JobActivity.RUNNING
    completed_400 = service.add_job(
        doc,
        label="cutoff_convergence_ecut_400",
        workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
        calc_type="castep_convergence_cutoff",
    )
    completed_400.status = JobStatus.COMPLETED
    failed_1400 = service.add_job(
        doc,
        label="cutoff_convergence_ecut_1400",
        workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
        calc_type="castep_convergence_cutoff",
    )
    failed_1400.status = JobStatus.ENDED
    failed_1400.end_reason = EndReason.UNKNOWN
    stale_300 = service.add_job(
        doc,
        label="cutoff_convergence_ecut_300",
        workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
        calc_type="castep_convergence_cutoff",
    )

    older.parameters["job_ids_by_cutoff"] = {
        "300": str(running_300.id),
        "400": str(completed_400.id),
        "1400": str(failed_1400.id),
    }
    active.parameters["job_ids_by_cutoff"] = {"300": str(stale_300.id)}
    doc.ui_state[window._ACTIVE_CONVERGENCE_DEFINITION_KEY] = str(active.id)
    doc = _reopened(service, doc)
    window._document = doc
    active = doc.calculations[active.id]

    states = window._convergence_controller.build_states()

    assert states[300.0].job_id == stale_300.id
    assert states[400.0].status == "completed"
    assert states[1400.0].status == "failed"
    assert active.parameters["job_ids_by_cutoff"] == {
        "300": str(stale_300.id),
        "400": str(completed_400.id),
        "1400": str(failed_1400.id),
    }
    assert doc.calculations[older.id].parameters["job_ids_by_cutoff"]["300"] == str(running_300.id)
    window.close()


def _reopened(service: ProjectService, doc):
    """Save ``doc`` and open it again, as the File menu does."""

    service.save_project(doc)
    return service.load_project(doc.project_root)


def test_materialize_convergence_jobs_repairs_legacy_zero_spin_supercell_asset(
    main_window, tmp_path: Path
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(
        tmp_path / "conv_materialize_legacy_spin_repair.mufinder",
        "ConvMaterializeLegacySpinRepair",
    )
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Fe"],
        fractional_positions=[[0.0, 0.0, 0.0]],
        properties={
            "atomic_spins": [2.0],
            "magnetic_structure": {
                "moments": [
                    {"label": "Fe1", "vector": [0.0, 0.0, 2.0], "coordinate_system": "cartesian"}
                ],
                "propagation_vector": [0.0, 0.0, 0.0],
            },
        },
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    asset = service.create_workflow_supercell_asset(
        doc,
        workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
        host_structure_id=host.id,
        matrix=[[2, 0, 0], [0, 1, 0], [0, 0, 1]],
        reuse_existing=False,
    )
    asset.properties["atomic_spins"] = [0.0] * len(asset.species)
    definition = service.register_convergence_cutoff_definition(
        doc,
        input_structure_id=asset.id,
        parameters={
            "sweep_values": [300.0],
            "shared_params": {"task": "SINGLEPOINT", "spin_polarized": True},
            "overrides": [],
            "name_prefix": "conv",
        },
        output_directory=doc.project_root / "files" / "convergence_cutoff",
        simulation_cell_mode="saved_supercell",
        supercell_source_workflow="convergence_cutoff",
    )
    service.use_workflow_supercell_asset(
        doc,
        workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
        asset_structure_id=asset.id,
    )
    doc.ui_state[window._ACTIVE_CONVERGENCE_DEFINITION_KEY] = str(definition.id)
    window._document = doc

    jobs = window._convergence_controller.materialize([300.0])

    assert len(jobs) == 1
    cell_path = (
        doc.project_root / "files" / "convergence_cutoff" / "conv_ecut_300" / "conv_ecut_300.cell"
    )
    cell_text = cell_path.read_text(encoding="utf-8")
    assert "SPIN=2" in cell_text
    window.close()


def test_main_window_syncs_convergence_row_status_and_energy(main_window, tmp_path: Path) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "conv_runtime.mufinder", "ConvRuntime")

    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "Si"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    doc.ui_state["convergence_form"] = {
        "name_prefix": "conv",
        "cutoff_energies": [300.0, 360.0],
        "shared_params": {"task": "SINGLEPOINT"},
    }

    job_300 = service.add_job(
        doc,
        label="conv_ecut_300",
        workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
        calc_type="castep_convergence_cutoff",
    )
    job_360 = service.add_job(
        doc,
        label="conv_ecut_360",
        workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
        calc_type="castep_convergence_cutoff",
    )
    job_300.status = JobStatus.COMPLETED
    job_360.status = JobStatus.DEFINED

    run = CalculationRun(job_id=job_300.id, status=JobStatus.COMPLETED, run_index=1)
    result = Result(
        calculation_run_id=run.id, result_type="castep_singlepoint", data={"total_energy": -12.3456}
    )
    run.result_id = result.id
    doc.runs[run.id] = run
    doc.results[result.id] = result

    service.register_convergence_cutoff_definition(
        doc,
        host_structure_id=host.id,
        parameters={
            "name_prefix": "conv",
            "sweep_values": [300.0, 360.0],
            "shared_params": {"task": "SINGLEPOINT"},
            "overrides": [],
        },
        output_directory=doc.project_root / "files" / "convergence_cutoff",
        job_ids_by_cutoff={
            main_window_module.MainWindow._cutoff_key(300.0): str(job_300.id),
            main_window_module.MainWindow._cutoff_key(360.0): str(job_360.id),
        },
    )

    window._document = doc
    window._refresh_ui_after_project_change()

    assert (
        window._convergence_view._table.item(0, window._convergence_view._STATUS_COLUMN).text()
        == "completed"
    )
    assert (
        window._convergence_view._table.item(
            0, window._convergence_view._TOTAL_ENERGY_COLUMN
        ).text()
        == "-12.3456"
    )
    assert (
        window._convergence_view._table.item(0, window._convergence_view._MAX_FORCE_COLUMN).text()
        == ""
    )
    assert (
        window._convergence_view._table.item(1, window._convergence_view._STATUS_COLUMN).text()
        == "ready"
    )
    window.close()


def test_main_window_syncs_convergence_row_max_force(main_window, tmp_path: Path) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "conv_force_runtime.mufinder", "ConvForceRuntime")

    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "Si"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    doc.ui_state["convergence_form"] = {
        "name_prefix": "conv",
        "cutoff_energies": [300.0],
        "shared_params": {"task": "SINGLEPOINT"},
    }

    job = service.add_job(
        doc,
        label="conv_ecut_300",
        workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
        calc_type="castep_convergence_cutoff",
    )
    job.status = JobStatus.COMPLETED

    run = CalculationRun(job_id=job.id, status=JobStatus.COMPLETED, run_index=1)
    result = Result(
        calculation_run_id=run.id,
        result_type="castep_singlepoint",
        data={"total_energy": -12.3456, "max_force": 0.0987},
    )
    run.result_id = result.id
    doc.runs[run.id] = run
    doc.results[result.id] = result

    service.register_convergence_cutoff_definition(
        doc,
        host_structure_id=host.id,
        parameters={
            "name_prefix": "conv",
            "sweep_values": [300.0],
            "shared_params": {"task": "SINGLEPOINT"},
            "overrides": [],
        },
        output_directory=doc.project_root / "files" / "convergence_cutoff",
        job_ids_by_cutoff={main_window_module.MainWindow._cutoff_key(300.0): str(job.id)},
    )

    window._document = doc
    window._refresh_ui_after_project_change()

    assert (
        window._convergence_view._table.item(0, window._convergence_view._MAX_FORCE_COLUMN).text()
        == "0.0987"
    )
    window.close()


def test_main_window_deserializes_convergence_config_with_structured_values(main_window) -> None:
    window = main_window

    config = deserialize_convergence_config(
        {
            "name_prefix": " conv ",
            "sweep_values": [300.0, 360.0],
            "shared_params": {
                "task": "SINGLEPOINT",
                "elec_energy_tol": {"value": 1e-6, "unit": "eV"},
                "kpoint_mp_grid": [2, 2, 2],
                "species_pot": {"name": "species_pot", "rows": [["Si", "Si_00PBE.usp"]]},
            },
            "overrides": [
                {
                    "cutoffs": [360.0],
                    "params": {"elec_energy_tol": {"value": 2e-6, "unit": "eV"}},
                },
                {"cutoffs": ["bad"], "params": {"task": "SINGLEPOINT"}},
            ],
        }
    )

    assert config is not None
    assert config.name_prefix == "conv"
    assert isinstance(config.shared_params["elec_energy_tol"], ValueWithUnit)
    assert config.shared_params["kpoint_mp_grid"] == (2, 2, 2)
    assert isinstance(config.shared_params["species_pot"], BlockSection)
    assert config.overrides[frozenset({360.0})]["elec_energy_tol"].unit == "eV"
    window.close()


def test_main_window_convergence_definition_helpers_support_legacy_labels(
    main_window, tmp_path: Path
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "conv_legacy_labels.mufinder", "ConvLegacyLabels")
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    job = service.add_job(
        doc,
        label="conv_ecut_300",
        workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
        calc_type="castep_convergence_cutoff",
    )
    definition = service.register_convergence_cutoff_definition(
        doc,
        host_structure_id=host.id,
        parameters={
            "name_prefix": "conv",
            "sweep_values": [300.0],
            "shared_params": {"task": "SINGLEPOINT"},
            "overrides": [],
        },
        output_directory=doc.project_root / "files" / "convergence_cutoff",
    )
    definition.parameters["job_labels"] = [job.label]
    definition.parameters.pop("job_ids_by_cutoff", None)
    window._document = doc

    resolved_job = window._convergence_controller.job_for_sweep_key(definition, 300.0)

    assert resolved_job is job
    assert (
        definition_output_directory(doc, definition)
        == doc.project_root / "files" / "convergence_cutoff"
    )
    window.close()


def test_opening_a_project_shows_the_equivalent_older_sweeps_finished_row(
    main_window,
    tmp_path: Path,
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(
        tmp_path / "conv_active_definition.mufinder", "ConvActiveDefinition"
    )
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id

    old_job = service.add_job(
        doc,
        label="conv_ecut_300",
        workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
        calc_type="castep_convergence_cutoff",
    )
    old_job.status = JobStatus.COMPLETED
    run = CalculationRun(job_id=old_job.id, status=JobStatus.COMPLETED, run_index=1)
    result = Result(
        calculation_run_id=run.id, result_type="castep_singlepoint", data={"total_energy": -9.99}
    )
    run.result_id = result.id
    doc.runs[run.id] = run
    doc.results[result.id] = result

    old_definition = service.register_convergence_cutoff_definition(
        doc,
        host_structure_id=host.id,
        parameters={
            "name_prefix": "conv",
            "sweep_values": [300.0],
            "shared_params": {"task": "SINGLEPOINT"},
            "overrides": [],
        },
        output_directory=doc.project_root / "files" / "convergence_cutoff",
        job_ids_by_cutoff={main_window_module.MainWindow._cutoff_key(300.0): str(old_job.id)},
    )
    new_definition = service.register_convergence_cutoff_definition(
        doc,
        host_structure_id=host.id,
        parameters={
            "name_prefix": "conv",
            "sweep_values": [300.0],
            "shared_params": {"task": "SINGLEPOINT"},
            "overrides": [],
        },
        output_directory=doc.project_root / "files" / "convergence_cutoff",
    )
    doc.ui_state[window._ACTIVE_CONVERGENCE_DEFINITION_KEY] = str(new_definition.id)
    doc = _reopened(service, doc)
    window._document = doc

    states = window._convergence_controller.build_states()

    assert old_definition.id != new_definition.id
    assert states[300.0].status == "completed"
    assert states[300.0].total_energy == -9.99
    window.close()


def test_opening_a_project_carries_only_rows_that_ran_with_the_same_parameters(
    main_window,
    tmp_path: Path,
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "conv_merge_reshaped.mufinder", "ConvMergeReshaped")
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id

    old_completed_300 = service.add_job(
        doc,
        label="conv_ecut_300",
        workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
        calc_type="castep_convergence_cutoff",
    )
    old_completed_300.status = JobStatus.COMPLETED
    completed_400 = service.add_job(
        doc,
        label="conv_ecut_400",
        workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
        calc_type="castep_convergence_cutoff",
    )
    completed_400.status = JobStatus.COMPLETED

    old_definition = service.register_convergence_cutoff_definition(
        doc,
        host_structure_id=host.id,
        parameters={
            "name_prefix": "conv",
            "sweep_values": [300.0, 400.0],
            "shared_params": {"task": "SINGLEPOINT", "max_scf_cycles": 100},
            "overrides": [],
        },
        output_directory=doc.project_root / "files" / "convergence_cutoff",
        job_ids_by_cutoff={
            main_window_module.MainWindow._cutoff_key(300.0): str(old_completed_300.id),
            main_window_module.MainWindow._cutoff_key(400.0): str(completed_400.id),
        },
    )
    active_definition = service.register_convergence_cutoff_definition(
        doc,
        host_structure_id=host.id,
        parameters={
            "name_prefix": "conv",
            "sweep_values": [300.0, 400.0],
            "shared_params": {"task": "SINGLEPOINT"},
            "overrides": [
                {"cutoffs": [300.0], "params": {"max_scf_cycles": 200}},
                {"cutoffs": [400.0], "params": {"max_scf_cycles": 100}},
            ],
        },
        output_directory=doc.project_root / "files" / "convergence_cutoff",
    )
    doc.ui_state[window._ACTIVE_CONVERGENCE_DEFINITION_KEY] = str(active_definition.id)
    doc = _reopened(service, doc)
    window._document = doc
    active_definition = doc.calculations[active_definition.id]

    states = window._convergence_controller.build_states()

    assert old_definition.id != active_definition.id
    assert states[300.0].status == "ready"
    assert states[400.0].status == "completed"
    assert active_definition.parameters["job_ids_by_cutoff"] == {"400": str(completed_400.id)}
    window.close()


def test_main_window_extended_cutoff_list_keeps_the_run_rows_result(
    main_window, tmp_path: Path
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(
        tmp_path / "conv_stale_result_guard.mufinder", "ConvStaleResultGuard"
    )
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id

    old_job = service.add_job(
        doc,
        label="conv_ecut_300",
        workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
        calc_type="castep_convergence_cutoff",
    )
    old_job.status = JobStatus.COMPLETED
    run = CalculationRun(job_id=old_job.id, status=JobStatus.COMPLETED, run_index=1)
    result = Result(
        calculation_run_id=run.id, result_type="castep_singlepoint", data={"total_energy": -9.99}
    )
    run.result_id = result.id
    doc.runs[run.id] = run
    doc.results[result.id] = result

    service.register_convergence_cutoff_definition(
        doc,
        host_structure_id=host.id,
        parameters={
            "name_prefix": "conv",
            "sweep_values": [300.0],
            "shared_params": {"task": "SINGLEPOINT"},
            "overrides": [],
        },
        output_directory=doc.project_root / "files" / "convergence_cutoff",
        job_ids_by_cutoff={main_window_module.MainWindow._cutoff_key(300.0): str(old_job.id)},
    )

    # A list extended past the active definition keeps the run row's result.
    doc.ui_state["convergence_form"] = {
        "name_prefix": "conv",
        "cutoff_energies": [300.0, 340.0],
        "cutoff_parameter_rows": [
            {"cutoff": 300.0, "params": {"task": "SINGLEPOINT"}, "added_advanced": []},
            {"cutoff": 340.0, "params": {"task": "SINGLEPOINT"}, "added_advanced": []},
        ],
    }
    window._document = doc

    states = window._convergence_controller.build_states()

    assert list(states) == [300.0, 340.0]
    assert states[300.0].status == "completed"
    assert states[300.0].job_id == old_job.id
    assert states[300.0].total_energy == pytest.approx(-9.99)
    assert states[340.0].status == "ready"
    assert states[340.0].total_energy is None
    window.close()


def test_convergence_configured_without_project_shows_info(
    main_window, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    infos: list[str] = []
    monkeypatch.setattr(
        main_window_module.QMessageBox,
        "information",
        lambda _parent, title, _message: infos.append(title),
    )

    window._convergence_view.configure_requested.emit(
        ConvergenceConfig(sweep_values=(300.0,), shared_params={"task": "SINGLEPOINT"})
    )

    assert infos == ["No project"]
    window.close()


def test_convergence_configured_without_host_structure_warns(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    service = ProjectService()
    window._document = service.create_project(tmp_path / "conv_no_host.mufinder", "ConvNoHost")

    warnings: list[str] = []
    monkeypatch.setattr(
        main_window_module.QMessageBox,
        "warning",
        lambda _parent, title, _message: warnings.append(title),
    )

    window._convergence_view.configure_requested.emit(
        ConvergenceConfig(sweep_values=(300.0,), shared_params={"task": "SINGLEPOINT"})
    )

    assert warnings == ["No host structure"]
    window.close()


def test_main_window_convergence_failed_handlers_forward_jobs(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "conv_failed_forward.mufinder", "ConvFailedForward")
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id

    job = service.add_job(
        doc,
        label="conv_ecut_300",
        workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
        calc_type="castep_convergence_cutoff",
    )
    job.status = JobStatus.ENDED
    job.end_reason = EndReason.UNKNOWN

    service.register_convergence_cutoff_definition(
        doc,
        host_structure_id=host.id,
        parameters={
            "name_prefix": "conv",
            "sweep_values": [300.0],
            "shared_params": {"task": "SINGLEPOINT"},
            "overrides": [],
        },
        output_directory=doc.project_root / "files" / "convergence_cutoff",
        job_ids_by_cutoff={main_window_module.MainWindow._cutoff_key(300.0): str(job.id)},
    )

    window._document = doc

    inspected: list[list[object]] = []
    monkeypatch.setattr(window._jobs, "inspect_failed_jobs", lambda jobs: inspected.append(jobs))

    window._convergence_view.inspect_failed_requested.emit([300.0])

    assert inspected == [[job]]
    window.close()


def test_main_window_configured_cutoff_shows_ready_and_stays_off_dashboard(
    main_window, tmp_path: Path
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "conv_ready.mufinder", "ConvReady")

    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id

    service.register_convergence_cutoff_definition(
        doc,
        host_structure_id=host.id,
        parameters={
            "name_prefix": "conv",
            "sweep_values": [300.0],
            "shared_params": {"task": "SINGLEPOINT"},
            "overrides": [],
        },
        output_directory=doc.project_root / "files" / "convergence_cutoff",
    )
    doc.ui_state["convergence_form"] = {
        "name_prefix": "conv",
        "cutoff_energies": [300.0],
        "shared_params": {"task": "SINGLEPOINT"},
    }

    window._document = doc
    window._refresh_ui_after_project_change()

    assert window._job_dashboard.table.rowCount() == 0
    assert (
        window._convergence_view._table.item(0, window._convergence_view._STATUS_COLUMN).text()
        == "ready"
    )
    window.close()


def test_main_window_form_cutoff_shows_ready_before_submission(main_window, tmp_path: Path) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "conv_form_ready.mufinder", "ConvFormReady")

    doc.ui_state["convergence_form"] = {
        "name_prefix": "conv",
        "cutoff_energies": [300.0, 360.0],
        "cutoff_parameter_rows": [
            {
                "cutoff": 300.0,
                "params": {"task": "SINGLEPOINT", "xc_functional": "PBE"},
                "added_advanced": [],
            },
            {
                "cutoff": 360.0,
                "params": {"task": "SINGLEPOINT", "xc_functional": "PBE"},
                "added_advanced": [],
            },
        ],
    }

    window._document = doc
    window._refresh_ui_after_project_change()

    assert window._job_dashboard.table.rowCount() == 0
    assert (
        window._convergence_view._table.item(0, window._convergence_view._STATUS_COLUMN).text()
        == "ready"
    )
    assert (
        window._convergence_view._table.item(1, window._convergence_view._STATUS_COLUMN).text()
        == "ready"
    )
    window.close()


def test_main_window_recovers_convergence_form_rows_from_definition_when_ui_state_incomplete(
    main_window, tmp_path: Path
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(
        tmp_path / "conv_restore_from_definition.mufinder", "ConvRestoreFromDefinition"
    )

    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id

    service.register_convergence_cutoff_definition(
        doc,
        host_structure_id=host.id,
        parameters={
            "name_prefix": "conv",
            "sweep_values": [300.0, 360.0],
            "shared_params": {"task": "SINGLEPOINT", "max_scf_cycles": 75},
            "overrides": [],
        },
        output_directory=doc.project_root / "files" / "convergence_cutoff",
    )

    doc.ui_state["convergence_form"] = {"name_prefix": "conv"}

    window._document = doc
    window._refresh_ui_after_project_change()

    assert window._convergence_view._table.rowCount() == 2
    assert (
        window._convergence_view._table.item(0, window._convergence_view._KEY_COLUMN).text()
        == "300"
    )
    assert (
        window._convergence_view._table.item(1, window._convergence_view._KEY_COLUMN).text()
        == "360"
    )
    assert doc.ui_state["convergence_form"]["cutoff_energies"] == [300.0, 360.0]
    assert "sweep_values" not in doc.ui_state["convergence_form"]
    window.close()


def test_main_window_remove_convergence_cutoff_deletes_files_and_entities(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "conv_remove_delete.mufinder", "ConvRemoveDelete")
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    doc.ui_state["convergence_form"] = {
        "name_prefix": "conv",
        "cutoff_energies": [300.0],
        "shared_params": {"task": "SINGLEPOINT"},
    }

    output_root = doc.project_root / "files" / "convergence_cutoff"
    job = service.add_job(
        doc,
        label="conv_ecut_300",
        workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
        calc_type="castep_convergence_cutoff",
    )
    job.status = JobStatus.ENDED
    job.end_reason = EndReason.UNKNOWN
    job_dir = output_root / job.label
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / f"{job.label}.castep").write_text("done", encoding="utf-8")

    run = CalculationRun(job_id=job.id, status=JobStatus.ENDED, run_index=1)
    result = Result(
        calculation_run_id=run.id, result_type="castep_singlepoint", data={"total_energy": -1.0}
    )
    run.result_id = result.id
    doc.runs[run.id] = run
    doc.results[result.id] = result

    service.register_convergence_cutoff_definition(
        doc,
        host_structure_id=host.id,
        parameters={
            "name_prefix": "conv",
            "sweep_values": [300.0],
            "shared_params": {"task": "SINGLEPOINT"},
            "overrides": [],
        },
        output_directory=output_root,
        job_ids_by_cutoff={main_window_module.MainWindow._cutoff_key(300.0): str(job.id)},
    )

    window._document = doc
    window._refresh_ui_after_project_change()
    monkeypatch.setattr(window._jobs, "prompt_job_file_disposition", lambda **kwargs: "delete")

    window._convergence_view.remove_cutoff_requested.emit([300.0], 0)

    assert not job_dir.exists()
    assert doc.jobs == {}
    assert doc.runs == {}
    assert doc.results == {}
    # The emptied sweep stays, as an empty tab.
    (sweep,) = doc.calculations.values()
    assert sweep.parameters["configuration"]["sweep_values"] == []
    assert window._convergence_view._table.rowCount() == 0
    window.close()


def test_main_window_remove_convergence_cutoff_archives_files_when_kept(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "conv_remove_archive.mufinder", "ConvRemoveArchive")
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    doc.ui_state["convergence_form"] = {
        "name_prefix": "conv",
        "cutoff_energies": [300.0],
        "shared_params": {"task": "SINGLEPOINT"},
    }

    output_root = doc.project_root / "files" / "convergence_cutoff"
    ready_dir = output_root / "conv_ecut_300"
    ready_dir.mkdir(parents=True, exist_ok=True)
    (ready_dir / "conv_ecut_300.param").write_text("param", encoding="utf-8")

    service.register_convergence_cutoff_definition(
        doc,
        host_structure_id=host.id,
        parameters={
            "name_prefix": "conv",
            "sweep_values": [300.0],
            "shared_params": {"task": "SINGLEPOINT"},
            "overrides": [],
        },
        output_directory=output_root,
    )

    window._document = doc
    window._refresh_ui_after_project_change()
    monkeypatch.setattr(window._jobs, "prompt_job_file_disposition", lambda **kwargs: "archive")

    window._convergence_view.remove_cutoff_requested.emit([300.0], 0)

    archived = output_root / "removed_from_workflow" / "conv_ecut_300"
    assert archived.exists()
    assert not ready_dir.exists()
    # The emptied sweep stays, as an empty tab.
    (sweep,) = doc.calculations.values()
    assert sweep.parameters["configuration"]["sweep_values"] == []
    assert window._convergence_view._table.rowCount() == 0
    window.close()


def test_main_window_remove_convergence_cutoff_cancel_keeps_row_and_files(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "conv_remove_cancel.mufinder", "ConvRemoveCancel")
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    doc.ui_state["convergence_form"] = {
        "name_prefix": "conv",
        "cutoff_energies": [300.0],
        "shared_params": {"task": "SINGLEPOINT"},
    }

    output_root = doc.project_root / "files" / "convergence_cutoff"
    ready_dir = output_root / "conv_ecut_300"
    ready_dir.mkdir(parents=True, exist_ok=True)
    (ready_dir / "conv_ecut_300.param").write_text("param", encoding="utf-8")

    service.register_convergence_cutoff_definition(
        doc,
        host_structure_id=host.id,
        parameters={
            "name_prefix": "conv",
            "sweep_values": [300.0],
            "shared_params": {"task": "SINGLEPOINT"},
            "overrides": [],
        },
        output_directory=output_root,
    )

    window._document = doc
    window._refresh_ui_after_project_change()
    monkeypatch.setattr(window._jobs, "prompt_job_file_disposition", lambda **kwargs: None)

    window._convergence_view.remove_cutoff_requested.emit([300.0], 0)

    assert ready_dir.exists()
    assert len(doc.calculations) == 1
    assert window._convergence_view._table.rowCount() == 1
    window.close()


def test_main_window_remove_cutoffs_without_document_delegates_to_widget(
    main_window, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window

    removed: list[list[float]] = []
    monkeypatch.setattr(
        window._convergence_view, "remove_keys", lambda cutoffs: removed.append(list(cutoffs))
    )

    window._convergence_view.remove_cutoff_requested.emit([300.0], 0)

    assert removed == [[300.0]]
    window.close()


def test_main_window_remove_convergence_cutoff_warns_on_file_cleanup_error(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "conv_remove_error.mufinder", "ConvRemoveError")
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    output_root = doc.project_root / "files" / "convergence_cutoff"
    ready_dir = output_root / "conv_ecut_300"
    ready_dir.mkdir(parents=True, exist_ok=True)
    (ready_dir / "conv_ecut_300.param").write_text("param", encoding="utf-8")
    service.register_convergence_cutoff_definition(
        doc,
        host_structure_id=host.id,
        parameters={
            "name_prefix": "conv",
            "sweep_values": [300.0],
            "shared_params": {"task": "SINGLEPOINT"},
            "overrides": [],
        },
        output_directory=output_root,
    )
    window._document = doc

    warnings: list[str] = []
    monkeypatch.setattr(window._jobs, "prompt_job_file_disposition", lambda **kwargs: "delete")
    monkeypatch.setattr(
        window._job_file_cleanup, "delete_path", lambda path: (_ for _ in ()).throw(OSError("busy"))
    )
    monkeypatch.setattr(
        main_window_module.QMessageBox,
        "warning",
        lambda _parent, title, message: warnings.append(f"{title}: {message}"),
    )
    removed: list[list[float]] = []
    monkeypatch.setattr(window._convergence_view, "remove_keys", removed.append)

    window._convergence_view.remove_cutoff_requested.emit([300.0], 0)

    assert warnings == ["File cleanup failed: Could not update files for cutoff 300 eV:\nbusy"]
    assert removed == []
    assert ready_dir.exists()
    window.close()


def test_main_window_remove_cutoff_from_definition_updates_lists_and_labels(
    main_window, tmp_path: Path
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(
        tmp_path / "conv_remove_definition.mufinder", "ConvRemoveDefinition"
    )
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    definition = service.register_convergence_cutoff_definition(
        doc,
        host_structure_id=host.id,
        parameters={
            "name_prefix": "conv",
            "sweep_values": [300.0, 360.0, "bad"],
            "shared_params": {"task": "SINGLEPOINT"},
            "overrides": [
                {"cutoffs": [300.0, 360.0], "params": {"max_scf_cycles": 50}},
                {"sweep_values": [300.0, 360.0], "params": {"metals_method": "DM"}},
                {"cutoffs": [300.0], "params": {"xc_functional": "PBE"}},
            ],
        },
        output_directory=doc.project_root / "files" / "convergence_cutoff",
        job_ids_by_cutoff={main_window_module.MainWindow._cutoff_key(300.0): "job-1"},
    )
    definition.parameters["job_labels"] = ["conv_ecut_300", "conv_ecut_360", "conv_ecut_bad"]
    window._document = doc

    window._convergence_controller.remove_key_from_definition(definition, 300.0)

    assert definition.parameters["configuration"]["sweep_values"] == [360.0, "bad"]
    assert definition.parameters["configuration"]["overrides"] == [
        {"cutoffs": [360.0], "params": {"max_scf_cycles": 50}},
        {"sweep_values": [360.0], "params": {"metals_method": "DM"}},
    ]
    assert definition.parameters["job_ids_by_cutoff"] == {}
    assert definition.parameters["job_labels"] == ["conv_ecut_360", "conv_ecut_bad"]
    window.close()


def test_main_window_remove_convergence_cutoff_leaves_other_definitions_alone(
    main_window, tmp_path: Path
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "conv_deleted_stale.mufinder", "ConvDeletedStale")
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    window._document = doc

    old_definition = service.register_convergence_cutoff_definition(
        doc,
        host_structure_id=host.id,
        parameters={
            "name_prefix": "conv",
            "sweep_values": [300.0],
            "shared_params": {"task": "SINGLEPOINT"},
            "overrides": [],
        },
        output_directory=doc.project_root / "files" / "convergence_cutoff",
    )
    running_job = service.add_job(
        doc,
        label="conv_ecut_300",
        workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
        calc_type="castep_convergence_cutoff",
    )
    running_job.status = JobStatus.ACTIVE
    running_job.activity = JobActivity.RUNNING
    old_definition.parameters["job_ids_by_cutoff"] = {"300": str(running_job.id)}

    active_definition = service.register_convergence_cutoff_definition(
        doc,
        host_structure_id=host.id,
        parameters={
            "name_prefix": "conv",
            "sweep_values": [300.0],
            "shared_params": {"task": "SINGLEPOINT"},
            "overrides": [],
        },
        output_directory=doc.project_root / "files" / "convergence_cutoff",
    )
    doc.ui_state[window._ACTIVE_CONVERGENCE_DEFINITION_KEY] = str(active_definition.id)

    window._convergence_view.remove_cutoff_requested.emit([300.0], 0)

    new_definition = service.register_convergence_cutoff_definition(
        doc,
        host_structure_id=host.id,
        parameters={
            "name_prefix": "conv",
            "sweep_values": [300.0],
            "shared_params": {"task": "SINGLEPOINT"},
            "overrides": [],
        },
        output_directory=doc.project_root / "files" / "convergence_cutoff",
    )
    doc.ui_state[window._ACTIVE_CONVERGENCE_DEFINITION_KEY] = str(new_definition.id)

    states = window._convergence_controller.build_states()

    # Only the sweep on show loses the row; an older definition keeps what it had.
    assert states[300.0].status == "ready"
    assert new_definition.parameters.get("job_ids_by_cutoff", {}) == {}
    assert old_definition.parameters["job_ids_by_cutoff"] == {"300": str(running_job.id)}
    window.close()


def test_main_window_remove_convergence_cutoff_preserves_other_contexts(
    main_window, tmp_path: Path
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "conv_preserve_other.mufinder", "ConvPreserveOther")
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    window._document = doc

    active_definition = service.register_convergence_cutoff_definition(
        doc,
        host_structure_id=host.id,
        parameters={
            "name_prefix": "conv",
            "sweep_values": [300.0],
            "shared_params": {"task": "SINGLEPOINT"},
            "overrides": [],
        },
        output_directory=doc.project_root / "files" / "convergence_cutoff",
    )
    other_definition = service.register_convergence_cutoff_definition(
        doc,
        host_structure_id=host.id,
        parameters={
            "name_prefix": "conv",
            "sweep_values": [300.0],
            "shared_params": {"task": "SINGLEPOINT"},
            "overrides": [],
        },
        output_directory=doc.project_root / "files" / "other_convergence_cutoff",
    )
    doc.ui_state[window._ACTIVE_CONVERGENCE_DEFINITION_KEY] = str(active_definition.id)

    window._convergence_view.remove_cutoff_requested.emit([300.0], 0)

    assert active_definition.parameters["configuration"]["sweep_values"] == []
    assert window._convergence_view._sweep_tabs.count() == 1
    assert other_definition.id in doc.calculations
    assert other_definition.parameters["configuration"]["sweep_values"] == [300.0]
    window.close()


class _FakeExaminerDialog:
    """Records how the window opens the examiner and keeps the callbacks it connects."""

    instances: list[_FakeExaminerDialog] = []

    def __init__(self, points, **kwargs) -> None:
        self.points = points
        self.kwargs = kwargs
        self.adopted_callbacks: list = []
        self.state_callbacks: list = []
        self.default_adopted = SimpleNamespace(connect=self.adopted_callbacks.append)
        self.state_changed = SimpleNamespace(connect=self.state_callbacks.append)
        self.opened = False
        type(self).instances.append(self)

    def exec(self) -> int:
        self.opened = True
        return 0

    def state_snapshot(self) -> dict[str, object]:
        return {"restored": True}


def test_main_window_examine_button_opens_the_examiner_and_adopts_through_it(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "conv_examine_launch.mufinder", "ConvExamineLaunch")
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "Si"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    window._document = doc
    window._refresh_ui_after_project_change()

    states = {
        300.0: SweepPointRunState(status="completed", total_energy=-10.0, max_force=0.2),
        400.0: SweepPointRunState(status="completed", total_energy=-10.02, max_force=0.15),
    }
    monkeypatch.setattr(window._convergence_controller, "build_states", lambda: states)
    monkeypatch.setattr(_FakeExaminerDialog, "instances", [])
    monkeypatch.setattr(main_window_module, "ConvergenceExaminerDialog", _FakeExaminerDialog)

    window._convergence_view.examine_requested.emit()

    (dialog,) = _FakeExaminerDialog.instances
    assert dialog.points == states
    assert dialog.kwargs == {
        "num_atoms": 2,
        "initial_state": {},
        "differing_parameters": (),
        "parent": window,
    }
    assert dialog.opened is True
    assert doc.ui_state[CUTOFF_EXAMINER_STATE_KEY] == {"restored": True}

    (state_changed,) = dialog.state_callbacks
    state_changed({"results_text": "cached"})
    assert doc.ui_state[CUTOFF_EXAMINER_STATE_KEY] == {"results_text": "cached"}

    (adopted,) = dialog.adopted_callbacks
    adopted(400.0, "converged", 0.001, 0.05, None)
    assert doc.project.recommended_cutoff_energy == pytest.approx(400.0)
    assert window.statusBar().currentMessage() == "Project default cutoff set to 400 eV"
    window.close()


def test_main_window_adopted_cutoff_refreshes_the_window(main_window, tmp_path: Path) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "conv_adopt_default.mufinder", "ConvAdoptDefault")
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    definition = service.register_convergence_cutoff_definition(
        doc,
        input_structure_id=host.id,
        parameters={
            "name_prefix": "conv",
            "sweep_parameter": "cut_off_energy",
            "sweep_values": [300.0, 400.0, 550.0],
            "shared_params": {"task": "SINGLEPOINT"},
            "overrides": [],
        },
        output_directory=doc.project_root / "files" / "convergence_cutoff",
    )
    doc.ui_state[window._ACTIVE_CONVERGENCE_DEFINITION_KEY] = str(definition.id)
    doc.ui_state[CUTOFF_EXAMINER_STATE_KEY] = {
        "plot_data": {
            "cutoffs": [300.0, 400.0, 550.0],
            "energies": [-10.0, -10.1, -10.15],
            "forces": [0.3, 0.18, 0.05],
            "energy_threshold": 0.001,
            "force_threshold": 0.05,
        }
    }
    window._document = doc
    window._refresh_ui_after_project_change()

    select_route(window, "convergence_cutoff")
    assert window._main_stack.currentWidget() is window._convergence_view

    window._convergence_controller.adopt(550.0, "converged", 0.001, 0.05, point_grids={})

    for strip in window._project_defaults_strips():
        assert strip._cutoff_value.text() == "550 eV"
    # The overview shows the pinned plot instead of its placeholder.
    assert window._convergence_overview_view._cutoff_card._plot._placeholder.isHidden() is True
    # The adoption is saved with the pinned snapshot.
    loaded = service.load_project(doc.project_root)
    assert loaded.project.recommended_cutoff_energy == pytest.approx(550.0)
    assert CONVERGENCE_OVERVIEW_SNAPSHOTS_KEY in loaded.ui_state
    assert "550" in window.statusBar().currentMessage()
    assert window._main_stack.currentWidget() is window._convergence_view
    window.close()


def test_main_window_convergence_overview_restores_pinned_snapshots_on_reload(
    main_window, tmp_path: Path
) -> None:
    window = main_window
    service = ProjectService()
    root = tmp_path / "overview_reload.mufinder"
    doc = service.create_project(root, "OverviewReload")
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    doc.project.recommended_cutoff_energy = 550.0
    doc.project.recommended_cutoff_method = "converged"
    doc.project.recommended_cutoff_energy_threshold = 0.001
    doc.project.recommended_cutoff_force_threshold = 0.05
    doc.project.recommended_kpoint_grid = (2, 2, 2)
    doc.project.recommended_kpoint_method = "converged"
    doc.project.recommended_kpoint_energy_threshold = 0.001
    doc.project.recommended_kpoint_force_threshold = 0.05
    doc.ui_state[CONVERGENCE_OVERVIEW_SNAPSHOTS_KEY] = {
        "cutoff": {
            "host_structure_id": str(host.id),
            "simulation_cell_structure_id": str(host.id),
            "default_value": 550.0,
            "method": "asymptotic",
            "energy_threshold": 0.001,
            "force_threshold": 0.05,
            "plot_data": {
                "cutoffs": [300.0, 400.0, 550.0],
                "energies": [-10.0, -10.1, -10.15],
                "forces": [0.3, 0.18, 0.05],
                "energy_threshold": 0.001,
                "force_threshold": 0.05,
            },
        },
        "kpoint": {
            "host_structure_id": str(host.id),
            "simulation_cell_structure_id": str(host.id),
            "default_value": [2, 2, 2],
            "method": "delta-threshold",
            "energy_threshold": 0.001,
            "force_threshold": 0.05,
            "point_labels": {"8.0": "Grid: 2 x 2 x 2"},
            "plot_data": {
                "cutoffs": [8.0],
                "energies": [-10.0],
                "forces": [0.05],
                "energy_threshold": 0.001,
                "force_threshold": 0.05,
            },
        },
    }
    service.save_project(doc)

    reopened = MainWindow()
    assert reopened._open_project_from_path(root)

    select_route(reopened, "convergence")

    assert reopened._main_stack.currentWidget() is reopened._convergence_overview_view
    assert reopened._convergence_overview_view._cutoff_card._plot._placeholder.isHidden() is True
    assert reopened._convergence_overview_view._kpoint_card._plot._placeholder.isHidden() is True
    assert len(reopened._convergence_overview_view._cutoff_card._plot._figure.axes) == 2
    # Energy, force, and the spacing axis placed on the host's lattice.
    kpoint_axes = reopened._convergence_overview_view._kpoint_card._plot._figure.axes
    assert [ax.get_xlabel() for ax in kpoint_axes][-1] == "K-point spacing (1/Ang)"
    assert len(kpoint_axes) == 3
    reopened.close()
    window.close()


def test_main_window_convergence_overview_hides_stale_snapshot_when_host_changes(
    main_window, tmp_path: Path
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "overview_stale.mufinder", "OverviewStale")
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    doc.project.recommended_cutoff_energy = 550.0
    doc.project.recommended_cutoff_method = "converged"
    doc.project.recommended_cutoff_energy_threshold = 0.001
    doc.project.recommended_cutoff_force_threshold = 0.05
    doc.ui_state[CONVERGENCE_OVERVIEW_SNAPSHOTS_KEY] = {
        "cutoff": {
            "host_structure_id": "different-host",
            "simulation_cell_structure_id": str(host.id),
            "default_value": 550.0,
            "method": "asymptotic",
            "energy_threshold": 0.001,
            "force_threshold": 0.05,
            "plot_data": {
                "cutoffs": [300.0, 400.0, 550.0],
                "energies": [-10.0, -10.1, -10.15],
                "forces": [0.3, 0.18, 0.05],
                "energy_threshold": 0.001,
                "force_threshold": 0.05,
            },
        }
    }
    window._document = doc
    window._refresh_ui_after_project_change()

    select_route(window, "convergence")

    assert (
        window._convergence_overview_view._cutoff_card._plot._placeholder.text()
        == "No adopted cutoff analysis is pinned yet.\nOpen the analysis dialog in the child workflow and adopt a project default to pin it here."
    )
    assert window._convergence_overview_view._cutoff_card._plot._canvas.isHidden() is True
    window.close()


def _cutoff_window_with_completed_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Run two default cutoff rows through the real flow and mark them completed."""

    window = MainWindow()
    service = ProjectService()
    doc = service.create_project(tmp_path / "cutoff_rerun.mufinder", "CutoffRerun")
    host = Structure(
        label="Host",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    window._document = doc
    window._refresh_ui_after_project_change()
    view = window._convergence_view
    for cutoff in (300.0, 360.0):
        view._add_row(cutoff)
    sent: list[list[str]] = []
    monkeypatch.setattr(
        window._jobs,
        "submit_jobs_on_cluster",
        # Stands for an accepted submission, which creates the jobs.
        lambda jobs, **kwargs: (
            accept_submission(jobs, kwargs),
            sent.append([job.label for job in jobs if job.status == JobStatus.DEFINED]),
        ),
    )
    view._run_cluster_selected()
    for job in doc.jobs.values():
        job.status = JobStatus.COMPLETED
    sent.clear()
    return window, doc, view, sent


def test_cutoff_rows_keep_their_completed_jobs_across_a_refresh_and_a_new_row(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: completed cutoff rows were submitted again after a refresh.

    A form state whose rows all use the default parameters was restored as if it
    were a legacy state, pinning each row to a task-only parameter set. The rows
    then no longer matched the definition their jobs ran under, so the next run
    registered a new definition, flipped them to ready and created new jobs.
    """

    window, doc, view, sent = _cutoff_window_with_completed_rows(tmp_path, monkeypatch)
    defaults = sorted(view.build_config().shared_params)

    window._refresh_ui_after_project_change()

    assert view._parameter_values == {}
    assert sorted(view.build_config().shared_params) == defaults
    status_column = view._STATUS_COLUMN
    assert [view._table.item(row, status_column).text() for row in range(2)] == [
        "completed",
        "completed",
    ]

    view._add_row(420.0)
    view._table.selectAll()
    view._run_cluster_selected()

    # Only the new row is submitted; the completed rows keep their jobs.
    assert sent == [["Sweep_1_ecut_420"]]
    assert sorted((job.label, job.status) for job in doc.jobs.values()) == [
        ("Sweep_1_ecut_300", JobStatus.COMPLETED),
        ("Sweep_1_ecut_360", JobStatus.COMPLETED),
        ("Sweep_1_ecut_420", JobStatus.DEFINED),
    ]
    assert [view._table.item(row, status_column).text() for row in range(2)] == [
        "completed",
        "completed",
    ]
    window.close()


def test_cutoff_rows_saved_with_task_only_parameters_are_read_back_as_defaults(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A project saved while the restore bug was live is repaired on load."""

    window, doc, view, sent = _cutoff_window_with_completed_rows(tmp_path, monkeypatch)
    doc.ui_state["convergence_form"] = {
        **doc.ui_state["convergence_form"],
        "cutoff_parameter_rows": [
            {"cutoff": cutoff, "params": {"task": "SINGLEPOINT"}, "added_advanced": []}
            for cutoff in (300.0, 360.0)
        ],
    }

    window._refresh_ui_after_project_change()

    assert view._parameter_values == {}
    view._table.selectAll()
    view._run_cluster_selected()
    assert sent in ([], [[]])
    assert len(doc.jobs) == 2
    window.close()


_FALLBACK = "Using single unit cell: the saved supercell was not available."
_SWEEPS = (
    ("_convergence_view", WorkflowStage.CONVERGENCE_CUTOFF),
    ("_kpoint_convergence_view", WorkflowStage.CONVERGENCE_KPOINT),
)


def _project_with_saved_cells_selected(window: MainWindow, tmp_path: Path):
    """Both sweeps on a saved supercell of the host, with a second host available."""

    service, document, host = open_project_with_host(window, tmp_path)
    other = host_structure()
    other.label = "Other host"
    service.add_structure(document, other)
    document.project.host_structure_id = host.id
    assets = {}
    for view_name, stage in _SWEEPS:
        asset = service.create_workflow_supercell_asset(
            document,
            workflow_stage=stage,
            host_structure_id=host.id,
            matrix=[[2, 0, 0], [0, 1, 0], [0, 0, 1]],
            reuse_existing=False,
        )
        getattr(window, view_name).simulation_cell_selection_requested.emit(str(asset.id))
        assets[view_name] = asset
    return document, host, other, assets


def _assert_both_sweeps_show_the_fallback(window: MainWindow) -> None:
    for view_name, _stage in _SWEEPS:
        view = getattr(window, view_name)
        assert view._simulation_cell_combo.currentText() == "Single unit cell"
        assert view._simulation_cell_combo.toolTip().startswith("Using single unit cell")
        assert not view._simulation_cell_warning.isHidden()
        assert view._simulation_cell_warning.text() == _FALLBACK


def test_active_host_combo_refreshes_both_sweeps_simulation_cell_at_once(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mufinder.app import workflow_table_utils

    # The saved supercells are work for the host, so each switch is asked about first.
    monkeypatch.setattr(workflow_table_utils, "confirm_choice", lambda *_a, **_k: "switch")
    window = main_window
    document, host, other, assets = _project_with_saved_cells_selected(window, tmp_path)
    for view_name, asset in assets.items():
        view = getattr(window, view_name)
        assert view._simulation_cell_combo.currentData() == str(asset.id)
        assert view._simulation_cell_warning.isHidden()

    window._host_structure_view.active_host_change_requested.emit(str(other.id))

    assert document.project.host_structure_id == other.id
    _assert_both_sweeps_show_the_fallback(window)

    # Back on the first host the supercell is listed again, and the line is still true.
    window._host_structure_view.active_host_change_requested.emit(str(host.id))

    _assert_both_sweeps_show_the_fallback(window)
    for view_name, asset in assets.items():
        combo = getattr(window, view_name)._simulation_cell_combo
        assert combo.findData(str(asset.id)) >= 0


@pytest.mark.parametrize(
    ("mismatch_type", "handler_name"),
    [
        (SiteHostMismatch, "_handle_site_host_mismatch"),
        (StructureHostMismatch, "_handle_structure_host_mismatch"),
    ],
)
def test_switching_host_from_a_mismatch_prompt_refreshes_both_sweeps(
    main_window,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mismatch_type,
    handler_name: str,
) -> None:
    window = main_window
    document, host, other, _assets = _project_with_saved_cells_selected(window, tmp_path)
    monkeypatch.setattr(
        main_window_module.workflow_table_utils,
        "confirm_choice",
        lambda *_args, **_kwargs: "switch",
    )
    mismatch = mismatch_type(
        active_host_id=host.id,
        active_host_label=host.label,
        offenders=[(uuid4(), "item", other.id, other.label)],
    )

    assert getattr(window, handler_name)(mismatch) is True

    assert document.project.host_structure_id == other.id
    _assert_both_sweeps_show_the_fallback(window)


def test_remove_cutoff_shows_why_its_folder_was_refused(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refusal is not a filesystem error, and there is no error to print."""

    window = main_window

    from mufinder.services.job_file_cleanup import (
        JobCleanupFailure,
        JobCleanupItem,
        JobCleanupOutcome,
    )

    service = ProjectService()
    doc = service.create_project(tmp_path / "project", "p")
    window._document = doc
    item = JobCleanupItem(label="300", key=(300.0, None))
    monkeypatch.setattr(
        window._job_file_cleanup,
        "execute",
        lambda *args, **kwargs: JobCleanupOutcome(
            failures=(JobCleanupFailure(item, refusal="- 300: its folder is a link"),)
        ),
    )
    warnings: list[str] = []
    monkeypatch.setattr(
        main_window_module.QMessageBox,
        "warning",
        lambda _parent, title, message: warnings.append(f"{title}: {message}"),
    )

    window._convergence_view.remove_cutoff_requested.emit([300.0], 0)

    assert len(warnings) == 1
    assert "its folder is a link" in warnings[0]
    assert "None" not in warnings[0]


def _saved_cutoff_project(
    tmp_path: Path,
    name: str,
    *,
    xc_functional: str | None = None,
    configured: dict[str, object] | None = None,
    legacy: bool = False,
) -> Path:
    """A saved project whose Cutoff page lists 300 eV, not run.

    With ``xc_functional``, the project has that default functional. With
    ``configured``, the row has those parameters, as its dialog stored them,
    or with ``legacy`` as an older build stored them (``shared_params``).
    """

    service = ProjectService()
    doc = service.create_project(tmp_path / f"{name}.mufinder", name)
    host = host_structure(species=("Si",), positions=((0.0, 0.0, 0.0),))
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    if xc_functional is not None:
        service.set_recommended_xc_functional(doc, xc_functional)
    form: dict[str, object] = {"name_prefix": "Sweep 1", "cutoff_energies": [300.0]}
    if legacy:
        form.update(shared_params=configured or {}, overrides=[])
    else:
        rows = [] if configured is None else [{"cutoff": 300.0, "params": configured}]
        form["cutoff_parameter_rows"] = rows
    doc.ui_state["convergence_form"] = form
    service.save_project(doc)
    return doc.project_root


@pytest.mark.parametrize("legacy", (False, True), ids=("rows", "legacy shared_params"))
@pytest.mark.parametrize("previous", ("fresh", "PBE project"))
def test_a_cutoff_row_configured_with_pbe_reopens_with_pbe(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, previous: str, legacy: bool
) -> None:
    """A saved row keeps its own functional, even where it equals the previous project's."""

    window = main_window
    if previous == "PBE project":
        assert window.open_project(_saved_cutoff_project(tmp_path, "Previous", xc_functional="PBE"))
    # Configured with PBE while this project had no default functional. Under a
    # PBE project default these are exactly the page's defaults.
    row = {
        "task": "SINGLEPOINT",
        "elec_energy_tol": {"value": 1e-06, "unit": "eV"},
        "xc_functional": "PBE",
        "spin_polarized": False,
        "max_scf_cycles": 100,
        "calculate_stress": False,
        "metals_method": "DM",
        "symmetry_generate": True,
    }
    assert window.open_project(
        _saved_cutoff_project(tmp_path, "ConfiguredPBE", configured=row, legacy=legacy)
    )

    _job, param = run_row(window, sweep_page(window, "cutoff"), 300.0, monkeypatch)

    assert "XC_FUNCTIONAL : PBE" in param
