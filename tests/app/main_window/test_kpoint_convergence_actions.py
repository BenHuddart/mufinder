"""k-point convergence actions in the main window."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace

import pytest

import mufinder.app.main_window as main_window_module
from mufinder.app.convergence_adapter import convergence_job_name
from mufinder.app.convergence_types import ConvergenceConfig
from mufinder.domain.enums import JobActivity, JobStatus, WorkflowStage
from mufinder.domain.models import Structure
from mufinder.services.convergence_defaults import (
    CONVERGENCE_OVERVIEW_SNAPSHOTS_KEY,
    KPOINT_EXAMINER_STATE_KEY,
)
from mufinder.services.project_service import ProjectService
from tests.support.convergence_sweeps import run_row, sweep_page
from tests.support.main_window import project_with_host, select_route


def test_kpoint_convergence_configured_registers_snapshot(main_window, tmp_path: Path) -> None:
    window = main_window
    service = ProjectService()
    window._document = service.create_project(tmp_path / "kpoint_ui.mufinder", "KPointUI")

    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "Si"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
    )
    window._project_service.add_structure(window._document, host)
    window._document.project.host_structure_id = host.id

    config = ConvergenceConfig(
        sweep_parameter="kpoint_mp_grid",
        sweep_values=((2, 2, 2), (3, 3, 2)),
        shared_params={"task": "SINGLEPOINT", "xc_functional": "PBE"},
        overrides={},
        name_prefix="kconv",
    )

    window._kpoint_convergence_view.configure_requested.emit(config)

    assert len(window._document.jobs) == 0
    assert len(window._document.calculations) == 1
    definition = next(iter(window._document.calculations.values()))
    assert definition.workflow_stage == WorkflowStage.CONVERGENCE_KPOINT
    assert definition.parameters["configuration"]["sweep_parameter"] == "kpoint_mp_grid"
    assert definition.parameters["configuration"]["sweep_values"] == [[2, 2, 2], [3, 3, 2]]
    assert definition.parameters["job_ids_by_grid"] == {}
    window.close()


def test_main_window_form_kpoint_shows_ready_before_submission(main_window, tmp_path: Path) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "kpoint_form_ready.mufinder", "KPointFormReady")
    doc.ui_state["kpoint_convergence_form"] = {
        "name_prefix": "kconv",
        "kpoint_grids": [[2, 2, 2], [3, 3, 2]],
    }

    window._document = doc
    window._refresh_ui_after_project_change()

    assert window._job_dashboard.table.rowCount() == 0
    assert (
        window._kpoint_convergence_view._table.item(
            0, window._kpoint_convergence_view._STATUS_COLUMN
        ).text()
        == "ready"
    )
    assert (
        window._kpoint_convergence_view._table.item(
            1, window._kpoint_convergence_view._STATUS_COLUMN
        ).text()
        == "ready"
    )
    window.close()


def test_kpoint_convergence_preserves_running_grid_across_reconfiguration(
    main_window, tmp_path: Path
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "kpoint_running.mufinder", "KPointRunning")
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    window._document = doc

    old_definition = service.register_convergence_kpoint_definition(
        doc,
        input_structure_id=host.id,
        parameters={
            "name_prefix": "kconv",
            "sweep_parameter": "kpoint_mp_grid",
            "sweep_values": [[2, 2, 2]],
            "shared_params": {"task": "SINGLEPOINT"},
            "overrides": [],
        },
        output_directory=doc.project_root / "files" / "convergence_kpoint",
    )
    running_job = service.add_job(
        doc,
        label="kconv_kgrid_2x2x2",
        workflow_stage=WorkflowStage.CONVERGENCE_KPOINT,
        calc_type="castep_convergence_kpoint",
    )
    running_job.status = JobStatus.ACTIVE
    running_job.activity = JobActivity.RUNNING
    old_definition.parameters["job_ids_by_grid"] = {
        main_window_module.MainWindow._grid_key((2, 2, 2)): str(running_job.id)
    }

    new_definition = service.register_convergence_kpoint_definition(
        doc,
        input_structure_id=host.id,
        parameters={
            "name_prefix": "kconv",
            "sweep_parameter": "kpoint_mp_grid",
            "sweep_values": [[2, 2, 2], [3, 3, 3]],
            "shared_params": {"task": "SINGLEPOINT"},
            "overrides": [],
        },
        output_directory=doc.project_root / "files" / "convergence_kpoint",
    )
    doc.ui_state[window._ACTIVE_KPOINT_DEFINITION_KEY] = str(new_definition.id)
    # Saved by an older build, which copied the binding on every read; opening it adds it.
    service.save_project(doc)
    doc = service.load_project(doc.project_root)
    window._document = doc
    new_definition = doc.calculations[new_definition.id]

    states = window._kpoint_convergence_controller.build_states()

    assert states[(2, 2, 2)].status == "running"
    assert states[(2, 2, 2)].job_id == running_job.id
    assert new_definition.parameters["job_ids_by_grid"]["2x2x2"] == str(running_job.id)
    window.close()


def test_kpoint_deleted_grid_does_not_reinherit_stale_status(main_window, tmp_path: Path) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "kpoint_deleted_stale.mufinder", "KPointDeletedStale")
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    window._document = doc

    old_definition = service.register_convergence_kpoint_definition(
        doc,
        input_structure_id=host.id,
        parameters={
            "name_prefix": "kconv",
            "sweep_parameter": "kpoint_mp_grid",
            "sweep_values": [[2, 2, 2]],
            "shared_params": {"task": "SINGLEPOINT"},
            "overrides": [],
        },
        output_directory=doc.project_root / "files" / "convergence_kpoint",
    )
    running_job = service.add_job(
        doc,
        label="kconv_kgrid_2x2x2",
        workflow_stage=WorkflowStage.CONVERGENCE_KPOINT,
        calc_type="castep_convergence_kpoint",
    )
    running_job.status = JobStatus.ACTIVE
    running_job.activity = JobActivity.RUNNING
    old_definition.parameters["job_ids_by_grid"] = {"2x2x2": str(running_job.id)}

    active_definition = service.register_convergence_kpoint_definition(
        doc,
        input_structure_id=host.id,
        parameters={
            "name_prefix": "kconv",
            "sweep_parameter": "kpoint_mp_grid",
            "sweep_values": [[2, 2, 2]],
            "shared_params": {"task": "SINGLEPOINT"},
            "overrides": [],
        },
        output_directory=doc.project_root / "files" / "convergence_kpoint",
    )
    doc.ui_state[window._ACTIVE_KPOINT_DEFINITION_KEY] = str(active_definition.id)

    window._kpoint_convergence_view.remove_grid_requested.emit([(2, 2, 2)], 0)

    new_definition = service.register_convergence_kpoint_definition(
        doc,
        input_structure_id=host.id,
        parameters={
            "name_prefix": "kconv",
            "sweep_parameter": "kpoint_mp_grid",
            "sweep_values": [[2, 2, 2]],
            "shared_params": {"task": "SINGLEPOINT"},
            "overrides": [],
        },
        output_directory=doc.project_root / "files" / "convergence_kpoint",
    )
    doc.ui_state[window._ACTIVE_KPOINT_DEFINITION_KEY] = str(new_definition.id)

    states = window._kpoint_convergence_controller.build_states()

    # Only the sweep on show loses the row; an older definition keeps what it had.
    assert states[(2, 2, 2)].status == "ready"
    assert new_definition.parameters.get("job_ids_by_grid", {}) == {}
    assert old_definition.parameters["job_ids_by_grid"] == {"2x2x2": str(running_job.id)}
    window.close()


def test_main_window_submit_from_kpoint_dedupes_existing_ready_jobs(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "kpoint_submit_dedupe.mufinder", "KPointSubmitDedupe")
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id

    label_a = convergence_job_name("kconv", (2, 2, 2), sweep_parameter="kpoint_mp_grid")
    label_b = convergence_job_name("kconv", (3, 3, 2), sweep_parameter="kpoint_mp_grid")
    job_a = service.add_job(
        doc,
        label=label_a,
        workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_KPOINT,
        calc_type="castep_convergence_kpoint",
    )
    job_b = service.add_job(
        doc,
        label=label_b,
        workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_KPOINT,
        calc_type="castep_convergence_kpoint",
    )
    job_a.status = JobStatus.DEFINED
    job_b.status = JobStatus.DEFINED

    service.register_convergence_kpoint_definition(
        doc,
        input_structure_id=host.id,
        parameters={
            "name_prefix": "kconv",
            "sweep_parameter": "kpoint_mp_grid",
            "sweep_values": [[2, 2, 2], [3, 3, 2]],
            "shared_params": {"task": "SINGLEPOINT"},
            "overrides": [],
        },
        output_directory=doc.project_root / "files" / "convergence_kpoint",
        job_ids_by_grid={
            main_window_module.MainWindow._grid_key((2, 2, 2)): str(job_a.id),
            main_window_module.MainWindow._grid_key((3, 3, 2)): str(job_b.id),
        },
    )
    window._document = doc

    submitted_ids: list[list[object]] = []
    monkeypatch.setattr(
        window._jobs,
        "submit_jobs_locally",
        lambda jobs, **_kwargs: submitted_ids.append([job.id for job in jobs]),
    )

    window._kpoint_convergence_controller.submit([(2, 2, 2), (2, 2, 2), (3, 3, 2)], target="local")

    assert submitted_ids == [[job_a.id, job_b.id]]
    window.close()


def test_main_window_remove_kpoint_grids_without_document_delegates_to_widget(
    main_window, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window

    removed: list[list[tuple[int, int, int]]] = []
    monkeypatch.setattr(
        window._kpoint_convergence_view, "remove_keys", lambda grids: removed.append(list(grids))
    )

    window._kpoint_convergence_view.remove_grid_requested.emit([(2, 2, 2)], 0)

    assert removed == [[(2, 2, 2)]]
    window.close()


def test_main_window_remove_kpoint_grids_updates_definition_configuration(
    main_window, tmp_path: Path
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "kpoint_remove_rows.mufinder", "KPointRemoveRows")
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    definition = service.register_convergence_kpoint_definition(
        doc,
        input_structure_id=host.id,
        parameters={
            "name_prefix": "kconv",
            "sweep_parameter": "kpoint_mp_grid",
            "sweep_values": [[2, 2, 2], [3, 3, 2]],
            "shared_params": {"task": "SINGLEPOINT"},
            "overrides": [],
        },
        output_directory=doc.project_root / "files" / "convergence_kpoint",
        job_ids_by_grid={"2x2x2": "a", "3x3x2": "b"},
    )
    doc.ui_state[window._ACTIVE_KPOINT_DEFINITION_KEY] = str(definition.id)
    doc.ui_state["kpoint_convergence_form"] = {
        "name_prefix": "kconv",
        "kpoint_grids": [[2, 2, 2], [3, 3, 2]],
    }

    window._document = doc
    window._refresh_ui_after_project_change()

    window._kpoint_convergence_view.remove_grid_requested.emit([(2, 2, 2)], 0)

    configuration = definition.parameters["configuration"]
    assert configuration["sweep_values"] == [[3, 3, 2]]
    assert definition.parameters["job_ids_by_grid"] == {"3x3x2": "b"}
    assert window._kpoint_convergence_view._table.rowCount() == 1
    assert (
        window._kpoint_convergence_view._table.item(
            0, window._kpoint_convergence_view._KEY_COLUMN
        ).text()
        == "3 x 3 x 2"
    )
    window.close()


def _kpoint_adopt_window(window, tmp_path: Path):
    service = ProjectService()
    doc = service.create_project(tmp_path / "kpoint_adopt_default.mufinder", "KPointAdoptDefault")
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    definition = service.register_convergence_kpoint_definition(
        doc,
        input_structure_id=host.id,
        parameters={
            "name_prefix": "kconv",
            "sweep_parameter": "kpoint_mp_grid",
            "sweep_values": [[2, 2, 2]],
            "shared_params": {"task": "SINGLEPOINT"},
            "overrides": [],
        },
        output_directory=doc.project_root / "files" / "convergence_kpoint",
    )
    doc.ui_state[window._ACTIVE_KPOINT_DEFINITION_KEY] = str(definition.id)
    doc.ui_state[KPOINT_EXAMINER_STATE_KEY] = {
        "plot_data": {
            "cutoffs": [8.0, 27.0],
            "energies": [-10.0, -10.01],
            "forces": [0.10, 0.04],
            "energy_threshold": 0.001,
            "force_threshold": 0.05,
        }
    }
    window._document = doc
    window._refresh_ui_after_project_change()
    return doc, host


def test_main_window_kpoint_examine_button_opens_the_examiner_and_adopts_through_it(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    doc, host = _kpoint_adopt_window(window, tmp_path)
    states = {
        (2, 2, 2): main_window_module.SweepPointRunState(
            status="completed", total_energy=-10.0, max_force=0.2
        ),
    }
    monkeypatch.setattr(window._kpoint_convergence_controller, "build_states", lambda: states)
    dialogs: list[SimpleNamespace] = []

    class _FakeDialog:
        def __init__(self, points, **kwargs) -> None:
            self.record = SimpleNamespace(points=points, kwargs=kwargs, adopted=[], opened=False)
            dialogs.append(self.record)
            self.default_adopted = SimpleNamespace(connect=self.record.adopted.append)
            self.state_changed = SimpleNamespace(connect=lambda _callback: None)

        def exec(self) -> int:
            self.record.opened = True
            return 0

        def state_snapshot(self) -> dict[str, object]:
            return {"cached": True}

    monkeypatch.setattr(main_window_module, "ConvergenceExaminerDialog", _FakeDialog)

    window._kpoint_convergence_view.examine_requested.emit()

    (dialog,) = dialogs
    assert dialog.points == {8.0: states[(2, 2, 2)]}
    initial_state = dialog.kwargs.pop("initial_state")
    assert initial_state["plot_data"]["cutoffs"] == [8.0, 27.0]
    assert dialog.kwargs == {
        "num_atoms": 1,
        "sweep_kind": "kpoint",
        "point_grids": {8.0: (2, 2, 2)},
        "lattice_vectors": host.lattice_vectors,
        "notes": [],
        "differing_parameters": (),
        "parent": window,
    }
    assert dialog.opened is True
    assert doc.ui_state[KPOINT_EXAMINER_STATE_KEY] == {
        "cached": True,
        "sweep_id": str(window._kpoint_convergence_controller.active_definition().id),
    }

    (adopted,) = dialog.adopted
    adopted((2, 2, 2), "converged", 0.001, 0.05, None)
    assert doc.project.recommended_kpoint_grid == (2, 2, 2)
    assert window.statusBar().currentMessage() == "Project default k-point grid set to 2x2x2"
    window.close()


def test_main_window_adopted_kpoint_grid_refreshes_the_window(main_window, tmp_path: Path) -> None:
    window = main_window
    doc, _host = _kpoint_adopt_window(window, tmp_path)
    select_route(window, "convergence_kpoint")
    assert window._main_stack.currentWidget() is window._kpoint_convergence_view

    window._kpoint_convergence_controller.adopt(
        (2, 2, 2), "converged", 0.001, 0.05, point_grids={8.0: (2, 2, 2)}
    )

    for strip in window._project_defaults_strips():
        assert strip.summary().kpoint_grid == (2, 2, 2)
        assert strip._kpoint_value.text() == "2 x 2 x 2"
    assert window._convergence_overview_view._kpoint_card._plot._placeholder.isHidden() is True
    loaded = ProjectService().load_project(doc.project_root)
    assert loaded.project.recommended_kpoint_grid == (2, 2, 2)
    assert CONVERGENCE_OVERVIEW_SNAPSHOTS_KEY in loaded.ui_state
    assert "2x2x2" in window.statusBar().currentMessage()
    assert window._main_stack.currentWidget() is window._kpoint_convergence_view
    window.close()


def _saved_kpoint_project(
    tmp_path: Path,
    name: str,
    *,
    cutoff: float | None = None,
    grids: tuple[tuple[int, int, int], ...] = ((2, 2, 2),),
    configured: Mapping[tuple[int, int, int], Mapping[str, object]] | None = None,
) -> Path:
    """A saved project whose K-Point page lists ``grids``, none run.

    With ``cutoff``, the project has that default cutoff. ``configured`` gives
    a grid's saved row parameters, as its dialog stored them; the other grids
    were never configured.
    """

    service, doc, host = project_with_host(tmp_path, name)
    if cutoff is not None:
        service.set_recommended_cutoff(doc, cutoff, method="manual", cell_id=str(host.id))
    doc.ui_state["kpoint_convergence_form"] = {
        "name_prefix": "Sweep 1",
        "kpoint_grids": [list(grid) for grid in grids],
        "kpoint_parameter_rows": [
            {"grid": list(grid), "params": dict(params), "added_advanced": []}
            for grid, params in (configured or {}).items()
        ],
    }
    service.save_project(doc)
    return doc.project_root


def _run_grid(window, grid: tuple[int, int, int], monkeypatch) -> str:
    """Run the row of ``grid`` with Run Selected Locally and return its ``.param``."""

    job, param = run_row(window, sweep_page(window, "kpoint"), grid, monkeypatch)
    assert job.label.endswith(f"kgrid_{grid[0]}x{grid[1]}x{grid[2]}"), job.label
    return param


def test_clearing_the_project_cutoff_gives_unconfigured_kpoint_rows_basis_precision_again(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    assert window.open_project(
        _saved_kpoint_project(tmp_path, "KPointBasis", grids=((2, 2, 2), (3, 3, 3)))
    )
    strip = window._kpoint_convergence_view.project_defaults_strip

    # As when a cutoff is typed into, then cleared from, the page's Project Defaults.
    strip.cutoff_energy_change_requested.emit(500.0)
    with_cutoff = _run_grid(window, (2, 2, 2), monkeypatch)
    strip.cutoff_energy_change_requested.emit(None)
    assert window._document.project.recommended_cutoff_energy is None
    cleared = _run_grid(window, (3, 3, 3), monkeypatch)

    assert "CUT_OFF_ENERGY : 500 eV" in with_cutoff
    assert "BASIS_PRECISION" not in with_cutoff
    assert "BASIS_PRECISION : FINE" in cleared
    assert "CUT_OFF_ENERGY" not in cleared


def test_opening_a_project_without_a_cutoff_gives_kpoint_rows_basis_precision_again(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    assert window.open_project(_saved_kpoint_project(tmp_path, "WithCutoff", cutoff=500.0))
    with_cutoff = _run_grid(window, (2, 2, 2), monkeypatch)

    assert window.open_project(_saved_kpoint_project(tmp_path, "WithoutCutoff"))
    without_cutoff = _run_grid(window, (2, 2, 2), monkeypatch)

    assert "CUT_OFF_ENERGY : 500 eV" in with_cutoff
    assert "BASIS_PRECISION" not in with_cutoff
    assert "BASIS_PRECISION : FINE" in without_cutoff
    assert "CUT_OFF_ENERGY" not in without_cutoff


# A K-Point row's parameters as its dialog stores them, accepted with nothing
# changed but the basis. With ``FINE`` they are the page's own defaults while
# no project cutoff is set; with 500 eV, the defaults under a 500 eV cutoff.
_ROW_DEFAULTS: dict[str, object] = {
    "task": "SINGLEPOINT",
    "elec_energy_tol": {"value": 1e-06, "unit": "eV"},
    "xc_functional": "LDA",
    "max_scf_cycles": 100,
    "calculate_stress": False,
    "symmetry_generate": True,
}
_ROW_AT_FINE = {**_ROW_DEFAULTS, "basis_precision": "FINE"}
_ROW_AT_500_EV = {**_ROW_DEFAULTS, "cut_off_energy": {"value": 500.0, "unit": "eV"}}


def _open_after(window, tmp_path: Path, previous: str) -> None:
    """Open, in ``window``, the project ``previous`` names ("fresh" opens none).

    It is saved under ``tmp_path`` the first time and opened from there after.
    """

    if previous == "fresh":
        return
    name, cutoff = {"no cutoff": ("PreviousNoCutoff", None), "500 eV": ("Previous500", 500.0)}[
        previous
    ]
    saved = tmp_path / f"{name}.mufinder"
    if not saved.exists():
        saved = _saved_kpoint_project(tmp_path, name, cutoff=cutoff)
    assert window.open_project(saved)


_PREVIOUS = ("fresh", "no cutoff", "500 eV")


@pytest.mark.parametrize("previous", _PREVIOUS)
def test_a_kpoint_row_configured_with_fine_reopens_with_fine_in_a_cutoff_project(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, previous: str
) -> None:
    window = main_window
    _open_after(window, tmp_path, previous)
    assert window.open_project(
        _saved_kpoint_project(
            tmp_path, "ConfiguredFine", cutoff=500.0, configured={(2, 2, 2): _ROW_AT_FINE}
        )
    )

    param = _run_grid(window, (2, 2, 2), monkeypatch)

    assert "BASIS_PRECISION : FINE" in param
    assert "CUT_OFF_ENERGY" not in param


@pytest.mark.parametrize("previous", _PREVIOUS)
def test_a_kpoint_row_configured_at_500_ev_reopens_at_500_ev_in_a_project_without_a_cutoff(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, previous: str
) -> None:
    window = main_window
    _open_after(window, tmp_path, previous)
    assert window.open_project(
        _saved_kpoint_project(tmp_path, "Configured500", configured={(2, 2, 2): _ROW_AT_500_EV})
    )

    param = _run_grid(window, (2, 2, 2), monkeypatch)

    assert "CUT_OFF_ENERGY : 500 eV" in param
    assert "BASIS_PRECISION" not in param


@pytest.mark.parametrize("previous", _PREVIOUS)
def test_a_kpoint_row_saved_unconfigured_follows_the_opened_projects_defaults(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, previous: str
) -> None:
    window = main_window
    _open_after(window, tmp_path, previous)
    assert window.open_project(
        _saved_kpoint_project(
            tmp_path,
            "Unconfigured",
            cutoff=500.0,
            grids=((2, 2, 2), (3, 3, 3), (4, 4, 4)),
            configured={(2, 2, 2): _ROW_AT_FINE},
        )
    )

    at_500 = _run_grid(window, (3, 3, 3), monkeypatch)
    # As when the cutoff is changed on the page's Project Defaults strip.
    window._kpoint_convergence_view.project_defaults_strip.cutoff_energy_change_requested.emit(
        600.0
    )
    at_600 = _run_grid(window, (4, 4, 4), monkeypatch)
    configured = _run_grid(window, (2, 2, 2), monkeypatch)

    assert "CUT_OFF_ENERGY : 500 eV" in at_500
    assert "BASIS_PRECISION" not in at_500
    assert "CUT_OFF_ENERGY : 600 eV" in at_600
    assert "BASIS_PRECISION" not in at_600
    assert "BASIS_PRECISION : FINE" in configured
    assert "CUT_OFF_ENERGY" not in configured


@pytest.mark.parametrize("previous", _PREVIOUS)
@pytest.mark.parametrize(
    ("cutoff", "shared", "new_cutoff"),
    [(None, _ROW_AT_FINE, 500.0), (500.0, _ROW_AT_500_EV, 600.0)],
    ids=["no cutoff", "500 eV"],
)
def test_kpoint_rows_a_sweep_saved_without_rows_recovers_follow_the_defaults(
    main_window,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    previous: str,
    cutoff: float | None,
    shared: Mapping[str, object],
    new_cutoff: float,
) -> None:
    """With no saved rows, the sweep's definition lists every grid with parameters;
    a grid whose parameters equal the opened project's defaults uses the defaults,
    after a save and a reopen too."""

    service, doc, host = project_with_host(tmp_path, "FromDefinition")
    if cutoff is not None:
        service.set_recommended_cutoff(doc, cutoff, method="manual", cell_id=str(host.id))
    definition = service.register_convergence_kpoint_definition(
        doc,
        input_structure_id=host.id,
        parameters={
            "name_prefix": "Sweep 1",
            "sweep_parameter": "kpoint_mp_grid",
            "sweep_values": [[2, 2, 2], [3, 3, 3]],
            "shared_params": dict(shared),
            "overrides": [],
        },
        output_directory=doc.project_root / "files" / "convergence_kpoint",
    )
    doc.ui_state[main_window_module.MainWindow._ACTIVE_KPOINT_DEFINITION_KEY] = str(definition.id)
    service.save_project(doc)

    window = main_window
    _open_after(window, tmp_path, previous)
    assert window.open_project(doc.project_root)
    strip = window._kpoint_convergence_view.project_defaults_strip
    # As when a cutoff is typed into the page's Project Defaults, which saves
    # the project with the page's rows.
    strip.cutoff_energy_change_requested.emit(new_cutoff)
    first = _run_grid(window, (2, 2, 2), monkeypatch)
    strip.cutoff_energy_change_requested.emit(cutoff)
    # The rows as the page saved them, reopened; a third cutoff, so a row
    # pinned to a cutoff it saw before cannot pass.
    _open_after(window, tmp_path, previous)
    assert window.open_project(doc.project_root)
    strip.cutoff_energy_change_requested.emit(new_cutoff + 100.0)
    reopened = _run_grid(window, (3, 3, 3), monkeypatch)

    assert f"CUT_OFF_ENERGY : {new_cutoff:g} eV" in first
    assert f"CUT_OFF_ENERGY : {new_cutoff + 100.0:g} eV" in reopened
    assert "BASIS_PRECISION" not in first + reopened


@pytest.mark.parametrize("previous", _PREVIOUS)
def test_a_kpoint_row_configured_to_equal_its_projects_defaults_stays_configured(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, previous: str
) -> None:
    """A row configured at 500 eV in a project whose default cutoff is also 500 eV
    (set after the row was configured) keeps 500 eV when the default changes."""

    window = main_window
    _open_after(window, tmp_path, previous)
    assert window.open_project(
        _saved_kpoint_project(
            tmp_path,
            "ConfiguredAsDefault",
            cutoff=500.0,
            grids=((2, 2, 2), (3, 3, 3)),
            configured={(2, 2, 2): _ROW_AT_500_EV},
        )
    )
    # As when the cutoff is changed on the page's Project Defaults strip.
    window._kpoint_convergence_view.project_defaults_strip.cutoff_energy_change_requested.emit(
        600.0
    )

    configured = _run_grid(window, (2, 2, 2), monkeypatch)
    unconfigured = _run_grid(window, (3, 3, 3), monkeypatch)

    assert "CUT_OFF_ENERGY : 500 eV" in configured
    assert "CUT_OFF_ENERGY : 600 eV" in unconfigured
    assert "BASIS_PRECISION" not in configured + unconfigured
