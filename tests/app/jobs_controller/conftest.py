"""Shared standalone ``JobsController`` harness helpers for ``tests/app/jobs_controller/``."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import pytest
from PySide6.QtWidgets import QMessageBox

from mufinder.app.convergence_pages import bind_sweep_page
from mufinder.app.convergence_widget import CutoffConvergenceWidget
from mufinder.app.kpoint_convergence_widget import KPointConvergenceWidget
from mufinder.app.muon_relaxation_widget import MuonRelaxationWidget
from mufinder.app.relaxation_widget import PristineRelaxationWidget
from mufinder.app.workflow_controllers.muon_relaxation import MuonRelaxationController
from mufinder.app.workflow_controllers.pristine_relaxation import PristineRelaxationController
from mufinder.app.workflow_controllers.quantum_corrections import (
    QuantumCorrectionsController,
    QuantumCorrectionsDeps,
)
from mufinder.app.workflow_parameters import structure_species_options
from tests.support.controllers import RecordingSweepWindow, stub_muon_deps, stub_relaxation_deps
from tests.support.jobs_controller import StandaloneJobsHarness, standalone_jobs_controller

WorkflowKind = Literal["pristine", "muon", "cutoff", "kpoint", "quantum"]


class _MinimalQuantumView:
    """Minimal stand-in for ``QuantumCorrectionsWidget`` on a standalone jobs harness."""

    def __init__(self) -> None:
        self.sources: list[list[object]] = []

    def set_sources(self, rows) -> None:
        self.sources.append(list(rows))

    def window(self) -> None:
        return None


@pytest.fixture
def jobs_harness(qapp, tmp_path: Path) -> StandaloneJobsHarness:
    return standalone_jobs_controller(tmp_path, create_document=False)


def attach_workflow(harness: StandaloneJobsHarness, kind: WorkflowKind) -> None:
    """Attach one workflow widget + controller to ``harness`` with project-change refresh."""

    ctx = harness.workflow_context()
    if kind == "pristine":
        view: object = PristineRelaxationWidget()
        controller: object = PristineRelaxationController(
            view=view, context=ctx, deps=stub_relaxation_deps()
        )
        harness._pristine_relaxation_view = view  # type: ignore[attr-defined]
        harness._pristine_relaxation_controller = controller  # type: ignore[attr-defined]
        harness._ACTIVE_PRISTINE_RELAXATION_DEFINITION_KEY = (  # type: ignore[attr-defined]
            PristineRelaxationController.active_key
        )
        view.set_row_remover(controller)
        view.configure_requested.connect(controller.configure)
        view.form_state_changed.connect(controller.store_form_state)
        view.submit_local_requested.connect(
            lambda keys: controller.submit(list(keys), target="local")
        )
        view.submit_cluster_requested.connect(
            lambda keys: controller.submit(list(keys), target="cluster")
        )
    elif kind == "muon":
        view = MuonRelaxationWidget()
        controller = MuonRelaxationController(
            view=view, context=ctx, deps=stub_muon_deps(dialog_parent=lambda: harness)
        )
        harness._muon_relaxation_view = view  # type: ignore[attr-defined]
        harness._muon_relaxation_controller = controller  # type: ignore[attr-defined]
        harness._ACTIVE_MUON_RELAXATION_DEFINITION_KEY = (  # type: ignore[attr-defined]
            MuonRelaxationController.active_key
        )
        view.set_row_remover(controller)
        view.configure_requested.connect(controller.configure)
        view.form_state_changed.connect(controller.store_form_state)
        view.submit_local_requested.connect(
            lambda keys: controller.submit(list(keys), target="local")
        )
        view.submit_cluster_requested.connect(
            lambda keys: controller.submit(list(keys), target="cluster")
        )
    elif kind == "cutoff":
        view = CutoffConvergenceWidget()
        sweep_client = RecordingSweepWindow()
        controller = bind_sweep_page(view, ctx, shutting_down=lambda: False, **sweep_client.deps())
        harness._convergence_view = view  # type: ignore[attr-defined]
        harness._convergence_controller = controller  # type: ignore[attr-defined]
    elif kind == "kpoint":
        view = KPointConvergenceWidget()
        sweep_client = RecordingSweepWindow()
        controller = bind_sweep_page(view, ctx, shutting_down=lambda: False, **sweep_client.deps())
        harness._kpoint_convergence_view = view  # type: ignore[attr-defined]
        harness._kpoint_convergence_controller = controller  # type: ignore[attr-defined]
    elif kind == "quantum":
        view = _MinimalQuantumView()
        deps = QuantumCorrectionsDeps(
            handle_structure_host_mismatch=lambda _mismatch: True,
            handle_site_host_mismatch=lambda _mismatch: True,
            show_page=lambda _route: None,
            show_warning=lambda title, text: QMessageBox.warning(harness, title, text),
        )
        controller = QuantumCorrectionsController(ctx, deps, view)
        harness._quantum_corrections_view = view  # type: ignore[attr-defined]
        harness._quantum_corrections_controller = controller  # type: ignore[attr-defined]
    else:
        raise ValueError(kind)

    harness._workflow_controllers.append(controller)  # type: ignore[arg-type]
    attached: list[tuple[object, object]] = getattr(harness, "_attached_workflows", [])
    attached.append((view, controller))
    harness._attached_workflows = attached  # type: ignore[attr-defined]

    def _refresh_ui_after_project_change() -> None:
        current = harness._document
        if current is None:
            return
        structure = harness.service.active_host_structure(current)
        project = current.project
        for attached_view, attached_controller in attached:
            if hasattr(attached_view, "set_parameter_species_options"):
                attached_view.set_parameter_species_options(structure_species_options(structure))
            if hasattr(attached_view, "set_host_lattice"):
                attached_view.set_host_lattice(
                    None if structure is None else [list(row) for row in structure.lattice_vectors]
                )
            if hasattr(attached_view, "set_host_structure"):
                attached_view.set_host_structure(structure)
            if hasattr(attached_view, "set_project_defaults"):
                attached_view.set_project_defaults(
                    cutoff_energy=project.recommended_cutoff_energy,
                    kpoint_grid=project.recommended_kpoint_grid,
                    kpoint_reference_lattice=project.recommended_kpoint_lattice,
                    xc_functional=project.recommended_xc_functional,
                )
            if hasattr(attached_controller, "restore_view"):
                attached_controller.restore_view()
                attached_controller.refresh_simulation_cell()
            elif hasattr(attached_view, "set_form_state"):
                attached_view.set_form_state(
                    current.ui_state.get(attached_controller.form_state_key, {})
                )
            attached_controller.refresh_view()
        harness._refresh_jobs_table()

    harness._refresh_ui_after_project_change = _refresh_ui_after_project_change  # type: ignore[attr-defined]
