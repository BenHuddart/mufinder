"""Smoke tests for main window wiring and route changes."""

from __future__ import annotations

from mufinder.services.job_monitoring import job_status_word
from collections.abc import Callable, Iterator
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QPixmap
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDockWidget,
    QFrame,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QTabWidget,
    QToolButton,
)

import mufinder.services.magnetic_field_calculation as magnetic_field_calculation_module
import mufinder.app.cluster_controller as cluster_controller_module
import mufinder.app.main_window as main_window_module
import mufinder.app.jobs_controller as jobs_controller_module
import mufinder.app.workflow_controllers.quantum_corrections as quantum_controller_module
import mufinder.app.workflow_controllers.energy_barriers as energy_barriers_controller_module
import mufinder.services.job_artifacts as job_artifacts_module
import mufinder.castep_io.schema as schema_module
from mufinder.app.main_window import MainWindow
from mufinder.app.page_layout import PageStack
from mufinder.app.project_navigator import PROJECT_HOME_ROUTE
from tests.support.main_window import answer_new_project, select_route
from tests.support.muon_sites import add_relaxed_muon_site, choose_page_sites
from mufinder.app.workflow_dialogs import QuantumCorrectionsConfigDialog
from mufinder.castep_io.types import ValueWithUnit
from mufinder.castep_io.ts_parser import TransitionStateImage, TransitionStatePath
from mufinder.app.param_dialog import ParameterDialog
from mufinder.domain.charge_states import MUON_RELAXATION_CALC_TYPES
from mufinder.domain.enums import EndReason, JobActivity, JobStatus, WorkflowStage
from mufinder.domain.models import (
    CalculationDefinition,
    CalculationRun,
    ComparisonTable,
    Job,
    MuonSite,
    Result,
    Structure,
)
from mufinder.workflow.energy_barriers import (
    NUDGED_ELASTIC_BAND_CALC_TYPE,
    TRANSITION_STATE_SEARCH_CALC_TYPE,
)
from mufinder.workflow.quantum import QUANTUM_PHONON_CALC_TYPE
from mufinder.science.magnetic_structure import (
    AtomSelector,
    MagneticStructureModel,
    build_collinear_component,
)
from mufinder.services.magnetic_field_results import (
    MAGNETIC_FIELD_RESULT_TYPE,
    magnetic_field_results,
)
from mufinder.persistence import json_store
from mufinder.persistence.json_store import ProjectStore
from mufinder.services.project_service import ProjectService
from mufinder.services.project_summary import StageStatus, summarize_project
from mufinder.services.source_candidates import (
    energy_barrier_generated_sources,
    quantum_source_relative_energies,
)
from mufinder.domain.cluster import ClusterConfig
from mufinder.services.cluster_runner import CheckTarget, ClusterJobRunner
from mufinder.services.cluster_submission_planner import ClusterSubmissionPlan
from mufinder.services.job_execution_controller import ClusterJobSubmission
from tests.support.cluster_ssh import FakeSSH
from tests.support.dashboard import row_actions


PHONON_TEXT = """ BEGIN header
 Number of ions         2
 Number of branches     6
 Number of wavevectors  1
 Frequencies in         cm-1
 Unit cell vectors (A)
    1.000000    0.000000    0.000000
    0.000000    1.000000    0.000000
    0.000000    0.000000    1.000000
 Fractional Co-ordinates
     1     0.000000    0.000000    0.000000   N        14.006740
     2     0.500000    0.500000    0.500000   H:mu      0.113429
 END header
     q-pt=    1    0.000000  0.000000  0.000000      1.0000000000
       1     100.000000
       2     400.000000
       3     900.000000
       4    1600.000000
       5    2500.000000
       6    3600.000000
                        Phonon Eigenvectors
Mode Ion                X                                   Y                                   Z
   1   1  0.408248000000  0.000000000000      0.408248000000  0.000000000000      0.408248000000  0.000000000000
   1   2  0.408248000000  0.000000000000      0.408248000000  0.000000000000      0.408248000000  0.000000000000
   2   1 -0.336650000000  0.000000000000      0.019803000000  0.000000000000      0.138621000000  0.000000000000
   2   2 -0.693103000000  0.000000000000      0.376256000000  0.000000000000      0.495074000000  0.000000000000
   3   1 -0.080432200000  0.000000000000     -0.350117000000  0.000000000000      0.230257000000  0.000000000000
   3   2  0.189252000000  0.000000000000     -0.619801000000  0.000000000000      0.630841000000  0.000000000000
   4   1 -0.501570000000  0.000000000000     -0.324961000000  0.000000000000     -0.339089000000  0.000000000000
   4   2  0.536891000000  0.000000000000      0.459183000000  0.000000000000      0.169545000000  0.000000000000
   5   1  0.583042000000  0.000000000000     -0.144467000000  0.000000000000     -0.701203000000  0.000000000000
   5   2 -0.145760000000  0.000000000000      0.057786700000  0.000000000000      0.350601000000  0.000000000000
   6   1 -0.349315000000  0.000000000000      0.764127000000  0.000000000000     -0.392979000000  0.000000000000
   6   2  0.087328800000  0.000000000000     -0.305651000000  0.000000000000      0.196490000000  0.000000000000
"""


def _add_transition_state_search_set_definition(
    doc,
    *,
    input_structure_ids: list,
    input_site_ids: list,
    parameters: dict,
) -> CalculationDefinition:
    """Store an Energy Barriers source definition as a saved project holds it."""

    definition = CalculationDefinition(
        workflow_stage=WorkflowStage.ENERGY_BARRIERS,
        calc_type="castep_transition_state_search_set",
        parameters={
            "configuration": parameters,
            "output_directory": "files/energy_barriers",
            "job_ids_by_label": {},
        },
        input_structure_ids=list(input_structure_ids),
        input_site_ids=list(input_site_ids),
    )
    doc.calculations[definition.id] = definition
    return definition


def _magnetic_model(label: str) -> MagneticStructureModel:
    return MagneticStructureModel(
        components=(
            build_collinear_component(
                label=label,
                selector=AtomSelector.indices([0]),
                q_coeff=(0.0, 0.0, 0.0),
                moment=(0.0, 0.0, 1.0),
                component_id=label.casefold().replace(" ", "_"),
            ),
        )
    )


def test_pages_are_built_in_the_attached_stack(qapp, monkeypatch) -> None:
    """Attaching a filled stack or a finished page restyles all its children."""
    initial_parents = {}
    add_widget = PageStack.addWidget

    def record_parents(stack, page):
        initial_parents[page] = (page.parentWidget(), stack.window())
        return add_widget(stack, page)

    monkeypatch.setattr(PageStack, "addWidget", record_parents)
    window = MainWindow()
    stack = window._main_stack
    for index in range(stack.count()):
        page = stack.widget(index)
        assert initial_parents[page] == (stack, window), type(page).__name__


def test_main_window_constructs_and_routes_to_muon_panel(qapp, tmp_path: Path) -> None:
    window = MainWindow()

    service = ProjectService()
    doc = service.create_project(tmp_path / "ui_doc.mufinder", "UI Doc")
    window._document = doc
    window._refresh_ui_after_project_change()

    # Pick the Generation row and check the page switches.
    select_route(window, "muon_candidates")

    assert window._main_stack.currentWidget() is window._muon_generation_view

    # Persist form state callback should mutate project UI state.
    window._site_generation_controller.store_form_state({"method": "random"})
    assert doc.ui_state["muon_generation_form"]["method"] == "random"

    window.close()


def test_main_window_constructs_with_bundled_castep_catalog_fallback(qapp, tmp_path: Path) -> None:
    original_candidate_sources = schema_module._candidate_catalog_sources

    try:
        schema_module._candidate_catalog_sources = lambda: (
            schema_module.CatalogSourceInfo(
                path=tmp_path / "missing.json",
                origin="test_missing",
            ),
        )
        source = schema_module.refresh_keyword_catalog(allow_fallback=True)

        assert source is not None
        assert source.origin == "bundled_starter_catalog"

        window = MainWindow()
        assert window._convergence_view is not None
        assert window._kpoint_convergence_view is not None
        window.close()
    finally:
        schema_module._candidate_catalog_sources = original_candidate_sources
        schema_module.refresh_keyword_catalog(allow_fallback=True)


def test_main_window_routes_to_convergence_panel(qapp, tmp_path: Path) -> None:
    window = MainWindow()

    service = ProjectService()
    doc = service.create_project(tmp_path / "ui_conv_doc.mufinder", "UI Conv")
    window._document = doc
    window._refresh_ui_after_project_change()

    select_route(window, "convergence_cutoff")

    assert window._main_stack.currentWidget() is window._convergence_view
    window.close()


def test_main_window_routes_to_convergence_overview_panel(qapp, tmp_path: Path) -> None:
    window = MainWindow()

    service = ProjectService()
    doc = service.create_project(tmp_path / "ui_conv_overview_doc.mufinder", "UI Conv Overview")
    window._document = doc
    window._refresh_ui_after_project_change()

    select_route(window, "convergence")

    assert window._main_stack.currentWidget() is window._convergence_overview_view
    window.close()


def test_main_window_routes_to_pristine_relaxation_panel(qapp, tmp_path: Path) -> None:
    window = MainWindow()

    service = ProjectService()
    doc = service.create_project(tmp_path / "ui_pristine_doc.mufinder", "UI Pristine")
    window._document = doc
    window._refresh_ui_after_project_change()

    select_route(window, "pristine_relaxation")

    assert window._main_stack.currentWidget() is window._pristine_relaxation_view
    window.close()


def test_main_window_routes_to_muon_relaxation_panel(qapp, tmp_path: Path) -> None:
    window = MainWindow()

    service = ProjectService()
    doc = service.create_project(tmp_path / "ui_muon_relax_doc.mufinder", "UI Muon Relax")
    window._document = doc
    window._refresh_ui_after_project_change()

    select_route(window, "muon_relaxations")

    assert window._main_stack.currentWidget() is window._muon_relaxation_view
    window.close()


def test_main_window_routes_to_magnetic_fields_panel_and_persists_rows(
    qapp, tmp_path: Path
) -> None:
    from mufinder.services.magnetic_field_rows import (
        add_manual_row,
        list_magnetic_field_rows,
    )
    from mufinder.services.magnetic_structures import create_magnetic_structure

    window = MainWindow()
    service = ProjectService()
    doc = service.create_project(tmp_path / "ui_magnetic_doc.mufinder", "UI Magnetic")
    host = Structure(
        label="Fe",
        lattice_vectors=[[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]],
        species=["Fe"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    mag = create_magnetic_structure(doc, name="FM", model=_magnetic_model("Main field").to_json())
    row = add_manual_row(
        doc,
        (0.25, 0.5, 0.75),
        label="Custom site",
        magnetic_structure_id=mag.id,
        contact_nnn=3,
        contact_rcont=4.5,
    )
    window._document = doc
    window._refresh_ui_after_project_change()

    select_route(window, "magnetic_fields")
    assert window._main_stack.currentWidget() is window._magnetic_field_view
    assert window._magnetic_field_view.row_count() == 1
    assert window._magnetic_field_view.row_id_at(0) == row.id

    service.save_project(doc)
    reloaded = service.load_project(doc.project_root)
    reloaded_window = MainWindow()
    reloaded_window._document = reloaded
    reloaded_window._refresh_ui_after_project_change()
    (reloaded_row,) = list_magnetic_field_rows(reloaded)
    assert reloaded_row.label == "Custom site"
    assert reloaded_row.contact_nnn == 3
    assert reloaded_row.contact_rcont == 4.5
    assert reloaded_window._magnetic_field_view.row_count() == 1

    window.close()
    reloaded_window.close()


def test_main_window_persists_magnetic_field_calculation_results(
    qapp, tmp_path: Path, monkeypatch
) -> None:
    from mufinder.services.magnetic_field_rows import (
        MagneticFieldRowStatus,
        add_manual_row,
        magnetic_field_row_owner,
        magnetic_field_row_status,
        update_row,
    )
    from mufinder.services.magnetic_structures import create_magnetic_structure

    window = MainWindow()
    service = ProjectService()
    doc = service.create_project(
        tmp_path / "ui_magnetic_results_doc.mufinder", "UI Magnetic Results"
    )
    host = Structure(
        label="Fe",
        lattice_vectors=[[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]],
        species=["Fe"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    mag = create_magnetic_structure(doc, name="FM", model=_magnetic_model("Main field").to_json())
    row = add_manual_row(
        doc,
        (0.25, 0.25, 0.25),
        label="Custom site",
        magnetic_structure_id=mag.id,
    )

    class _Result:
        site_label = "site 1"
        muon_position = (0.25, 0.25, 0.25)
        total = (0.1, 0.2, 0.3)
        magnitude = float(np.linalg.norm(total))
        distortion = None

        def to_json(self):
            return {
                "site_label": self.site_label,
                "muon_position": list(self.muon_position),
                "total_T": list(self.total),
                "magnitude_T": self.magnitude,
            }

    monkeypatch.setattr(
        magnetic_field_calculation_module,
        "classify_magnetic_model",
        lambda *_args, **_kwargs: "commensurate",
    )
    monkeypatch.setattr(
        magnetic_field_calculation_module,
        "calculate_commensurate_fields",
        lambda *_args, **_kwargs: (_Result(),),
    )

    window._document = doc
    window._refresh_ui_after_project_change()
    window._magnetic_fields_controller.calculate_rows([row.id])

    assert "magnetic_field_form" not in doc.ui_state
    (record,) = magnetic_field_results(doc)
    assert record.result_type == MAGNETIC_FIELD_RESULT_TYPE
    assert record.calculation_run_id is None
    assert record.data["owner"] == magnetic_field_row_owner(row.id)
    assert record.data["kind"] == "commensurate"
    assert record.data["results"][0]["total_T"] == [0.1, 0.2, 0.3]
    assert magnetic_field_row_status(doc, row) == MagneticFieldRowStatus.COMPLETED

    service.save_project(doc)
    reloaded = service.load_project(doc.project_root)
    assert [result.id for result in magnetic_field_results(reloaded)] == [record.id]
    reloaded_window = MainWindow()
    reloaded_window._document = reloaded
    reloaded_window._refresh_ui_after_project_change()

    assert reloaded_window._magnetic_field_view.row_count() == 1
    assert "0.3742" in reloaded_window._magnetic_field_view.table.item(0, 5).text()

    # Editing a row parameter marks it edited while preserving its previous result.
    reloaded_row = reloaded.magnetic_field_rows[row.id]
    update_row(reloaded, reloaded_row.id, contact_nnn=4)
    assert magnetic_field_row_status(reloaded, reloaded_row) == MagneticFieldRowStatus.EDITED

    window.close()
    reloaded_window.close()


def test_main_window_magnetic_field_results_do_not_leak_into_the_next_project(
    qapp, tmp_path: Path
) -> None:
    from mufinder.services.magnetic_field_rows import add_manual_row, store_row_field_result

    window = MainWindow()
    service = ProjectService()
    first = service.create_project(tmp_path / "first.mufinder", "First")
    host = Structure(
        label="Fe",
        lattice_vectors=[[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]],
        species=["Fe"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(first, host)
    row = add_manual_row(first, (0.25, 0.25, 0.25), label="First row")
    store_row_field_result(
        first,
        row.id,
        kind="commensurate",
        results=[{"site_label": "s1", "muon_position": [0.25, 0.25, 0.25], "magnitude_T": 0.4}],
    )
    second = service.create_project(tmp_path / "second.mufinder", "Second")

    window._document = first
    window._refresh_ui_after_project_change()
    assert window._magnetic_field_view.row_count() == 1

    window._document = second
    window._refresh_ui_after_project_change()

    assert window._magnetic_field_view.row_count() == 0
    assert magnetic_field_results(second) == []
    window.close()


def test_main_window_duplicates_renames_and_removes_magnetic_field_row(
    qapp,
    tmp_path: Path,
    monkeypatch,
) -> None:
    from mufinder.app import workflow_table_utils
    from mufinder.services.magnetic_field_rows import (
        add_manual_row,
        list_magnetic_field_rows,
        magnetic_field_row_owner,
        store_row_field_result,
    )

    window = MainWindow()
    service = ProjectService()
    doc = service.create_project(tmp_path / "ui_magnetic_rows_doc.mufinder", "UI Magnetic Rows")
    host = Structure(
        label="Fe",
        lattice_vectors=[[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]],
        species=["Fe"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    row = add_manual_row(doc, (0.25, 0.25, 0.25), label="Helix", contact_nnn=4)
    store_row_field_result(
        doc,
        row.id,
        kind="commensurate",
        results=[{"site_label": "s1", "muon_position": [0.25, 0.25, 0.25], "magnitude_T": 0.374}],
    )
    window._document = doc
    window._refresh_ui_after_project_change()
    window._set_active_route("magnetic_fields")

    window._magnetic_fields_controller.duplicate_row(row.id)
    rows = list_magnetic_field_rows(doc)
    assert len(rows) == 2
    dup = rows[1]
    assert dup.contact_nnn == 4
    assert magnetic_field_results(doc, magnetic_field_row_owner(dup.id)) == []

    window._magnetic_fields_controller.rename_row(dup.id, "Renamed helix")
    assert dup.label == "Renamed helix"

    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_args, **_kwargs: True)
    window._magnetic_fields_controller.remove_rows([dup.id])
    assert [r.id for r in list_magnetic_field_rows(doc)] == [row.id]
    assert len(magnetic_field_results(doc, magnetic_field_row_owner(row.id))) == 1
    window.close()


def test_main_window_routes_to_quantum_view_and_construction_placeholders(
    qapp, tmp_path: Path
) -> None:
    window = MainWindow()

    service = ProjectService()
    doc = service.create_project(tmp_path / "ui_placeholders_doc.mufinder", "UI Placeholders")
    window._document = doc
    window._refresh_ui_after_project_change()

    select_route(window, "quantum_corrections")

    assert window._main_stack.currentWidget() is window._quantum_corrections_view
    assert window._quantum_corrections_view.accessibleName() == "Quantum Corrections workflow"

    select_route(window, "energy_barriers")

    assert window._main_stack.currentWidget() is window._energy_barriers_view
    assert window._energy_barriers_view.accessibleName() == "Energy Barriers workflow"
    # One page built around the hop: no tabs.
    assert window._energy_barriers_view.findChildren(QTabWidget) == []
    window.close()


def test_main_window_launches_quantum_phonon_analysis_for_result(
    qapp,
    tmp_path: Path,
    monkeypatch,
) -> None:
    window = MainWindow()

    service = ProjectService()
    doc = service.create_project(tmp_path / "quantum_analysis_doc.mufinder", "Quantum Analysis")
    window._document = doc

    phonon_path = doc.project_root / "files" / "quantum_corrections" / "site.phonon"
    phonon_path.parent.mkdir(parents=True, exist_ok=True)
    phonon_path.write_text("phonon", encoding="utf-8")

    job = Job(
        label="quantum_phonon_siteA",
        workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
        calc_type=QUANTUM_PHONON_CALC_TYPE,
        status=JobStatus.COMPLETED,
    )
    run = CalculationRun(job_id=job.id, status=JobStatus.COMPLETED)
    result = Result(
        calculation_run_id=run.id,
        result_type=QUANTUM_PHONON_CALC_TYPE,
        data={"phonon_file": str(phonon_path), "muon_zpe_total_eV": 0.1},
    )
    run.result_id = result.id
    doc.jobs[job.id] = job
    doc.runs[run.id] = run
    doc.results[result.id] = result

    constructed: list[dict[str, object]] = []

    class _Signal:
        def connect(self, _callback) -> None:
            return None

    class _FakeDialog:
        destroyed = _Signal()

        def __init__(self, **kwargs) -> None:
            constructed.append(kwargs)
            self.shown = False

        def isVisible(self) -> bool:
            return self.shown

        def show(self) -> None:
            self.shown = True

        def raise_(self) -> None:
            return None

        def activateWindow(self) -> None:
            return None

    monkeypatch.setattr(quantum_controller_module, "QuantumPhononAnalysisDialog", _FakeDialog)

    controller = window._quantum_corrections_controller
    controller.open_analysis(str(result.id))

    assert len(constructed) == 1
    assert constructed[0]["phonon_path"] == str(phonon_path)
    # This job is bound to no site, so the window falls back on its label.
    assert constructed[0]["site_label"] == "quantum_phonon_siteA"
    assert constructed[0]["result_data"] == result.data
    assert controller.analysis_dialog(result.id).shown is True

    window.close()


def test_main_window_close_tolerates_missing_relaxation_analysis_view(qapp) -> None:
    window = MainWindow()

    delattr(window, "_relaxation_analysis_view")

    window.close()

    assert window._shutting_down is True


@pytest.fixture
def visible_project_window(main_window: MainWindow, tmp_path: Path) -> Iterator[MainWindow]:
    """A shown window with a changed viewer choice, so closing it asks whether to save."""

    main_window._document = ProjectService().create_project(tmp_path / "close.mufinder", "Close")
    main_window._project_service.settle_ui_state(main_window._document)
    main_window._document.ui_state["changed_viewer_choice"] = True
    main_window.show()
    yield main_window
    # The Qt clean-up closes every window once the conftest stubs are gone, so a test
    # that failed with this window still open must not leave it a real prompt to show.
    main_window.hide()


def _fail_project_writes(monkeypatch: pytest.MonkeyPatch, exc: Exception) -> None:
    def _raise(*_args, **_kwargs) -> None:
        raise exc

    monkeypatch.setattr(ProjectStore, "write_json", _raise)


def _record_critical_messages(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    messages: list[tuple[str, str]] = []
    monkeypatch.setattr(
        main_window_module.QMessageBox,
        "critical",
        lambda _parent, title, text: messages.append((title, text)),
    )
    return messages


@pytest.mark.parametrize(
    "error",
    [
        OSError(28, "No space left on device"),
        PermissionError(13, "Permission denied"),
        ValueError("Project integrity check failed"),
    ],
    ids=["full-disk", "read-only-folder", "integrity-check"],
)
def test_failed_save_on_close_keeps_the_window_open_and_asks_again(
    visible_project_window: MainWindow,
    monkeypatch: pytest.MonkeyPatch,
    answered_choices: list[dict[str, object]],
    error: Exception,
) -> None:
    window = visible_project_window
    messages = _record_critical_messages(monkeypatch)
    _fail_project_writes(monkeypatch, error)
    window._request_dashboard_flush(failure_message="Job finished, but autosave failed")

    assert window.close() is False

    assert window.isVisible()
    assert messages == [("Save blocked", str(error))]
    assert len(answered_choices) == 1
    # The window stays usable: nothing it runs was left stopped by the close.
    assert window._shutting_down is False
    assert window._jobs.check_timer.isActive()
    assert window._dashboard_flush_pending is False
    assert window.statusBar().currentMessage() == "Job finished, but autosave failed"

    # A later close asks again and, once the save works, saves and closes.
    saved: list[object] = []
    monkeypatch.setattr(
        window._project_service, "save_project", lambda document: saved.append(document)
    )

    assert window.close() is True

    assert len(answered_choices) == 2
    assert saved == [window._document]
    assert window._shutting_down is True


def test_failed_save_on_close_shows_the_reason_and_keeps_the_saved_project(
    visible_project_window: MainWindow,
    monkeypatch: pytest.MonkeyPatch,
    answered_choices: list[dict[str, object]],
) -> None:
    window = visible_project_window
    manifest = window._document.project_root / "project.json"
    earlier = manifest.read_bytes()
    messages = _record_critical_messages(monkeypatch)

    def _no_space(_descriptor: int) -> None:
        raise OSError(28, "No space left on device")

    # The real write path runs up to the failure, unlike _fail_project_writes.
    monkeypatch.setattr(json_store.os, "fsync", _no_space)

    assert window.close() is False

    assert window.isVisible()
    assert [title for title, _text in messages[:1]] == ["Save blocked"]
    assert "No space left on device" in messages[0][1]
    assert manifest.read_bytes() == earlier
    assert len(answered_choices) == 1


def test_failed_save_on_close_leaves_uep_analysis_dialogs_open(
    visible_project_window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = visible_project_window
    _record_critical_messages(monkeypatch)
    _fail_project_writes(monkeypatch, OSError(28, "No space left on device"))
    closed: list[bool] = []
    monkeypatch.setattr(
        window._uep_controller, "close_analysis_dialogs", lambda: closed.append(True)
    )

    assert window.close() is False
    assert closed == []

    monkeypatch.setattr(
        main_window_module.workflow_table_utils, "confirm_choice", lambda *_a, **_k: "discard"
    )
    assert window.close() is True
    assert closed == [True]


def test_dont_save_closes_without_writing_the_project(
    visible_project_window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = visible_project_window
    messages = _record_critical_messages(monkeypatch)
    _fail_project_writes(monkeypatch, OSError(28, "No space left on device"))
    monkeypatch.setattr(
        main_window_module.workflow_table_utils, "confirm_choice", lambda *_a, **_k: "discard"
    )

    assert window.close() is True

    assert messages == []
    assert window._shutting_down is True


def test_cancelled_close_survives_a_failed_autosave(
    visible_project_window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = visible_project_window
    _fail_project_writes(monkeypatch, OSError(28, "No space left on device"))
    window._request_dashboard_flush(failure_message="Job finished, but autosave failed")
    answers: list[str] = []

    def _cancel(*_args, **_kwargs) -> str:
        answers.append("cancel")
        return "cancel"

    monkeypatch.setattr(main_window_module.workflow_table_utils, "confirm_choice", _cancel)

    assert window.close() is False

    assert window.isVisible()
    assert window._shutting_down is False
    assert window.statusBar().currentMessage() == "Job finished, but autosave failed"

    assert window.close() is False
    assert len(answers) == 2

    monkeypatch.setattr(
        main_window_module.workflow_table_utils, "confirm_choice", lambda *_a, **_k: "discard"
    )
    assert window.close() is True


def test_cancelled_close_restarts_the_job_check(
    visible_project_window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = visible_project_window
    monkeypatch.setattr(
        main_window_module.workflow_table_utils, "confirm_choice", lambda *_a, **_k: "cancel"
    )
    assert window._jobs.check_timer.isActive()

    assert window.close() is False

    assert window._jobs.check_timer.isActive()
    monkeypatch.setattr(
        main_window_module.workflow_table_utils, "confirm_choice", lambda *_a, **_k: "discard"
    )
    assert window.close() is True
    assert not window._jobs.check_timer.isActive()


@pytest.mark.parametrize(
    "error",
    [
        OSError(28, "No space left on device"),
        PermissionError(13, "Permission denied"),
        ValueError("Project integrity check failed"),
    ],
    ids=["full-disk", "read-only-folder", "integrity-check"],
)
def test_new_project_failure_shows_the_reason_and_keeps_the_open_project(
    main_window: MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
) -> None:
    window = main_window
    current = ProjectService().create_project(tmp_path / "current.mufinder", "Current")
    window._document = current
    messages = _record_critical_messages(monkeypatch)
    answer_new_project(monkeypatch, "Fresh", location=tmp_path)
    _fail_project_writes(monkeypatch, error)

    window._new_project()

    assert messages == [("Project error", str(error))]
    assert window._document is current


class _StuckCluster:
    """A cluster whose next SSH call sticks until released or its connection is closed.

    ``frees_on_abort`` says whether closing the connection under the call ends
    it, as it does for a paramiko call, or leaves it stuck.
    """

    def __init__(self, window: MainWindow, *, frees_on_abort: bool) -> None:
        self.stalled = threading.Event()
        self.release = threading.Event()
        self.aborted = threading.Event()
        self.frees_on_abort = frees_on_abort
        self.runner = window._cluster_runner._runner
        cluster = self

        class _SSH(FakeSSH):
            def abort(self) -> None:
                cluster.aborted.set()
                if cluster.frees_on_abort:
                    cluster.release.set()

        self.runner._ssh = _SSH()

    def stick(self, result: object = None) -> object:
        self.stalled.set()
        self.release.wait(20.0)
        if self.aborted.is_set():
            raise ConnectionError("the SSH connection was closed")
        return result

    def finish(self, window: MainWindow) -> None:
        """Release the stuck call and let the worker thread end."""

        self.release.set()
        assert window._cluster_runner._thread.wait(5000)


def _quick_cluster_shutdown(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cluster_controller_module, "SHUTDOWN_GRACE_SECONDS", 0.2)
    monkeypatch.setattr(cluster_controller_module, "SHUTDOWN_ABORT_SECONDS", 0.3)


def _record_busy_dialogs(seen: list[tuple[str, str]]) -> QTimer:
    def look() -> None:
        for widget in QApplication.topLevelWidgets():
            if isinstance(widget, QProgressDialog) and widget.isVisible():
                seen.append((widget.windowTitle(), widget.labelText()))

    timer = QTimer()
    timer.setInterval(20)
    timer.timeout.connect(look)
    timer.start()
    return timer


@pytest.mark.timeout(60)
@pytest.mark.parametrize("frees_on_abort", [True, False], ids=["freed", "still-stuck"])
def test_closing_while_a_cluster_check_is_stuck_closes_within_the_time_limit(
    visible_project_window: MainWindow,
    monkeypatch: pytest.MonkeyPatch,
    frees_on_abort: bool,
) -> None:
    window = visible_project_window
    _quick_cluster_shutdown(monkeypatch)
    monkeypatch.setattr(
        main_window_module.workflow_table_utils, "confirm_choice", lambda *_a, **_k: "discard"
    )
    cluster = _StuckCluster(window, frees_on_abort=frees_on_abort)
    cluster.runner._scheduler = SimpleNamespace(
        status=lambda _ssh, _ids: cluster.stick({}), history=lambda _ssh, _ids: {}
    )
    target = CheckTarget(
        job_id=uuid4(),
        remote_job_id="4242",
        remote_dir="/remote/job",
        seed_name="job",
        local_output_dir=window._document.project_root,
    )
    window._cluster_runner.check_jobs([target])
    assert cluster.stalled.wait(2.0)
    dialogs: list[tuple[str, str]] = []
    probe = _record_busy_dialogs(dialogs)

    started = time.monotonic()
    try:
        assert window.close() is True
        elapsed = time.monotonic() - started
    finally:
        probe.stop()

    assert elapsed < 3.0
    assert cluster.aborted.is_set()
    if not frees_on_abort:
        # A wait longer than a moment shows why the window has not closed yet.
        assert ("Closing", "Closing the cluster connection…") in dialogs
    assert cluster_controller_module.worker_threads_abandoned() is not frees_on_abort
    cluster.finish(window)
    assert not cluster_controller_module.worker_threads_abandoned()


def _prepared_cluster_jobs(window: MainWindow, labels: list[str]) -> tuple[list, dict]:
    """Jobs prepared for a cluster submission, and the batch items the worker submits."""

    service = window._project_service
    items: list[dict[str, object]] = []
    prepared_by_job: dict = {}
    jobs = [
        service.add_job(
            window._document,
            label=label,
            workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
            execution_target="alpha",
        )
        for label in labels
    ]
    # An accepted submission saves its defined jobs before it prepares them.
    service.save_project(window._document)
    for label, job in zip(labels, jobs, strict=True):
        prepared = window._job_execution.prepare_cluster_submission(
            ClusterJobSubmission(
                job=job,
                output_dir=window._document.project_root / label,
                seed_name=label,
                remote_target=f"/remote/{label}",
                execution_target="alpha",
                num_processes=1,
                walltime="01:00:00",
                working_directory="/remote",
                template_script_path="",
                cores_per_node=1,
            )
        )
        assert prepared is not None
        prepared_by_job[job.id] = prepared
        items.append({"job_id": job.id, "label": label, "submit_kwargs": prepared.submit_kwargs})
    return items, prepared_by_job


_CUT_OFF_NOTE = "Its submission was cut off while MuFinder was closing; it may be running on alpha."


def _saved_job(window: MainWindow, label: str) -> Job:
    saved = ProjectService().load_project(window._document.project_root)
    return next(job for job in saved.jobs.values() if job.label == label)


@pytest.mark.timeout(60)
@pytest.mark.parametrize(
    ("ending", "answer", "sent_first"),
    [
        ("answered", "nothing", False),
        ("answered", "save", False),
        ("answered", "discard", False),
        ("cancelling", "save", False),
        ("at-question", "discard", False),
        ("cancelled-at-question", "save", False),
        ("freed", "nothing", False),
        ("freed", "nothing", True),
        ("freed", "save", True),
        ("freed", "discard", False),
        ("freed", "discard", True),
        ("still-stuck", "nothing", False),
        ("still-stuck", "save", True),
        ("still-stuck", "discard", False),
    ],
)
def test_closing_during_a_cluster_submission_saves_what_each_job_became(
    visible_project_window: MainWindow,
    monkeypatch: pytest.MonkeyPatch,
    ending: str,
    answer: str,
    sent_first: bool,
) -> None:
    # What the cluster made of a job it was sent is recorded whatever the
    # answer to the save question; "Don't save" still drops the user's edits.
    # With ``sent_first`` an earlier job of the batch was submitted, so the
    # submission's report saves after the close (#409).
    window = visible_project_window
    window._document.ui_state.pop("changed_viewer_choice")
    _quick_cluster_shutdown(monkeypatch)
    cluster = _StuckCluster(window, frees_on_abort=ending == "freed")
    if ending in ("answered", "cancelling"):
        # Answered within the close's first wait, so the connection stays open.
        # The answer comes once that wait starts, after the close has stopped
        # the batch; a release on a timer could come while the close is still
        # saving, and the worker would then submit the next job as well.
        monkeypatch.setattr(cluster_controller_module, "SHUTDOWN_GRACE_SECONDS", 5.0)
        closing_wait = window._closing_wait

        def answering_wait() -> Callable[[threading.Event, float], bool]:
            wait = closing_wait()

            def answer_then_wait(stopped: threading.Event, seconds: float) -> bool:
                cluster.release.set()
                return wait(stopped, seconds)

            return answer_then_wait

        monkeypatch.setattr(window, "_closing_wait", answering_wait)
    submits: list[str] = []

    def submit(**_kwargs) -> object:
        submits.append("submit")
        if sent_first and len(submits) == 1:
            return "4241"
        return cluster.stick("4242")

    monkeypatch.setattr(cluster.runner, "submit", submit)
    labels = ["sent", "in_hand", "not_reached"] if sent_first else ["in_hand", "not_reached"]
    items, prepared_by_job = _prepared_cluster_jobs(window, labels)
    asked: list[str] = []

    def answer_question(*_args, **_kwargs) -> str:
        asked.append(answer)
        if ending in ("at-question", "cancelled-at-question"):
            # The batch ends while the question is open, so closing finds none.
            cluster.release.set()
            deadline = time.monotonic() + 5.0
            while window._cluster_runner._batches and time.monotonic() < deadline:
                QApplication.processEvents()
            assert not window._cluster_runner._batches
        return answer

    asked: list[str] = []
    if answer != "nothing":
        window._document.ui_state["unrelated_edit"] = True
        monkeypatch.setattr(
            main_window_module.workflow_table_utils, "confirm_choice", answer_question
        )
    after_close: list = []

    def close_while_stuck() -> None:
        if not cluster.stalled.is_set():
            QTimer.singleShot(10, close_while_stuck)
            return
        if ending in ("cancelling", "cancelled-at-question"):
            # Closing still works while the dialog waits on a cancel.
            _dismiss(_visible_progress_dialog(), "cancel")
            assert _visible_progress_dialog().labelText() == "Cancelling…"
        assert window.close() is True
        after_close.append(ProjectService().load_project(window._document.project_root))
        if ending == "still-stuck":
            # Stands in for the application quitting, which ends the dialog's wait.
            window._cluster_runner.blockSignals(False)
            cluster.release.set()

    QTimer.singleShot(0, close_while_stuck)
    submitted, failed, _cancels = window._jobs._run_cluster_submit_batch(items, prepared_by_job)
    # The submission then reports what it sent, as it does once the window has closed.
    monkeypatch.setattr(jobs_controller_module, "show_detailed_warning", lambda *_a, **_k: None)
    window._jobs._report_cluster_submission(
        ClusterSubmissionPlan(),
        submitted_jobs=submitted,
        failed_submit=failed,
        labels=labels,
        cluster_name="alpha",
        success_message=None,
        jobs_changed=True,
    )
    reopened = ProjectService().load_project(window._document.project_root)
    on_disk = {job.label: job for job in reopened.jobs.values()}

    assert asked == ([] if answer == "nothing" else [answer])
    assert ("unrelated_edit" in after_close[0].ui_state) is (answer == "save")
    assert ("unrelated_edit" in reopened.ui_state) is (answer == "save")
    not_reached = on_disk["not_reached"]
    if ending == "at-question":
        # Both were submitted before the close began.
        assert not_reached.remote_job_id == "4242"
    elif ending == "cancelled-at-question":
        # The user's Cancel stopped it before closing began: it is cancelled.
        assert (not_reached.status, not_reached.end_reason) == (
            JobStatus.ENDED,
            EndReason.CANCELLED,
        )
    elif answer == "discard":
        # Never sent, so it is left as the user last saved it.
        assert not_reached.status == JobStatus.DEFINED
    else:
        assert not_reached.status == JobStatus.ENDED
        assert not_reached.end_reason == EndReason.SUBMISSION
        assert not_reached.error_message == cluster_controller_module.CLOSED_BEFORE_SUBMITTING
    if sent_first:
        sent = on_disk["sent"]
        assert (sent.status, sent.activity, sent.remote_job_id) == (
            JobStatus.ACTIVE,
            JobActivity.QUEUED,
            "4241",
        )
    in_hand = on_disk["in_hand"]
    if ending not in ("at-question", "cancelled-at-question"):
        # The close wrote it; the report after the batch changed nothing.
        assert {job.label: job for job in after_close[0].jobs.values()}["in_hand"] == in_hand
    if ending in ("answered", "cancelling", "at-question", "cancelled-at-question"):
        assert (in_hand.status, in_hand.activity) == (JobStatus.ACTIVE, JobActivity.QUEUED)
        assert in_hand.remote_job_id == "4242"
    else:
        # Whether the scheduler took it is unknown: it stays active without a
        # scheduler job ID, which the next open shows with a marker.
        assert (in_hand.status, in_hand.activity) == (JobStatus.ACTIVE, JobActivity.SUBMITTING)
        assert not in_hand.remote_job_id
        assert in_hand.last_status_message == _CUT_OFF_NOTE
    cluster.finish(window)


def _visible_progress_dialog() -> QProgressDialog:
    return next(
        widget
        for widget in QApplication.topLevelWidgets()
        if isinstance(widget, QProgressDialog) and widget.isVisible()
    )


def _project_routes_taken(window: MainWindow, opened: list[str], created: list[str]) -> set[str]:
    """Press Ctrl+O and Ctrl+N and click the File menu as the window system delivers them."""

    taken: set[str] = set()
    window.activateWindow()
    QApplication.processEvents()
    handle = window.windowHandle()
    for name, key, asked in (("open", Qt.Key.Key_O, opened), ("new", Qt.Key.Key_N, created)):
        before = len(asked)
        QTest.keyClick(handle, key, Qt.KeyboardModifier.ControlModifier)
        QApplication.processEvents()
        if len(asked) > before:
            taken.add(name)
    bar = window.menuBar()
    file_menu = bar.mapTo(window, bar.actionGeometry(bar.actions()[0]).center())
    QTest.mouseClick(handle, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, file_menu)
    QApplication.processEvents()
    if (popup := QApplication.activePopupWidget()) is not None:
        taken.add("file menu")  # File > Open recent is in it.
        popup.close()
    return taken


def _dismiss(dialog: QProgressDialog, how: str) -> None:
    """Press Escape or the Cancel key on ``dialog``, or click its Cancel button, as the window
    system delivers it."""

    if how in ("escape", "cancel key"):
        key = Qt.Key.Key_Escape if how == "escape" else Qt.Key.Key_Cancel
        QTest.keyClick(dialog.windowHandle(), key)
    else:
        button = dialog.findChild(QPushButton)
        point = button.mapTo(dialog, button.rect().center())
        QTest.mouseClick(
            dialog.windowHandle(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point
        )
    QApplication.processEvents()


@pytest.mark.timeout(60)
@pytest.mark.parametrize(
    ("wait", "how"),
    [
        ("submission", "escape"),
        ("submission", "cancel"),
        ("submission", "cancel key"),
        ("folder check", "escape"),
        ("folder check", "cancel key"),
    ],
)
def test_a_cluster_submission_holds_its_project_until_its_wait_ends(
    visible_project_window: MainWindow, monkeypatch: pytest.MonkeyPatch, wait: str, how: str
) -> None:
    # The submission records and saves in the open project, so its dialogs stay
    # until the work they wait for answers (#401). A cancel shows "Cancelling…".
    window = visible_project_window
    document = window._document
    opened: list[str] = []
    monkeypatch.setattr(
        window._file_dialogs, "get_existing_directory", lambda **_k: opened.append("open") or ""
    )
    created = answer_new_project(monkeypatch, "Other", accept=False)
    assert _project_routes_taken(window, opened, created) == {"open", "new", "file menu"}

    cluster = _StuckCluster(window, frees_on_abort=True)
    monkeypatch.setattr(cluster.runner, "submit", lambda **_kwargs: cluster.stick("4242"))
    monkeypatch.setattr(cluster.runner, "remote_directory_exists", lambda _d: cluster.stick(False))
    items, prepared_by_job = _prepared_cluster_jobs(window, ["in_hand", "not_reached"])
    seen: dict[str, object] = {}

    def dismiss_when_stuck() -> None:
        if not cluster.stalled.is_set():
            return
        poll.stop()
        dialog = _visible_progress_dialog()
        _dismiss(dialog, how)
        seen["label"] = dialog.labelText()
        seen["shown"] = dialog.isVisible()
        button = dialog.findChild(QPushButton)
        seen["cancel enabled"] = button is not None and button.isVisible() and button.isEnabled()
        _dismiss(dialog, "escape")  # Nothing more happens.
        seen["taken"] = _project_routes_taken(window, opened, created)
        cluster.release.set()

    poll = QTimer()
    poll.setInterval(10)
    poll.timeout.connect(dismiss_when_stuck)
    poll.start()
    try:
        if wait == "folder check":
            result = window._jobs._await_remote_dir_check([(uuid4(), "/remote/in_hand")])
            assert result == {"existing": [], "errors": {}}
        else:
            submitted, failed, cancels = window._jobs._run_cluster_submit_batch(
                items, prepared_by_job
            )
    finally:
        poll.stop()
        cluster.release.set()

    assert seen["taken"] == set(), seen
    assert seen["shown"] is True
    assert window._document is document
    if wait == "folder check":
        assert seen["label"] == "Checking existing remote job directories…"
        return
    assert (seen["label"], seen["cancel enabled"]) == ("Cancelling…", False)
    in_hand = next(job for job in document.jobs.values() if job.label == "in_hand")
    assert [job.label for job in submitted] == ["in_hand"]
    assert cancels == [(in_hand.id, "4242", "alpha")]
    monkeypatch.setattr(jobs_controller_module, "show_detailed_warning", lambda *_a, **_k: None)
    window._jobs._report_cluster_submission(
        ClusterSubmissionPlan(),
        submitted_jobs=submitted,
        failed_submit=failed,
        labels=["in_hand", "not_reached"],
        cluster_name="alpha",
        success_message=None,
        jobs_changed=True,
    )
    on_disk = _saved_job(window, "in_hand")
    assert (on_disk.status, on_disk.activity, on_disk.remote_job_id) == (
        JobStatus.ACTIVE,
        JobActivity.QUEUED,
        "4242",
    )
    assert _saved_job(window, "not_reached").end_reason == EndReason.CANCELLED


_COMPLETE_OUTPUT = Path(__file__).parents[1] / "fixtures" / "uep" / "Si2.castep"


def _fast_submission_watchdog(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FastTimer(jobs_controller_module.QTimer):
        def setInterval(self, _msec: int) -> None:  # noqa: N802 - Qt API naming
            super().setInterval(10)

    monkeypatch.setattr(jobs_controller_module, "QTimer", _FastTimer)


def _status_tooltip(window: MainWindow, label: str) -> str:
    window._refresh_jobs_table()
    table = window._job_dashboard.table
    for row in range(table.rowCount()):
        job_id = window._job_dashboard.job_id_at_row(row)
        if window._document.jobs[job_id].label == label:
            return table.item(row, window._job_dashboard.STATUS_COLUMN).toolTip()
    raise AssertionError(f"no dashboard row for {label}")


def _connect_simulated_cluster(window: MainWindow, monkeypatch: pytest.MonkeyPatch, tmp_path):
    """Connect ``window`` to a simulated 'alpha' whose checks run on the GUI thread."""

    runner = ClusterJobRunner()
    runner._ssh = FakeSSH()
    runner._scheduler = SimpleNamespace(status=lambda _ssh, _ids: {}, history=lambda _ssh, _ids: {})
    runner._config = ClusterConfig(name="alpha", hostname="alpha.invalid")
    runner.job_checked.connect(window._jobs._on_cluster_job_checked)
    runner.queue_checked.connect(window._jobs._on_cluster_queue_checked)
    monkeypatch.setattr(
        window._cluster_runner,
        "check_jobs",
        lambda targets, **kwargs: (
            runner.check_jobs(list(targets), refresh=kwargs.get("refresh", False)) or True
        ),
    )
    execution = window._job_execution
    monkeypatch.setattr(
        execution, "_job_output_directory", lambda job: tmp_path / "out" / job.label
    )
    monkeypatch.setattr(execution, "_job_seed_name", lambda job: job.label)
    window._cluster_runner._connected = True
    window._cluster_runner._connected_cluster_name = "alpha"
    return runner._ssh


@pytest.mark.timeout(60)
@pytest.mark.parametrize("frees_on_abort", [True, False], ids=["freed", "still-stuck"])
def test_closing_cuts_off_a_submission_the_dialog_gave_up_on_and_notes_it_on_the_job(
    visible_project_window: MainWindow,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    frees_on_abort: bool,
) -> None:
    window = visible_project_window
    window._document.ui_state.pop("changed_viewer_choice")
    project_root = window._document.project_root
    _quick_cluster_shutdown(monkeypatch)
    _fast_submission_watchdog(monkeypatch)
    cluster = _StuckCluster(window, frees_on_abort=frees_on_abort)
    monkeypatch.setattr(cluster.runner, "submit", lambda **_kwargs: cluster.stick("4242"))
    items, prepared_by_job = _prepared_cluster_jobs(window, ["in_hand"])

    # The dialog gives the batch up while its submit is stuck, and cancels the job.
    _submitted, failed, _cancels = window._jobs._run_cluster_submit_batch(items, prepared_by_job)
    assert failed[-1].startswith("- Cluster submission stopped responding")
    assert cluster.stalled.is_set()

    assert window.close() is True
    cluster.finish(window)

    saved = _saved_job(window, "in_hand")
    assert (saved.status, saved.end_reason) == (JobStatus.ENDED, EndReason.CANCELLED)
    assert saved.error_message == _CUT_OFF_NOTE
    assert saved.last_status_message == _CUT_OFF_NOTE
    assert saved.remote_directory == "/remote/in_hand"
    assert not saved.remote_job_id

    # Reopened, the row says so; a refresh finds its output and completes it.
    reopened = MainWindow()
    try:
        assert reopened.open_project(project_root)
        assert _CUT_OFF_NOTE in _status_tooltip(reopened, "in_hand")
        # Its output may be on the cluster, so the row's second slot offers Check now.
        assert row_actions(reopened, 0)[1] == "Check now"
        ssh = _connect_simulated_cluster(reopened, monkeypatch, tmp_path)
        ssh.remote_files["/remote/in_hand/in_hand.castep"] = _COMPLETE_OUTPUT.read_bytes()
        (tmp_path / "out" / "in_hand").mkdir(parents=True)
        reopened._refresh_jobs_table()
        reopened._jobs.sync_cluster_status_widgets()
        reopened._jobs._on_refresh_cluster_queue()
        job = next(job for job in reopened._document.jobs.values() if job.label == "in_hand")
        assert job.status == JobStatus.COMPLETED
    finally:
        reopened._document = None
        reopened.close()


@pytest.mark.timeout(60)
def test_every_project_write_is_finished_before_a_close_that_gave_up_returns(
    visible_project_window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    # main.run can end the process with os._exit only after the event loop
    # returns, which is after closeEvent returns: every write the close made
    # must be complete by then, on the GUI thread, and none may come later.
    window = visible_project_window
    window._document.ui_state.pop("changed_viewer_choice")
    _quick_cluster_shutdown(monkeypatch)
    cluster = _StuckCluster(window, frees_on_abort=False)
    monkeypatch.setattr(cluster.runner, "submit", lambda **_kwargs: cluster.stick("4242"))
    items, prepared_by_job = _prepared_cluster_jobs(window, ["in_hand", "not_reached"])
    writes: list[tuple[str, threading.Thread]] = []
    write_json = ProjectStore.write_json

    def recording_write(store, path, payload) -> None:
        write_json(store, path, payload)
        writes.append(("written", threading.current_thread()))

    monkeypatch.setattr(ProjectStore, "write_json", recording_write)
    closed_at: list[int] = []

    def close_while_stuck() -> None:
        if not cluster.stalled.is_set():
            QTimer.singleShot(10, close_while_stuck)
            return
        assert window.close() is True
        closed_at.append(len(writes))
        assert cluster_controller_module.worker_threads_abandoned()
        window._cluster_runner.blockSignals(False)
        cluster.release.set()

    QTimer.singleShot(0, close_while_stuck)
    window._jobs._run_cluster_submit_batch(items, prepared_by_job)
    cluster.finish(window)
    QApplication.processEvents()

    assert closed_at and closed_at[0] > 0
    # The close's own saves (before and after the wait), and nothing since.
    assert len(writes) == closed_at[0]
    assert all(thread is threading.main_thread() for _note, thread in writes)
    root = window._document.project_root
    assert not list(root.rglob("*.tmp"))
    assert _saved_job(window, "not_reached").end_reason == EndReason.SUBMISSION


@pytest.mark.timeout(60)
def test_a_cut_off_submission_keeps_its_note_through_the_next_open(
    visible_project_window: MainWindow, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    window = visible_project_window
    window._document.ui_state.pop("changed_viewer_choice")
    project_root = window._document.project_root
    _quick_cluster_shutdown(monkeypatch)
    cluster = _StuckCluster(window, frees_on_abort=True)
    monkeypatch.setattr(cluster.runner, "submit", lambda **_kwargs: cluster.stick("4242"))
    items, prepared_by_job = _prepared_cluster_jobs(window, ["in_hand"])

    def close_while_stuck() -> None:
        if not cluster.stalled.is_set():
            QTimer.singleShot(10, close_while_stuck)
            return
        assert window.close() is True

    QTimer.singleShot(0, close_while_stuck)
    window._jobs._run_cluster_submit_batch(items, prepared_by_job)
    cluster.finish(window)

    saved = _saved_job(window, "in_hand")
    assert (saved.status, saved.activity) == (JobStatus.ACTIVE, JobActivity.SUBMITTING)
    assert saved.last_status_message == _CUT_OFF_NOTE

    # The check that opens the project has no scheduler job ID to ask about;
    # the note saying why stays beside the marker.
    reopened = MainWindow()
    try:
        assert reopened.open_project(project_root)
        _connect_simulated_cluster(reopened, monkeypatch, tmp_path)
        reopened._jobs.check_jobs()
        tooltip = _status_tooltip(reopened, "in_hand")
        assert _CUT_OFF_NOTE in tooltip
        assert "no scheduler job ID was recorded" in tooltip
    finally:
        reopened._document = None
        reopened.close()


def test_close_without_a_prompt_survives_a_failed_autosave(
    main_window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    window._document = ProjectService().create_project(tmp_path / "hidden.mufinder", "Hidden")
    _fail_project_writes(monkeypatch, OSError(28, "No space left on device"))
    window._request_dashboard_flush(failure_message="Job finished, but autosave failed")

    window.close()

    assert window._dashboard_flush_pending is False
    assert window._shutting_down is True


@pytest.mark.parametrize(
    "error",
    [OSError(28, "No space left on device"), ValueError("Project integrity check failed")],
    ids=["os-error", "integrity-check"],
)
def test_failed_save_action_shows_the_failed_save_message(
    main_window: MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
) -> None:
    window = main_window
    window._document = ProjectService().create_project(tmp_path / "save.mufinder", "Save")
    messages = _record_critical_messages(monkeypatch)
    _fail_project_writes(monkeypatch, error)
    window._request_dashboard_flush(failure_message="Job finished, but autosave failed")

    window._save_project()

    assert messages == [("Save blocked", str(error))]
    assert window.statusBar().currentMessage() != "Project saved"
    # The pending flush was not written, so it still runs later.
    assert window._dashboard_flush_pending is True
    assert window._dashboard_flush_timer.isActive()


def test_save_action_subsumes_a_pending_dashboard_flush(
    main_window: MainWindow, tmp_path: Path
) -> None:
    window = main_window
    window._document = ProjectService().create_project(tmp_path / "save.mufinder", "Save")
    window._request_dashboard_flush(failure_message="Job finished, but autosave failed")

    window._save_project()

    assert window.statusBar().currentMessage() == "Project saved"
    assert window._dashboard_flush_pending is False
    assert not window._dashboard_flush_timer.isActive()


def test_main_window_materializes_one_quantum_phonon_job_from_relaxed_sources(
    qapp, tmp_path: Path
) -> None:
    window = MainWindow()
    service = ProjectService()
    doc = service.create_project(tmp_path / "quantum_doc.mufinder", "Quantum")
    window._document = doc
    doc.project.recommended_cutoff_energy = 620.0
    doc.project.recommended_kpoint_grid = (2, 2, 1)

    relaxed_structure = Structure(
        label="site relaxed",
        origin="muon_relaxation",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "H:mu"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        properties={"source_workflow_stage": WorkflowStage.MUON_RELAXATION.value},
    )
    doc.structures[relaxed_structure.id] = relaxed_structure

    source_job = Job(
        label="mu-site",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type="castep_positivemuon_relaxation",
        status=JobStatus.COMPLETED,
    )
    doc.jobs[source_job.id] = source_job
    run = CalculationRun(
        job_id=source_job.id, status=JobStatus.COMPLETED, convergence_achieved=True
    )
    result = Result(
        calculation_run_id=run.id,
        result_type=source_job.calc_type,
        data={"total_energy": -1.0},
        derived_structure_ids=[relaxed_structure.id],
    )
    run.result_id = result.id
    doc.runs[run.id] = run
    doc.results[result.id] = result
    site = MuonSite(label="siteA", status="relaxed", relaxation_run_id=run.id, total_energy_eV=-1.0)
    doc.sites[site.id] = site
    source_dir = doc.project_root / "files" / WorkflowStage.MUON_RELAXATION.value / source_job.label
    source_dir.mkdir(parents=True, exist_ok=True)
    (source_dir / f"{source_job.label}.cell").write_text(
        "\n".join(
            [
                "%BLOCK LATTICE_CART",
                "ang",
                "5.0 0.0 0.0",
                "0.0 5.0 0.0",
                "0.0 0.0 5.0",
                "%ENDBLOCK LATTICE_CART",
                "",
                "%BLOCK POSITIONS_FRAC",
                "Si 0.0 0.0 0.0",
                "H:mu 0.25 0.25 0.25",
                "%ENDBLOCK POSITIONS_FRAC",
                "",
                "KPOINT_MP_GRID 4 1 1",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (source_dir / f"{source_job.label}.param").write_text(
        "TASK : GEOMETRYOPTIMIZATION\nCUT_OFF_ENERGY : 700 eV\n",
        encoding="utf-8",
    )

    jobs = window._quantum_corrections_controller.materialize([str(site.id)])

    assert len(jobs) == 1
    assert jobs[0].calc_type == QUANTUM_PHONON_CALC_TYPE
    assert jobs[0].label == "quantum_phonon_siteA"
    output_dir = window._job_output_directory(jobs[0])
    assert output_dir is not None
    assert output_dir.name == "quantum_siteA"
    cell_text = (output_dir / "quantum_siteA.cell").read_text(encoding="utf-8")
    param_text = (output_dir / "quantum_siteA.param").read_text(encoding="utf-8")
    assert "PHONON_KPOINT_MP_GRID 1 1 1" in cell_text
    assert "%BLOCK SPECIES_MASS" in cell_text
    assert "%BLOCK SPECIES_GAMMA" in cell_text
    assert "KPOINT_MP_GRID 4 1 1" in cell_text
    assert "KPOINT_MP_GRID 2 2 1" not in cell_text
    assert "TASK : PHONON" in param_text
    assert "PHONON_METHOD : FINITEDISPLACEMENT" in param_text
    assert "CONTINUATION : DEFAULT" in param_text
    assert "CUT_OFF_ENERGY : 700 eV" in param_text
    assert "CUT_OFF_ENERGY : 620" not in param_text
    assert "ELEC_ENERGY_TOL : 1e-09 eV" in param_text
    assert "NUM_FARMS" not in param_text


def test_main_window_materializes_a_configured_quantum_phonon_job_and_shows_its_farms(
    qapp, tmp_path: Path
) -> None:
    window = MainWindow()
    service = ProjectService()
    doc = service.create_project(tmp_path / "quantum_farms_doc.mufinder", "QuantumFarms")
    window._document = doc

    relaxed_structure = Structure(
        label="site relaxed",
        origin="muon_relaxation",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "H:mu"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        properties={"source_workflow_stage": WorkflowStage.MUON_RELAXATION.value},
    )
    doc.structures[relaxed_structure.id] = relaxed_structure

    source_job = Job(
        label="mu-site",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type="castep_positivemuon_relaxation",
        status=JobStatus.COMPLETED,
    )
    doc.jobs[source_job.id] = source_job
    run = CalculationRun(
        job_id=source_job.id, status=JobStatus.COMPLETED, convergence_achieved=True
    )
    result = Result(
        calculation_run_id=run.id,
        result_type=source_job.calc_type,
        data={"total_energy": -1.0},
        derived_structure_ids=[relaxed_structure.id],
    )
    run.result_id = result.id
    doc.runs[run.id] = run
    doc.results[result.id] = result
    site = MuonSite(label="siteA", status="relaxed", relaxation_run_id=run.id, total_energy_eV=-1.0)
    doc.sites[site.id] = site
    source_dir = doc.project_root / "files" / WorkflowStage.MUON_RELAXATION.value / source_job.label
    source_dir.mkdir(parents=True, exist_ok=True)
    (source_dir / f"{source_job.label}.cell").write_text(
        "%BLOCK LATTICE_CART\nang\n5.0 0.0 0.0\n0.0 5.0 0.0\n0.0 0.0 5.0\n%ENDBLOCK LATTICE_CART\n\n"
        "%BLOCK POSITIONS_FRAC\nSi 0.0 0.0 0.0\nH:mu 0.25 0.25 0.25\n%ENDBLOCK POSITIONS_FRAC\n\n"
        "KPOINT_MP_GRID 4 1 1\n",
        encoding="utf-8",
    )
    (source_dir / f"{source_job.label}.param").write_text(
        "TASK : GEOMETRYOPTIMIZATION\nCUT_OFF_ENERGY : 700 eV\n",
        encoding="utf-8",
    )

    definition = window._quantum_corrections_controller.ensure_definition([str(site.id)])
    assert definition is not None
    definition.parameters["configuration"]["row_settings"] = {
        str(site.id): {
            "parameter_values": {
                "phonon_method": "DFPT",
                "cut_off_energy": {"value": 650.0, "unit": "eV"},
                "kpoint_mp_grid": [2, 2, 2],
            },
            "pseudopotential_family": "norm_conserving",
            "num_farms": 4,
        }
    }

    window._quantum_corrections_controller.refresh_view()
    table = window._quantum_corrections_view._sources_table
    assert "Displacements: 6" in table.item(0, 0).toolTip()
    assert table.item(0, 2).text() == "Full cell"
    assert table.item(0, 10).text() == "4"
    assert table.item(0, 3).text() == "ready"

    phonon_jobs = window._quantum_corrections_controller.materialize([str(site.id)])
    # A staged phonon job has not run: its row still reads ready.
    assert table.item(0, 3).text() == "ready"

    assert len(phonon_jobs) == 1
    assert phonon_jobs[0].calc_type == QUANTUM_PHONON_CALC_TYPE
    assert phonon_jobs[0].label == "quantum_phonon_siteA"
    output_dir = window._job_output_directory(phonon_jobs[0])
    assert output_dir is not None
    assert output_dir.name == "quantum_siteA"
    cell_text = (output_dir / "quantum_siteA.cell").read_text(encoding="utf-8")
    param_text = (output_dir / "quantum_siteA.param").read_text(encoding="utf-8")
    assert "PHONON_KPOINT_MP_GRID 1 1 1" in cell_text
    assert "KPOINT_MP_GRID 2 2 2" in cell_text
    # A row an older version configured for DFPT runs as finite displacement.
    assert "PHONON_METHOD : FINITEDISPLACEMENT" in param_text
    assert "CONTINUATION : DEFAULT" in param_text
    assert "NUM_FARMS : 4" in param_text
    assert "TASK : PHONON" in param_text


def test_main_window_applies_quantum_row_configuration_to_materialized_job(
    qapp, tmp_path: Path
) -> None:
    window = MainWindow()
    service = ProjectService()
    doc = service.create_project(tmp_path / "quantum_row_config_doc.mufinder", "QuantumRowConfig")
    window._document = doc

    relaxed_structure = Structure(
        label="site relaxed",
        origin="muon_relaxation",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "H:mu"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        properties={"source_workflow_stage": WorkflowStage.MUON_RELAXATION.value},
    )
    doc.structures[relaxed_structure.id] = relaxed_structure

    source_job = Job(
        label="mu-site",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type="castep_positivemuon_relaxation",
        status=JobStatus.COMPLETED,
    )
    doc.jobs[source_job.id] = source_job
    run = CalculationRun(
        job_id=source_job.id, status=JobStatus.COMPLETED, convergence_achieved=True
    )
    result = Result(
        calculation_run_id=run.id,
        result_type=source_job.calc_type,
        data={"total_energy": -1.0},
        derived_structure_ids=[relaxed_structure.id],
    )
    run.result_id = result.id
    doc.runs[run.id] = run
    doc.results[result.id] = result
    site = MuonSite(label="siteA", status="relaxed", relaxation_run_id=run.id, total_energy_eV=-1.0)
    doc.sites[site.id] = site
    source_dir = doc.project_root / "files" / WorkflowStage.MUON_RELAXATION.value / source_job.label
    source_dir.mkdir(parents=True, exist_ok=True)
    (source_dir / f"{source_job.label}.cell").write_text(
        "\n".join(
            [
                "%BLOCK LATTICE_CART",
                "ang",
                "5.0 0.0 0.0",
                "0.0 5.0 0.0",
                "0.0 0.0 5.0",
                "%ENDBLOCK LATTICE_CART",
                "",
                "%BLOCK POSITIONS_FRAC",
                "Si 0.0 0.0 0.0",
                "H:mu 0.25 0.25 0.25",
                "%ENDBLOCK POSITIONS_FRAC",
                "",
                "KPOINT_MP_GRID 4 4 1",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (source_dir / f"{source_job.label}.param").write_text(
        "TASK : GEOMETRYOPTIMIZATION\nCUT_OFF_ENERGY : 710 eV\n",
        encoding="utf-8",
    )

    definition = window._quantum_corrections_controller.ensure_definition([str(site.id)])
    assert definition is not None
    definition.parameters["configuration"]["row_settings"] = {
        str(site.id): {
            "parameter_values": {
                "phonon_method": "DFPT",
                "cut_off_energy": {"value": 650.0, "unit": "eV"},
                "kpoint_mp_grid": [2, 2, 2],
            },
            "pseudopotential_family": "norm_conserving",
            "num_farms": 3,
        }
    }

    window._quantum_corrections_controller.refresh_view()
    jobs = window._quantum_corrections_controller.materialize([str(site.id)])

    assert len(jobs) == 1
    output_dir = window._job_output_directory(jobs[0])
    assert output_dir is not None
    cell_text = (output_dir / "quantum_siteA.cell").read_text(encoding="utf-8")
    param_text = (output_dir / "quantum_siteA.param").read_text(encoding="utf-8")
    # A row an older version configured for DFPT runs as finite displacement.
    assert "PHONON_METHOD : FINITEDISPLACEMENT" in param_text
    assert "CUT_OFF_ENERGY : 650" in param_text
    assert "CUT_OFF_ENERGY : 710" not in param_text
    assert "KPOINT_MP_GRID 2 2 2" in cell_text
    assert "KPOINT_MP_GRID 4 4 1" not in cell_text
    assert "TASK : PHONON" in param_text
    assert "NUM_FARMS : 3" in param_text


def test_main_window_quantum_corrections_hides_fine_cutoff_from_default_rows(qapp) -> None:
    window = MainWindow()

    dialog = QuantumCorrectionsConfigDialog(
        specs=window._quantum_corrections_controller.parameter_specs()
    )

    assert "fine_cut_off_energy" not in dialog._visible_names()
    assert "fine_cut_off_energy" in {spec.name for spec in dialog._available_advanced_specs()}
    assert dialog._visible_names()[:4] == [
        "basis_precision",
        "cut_off_energy",
        "elec_energy_tol",
        "kpoint_mp_grid",
    ]
    assert dialog.collect_values()["elec_energy_tol"] == ValueWithUnit(1e-09, "eV")

    dialog.close()
    window.close()


def test_main_window_energy_barriers_hides_fine_cutoff_from_default_rows(qapp) -> None:
    window = MainWindow()

    # Mirror the locked values the real NEB configure handler passes, including the
    # locked climbing flag (a non-string locked value must not crash dialog construction).
    neb_dialog = ParameterDialog(
        specs=window._energy_barriers_controller.parameter_specs(),
        workflow_stage="energy_barriers",
        locked_values={
            "task": "TRANSITIONSTATESEARCH",
            "tssearch_method": "NEB",
            "tssearch_neb_climbing": "TRUE",
        },
    )

    assert "fine_cut_off_energy" not in neb_dialog._visible_names()
    assert "fine_cut_off_energy" in {spec.name for spec in neb_dialog._available_advanced_specs()}
    assert neb_dialog._visible_names()[:4] == [
        "basis_precision",
        "cut_off_energy",
        "elec_energy_tol",
        "kpoint_mp_grid",
    ]
    # Climbing is locked on and shown as a fixed row.
    assert "tssearch_neb_climbing" in neb_dialog._visible_names()

    neb_dialog.close()
    window.close()


def test_main_window_quantum_corrections_uses_numeric_suffixes_for_duplicate_site_labels(
    qapp,
    tmp_path: Path,
) -> None:
    window = MainWindow()
    service = ProjectService()
    doc = service.create_project(
        tmp_path / "quantum_duplicate_labels_doc.mufinder", "Quantum Duplicates"
    )
    window._document = doc

    for index, muon_x in enumerate((0.25, 0.75), start=1):
        relaxed_structure = Structure(
            label=f"site relaxed {index}",
            origin="muon_relaxation",
            lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
            species=["Si", "H:mu"],
            fractional_positions=[[0.0, 0.0, 0.0], [muon_x, 0.25, 0.25]],
            properties={"source_workflow_stage": WorkflowStage.MUON_RELAXATION.value},
        )
        doc.structures[relaxed_structure.id] = relaxed_structure

        source_job = Job(
            label=f"mu-site-{index}",
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            calc_type="castep_positivemuon_relaxation",
            status=JobStatus.COMPLETED,
        )
        doc.jobs[source_job.id] = source_job
        run = CalculationRun(
            job_id=source_job.id, status=JobStatus.COMPLETED, convergence_achieved=True
        )
        result = Result(
            calculation_run_id=run.id,
            result_type=source_job.calc_type,
            data={"total_energy": -1.0 - index},
            derived_structure_ids=[relaxed_structure.id],
        )
        run.result_id = result.id
        doc.runs[run.id] = run
        doc.results[result.id] = result
        site = MuonSite(
            label="siteA", status="relaxed", relaxation_run_id=run.id, total_energy_eV=-1.0 - index
        )
        doc.sites[site.id] = site

        source_dir = (
            doc.project_root / "files" / WorkflowStage.MUON_RELAXATION.value / source_job.label
        )
        source_dir.mkdir(parents=True, exist_ok=True)
        (source_dir / f"{source_job.label}.cell").write_text(
            "\n".join(
                [
                    "%BLOCK LATTICE_CART",
                    "ang",
                    "5.0 0.0 0.0",
                    "0.0 5.0 0.0",
                    "0.0 0.0 5.0",
                    "%ENDBLOCK LATTICE_CART",
                    "",
                    "%BLOCK POSITIONS_FRAC",
                    "Si 0.0 0.0 0.0",
                    f"H:mu {muon_x} 0.25 0.25",
                    "%ENDBLOCK POSITIONS_FRAC",
                    "",
                    "KPOINT_MP_GRID 2 2 1",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        (source_dir / f"{source_job.label}.param").write_text(
            "TASK : GEOMETRYOPTIMIZATION\nCUT_OFF_ENERGY : 650 eV\n",
            encoding="utf-8",
        )

    labels = [
        window._quantum_corrections_controller.source_label(candidate)
        for candidate in window._quantum_corrections_controller.candidates()
    ]

    assert labels == ["siteA", "siteA_2"]

    jobs = window._quantum_corrections_controller.materialize(
        [candidate.key for candidate in window._quantum_corrections_controller.candidates()]
    )

    assert [job.label for job in jobs] == ["quantum_phonon_siteA", "quantum_phonon_siteA_2"]

    window.close()


def test_main_window_materialize_quantum_corrections_repairs_stale_suffixed_job_labels(
    qapp,
    tmp_path: Path,
) -> None:
    window = MainWindow()
    service = ProjectService()
    doc = service.create_project(
        tmp_path / "quantum_stale_label_doc.mufinder", "Quantum Stale Label"
    )
    window._document = doc

    relaxed_structure = Structure(
        label="site relaxed",
        origin="muon_relaxation",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "H:mu"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        properties={"source_workflow_stage": WorkflowStage.MUON_RELAXATION.value},
    )
    doc.structures[relaxed_structure.id] = relaxed_structure

    source_job = Job(
        label="mu-site",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type="castep_positivemuon_relaxation",
        status=JobStatus.COMPLETED,
    )
    doc.jobs[source_job.id] = source_job
    run = CalculationRun(
        job_id=source_job.id, status=JobStatus.COMPLETED, convergence_achieved=True
    )
    result = Result(
        calculation_run_id=run.id,
        result_type=source_job.calc_type,
        data={"total_energy": -1.0},
        derived_structure_ids=[relaxed_structure.id],
    )
    run.result_id = result.id
    doc.runs[run.id] = run
    doc.results[result.id] = result
    site = MuonSite(label="siteA", status="relaxed", relaxation_run_id=run.id, total_energy_eV=-1.0)
    doc.sites[site.id] = site

    definition = window._quantum_corrections_controller.ensure_definition([str(site.id)])
    assert definition is not None
    stale_job = service.add_job(
        doc,
        label=f"quantum_phonon_siteA_{str(site.id)[:8]}",
        workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
        calc_type=QUANTUM_PHONON_CALC_TYPE,
    )
    definition.parameters["phonon_job_ids_by_label"] = {str(site.id): str(stale_job.id)}

    jobs = window._quantum_corrections_controller.materialize([str(site.id)])

    assert [job.id for job in jobs] == [stale_job.id]
    assert stale_job.label == "quantum_phonon_siteA"
    assert definition.parameters["phonon_job_ids_by_label"][str(site.id)] == str(stale_job.id)
    output_dir = window._job_output_directory(stale_job)
    assert output_dir is not None
    assert output_dir.name == "quantum_siteA"

    window.close()


def test_main_window_applies_energy_barrier_row_configuration_and_shows_the_hop(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow()
    service = ProjectService()
    doc = service.create_project(tmp_path / "barrier_row_config_doc.mufinder", "BarrierRowConfig")
    window._document = doc

    host = Structure(
        label="host",
        origin="imported",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "Si"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    doc.structures[host.id] = host
    doc.project.host_structure_id = host.id

    relaxed_a = Structure(
        label="siteA relaxed",
        origin="muon_relaxation",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "Si", "H:mu"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.52, 0.5, 0.5], [0.25, 0.25, 0.25]],
        parent_structure_id=host.id,
        properties={
            "source_workflow_stage": WorkflowStage.MUON_RELAXATION.value,
            "atomic_spins": [1.0, -1.0, 0.0],
        },
    )
    relaxed_b = Structure(
        label="siteB relaxed",
        origin="muon_relaxation",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "Si", "H:mu"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.52, 0.5, 0.5], [0.75, 0.25, 0.25]],
        parent_structure_id=host.id,
        properties={
            "source_workflow_stage": WorkflowStage.MUON_RELAXATION.value,
            "atomic_spins": [1.0, -1.0, 0.0],
        },
    )
    doc.structures[relaxed_a.id] = relaxed_a
    doc.structures[relaxed_b.id] = relaxed_b

    job_a = Job(
        label="mu-site-a",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type="castep_positivemuon_relaxation",
        status=JobStatus.COMPLETED,
    )
    job_b = Job(
        label="mu-site-b",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type="castep_positivemuon_relaxation",
        status=JobStatus.COMPLETED,
    )
    doc.jobs[job_a.id] = job_a
    doc.jobs[job_b.id] = job_b
    run_a = CalculationRun(job_id=job_a.id, status=JobStatus.COMPLETED, convergence_achieved=True)
    run_b = CalculationRun(job_id=job_b.id, status=JobStatus.COMPLETED, convergence_achieved=True)
    result_a = Result(
        calculation_run_id=run_a.id,
        result_type=job_a.calc_type,
        data={"total_energy": -1.0},
        derived_structure_ids=[relaxed_a.id],
    )
    result_b = Result(
        calculation_run_id=run_b.id,
        result_type=job_b.calc_type,
        data={"total_energy": -0.9},
        derived_structure_ids=[relaxed_b.id],
    )
    run_a.result_id = result_a.id
    run_b.result_id = result_b.id
    doc.runs[run_a.id] = run_a
    doc.runs[run_b.id] = run_b
    doc.results[result_a.id] = result_a
    doc.results[result_b.id] = result_b
    site_a = MuonSite(
        label="siteA", status="relaxed", relaxation_run_id=run_a.id, total_energy_eV=-1.0
    )
    site_b = MuonSite(
        label="siteB", status="relaxed", relaxation_run_id=run_b.id, total_energy_eV=-0.9
    )
    doc.sites[site_a.id] = site_a
    doc.sites[site_b.id] = site_b

    window._energy_barriers_controller.generate_paths(str(site_a.id), str(site_b.id))
    candidate = window._energy_barriers_controller.candidates()[0]
    neb_definition = window._energy_barriers_controller.ensure_definition([candidate.key])
    assert neb_definition is not None
    neb_definition.parameters["configuration"]["row_settings"] = {
        candidate.key: {
            "parameter_values": {
                "kpoint_mp_grid": [2, 1, 1],
                "tssearch_neb_max_iter": 18,
            }
        }
    }

    window._ensure_energy_barriers_view()
    window._energy_barriers_controller.refresh_view()
    jobs = window._energy_barriers_controller.materialize([candidate.key])

    assert len(jobs) == 1
    output_dir = window._job_output_directory(jobs[0])
    assert output_dir is not None
    cell_text = (output_dir / f"{output_dir.name}.cell").read_text(encoding="utf-8")
    param_text = (output_dir / f"{output_dir.name}.param").read_text(encoding="utf-8")
    assert "KPOINT_MP_GRID 2 1 1" in cell_text
    assert "TSSEARCH_NEB_MAX_ITER : 18" in param_text

    view = window._energy_barriers_view
    view._sources_table.selectRow(0)

    assert view.hop_card.heading_text().startswith("siteA → siteB")
    assert view._band_controls.isHidden()
    assert view._preview_viewer._structure.origin == "energy_barriers_path_preview"
    assert len(view._preview_viewer._line_overlay_specs) == 1
    window.hide()
    window.close()


def test_main_window_energy_barrier_paths_persist_when_endpoint_selection_changes(
    qapp, tmp_path: Path
) -> None:
    window = MainWindow()
    service = ProjectService()
    doc = service.create_project(tmp_path / "barrier_persist_doc.mufinder", "BarrierPersist")
    window._document = doc

    host = Structure(
        label="host",
        origin="imported",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "Si"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    doc.structures[host.id] = host
    doc.project.host_structure_id = host.id

    relaxed_a = Structure(
        label="siteA relaxed",
        origin="muon_relaxation",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "Si", "H:mu"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.52, 0.5, 0.5], [0.25, 0.25, 0.25]],
        parent_structure_id=host.id,
        properties={"source_workflow_stage": WorkflowStage.MUON_RELAXATION.value},
    )
    relaxed_b = Structure(
        label="siteB relaxed",
        origin="muon_relaxation",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "Si", "H:mu"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.52, 0.5, 0.5], [0.75, 0.25, 0.25]],
        parent_structure_id=host.id,
        properties={"source_workflow_stage": WorkflowStage.MUON_RELAXATION.value},
    )
    doc.structures[relaxed_a.id] = relaxed_a
    doc.structures[relaxed_b.id] = relaxed_b

    job_a = Job(
        label="mu-site-a",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type="castep_positivemuon_relaxation",
        status=JobStatus.COMPLETED,
    )
    job_b = Job(
        label="mu-site-b",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type="castep_positivemuon_relaxation",
        status=JobStatus.COMPLETED,
    )
    doc.jobs[job_a.id] = job_a
    doc.jobs[job_b.id] = job_b
    run_a = CalculationRun(job_id=job_a.id, status=JobStatus.COMPLETED, convergence_achieved=True)
    run_b = CalculationRun(job_id=job_b.id, status=JobStatus.COMPLETED, convergence_achieved=True)
    result_a = Result(
        calculation_run_id=run_a.id,
        result_type=job_a.calc_type,
        data={"total_energy": -1.0},
        derived_structure_ids=[relaxed_a.id],
    )
    result_b = Result(
        calculation_run_id=run_b.id,
        result_type=job_b.calc_type,
        data={"total_energy": -0.9},
        derived_structure_ids=[relaxed_b.id],
    )
    run_a.result_id = result_a.id
    run_b.result_id = result_b.id
    doc.runs[run_a.id] = run_a
    doc.runs[run_b.id] = run_b
    doc.results[result_a.id] = result_a
    doc.results[result_b.id] = result_b
    site_a = MuonSite(
        label="siteA", status="relaxed", relaxation_run_id=run_a.id, total_energy_eV=-1.0
    )
    site_b = MuonSite(
        label="siteB", status="relaxed", relaxation_run_id=run_b.id, total_energy_eV=-0.9
    )
    doc.sites[site_a.id] = site_a
    doc.sites[site_b.id] = site_b

    window._energy_barriers_controller.generate_paths(str(site_a.id), str(site_b.id), "")
    generated_before = window._energy_barriers_controller.candidates()

    assert generated_before

    window._energy_barriers_controller.select_endpoints(str(site_b.id), str(site_a.id))
    generated_after = window._energy_barriers_controller.candidates()

    assert [candidate.key for candidate in generated_after] == [
        candidate.key for candidate in generated_before
    ]
    window.close()


def test_main_window_energy_barrier_defaults_apply_equivalent_density_kpoints_for_supercell(
    qapp, tmp_path: Path
) -> None:
    window = MainWindow()
    service = ProjectService()
    doc = service.create_project(
        tmp_path / "barrier_supercell_kpoints_doc.mufinder", "BarrierSupercellKPoints"
    )
    window._document = doc

    host = Structure(
        label="host",
        origin="imported",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    doc.structures[host.id] = host
    doc.project.host_structure_id = host.id
    doc.project.recommended_kpoint_grid = (4, 4, 4)
    doc.project.recommended_kpoint_lattice = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]

    supercell_species = ["Si"] * 8 + ["H:mu"]
    supercell_positions_a = [
        [0.0, 0.0, 0.0],
        [0.5, 0.0, 0.0],
        [0.0, 0.5, 0.0],
        [0.5, 0.5, 0.0],
        [0.0, 0.0, 0.5],
        [0.5, 0.0, 0.5],
        [0.0, 0.5, 0.5],
        [0.5, 0.5, 0.5],
        [0.125, 0.125, 0.125],
    ]
    supercell_positions_b = [
        [0.0, 0.0, 0.0],
        [0.5, 0.0, 0.0],
        [0.0, 0.5, 0.0],
        [0.5, 0.5, 0.0],
        [0.0, 0.0, 0.5],
        [0.5, 0.0, 0.5],
        [0.0, 0.5, 0.5],
        [0.5, 0.5, 0.5],
        [0.375, 0.125, 0.125],
    ]
    relaxed_a = Structure(
        label="siteA relaxed",
        origin="muon_relaxation",
        lattice_vectors=[[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]],
        species=supercell_species,
        fractional_positions=supercell_positions_a,
        parent_structure_id=host.id,
        properties={"source_workflow_stage": WorkflowStage.MUON_RELAXATION.value},
    )
    relaxed_b = Structure(
        label="siteB relaxed",
        origin="muon_relaxation",
        lattice_vectors=[[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]],
        species=supercell_species,
        fractional_positions=supercell_positions_b,
        parent_structure_id=host.id,
        properties={"source_workflow_stage": WorkflowStage.MUON_RELAXATION.value},
    )
    doc.structures[relaxed_a.id] = relaxed_a
    doc.structures[relaxed_b.id] = relaxed_b

    job_a = Job(
        label="mu-site-a",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type="castep_positivemuon_relaxation",
        status=JobStatus.COMPLETED,
    )
    job_b = Job(
        label="mu-site-b",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type="castep_positivemuon_relaxation",
        status=JobStatus.COMPLETED,
    )
    doc.jobs[job_a.id] = job_a
    doc.jobs[job_b.id] = job_b
    run_a = CalculationRun(job_id=job_a.id, status=JobStatus.COMPLETED, convergence_achieved=True)
    run_b = CalculationRun(job_id=job_b.id, status=JobStatus.COMPLETED, convergence_achieved=True)
    result_a = Result(
        calculation_run_id=run_a.id,
        result_type=job_a.calc_type,
        data={"total_energy": -1.0},
        derived_structure_ids=[relaxed_a.id],
    )
    result_b = Result(
        calculation_run_id=run_b.id,
        result_type=job_b.calc_type,
        data={"total_energy": -0.9},
        derived_structure_ids=[relaxed_b.id],
    )
    run_a.result_id = result_a.id
    run_b.result_id = result_b.id
    doc.runs[run_a.id] = run_a
    doc.runs[run_b.id] = run_b
    doc.results[result_a.id] = result_a
    doc.results[result_b.id] = result_b
    site_a = MuonSite(
        label="siteA", status="relaxed", relaxation_run_id=run_a.id, total_energy_eV=-1.0
    )
    site_b = MuonSite(
        label="siteB", status="relaxed", relaxation_run_id=run_b.id, total_energy_eV=-0.9
    )
    doc.sites[site_a.id] = site_a
    doc.sites[site_b.id] = site_b

    window._energy_barriers_controller.generate_paths(str(site_a.id), str(site_b.id))
    candidate = window._energy_barriers_controller.candidates()[0]

    jobs = window._energy_barriers_controller.materialize([candidate.key])

    assert len(jobs) == 1
    output_dir = window._job_output_directory(jobs[0])
    assert output_dir is not None
    cell_text = (output_dir / f"{output_dir.name}.cell").read_text(encoding="utf-8")
    assert "KPOINT_MP_GRID 2 2 2" in cell_text
    window.close()


def test_main_window_energy_barriers_view_loads_with_existing_state(qapp, tmp_path: Path) -> None:
    """Navigating to energy barriers with pre-existing generated sources and max_path_length works."""
    window = MainWindow()
    service = ProjectService()
    doc = service.create_project(
        tmp_path / "barrier_existing_state.mufinder", "BarrierExistingState"
    )
    window._document = doc

    host = Structure(
        label="host",
        origin="imported",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "Si"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    doc.structures[host.id] = host
    doc.project.host_structure_id = host.id

    relaxed_a = Structure(
        label="siteA relaxed",
        origin="muon_relaxation",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "Si", "H:mu"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.52, 0.5, 0.5], [0.25, 0.25, 0.25]],
        parent_structure_id=host.id,
        properties={"source_workflow_stage": WorkflowStage.MUON_RELAXATION.value},
    )
    relaxed_b = Structure(
        label="siteB relaxed",
        origin="muon_relaxation",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "Si", "H:mu"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.52, 0.5, 0.5], [0.75, 0.25, 0.25]],
        parent_structure_id=host.id,
        properties={"source_workflow_stage": WorkflowStage.MUON_RELAXATION.value},
    )
    doc.structures[relaxed_a.id] = relaxed_a
    doc.structures[relaxed_b.id] = relaxed_b

    job_a = Job(
        label="mu-site-a",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type="castep_positivemuon_relaxation",
        status=JobStatus.COMPLETED,
    )
    job_b = Job(
        label="mu-site-b",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type="castep_positivemuon_relaxation",
        status=JobStatus.COMPLETED,
    )
    doc.jobs[job_a.id] = job_a
    doc.jobs[job_b.id] = job_b
    run_a = CalculationRun(job_id=job_a.id, status=JobStatus.COMPLETED, convergence_achieved=True)
    run_b = CalculationRun(job_id=job_b.id, status=JobStatus.COMPLETED, convergence_achieved=True)
    result_a = Result(
        calculation_run_id=run_a.id,
        result_type=job_a.calc_type,
        data={"total_energy": -1.0},
        derived_structure_ids=[relaxed_a.id],
    )
    result_b = Result(
        calculation_run_id=run_b.id,
        result_type=job_b.calc_type,
        data={"total_energy": -0.9},
        derived_structure_ids=[relaxed_b.id],
    )
    run_a.result_id = result_a.id
    run_b.result_id = result_b.id
    doc.runs[run_a.id] = run_a
    doc.runs[run_b.id] = run_b
    doc.results[result_a.id] = result_a
    doc.results[result_b.id] = result_b
    site_a = MuonSite(
        label="siteA", status="relaxed", relaxation_run_id=run_a.id, total_energy_eV=-1.0
    )
    site_b = MuonSite(
        label="siteB", status="relaxed", relaxation_run_id=run_b.id, total_energy_eV=-0.9
    )
    doc.sites[site_a.id] = site_a
    doc.sites[site_b.id] = site_b

    # Add hops first so state has generated_sources and max_path_length_ang.
    window._energy_barriers_controller.generate_paths(str(site_a.id), str(site_b.id), "4.0")
    assert doc.ui_state.get("energy_barriers_form", {}).get("generated_sources")

    # Simulate re-opening the project: create a fresh window that only has the document.
    window2 = MainWindow()
    window2._document = doc

    # Navigate to energy barriers — this is what happens when the user opens the section.
    window2._ensure_energy_barriers_view()
    window2._energy_barriers_controller.refresh_view()  # Must not raise

    # The view should show the generated paths.
    candidates = window2._energy_barriers_controller.candidates()
    assert len(candidates) > 0

    # NEB configure dialog values must be gettable without error.
    definition = window2._energy_barriers_controller.active_definition()
    for candidate in candidates:
        values, _advanced, _extras = window2._energy_barriers_controller.row_configuration(
            definition,
            candidate.key,
            target_lattice=candidate.reactant.structure.lattice_vectors,
        )
        assert isinstance(values, dict)

    window.close()
    window2.close()


def test_main_window_energy_barrier_strips_legacy_tss_params_from_stored_config(
    qapp, tmp_path: Path
) -> None:
    """Legacy projects with zero-value tolerance params and tssearch_lst_max_iter open cleanly."""
    window = MainWindow()
    service = ProjectService()
    doc = service.create_project(tmp_path / "barrier_legacy_doc.mufinder", "BarrierLegacy")
    window._document = doc

    host = Structure(
        label="host",
        origin="imported",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "Si"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    doc.structures[host.id] = host
    doc.project.host_structure_id = host.id

    relaxed_a = Structure(
        label="siteA relaxed",
        origin="muon_relaxation",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "Si", "H:mu"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.52, 0.5, 0.5], [0.25, 0.25, 0.25]],
        parent_structure_id=host.id,
        properties={"source_workflow_stage": WorkflowStage.MUON_RELAXATION.value},
    )
    relaxed_b = Structure(
        label="siteB relaxed",
        origin="muon_relaxation",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "Si", "H:mu"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.52, 0.5, 0.5], [0.75, 0.25, 0.25]],
        parent_structure_id=host.id,
        properties={"source_workflow_stage": WorkflowStage.MUON_RELAXATION.value},
    )
    doc.structures[relaxed_a.id] = relaxed_a
    doc.structures[relaxed_b.id] = relaxed_b

    job_a = Job(
        label="mu-site-a",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type="castep_positivemuon_relaxation",
        status=JobStatus.COMPLETED,
    )
    job_b = Job(
        label="mu-site-b",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type="castep_positivemuon_relaxation",
        status=JobStatus.COMPLETED,
    )
    doc.jobs[job_a.id] = job_a
    doc.jobs[job_b.id] = job_b
    run_a = CalculationRun(job_id=job_a.id, status=JobStatus.COMPLETED, convergence_achieved=True)
    run_b = CalculationRun(job_id=job_b.id, status=JobStatus.COMPLETED, convergence_achieved=True)
    result_a = Result(
        calculation_run_id=run_a.id,
        result_type=job_a.calc_type,
        data={"total_energy": -1.0},
        derived_structure_ids=[relaxed_a.id],
    )
    result_b = Result(
        calculation_run_id=run_b.id,
        result_type=job_b.calc_type,
        data={"total_energy": -0.9},
        derived_structure_ids=[relaxed_b.id],
    )
    run_a.result_id = result_a.id
    run_b.result_id = result_b.id
    doc.runs[run_a.id] = run_a
    doc.runs[run_b.id] = run_b
    doc.results[result_a.id] = result_a
    doc.results[result_b.id] = result_b
    site_a = MuonSite(
        label="siteA", status="relaxed", relaxation_run_id=run_a.id, total_energy_eV=-1.0
    )
    site_b = MuonSite(
        label="siteB", status="relaxed", relaxation_run_id=run_b.id, total_energy_eV=-0.9
    )
    doc.sites[site_a.id] = site_a
    doc.sites[site_b.id] = site_b

    window._energy_barriers_controller.generate_paths(str(site_a.id), str(site_b.id))
    candidate = window._energy_barriers_controller.candidates()[0]

    # Simulate legacy stored config as it would have been written by the old TSS dialog:
    # tssearch_force/disp/energy_tol stored as 0 with cross-reference unit strings,
    # and tssearch_lst_max_iter present as an obsolete keyword.
    definition = window._energy_barriers_controller.ensure_definition([candidate.key])
    assert definition is not None
    definition.parameters["configuration"]["row_settings"] = {
        candidate.key: {
            "parameter_values": {
                "cut_off_energy": {"value": 700.0, "unit": "eV"},
                "fine_cut_off_energy": {"value": 0.0, "unit": "FINE_GMAX"},
                "tssearch_lst_max_iter": 20,
                "tssearch_force_tol": {"value": 0.0, "unit": "GEOM_FORCE_TOL"},
                "tssearch_disp_tol": {"value": 0.0, "unit": "GEOM_DISP_TOL"},
                "tssearch_energy_tol": {"value": 0.0, "unit": "GEOM_ENERGY_TOL"},
            }
        }
    }

    jobs = window._energy_barriers_controller.materialize([candidate.key])

    assert len(jobs) == 1
    output_dir = window._job_output_directory(jobs[0])
    assert output_dir is not None
    param_text = (output_dir / f"{output_dir.name}.param").read_text(encoding="utf-8")
    # Legacy zero-value tolerances and obsolete keyword must not appear in the output.
    assert "FINE_CUT_OFF_ENERGY" not in param_text
    assert "TSSEARCH_FORCE_TOL" not in param_text
    assert "TSSEARCH_DISP_TOL" not in param_text
    assert "TSSEARCH_ENERGY_TOL" not in param_text
    assert "TSSEARCH_LST_MAX_ITER" not in param_text
    # Valid user-configured value must still be written.
    assert "CUT_OFF_ENERGY : 700" in param_text
    window.close()


def test_main_window_neb_inherits_kpoints_from_reactant_relaxation_cell_file(
    qapp, tmp_path: Path
) -> None:
    """NEB jobs inherit the k-point grid from the reactant relaxation's output cell file."""
    window = MainWindow()
    service = ProjectService()
    doc = service.create_project(
        tmp_path / "barrier_cell_kpoints_doc.mufinder", "BarrierCellKPoints"
    )
    window._document = doc

    doc.project.recommended_kpoint_grid = (4, 4, 4)
    # Deliberately omit recommended_kpoint_lattice so the project-default scaling path cannot work.

    host = Structure(
        label="host",
        origin="imported",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    doc.structures[host.id] = host
    doc.project.host_structure_id = host.id

    supercell_species = ["Si"] * 8 + ["H:mu"]
    supercell_positions_a = [
        [0.0, 0.0, 0.0],
        [0.5, 0.0, 0.0],
        [0.0, 0.5, 0.0],
        [0.5, 0.5, 0.0],
        [0.0, 0.0, 0.5],
        [0.5, 0.0, 0.5],
        [0.0, 0.5, 0.5],
        [0.5, 0.5, 0.5],
        [0.125, 0.125, 0.125],
    ]
    supercell_positions_b = [
        [0.0, 0.0, 0.0],
        [0.5, 0.0, 0.0],
        [0.0, 0.5, 0.0],
        [0.5, 0.5, 0.0],
        [0.0, 0.0, 0.5],
        [0.5, 0.0, 0.5],
        [0.0, 0.5, 0.5],
        [0.5, 0.5, 0.5],
        [0.375, 0.125, 0.125],
    ]
    relaxed_a = Structure(
        label="siteA relaxed",
        origin="muon_relaxation",
        lattice_vectors=[[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]],
        species=supercell_species,
        fractional_positions=supercell_positions_a,
        parent_structure_id=host.id,
        properties={"source_workflow_stage": WorkflowStage.MUON_RELAXATION.value},
    )
    relaxed_b = Structure(
        label="siteB relaxed",
        origin="muon_relaxation",
        lattice_vectors=[[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]],
        species=supercell_species,
        fractional_positions=supercell_positions_b,
        parent_structure_id=host.id,
        properties={"source_workflow_stage": WorkflowStage.MUON_RELAXATION.value},
    )
    doc.structures[relaxed_a.id] = relaxed_a
    doc.structures[relaxed_b.id] = relaxed_b

    job_a = Job(
        label="mu-site-a",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type="castep_positivemuon_relaxation",
        status=JobStatus.COMPLETED,
    )
    job_b = Job(
        label="mu-site-b",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type="castep_positivemuon_relaxation",
        status=JobStatus.COMPLETED,
    )
    doc.jobs[job_a.id] = job_a
    doc.jobs[job_b.id] = job_b
    run_a = CalculationRun(job_id=job_a.id, status=JobStatus.COMPLETED, convergence_achieved=True)
    run_b = CalculationRun(job_id=job_b.id, status=JobStatus.COMPLETED, convergence_achieved=True)
    result_a = Result(
        calculation_run_id=run_a.id,
        result_type=job_a.calc_type,
        data={"total_energy": -1.0},
        derived_structure_ids=[relaxed_a.id],
    )
    result_b = Result(
        calculation_run_id=run_b.id,
        result_type=job_b.calc_type,
        data={"total_energy": -0.9},
        derived_structure_ids=[relaxed_b.id],
    )
    run_a.result_id = result_a.id
    run_b.result_id = result_b.id
    doc.runs[run_a.id] = run_a
    doc.runs[run_b.id] = run_b
    doc.results[result_a.id] = result_a
    doc.results[result_b.id] = result_b
    site_a = MuonSite(
        label="siteA", status="relaxed", relaxation_run_id=run_a.id, total_energy_eV=-1.0
    )
    site_b = MuonSite(
        label="siteB", status="relaxed", relaxation_run_id=run_b.id, total_energy_eV=-0.9
    )
    doc.sites[site_a.id] = site_a
    doc.sites[site_b.id] = site_b

    # Write the reactant job's output cell file with the supercell k-point grid.
    source_dir_a = doc.project_root / "files" / WorkflowStage.MUON_RELAXATION.value / job_a.label
    source_dir_a.mkdir(parents=True, exist_ok=True)
    (source_dir_a / f"{job_a.label}.cell").write_text(
        "\n".join(
            [
                "%BLOCK LATTICE_CART",
                "ang",
                "8.0 0.0 0.0",
                "0.0 8.0 0.0",
                "0.0 0.0 8.0",
                "%ENDBLOCK LATTICE_CART",
                "%BLOCK POSITIONS_FRAC",
                "Si 0.0 0.0 0.0",
                "H:mu 0.125 0.125 0.125",
                "%ENDBLOCK POSITIONS_FRAC",
                "KPOINT_MP_GRID 2 2 2",
                "",
            ]
        ),
        encoding="utf-8",
    )

    window._energy_barriers_controller.generate_paths(str(site_a.id), str(site_b.id))
    candidate = window._energy_barriers_controller.candidates()[0]
    jobs = window._energy_barriers_controller.materialize([candidate.key])

    assert len(jobs) == 1
    output_dir = window._job_output_directory(jobs[0])
    assert output_dir is not None
    cell_text = (output_dir / f"{output_dir.name}.cell").read_text(encoding="utf-8")
    # Must use supercell grid from reactant job's cell file, not the raw project default (4 4 4).
    assert "KPOINT_MP_GRID 2 2 2" in cell_text
    assert "KPOINT_MP_GRID 4 4 4" not in cell_text
    window.close()


def test_main_window_generates_same_site_energy_barrier_paths(qapp, tmp_path: Path) -> None:
    window = MainWindow()
    service = ProjectService()
    doc = service.create_project(tmp_path / "barrier_same_site_doc.mufinder", "BarrierSameSite")
    window._document = doc

    host = Structure(
        label="host",
        origin="imported",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "Si"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    doc.structures[host.id] = host
    doc.project.host_structure_id = host.id

    relaxed = Structure(
        label="siteA relaxed",
        origin="muon_relaxation",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "Si", "H:mu"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.52, 0.5, 0.5], [0.25, 0.25, 0.25]],
        parent_structure_id=host.id,
        properties={"source_workflow_stage": WorkflowStage.MUON_RELAXATION.value},
    )
    doc.structures[relaxed.id] = relaxed

    job = Job(
        label="mu-site-a",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type="castep_positivemuon_relaxation",
        status=JobStatus.COMPLETED,
    )
    doc.jobs[job.id] = job
    run = CalculationRun(job_id=job.id, status=JobStatus.COMPLETED, convergence_achieved=True)
    result = Result(
        calculation_run_id=run.id,
        result_type=job.calc_type,
        data={"total_energy": -1.0},
        derived_structure_ids=[relaxed.id],
    )
    run.result_id = result.id
    doc.runs[run.id] = run
    doc.results[result.id] = result
    site = MuonSite(label="siteA", status="relaxed", relaxation_run_id=run.id, total_energy_eV=-1.0)
    doc.sites[site.id] = site

    window._energy_barriers_controller.generate_paths(str(site.id), str(site.id), "")
    generated = window._energy_barriers_controller.candidates()

    assert generated
    assert all(candidate.path.length_ang > 0.0 for candidate in generated)
    assert all(candidate.reactant.site.id == site.id for candidate in generated)
    assert all(candidate.product.site.id == site.id for candidate in generated)
    window.close()


def test_main_window_generates_energy_barrier_paths_with_user_max_length(
    qapp, tmp_path: Path, monkeypatch
) -> None:
    told: list[str] = []
    monkeypatch.setattr(
        QMessageBox, "information", lambda _parent, title, _text: told.append(title)
    )
    window = MainWindow()
    service = ProjectService()
    doc = service.create_project(tmp_path / "barrier_max_length_doc.mufinder", "BarrierMaxLength")
    window._document = doc

    host = Structure(
        label="host",
        origin="imported",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Si", "Si"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    doc.structures[host.id] = host
    doc.project.host_structure_id = host.id

    relaxed_a = Structure(
        label="siteA relaxed",
        origin="muon_relaxation",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Si", "Si", "H:mu"],
        fractional_positions=[[0.98, 0.0, 0.0], [0.52, 0.5, 0.5], [0.25, 0.25, 0.25]],
        parent_structure_id=host.id,
        properties={"source_workflow_stage": WorkflowStage.MUON_RELAXATION.value},
    )
    relaxed_b = Structure(
        label="siteB relaxed",
        origin="muon_relaxation",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Si", "Si", "H:mu"],
        fractional_positions=[[0.98, 0.0, 0.0], [0.52, 0.5, 0.5], [0.75, 0.25, 0.25]],
        parent_structure_id=host.id,
        properties={"source_workflow_stage": WorkflowStage.MUON_RELAXATION.value},
    )
    doc.structures[relaxed_a.id] = relaxed_a
    doc.structures[relaxed_b.id] = relaxed_b

    job_a = Job(
        label="mu-site-a",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type="castep_positivemuon_relaxation",
        status=JobStatus.COMPLETED,
    )
    job_b = Job(
        label="mu-site-b",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type="castep_positivemuon_relaxation",
        status=JobStatus.COMPLETED,
    )
    doc.jobs[job_a.id] = job_a
    doc.jobs[job_b.id] = job_b
    run_a = CalculationRun(job_id=job_a.id, status=JobStatus.COMPLETED, convergence_achieved=True)
    run_b = CalculationRun(job_id=job_b.id, status=JobStatus.COMPLETED, convergence_achieved=True)
    result_a = Result(
        calculation_run_id=run_a.id,
        result_type=job_a.calc_type,
        data={"total_energy": -1.0},
        derived_structure_ids=[relaxed_a.id],
    )
    result_b = Result(
        calculation_run_id=run_b.id,
        result_type=job_b.calc_type,
        data={"total_energy": -0.9},
        derived_structure_ids=[relaxed_b.id],
    )
    run_a.result_id = result_a.id
    run_b.result_id = result_b.id
    doc.runs[run_a.id] = run_a
    doc.runs[run_b.id] = run_b
    doc.results[result_a.id] = result_a
    doc.results[result_b.id] = result_b
    site_a = MuonSite(
        label="siteA", status="relaxed", relaxation_run_id=run_a.id, total_energy_eV=-1.0
    )
    site_b = MuonSite(
        label="siteB", status="relaxed", relaxation_run_id=run_b.id, total_energy_eV=-0.9
    )
    doc.sites[site_a.id] = site_a
    doc.sites[site_b.id] = site_b

    added = window._energy_barriers_controller.generate_paths(str(site_a.id), str(site_b.id), "1.9")

    # No hop is that short: Add hops says so, stays open, and changes nothing.
    assert added is False
    assert told == ["No hops found"]
    assert window._energy_barriers_controller.candidates() == []
    form = window._document.ui_state.get("energy_barriers_form", {})
    assert "max_path_length_ang" not in form
    window.close()


def test_main_window_removes_energy_barrier_generated_path(qapp, tmp_path: Path) -> None:
    window = MainWindow()
    service = ProjectService()
    doc = service.create_project(tmp_path / "barrier_remove_doc.mufinder", "BarrierRemove")
    window._document = doc

    host = Structure(
        label="host",
        origin="imported",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "Si"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    doc.structures[host.id] = host
    doc.project.host_structure_id = host.id

    relaxed_a = Structure(
        label="siteA relaxed",
        origin="muon_relaxation",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "Si", "H:mu"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.52, 0.5, 0.5], [0.25, 0.25, 0.25]],
        parent_structure_id=host.id,
        properties={"source_workflow_stage": WorkflowStage.MUON_RELAXATION.value},
    )
    relaxed_b = Structure(
        label="siteB relaxed",
        origin="muon_relaxation",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "Si", "H:mu"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.52, 0.5, 0.5], [0.75, 0.25, 0.25]],
        parent_structure_id=host.id,
        properties={"source_workflow_stage": WorkflowStage.MUON_RELAXATION.value},
    )
    doc.structures[relaxed_a.id] = relaxed_a
    doc.structures[relaxed_b.id] = relaxed_b

    job_a = Job(
        label="mu-site-a",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type="castep_positivemuon_relaxation",
        status=JobStatus.COMPLETED,
    )
    job_b = Job(
        label="mu-site-b",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type="castep_positivemuon_relaxation",
        status=JobStatus.COMPLETED,
    )
    doc.jobs[job_a.id] = job_a
    doc.jobs[job_b.id] = job_b
    run_a = CalculationRun(job_id=job_a.id, status=JobStatus.COMPLETED, convergence_achieved=True)
    run_b = CalculationRun(job_id=job_b.id, status=JobStatus.COMPLETED, convergence_achieved=True)
    result_a = Result(
        calculation_run_id=run_a.id,
        result_type=job_a.calc_type,
        data={"total_energy": -1.0},
        derived_structure_ids=[relaxed_a.id],
    )
    result_b = Result(
        calculation_run_id=run_b.id,
        result_type=job_b.calc_type,
        data={"total_energy": -0.9},
        derived_structure_ids=[relaxed_b.id],
    )
    run_a.result_id = result_a.id
    run_b.result_id = result_b.id
    doc.runs[run_a.id] = run_a
    doc.runs[run_b.id] = run_b
    doc.results[result_a.id] = result_a
    doc.results[result_b.id] = result_b
    site_a = MuonSite(
        label="siteA", status="relaxed", relaxation_run_id=run_a.id, total_energy_eV=-1.0
    )
    site_b = MuonSite(
        label="siteB", status="relaxed", relaxation_run_id=run_b.id, total_energy_eV=-0.9
    )
    doc.sites[site_a.id] = site_a
    doc.sites[site_b.id] = site_b

    window._energy_barriers_controller.generate_paths(str(site_a.id), str(site_b.id), "")
    candidate = window._energy_barriers_controller.candidates()[0]
    definition = window._energy_barriers_controller.ensure_definition([candidate.key])

    assert definition is not None

    window._energy_barriers_controller.remove_keys([candidate.key])

    assert candidate.key not in {
        str(source.get("key", "")).strip()
        for source in energy_barrier_generated_sources(window._document)
    }
    assert candidate.key not in {
        str(source.get("key", "")).strip()
        for source in definition.parameters["configuration"].get("sources", [])
        if isinstance(source, dict)
    }
    window.close()


def test_main_window_records_energy_barrier_result_from_ts_file(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow()
    service = ProjectService()
    doc = service.create_project(tmp_path / "barrier_result_doc.mufinder", "BarrierResult")
    window._document = doc

    definition = CalculationDefinition(
        workflow_stage=WorkflowStage.ENERGY_BARRIERS,
        calc_type="castep_transition_state_search_set",
        parameters={
            "output_directory": "files/energy_barriers",
            "job_ids_by_label": {},
        },
    )
    doc.calculations[definition.id] = definition

    job = service.add_job(
        doc,
        label="barrier_siteA_to_siteB_path1",
        workflow_stage=WorkflowStage.ENERGY_BARRIERS,
        calc_type=TRANSITION_STATE_SEARCH_CALC_TYPE,
    )
    definition.parameters["job_ids_by_label"] = {"source-key": str(job.id)}
    output_dir = window._job_output_directory(job)
    assert output_dir is not None
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{output_dir.name}.ts").write_text("placeholder", encoding="utf-8")

    def _fake_parse(_path):
        return TransitionStatePath(
            images=(
                TransitionStateImage(
                    label="REA",
                    iteration=1,
                    reaction_coordinate=0.0,
                    energy=-1.0,
                    lattice_vectors=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                    species=("Si",),
                    cartesian_positions=((0.0, 0.0, 0.0),),
                    forces=((0.0, 0.0, 0.0),),
                ),
                TransitionStateImage(
                    label="TST",
                    iteration=1,
                    reaction_coordinate=0.5,
                    energy=-0.8,
                    lattice_vectors=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                    species=("Si",),
                    cartesian_positions=((0.0, 0.0, 0.0),),
                    forces=((0.0, 0.0, 0.0),),
                ),
                TransitionStateImage(
                    label="PRO",
                    iteration=1,
                    reaction_coordinate=1.0,
                    energy=-0.9,
                    lattice_vectors=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                    species=("Si",),
                    cartesian_positions=((0.0, 0.0, 0.0),),
                    forces=((0.0, 0.0, 0.0),),
                ),
            )
        )

    # The ``.ts`` is parsed once by the off-thread collector
    # (mufinder.services.job_artifacts) and carried to both the controller's
    # validate_artifacts and build_result, so patch the collector's parse helper.
    monkeypatch.setattr(job_artifacts_module, "parse_transition_state_file", _fake_parse)

    window._jobs._on_local_job_finished(
        job.id, jobs_controller_module.CastepResult(completed=True, total_energy=-1.0)
    )

    stored = next(iter(doc.results.values()))
    assert stored.result_type == TRANSITION_STATE_SEARCH_CALC_TYPE
    assert stored.data["barrier_height_eV"] == 0.19999999999999996
    assert stored.data["num_images"] == 3

    window.close()


def test_main_window_materializes_neb_jobs_directly_from_endpoints(qapp, tmp_path: Path) -> None:
    # The simplified workflow: NEB is seeded straight from the two relaxed endpoints with no
    # transition-state search. A CASTEP NEB job still needs an INTERMEDIATE structure, so the
    # app seeds an IDPP central image (or the linear midpoint, its fallback) and writes both a
    # product and an intermediate block.
    window = MainWindow()
    service = ProjectService()
    doc = service.create_project(tmp_path / "barrier_neb_endpoints.mufinder", "BarrierNebEndpoints")
    window._document = doc

    host = Structure(
        label="host",
        origin="imported",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "Si"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    doc.structures[host.id] = host
    doc.project.host_structure_id = host.id

    relaxed_a = Structure(
        label="siteA relaxed",
        origin="muon_relaxation",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "Si", "H:mu"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.52, 0.5, 0.5], [0.25, 0.25, 0.25]],
        parent_structure_id=host.id,
        properties={"atomic_spins": [1.0, -1.0, 0.0]},
    )
    relaxed_b = Structure(
        label="siteB relaxed",
        origin="muon_relaxation",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "Si", "H:mu"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.52, 0.5, 0.5], [0.75, 0.25, 0.25]],
        parent_structure_id=host.id,
        properties={"atomic_spins": [1.0, -1.0, 0.0]},
    )
    doc.structures[relaxed_a.id] = relaxed_a
    doc.structures[relaxed_b.id] = relaxed_b

    site_a = MuonSite(label="siteA", status="relaxed")
    site_b = MuonSite(label="siteB", status="relaxed")
    doc.sites[site_a.id] = site_a
    doc.sites[site_b.id] = site_b

    # Only the endpoint path source exists: no TS job, no job_ids_by_label, no TS result.
    _add_transition_state_search_set_definition(
        doc,
        input_structure_ids=[relaxed_a.id, relaxed_b.id],
        input_site_ids=[site_a.id, site_b.id],
        parameters={
            "method": "NEB",
            "sources": [
                {
                    "key": "source-key",
                    "label": "siteA_to_siteB_path1",
                    "reactant_site_id": str(site_a.id),
                    "product_site_id": str(site_b.id),
                    "reactant_run_id": str(uuid4()),
                    "product_run_id": str(uuid4()),
                    "reactant_job_id": str(uuid4()),
                    "product_job_id": str(uuid4()),
                    "reactant_structure_id": str(relaxed_a.id),
                    "product_structure_id": str(relaxed_b.id),
                    "path_start_fractional": [0.25, 0.25, 0.25],
                    "path_end_fractional": [0.75, 0.25, 0.25],
                    "path_length_ang": 2.5,
                }
            ],
        },
    )

    jobs = window._energy_barriers_controller.materialize(["source-key"])

    assert len(jobs) == 1
    assert jobs[0].calc_type == NUDGED_ELASTIC_BAND_CALC_TYPE
    output_dir = window._job_output_directory(jobs[0])
    assert output_dir is not None
    cell_text = (output_dir / f"{output_dir.name}.cell").read_text(encoding="utf-8")
    param_text = (output_dir / f"{output_dir.name}.param").read_text(encoding="utf-8")
    assert "%BLOCK POSITIONS_FRAC_PRODUCT" in cell_text
    # CASTEP NEB requires the intermediate; the app supplies an IDPP-seeded central image. We don't
    # assert its exact (optimiser-determined) coordinates, only that the block exists and carries
    # the muon as a tagged species with three fractional coordinates.
    assert "%BLOCK POSITIONS_FRAC_INTERMEDIATE" in cell_text
    intermediate_section = cell_text.split("%BLOCK POSITIONS_FRAC_INTERMEDIATE", 1)[1]
    intermediate_section = intermediate_section.split("%ENDBLOCK POSITIONS_FRAC_INTERMEDIATE", 1)[0]
    muon_line = next(
        line for line in intermediate_section.splitlines() if line.strip().startswith("H:mu")
    )
    muon_coords = [float(value) for value in muon_line.split()[1:4]]
    assert len(muon_coords) == 3
    assert "TSSEARCH_METHOD : NEB" in param_text
    # Climbing image is locked on, and the image count defaults to an odd value (11).
    assert "TSSEARCH_NEB_CLIMBING : TRUE" in param_text
    assert "TSSEARCH_MAX_PATH_POINTS : 11" in param_text

    window.close()


def test_main_window_applies_neb_row_configuration_to_materialized_job(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow()
    service = ProjectService()
    doc = service.create_project(
        tmp_path / "barrier_neb_row_config_doc.mufinder", "BarrierNebRowConfig"
    )
    window._document = doc
    doc.project.recommended_cutoff_energy = 680.0

    host = Structure(
        label="host",
        origin="imported",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "Si"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    doc.structures[host.id] = host
    doc.project.host_structure_id = host.id

    relaxed_a = Structure(
        label="siteA relaxed",
        origin="muon_relaxation",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "Si", "H:mu"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.52, 0.5, 0.5], [0.25, 0.25, 0.25]],
        parent_structure_id=host.id,
        properties={"atomic_spins": [1.0, -1.0, 0.0]},
    )
    relaxed_b = Structure(
        label="siteB relaxed",
        origin="muon_relaxation",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "Si", "H:mu"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.52, 0.5, 0.5], [0.75, 0.25, 0.25]],
        parent_structure_id=host.id,
        properties={"atomic_spins": [1.0, -1.0, 0.0]},
    )
    doc.structures[relaxed_a.id] = relaxed_a
    doc.structures[relaxed_b.id] = relaxed_b

    site_a = MuonSite(label="siteA", status="relaxed")
    site_b = MuonSite(label="siteB", status="relaxed")
    doc.sites[site_a.id] = site_a
    doc.sites[site_b.id] = site_b

    definition = _add_transition_state_search_set_definition(
        doc,
        input_structure_ids=[relaxed_a.id, relaxed_b.id],
        input_site_ids=[site_a.id, site_b.id],
        parameters={
            "method": "LSTQST",
            "sources": [
                {
                    "key": "source-key",
                    "label": "siteA_to_siteB_path1",
                    "reactant_site_id": str(site_a.id),
                    "product_site_id": str(site_b.id),
                    "reactant_run_id": str(uuid4()),
                    "product_run_id": str(uuid4()),
                    "reactant_job_id": str(uuid4()),
                    "product_job_id": str(uuid4()),
                    "reactant_structure_id": str(relaxed_a.id),
                    "product_structure_id": str(relaxed_b.id),
                    "path_start_fractional": [0.25, 0.25, 0.25],
                    "path_end_fractional": [0.75, 0.25, 0.25],
                    "path_length_ang": 2.5,
                }
            ],
        },
    )

    ts_job = service.add_job(
        doc,
        label="barrier_siteA_to_siteB_path1",
        workflow_stage=WorkflowStage.ENERGY_BARRIERS,
        calc_type=TRANSITION_STATE_SEARCH_CALC_TYPE,
    )
    definition.parameters["job_ids_by_label"] = {"source-key": str(ts_job.id)}
    ts_run = CalculationRun(job_id=ts_job.id, status=JobStatus.COMPLETED, convergence_achieved=True)
    ts_path = doc.project_root / "files" / "energy_barriers" / ts_job.label / f"{ts_job.label}.ts"
    ts_path.parent.mkdir(parents=True, exist_ok=True)
    ts_path.write_text("placeholder", encoding="utf-8")
    ts_result = Result(
        calculation_run_id=ts_run.id,
        result_type=TRANSITION_STATE_SEARCH_CALC_TYPE,
        data={
            "transition_state_file": str(ts_path),
            "barrier_height_eV": 0.2,
            "num_images": 3,
        },
    )
    ts_run.result_id = ts_result.id
    doc.runs[ts_run.id] = ts_run
    doc.results[ts_result.id] = ts_result

    monkeypatch.setattr(
        energy_barriers_controller_module,
        "parse_transition_state_file",
        lambda _path: TransitionStatePath(
            images=(
                TransitionStateImage(
                    label="REA",
                    iteration=1,
                    reaction_coordinate=0.0,
                    energy=-1.0,
                    lattice_vectors=((5.0, 0.0, 0.0), (0.0, 5.0, 0.0), (0.0, 0.0, 5.0)),
                    species=("Si", "Si", "H:mu"),
                    cartesian_positions=((0.0, 0.0, 0.0), (2.6, 2.5, 2.5), (1.25, 1.25, 1.25)),
                    forces=((0.0, 0.0, 0.0),) * 3,
                ),
                TransitionStateImage(
                    label="TST",
                    iteration=1,
                    reaction_coordinate=0.5,
                    energy=-0.8,
                    lattice_vectors=((5.0, 0.0, 0.0), (0.0, 5.0, 0.0), (0.0, 0.0, 5.0)),
                    species=("Si", "Si", "H:mu"),
                    cartesian_positions=((0.0, 0.0, 0.0), (2.6, 2.5, 2.5), (2.5, 1.25, 1.25)),
                    forces=((0.0, 0.0, 0.0),) * 3,
                ),
                TransitionStateImage(
                    label="PRO",
                    iteration=1,
                    reaction_coordinate=1.0,
                    energy=-0.9,
                    lattice_vectors=((5.0, 0.0, 0.0), (0.0, 5.0, 0.0), (0.0, 0.0, 5.0)),
                    species=("Si", "Si", "H:mu"),
                    cartesian_positions=((0.0, 0.0, 0.0), (2.6, 2.5, 2.5), (3.75, 1.25, 1.25)),
                    forces=((0.0, 0.0, 0.0),) * 3,
                ),
            )
        ),
    )

    neb_definition = window._energy_barriers_controller.ensure_definition(["source-key"])
    assert neb_definition is not None
    neb_definition.parameters["configuration"]["row_settings"] = {
        "source-key": {
            "parameter_values": {
                "kpoint_mp_grid": [1, 1, 2],
                "tssearch_neb_max_iter": 24,
                "tssearch_max_path_points": 8,
                "tssearch_force_tol": {"value": 0.15, "unit": "eV/ang"},
            }
        }
    }

    jobs = window._energy_barriers_controller.materialize(["source-key"])

    assert len(jobs) == 1
    output_dir = window._job_output_directory(jobs[0])
    assert output_dir is not None
    cell_text = (output_dir / f"{output_dir.name}.cell").read_text(encoding="utf-8")
    param_text = (output_dir / f"{output_dir.name}.param").read_text(encoding="utf-8")
    assert "KPOINT_MP_GRID 1 1 2" in cell_text
    assert "CUT_OFF_ENERGY : 680" in param_text
    assert "TSSEARCH_NEB_MAX_ITER : 24" in param_text
    # An even configured image count is rounded up to the next odd value for climbing NEB.
    assert "TSSEARCH_MAX_PATH_POINTS : 9" in param_text
    # A user-set force tolerance is written through in eV/Å.
    assert "TSSEARCH_FORCE_TOL : 0.15 eV/ang" in param_text


def test_energy_barrier_neb_specs_expose_force_tol_editable_with_castep_default(qapp) -> None:
    # TSSEARCH_FORCE_TOL is an editable NEB row defaulting to CASTEP's own value (0.05), surfaced in
    # eV/Å rather than its H/BOHR catalog unit so the editor labels it the way the .castep reports.
    window = MainWindow()
    try:
        spec = next(
            (
                s
                for s in window._energy_barriers_controller.parameter_specs()
                if s.name == "tssearch_force_tol"
            ),
            None,
        )
        assert spec is not None, "tssearch_force_tol should be an exposed NEB parameter"
        assert spec.unit == "eV/ang"
        assert spec.value_type == "physical"
        assert spec.default_value == ValueWithUnit(0.05, "eV/ang")
    finally:
        window.close()


def test_main_window_records_neb_result_and_loads_preview(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow()
    service = ProjectService()
    doc = service.create_project(tmp_path / "barrier_neb_preview_doc.mufinder", "BarrierNebPreview")
    window._document = doc

    host = Structure(
        label="host",
        origin="imported",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "Si"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    doc.structures[host.id] = host
    doc.project.host_structure_id = host.id

    definition = CalculationDefinition(
        workflow_stage=WorkflowStage.ENERGY_BARRIERS,
        calc_type="castep_nudged_elastic_band_set",
        parameters={
            "output_directory": "files/energy_barriers_neb",
            "job_ids_by_label": {},
        },
    )
    doc.calculations[definition.id] = definition

    job = service.add_job(
        doc,
        label="barrier_siteA_to_siteB_path1_neb",
        workflow_stage=WorkflowStage.ENERGY_BARRIERS,
        calc_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
    )
    definition.parameters["job_ids_by_label"] = {"source-key": str(job.id)}
    output_dir = window._job_output_directory(job)
    assert output_dir is not None
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{output_dir.name}.ts").write_text("placeholder", encoding="utf-8")

    def _fake_parse(_path):
        return TransitionStatePath(
            images=(
                TransitionStateImage(
                    label="REA",
                    iteration=1,
                    reaction_coordinate=0.0,
                    energy=-1.0,
                    lattice_vectors=((5.0, 0.0, 0.0), (0.0, 5.0, 0.0), (0.0, 0.0, 5.0)),
                    species=("Si", "Si", "H:mu"),
                    cartesian_positions=((0.0, 0.0, 0.0), (2.5, 2.5, 2.5), (1.25, 1.25, 1.25)),
                    forces=((0.0, 0.0, 0.0),) * 3,
                ),
                TransitionStateImage(
                    label="TST",
                    iteration=1,
                    reaction_coordinate=0.5,
                    energy=-0.8,
                    lattice_vectors=((5.0, 0.0, 0.0), (0.0, 5.0, 0.0), (0.0, 0.0, 5.0)),
                    species=("Si", "Si", "H:mu"),
                    cartesian_positions=((0.0, 0.0, 0.0), (2.5, 2.5, 2.5), (2.5, 1.25, 1.25)),
                    forces=((0.0, 0.0, 0.0),) * 3,
                ),
                TransitionStateImage(
                    label="PRO",
                    iteration=1,
                    reaction_coordinate=1.0,
                    energy=-0.9,
                    lattice_vectors=((5.0, 0.0, 0.0), (0.0, 5.0, 0.0), (0.0, 0.0, 5.0)),
                    species=("Si", "Si", "H:mu"),
                    cartesian_positions=((0.0, 0.0, 0.0), (2.5, 2.5, 2.5), (3.75, 1.25, 1.25)),
                    forces=((0.0, 0.0, 0.0),) * 3,
                ),
            )
        )

    # Completion parses the ``.ts`` once via the off-thread collector
    # (mufinder.services.job_artifacts). The later result-preview selection
    # (``EnergyBarriersController.show_path``) is a separate on-demand
    # parse in the controller module, so patch both.
    monkeypatch.setattr(job_artifacts_module, "parse_transition_state_file", _fake_parse)
    monkeypatch.setattr(
        energy_barriers_controller_module, "parse_transition_state_file", _fake_parse
    )

    window._jobs._on_local_job_finished(
        job.id, jobs_controller_module.CastepResult(completed=True, total_energy=-1.0)
    )

    stored = next(iter(doc.results.values()))
    assert stored.result_type == NUDGED_ELASTIC_BAND_CALC_TYPE
    assert stored.data["barrier_height_eV"] == 0.19999999999999996
    assert stored.data["num_images"] == 3

    window._ensure_energy_barriers_view()
    window._energy_barriers_controller.refresh_view()
    results_table = window._energy_barriers_view._sources_table
    assert results_table.rowCount() == 1

    window._energy_barriers_view._sources_table.selectRow(0)

    assert window._energy_barriers_view._profile_plot.point_count() == 3
    assert window._energy_barriers_view._preview_position_label.text() == "Image 1 / 3"
    assert results_table.item(0, 2).text() == "+200 meV"
    assert results_table.item(0, 3).text() == "–"
    assert results_table.item(0, 4).text() == "+100 meV"
    assert results_table.item(0, 5).text() == "NEB"
    window._energy_barriers_view._preview_next_button.click()
    assert window._energy_barriers_view._preview_position_label.text() == "Image 2 / 3"

    window.close()


def test_main_window_jobs_table_includes_cluster_columns(qapp) -> None:
    window = MainWindow()

    headers = [
        window._job_dashboard.table.horizontalHeaderItem(index).text()
        for index in range(window._job_dashboard.table.columnCount())
    ]

    assert headers == ["Job", "Stage", "Status", "Where", "Job ID", "Runtime", "Cores", "Action"]
    assert window._job_dashboard.table.property("squareTopCorners") == "true"
    header = window._job_dashboard.table.horizontalHeader()
    # Every column is sized by the dashboard, never by Qt on each cell change.
    for column in range(window._job_dashboard.table.columnCount()):
        assert header.sectionResizeMode(column) == QHeaderView.ResizeMode.Fixed
    dock = window.findChild(QDockWidget, "jobDashboardDock")
    assert dock is not None
    window.close()


def test_main_window_navigator_uses_custom_panel_header(qapp) -> None:
    window = MainWindow()

    panel = window.findChild(QFrame, "projectTreePanel")
    header = window.findChild(QFrame, "projectTreePanelHeader")
    body = window.findChild(QFrame, "projectTreePanelBody")
    title = window.findChild(QLabel, "projectTreePanelTitle")

    assert panel is not None
    assert header is not None
    assert body is not None
    assert title is not None
    assert title.text() == ""
    # The header holds the project's name alone: no home button beside it.
    assert window.findChild(QToolButton, "projectHomeButton") is None
    assert panel.minimumWidth() == 180

    window.close()


def test_main_window_navigator_header_shows_the_project_name(qapp, tmp_path: Path) -> None:
    window = MainWindow()

    doc = ProjectService().create_project(tmp_path / "ui_flat_tree_doc.mufinder", "CoF2")
    window._document = doc
    window._refresh_ui_after_project_change()

    title = window.findChild(QLabel, "projectTreePanelTitle")
    assert title is not None
    assert title.text() == "CoF2"
    assert title.toolTip() == "CoF2"
    assert [row.label for row in window._project_navigator.rows()[:3]] == [
        "Project Home",
        "Journal",
        "Prepare",
    ]
    assert window._project_navigator.has_route("host_structure")
    assert window._main_stack.currentWidget() is window._home_page
    assert window._home_page.content_stack.currentWidget() is window._home_page.project_page
    # The project home is a row like every page: the current one.
    assert window._project_navigator.current_route() == PROJECT_HOME_ROUTE

    window.close()


def test_project_home_names_the_project_and_opens_the_journal(qapp, tmp_path: Path) -> None:
    window = MainWindow()

    doc = ProjectService().create_project(tmp_path / "project_home_doc.mufinder", "Home")
    window._document = doc
    window._refresh_ui_after_project_change()
    window._show_project_home()
    home = window._home_page.project_home
    home.refresh()

    assert home.name_label.text() == "Home"
    assert home.stage_title.text() == "Host Structure"
    assert not hasattr(main_window_module, "ProjectHomeTrailWidget")

    pixmap = QPixmap(960, 620)
    home.resize(960, 620)
    home.render(pixmap)
    assert not pixmap.isNull()

    home.journal_button.click()
    assert window._main_stack.currentWidget() is window._journal_view

    window.close()


def test_project_home_opens_the_stage_left_off_at_and_stores_no_stage(qapp, tmp_path: Path) -> None:
    window = MainWindow()

    doc = ProjectService().create_project(tmp_path / "project_home_stage_doc.mufinder", "Stage")
    window._document = doc
    window._refresh_ui_after_project_change()
    window._show_project_home()
    home = window._home_page.project_home
    home.refresh()

    home.open_stage_button.click()

    assert window._main_stack.currentWidget() is window._host_structure_view
    assert "project_home_stage" not in doc.ui_state

    window.close()


def test_project_home_row_returns_to_project_home(qapp, tmp_path: Path) -> None:
    window = MainWindow()

    doc = ProjectService().create_project(tmp_path / "project_home_button_doc.mufinder", "Home")
    window._document = doc
    window._refresh_ui_after_project_change()

    window._set_active_route("host_structure")
    assert window._main_stack.currentWidget() is window._host_structure_view

    select_route(window, PROJECT_HOME_ROUTE)

    assert window._main_stack.currentWidget() is window._home_page
    assert window._home_page.content_stack.currentWidget() is window._home_page.project_page
    assert window._project_navigator.current_route() == PROJECT_HOME_ROUTE
    assert window._project_navigator.active_route() is None

    window.close()


def test_main_window_workflow_completion_roles_track_project_defaults(
    qapp,
    tmp_path: Path,
) -> None:
    window = MainWindow()

    service = ProjectService()
    doc = service.create_project(tmp_path / "ui_progress_doc.mufinder", "UI Progress")
    window._document = doc
    window._refresh_ui_after_project_change()

    host_row = window._project_navigator.row("host_structure")
    cutoff_row = window._project_navigator.row("convergence_cutoff")
    kpoint_row = window._project_navigator.row("convergence_kpoint")
    pristine_row = window._project_navigator.row("pristine_relaxation")
    convergence_row = window._project_navigator.row("convergence")

    assert host_row is not None
    assert cutoff_row is not None
    assert kpoint_row is not None
    assert pristine_row is not None
    assert convergence_row is not None

    assert host_row.status is not StageStatus.COMPLETE
    assert cutoff_row.status is not StageStatus.COMPLETE
    assert kpoint_row.status is not StageStatus.COMPLETE
    assert pristine_row.status is not StageStatus.COMPLETE
    assert convergence_row.status is not StageStatus.COMPLETE

    doc.project.host_structure_id = uuid4()
    doc.project.recommended_cutoff_energy = 500.0
    doc.project.recommended_kpoint_grid = (2, 2, 2)
    doc.comparison_tables[uuid4()] = ComparisonTable(label="Comparison 1")
    window._refresh_navigator()

    host_row = window._project_navigator.row("host_structure")
    cutoff_row = window._project_navigator.row("convergence_cutoff")
    kpoint_row = window._project_navigator.row("convergence_kpoint")
    pristine_row = window._project_navigator.row("pristine_relaxation")
    convergence_row = window._project_navigator.row("convergence")

    assert host_row is not None
    assert cutoff_row is not None
    assert kpoint_row is not None
    assert pristine_row is not None
    assert convergence_row is not None

    assert host_row.status is StageStatus.COMPLETE
    assert cutoff_row.status is StageStatus.COMPLETE
    assert kpoint_row.status is StageStatus.COMPLETE
    assert pristine_row.status is StageStatus.COMPLETE
    assert convergence_row.status is StageStatus.COMPLETE

    assert "Load a host structure" in host_row.tooltip
    assert "project default cutoff" in cutoff_row.tooltip.lower()
    assert "project default k-point" in kpoint_row.tooltip.lower()
    assert "comparison table" in pristine_row.tooltip.lower()

    window.close()


def test_main_window_refreshes_uep_and_muon_site_completion_from_live_document(
    qapp,
    tmp_path: Path,
) -> None:
    window = MainWindow()

    service = ProjectService()
    doc = service.create_project(tmp_path / "ui_uep_muon_progress_doc.mufinder", "UEP Progress")
    window._document = doc
    window._refresh_ui_after_project_change()

    uep_row = window._project_navigator.row("uep")
    muon_row = window._project_navigator.row("muon_candidates")

    assert uep_row is not None
    assert muon_row is not None
    assert uep_row.status is not StageStatus.COMPLETE
    assert muon_row.status is not StageStatus.COMPLETE

    doc.jobs[uuid4()] = Job(
        label="uep_PBE",
        workflow_stage=WorkflowStage.UEP,
        calc_type="castep_uep_source",
        status=JobStatus.COMPLETED,
    )
    doc.sites[uuid4()] = MuonSite(
        label="UEP Cluster 1",
        generation_method="uep_cluster",
        status="staged",
    )

    window._refresh_jobs_table()
    window._refresh_muon_generation_table()

    uep_row = window._project_navigator.row("uep")
    muon_row = window._project_navigator.row("muon_candidates")
    assert uep_row is not None
    assert muon_row is not None
    assert uep_row.status is StageStatus.COMPLETE
    assert muon_row.status is StageStatus.COMPLETE

    summary = summarize_project(doc)
    assert summary.stage("uep").status == StageStatus.COMPLETE
    assert summary.stage("muon_candidates").status == StageStatus.COMPLETE

    window.close()


def test_main_window_muon_relaxation_workflow_complete_when_table_jobs_done(
    qapp,
    tmp_path: Path,
) -> None:
    window = MainWindow()
    service = ProjectService()
    doc = service.create_project(
        tmp_path / "ui_muon_relax_progress.mufinder", "Muon Relax Progress"
    )

    first_job = service.add_job(
        doc,
        label="Relax A",
        workflow_stage=main_window_module.WorkflowStage.MUON_RELAXATION,
        calc_type=MUON_RELAXATION_CALC_TYPES["positive_muon"],
    )
    first_job.status = JobStatus.COMPLETED
    second_job = service.add_job(
        doc,
        label="Relax B",
        workflow_stage=main_window_module.WorkflowStage.MUON_RELAXATION,
        calc_type=MUON_RELAXATION_CALC_TYPES["positive_muon"],
    )
    second_job.status = JobStatus.ACTIVE
    second_job.activity = JobActivity.QUEUED
    extra_job = service.add_job(
        doc,
        label="Historical Relax",
        workflow_stage=main_window_module.WorkflowStage.MUON_RELAXATION,
        calc_type=MUON_RELAXATION_CALC_TYPES["positive_muon"],
    )
    extra_job.status = JobStatus.ACTIVE
    extra_job.activity = JobActivity.RUNNING
    definition = CalculationDefinition(
        workflow_stage=main_window_module.WorkflowStage.MUON_RELAXATION,
        calc_type="castep_muon_relaxation",
        parameters={
            "configuration": {
                "rows": [
                    {
                        "site_id": str(uuid4()),
                        "label": "Relax A",
                        "initial_fractional_position": [0.1, 0.2, 0.3],
                        "charge_state": "positive_muon",
                    },
                    {
                        "site_id": str(uuid4()),
                        "label": "Relax B",
                        "initial_fractional_position": [0.4, 0.5, 0.6],
                        "charge_state": "positive_muon",
                    },
                ]
            },
            "job_ids_by_label": {
                "positivemuon:Relax A": str(first_job.id),
                "positivemuon:Relax B": str(second_job.id),
            },
        },
    )
    doc.calculations[definition.id] = definition
    doc.ui_state[window._ACTIVE_MUON_RELAXATION_DEFINITION_KEY] = str(definition.id)
    window._document = doc
    window._refresh_ui_after_project_change()

    relaxation_row = window._project_navigator.row("muon_relaxations")

    assert relaxation_row is not None
    assert relaxation_row.tooltip == "Complete when: All structural relaxations completed."
    assert relaxation_row.status is not StageStatus.COMPLETE

    second_job.status = JobStatus.COMPLETED
    window._refresh_navigator()

    relaxation_row = window._project_navigator.row("muon_relaxations")
    assert relaxation_row is not None
    assert relaxation_row.status is StageStatus.COMPLETE

    window.close()


def test_main_window_persists_and_restores_geometry_via_qsettings(qapp) -> None:
    window = MainWindow()
    window.show()
    # Move to a distinctive position, but keep the window's current (already
    # screen-fitting) size, so the post-restore clamp_to_screen() call in
    # __init__ (SC-3/SC-4) is a no-op here and does not itself relocate the
    # window -- this test is about the QSettings save/restore wiring, not
    # about clamp_to_screen, which has its own dedicated coverage in
    # test_screen_utils.py.
    window.move(37, 41)
    qapp.processEvents()

    # closeEvent saves geometry under _MAIN_WINDOW_GEOMETRY_KEY without a
    # document loaded (no save-project prompt), exercising the persistence
    # path added alongside the small-screen sizing fixes.
    window.close()

    settings = window._settings
    saved = settings.value(window._MAIN_WINDOW_GEOMETRY_KEY)
    assert saved is not None

    # _isolate_qsettings redirects QSettings to a shared per-test tmp_path, so
    # a second MainWindow constructed in the same test reads back the same
    # store and restores the geometry saved above.
    reloaded_window = MainWindow()
    try:
        avail = reloaded_window.screen().availableGeometry()
        if (
            window.frameGeometry().width() <= avail.width()
            and window.frameGeometry().height() <= avail.height()
        ):
            assert reloaded_window.pos().x() == window.pos().x()
            assert reloaded_window.pos().y() == window.pos().y()
        else:
            # The window itself does not fit this screen (e.g. a small
            # offscreen-platform test display): clamp_to_screen legitimately
            # repositions it, so just confirm restoreGeometry actually ran by
            # checking the restored frame stays fully on-screen.
            frame = reloaded_window.frameGeometry()
            assert avail.left() <= frame.left()
            assert avail.top() <= frame.top()
    finally:
        reloaded_window.close()


def test_main_window_task_farming_dispatch_covers_neb_jobs(qapp, tmp_path: Path) -> None:
    """``_task_farming_for_job`` must resolve NEB jobs, not just quantum phonon ones.

    Both runners use this to decide whether to read ``<seed>_farm001.*`` instead
    of ``<seed>.*``. If a NEB job reports "unfarmed" here, the runner parses the
    master ``.castep`` stub -- which carries neither the band nor the failure --
    and the job's real outcome is lost.
    """

    window = MainWindow()
    service = ProjectService()
    doc = service.create_project(tmp_path / "farm_dispatch.mufinder", "FarmDispatch")
    window._document = doc

    host = Structure(
        label="host",
        origin="import",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    doc.structures[host.id] = host

    job = service.add_job(
        doc,
        label="barrier_siteA_to_siteB_neb",
        workflow_stage=WorkflowStage.ENERGY_BARRIERS,
        calc_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
    )
    definition = service.register_nudged_elastic_band_definition(
        doc,
        input_structure_ids=[host.id],
        input_site_ids=[],
        parameters={
            "method": "NEB",
            "row_settings": {
                "source-key": {
                    "parameter_values": {},
                    "added_advanced": [],
                    "num_farms": 3,
                }
            },
        },
        output_directory=doc.project_root / "files" / "energy_barriers_neb",
        job_ids_by_label={"source-key": str(job.id)},
    )
    assert definition is not None

    assert window._jobs._task_farming_for_job(job) == (True, 3)
    assert window._jobs._farm_counts_for_jobs([job]) == {"barrier_siteA_to_siteB_neb": 3}
    window.close()


def test_main_window_task_farming_reports_off_for_unfarmed_neb_jobs(qapp, tmp_path: Path) -> None:
    window = MainWindow()
    service = ProjectService()
    doc = service.create_project(tmp_path / "farm_off.mufinder", "FarmOff")
    window._document = doc

    host = Structure(
        label="host",
        origin="import",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    doc.structures[host.id] = host

    job = service.add_job(
        doc,
        label="barrier_siteA_to_siteB_neb",
        workflow_stage=WorkflowStage.ENERGY_BARRIERS,
        calc_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
    )
    service.register_nudged_elastic_band_definition(
        doc,
        input_structure_ids=[host.id],
        input_site_ids=[],
        parameters={"method": "NEB"},
        output_directory=doc.project_root / "files" / "energy_barriers_neb",
        job_ids_by_label={"source-key": str(job.id)},
    )

    assert window._jobs._task_farming_for_job(job) == (False, None)
    assert window._jobs._farm_counts_for_jobs([job]) == {}
    window.close()


def test_main_window_neb_submit_passes_farm_settings_to_local_runner(
    qapp, tmp_path: Path, monkeypatch
) -> None:
    """The NEB row's farm count reaches the runner, which needs it to know that
    the finished job's outputs carry CASTEP's ``_farmNNN`` seedname suffix.

    ``_task_farming_for_job`` is consulted at five separate call sites; this
    pins the local submit path end to end so a missed site cannot regress
    silently into "job completed but no .ts found"."""

    window = MainWindow()
    service = ProjectService()
    doc = service.create_project(tmp_path / "farm_submit.mufinder", "FarmSubmit")
    window._document = doc

    host = Structure(
        label="host",
        origin="import",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    doc.structures[host.id] = host

    job = service.add_job(
        doc,
        label="barrier_siteA_to_siteB_neb",
        workflow_stage=WorkflowStage.ENERGY_BARRIERS,
        calc_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
    )
    service.register_nudged_elastic_band_definition(
        doc,
        input_structure_ids=[host.id],
        input_site_ids=[],
        parameters={
            "method": "NEB",
            "row_settings": {
                "source-key": {
                    "parameter_values": {},
                    "added_advanced": [],
                    "num_farms": 4,
                }
            },
        },
        output_directory=doc.project_root / "files" / "energy_barriers_neb",
        job_ids_by_label={"source-key": str(job.id)},
    )
    output_dir = doc.project_root / "files" / "energy_barriers_neb" / job.label
    output_dir.mkdir(parents=True, exist_ok=True)

    submit_calls: list[dict[str, object]] = []
    monkeypatch.setattr(
        window._local_runner,
        "submit",
        lambda **kwargs: submit_calls.append(kwargs),
    )

    window._job_execution.submit_local_jobs(
        [job],
        num_cores=8,
        max_concurrent=1,
        castep_executable="/bin/castep",
        mpirun_path="/bin/mpirun",
        eligible_statuses={JobStatus.DEFINED},
        task_farming_for_job=window._jobs._task_farming_for_job,
        retrieve_flags_for_job=window._jobs._cluster_retrieve_flags,
    )

    assert len(submit_calls) == 1
    assert submit_calls[0]["task_farming_enabled"] is True
    assert submit_calls[0]["num_farms"] == 4
    assert submit_calls[0]["retrieve_ts"] is True
    window.close()


def test_main_window_fallback_collection_reads_farmed_ts(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The no-carrier fallback path must resolve the farm count too.

    ``_on_local_job_finished`` collects synchronously when no artifacts carrier
    is supplied (reconciliation and retry paths). Collecting at the default of
    one farm there would look for <seed>.ts, which a task-farmed run never
    writes -- failing a job that actually succeeded."""

    window = MainWindow()
    service = ProjectService()
    doc = service.create_project(tmp_path / "farmed_fallback.mufinder", "FarmedFallback")
    window._document = doc

    host = Structure(
        label="host",
        origin="imported",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "Si"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    doc.structures[host.id] = host
    doc.project.host_structure_id = host.id

    job = service.add_job(
        doc,
        label="barrier_siteA_to_siteB_farmed_neb",
        workflow_stage=WorkflowStage.ENERGY_BARRIERS,
        calc_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
    )
    service.register_nudged_elastic_band_definition(
        doc,
        input_structure_ids=[host.id],
        input_site_ids=[],
        parameters={
            "method": "NEB",
            "row_settings": {
                "source-key": {
                    "parameter_values": {},
                    "added_advanced": [],
                    "num_farms": 3,
                }
            },
        },
        output_directory=doc.project_root / "files" / "energy_barriers_neb",
        job_ids_by_label={"source-key": str(job.id)},
    )

    output_dir = window._job_output_directory(job)
    assert output_dir is not None
    output_dir.mkdir(parents=True, exist_ok=True)
    # Exactly what a farmed CASTEP run leaves behind: the band under the farm
    # seedname, and no unfarmed .ts at all.
    (output_dir / f"{output_dir.name}_farm001.ts").write_text("placeholder", encoding="utf-8")
    assert not (output_dir / f"{output_dir.name}.ts").exists()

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

    window._jobs._on_local_job_finished(
        job.id, jobs_controller_module.CastepResult(completed=True, total_energy=-1.0)
    )

    assert job_status_word(job) != "failed"
    stored = next(iter(doc.results.values()))
    assert stored.result_type == NUDGED_ELASTIC_BAND_CALC_TYPE
    assert stored.data["num_images"] == 2
    # The recorded trajectory path is the farmed file the collector actually read.
    assert stored.data["transition_state_file"].endswith("_farm001.ts")
    window.close()


def test_main_window_missing_farmed_ts_names_the_farmed_file(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing-output failure names the file the collector looked for.

    Reporting <seed>.ts for a farmed job would send the user hunting for a file
    CASTEP never writes."""

    window = MainWindow()
    service = ProjectService()
    doc = service.create_project(tmp_path / "farmed_missing.mufinder", "FarmedMissing")
    window._document = doc

    host = Structure(
        label="host",
        origin="imported",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "Si"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    doc.structures[host.id] = host
    doc.project.host_structure_id = host.id

    job = service.add_job(
        doc,
        label="barrier_siteA_to_siteB_farmed_neb",
        workflow_stage=WorkflowStage.ENERGY_BARRIERS,
        calc_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
    )
    service.register_nudged_elastic_band_definition(
        doc,
        input_structure_ids=[host.id],
        input_site_ids=[],
        parameters={
            "method": "NEB",
            "row_settings": {
                "source-key": {
                    "parameter_values": {},
                    "added_advanced": [],
                    "num_farms": 2,
                }
            },
        },
        output_directory=doc.project_root / "files" / "energy_barriers_neb",
        job_ids_by_label={"source-key": str(job.id)},
    )
    output_dir = window._job_output_directory(job)
    assert output_dir is not None
    output_dir.mkdir(parents=True, exist_ok=True)

    failures: list[str] = []
    monkeypatch.setattr(
        window._jobs,
        "_on_local_job_failed",
        lambda _job_id, message: failures.append(message),
    )

    window._jobs._on_local_job_finished(
        job.id, jobs_controller_module.CastepResult(completed=True, total_energy=-1.0)
    )

    assert len(failures) == 1
    assert "_farm001.ts" in failures[0]
    window.close()


def test_main_window_quantum_sources_show_energy_relative_to_comparable_minimum(
    qapp, tmp_path: Path
) -> None:
    """The dE column offsets each site by the lowest site with the same charge state and cell.

    ``MuonSite.total_energy_eV`` stores the absolute total energy, so two
    positive-muon sites in the same cell must read 0 and their difference,
    while a muonium site and a positive-muon site in a larger cell are each the
    zero of their own group rather than being compared across charge or cell.
    """

    window = MainWindow()
    service = ProjectService()
    doc = service.create_project(tmp_path / "quantum_relative_energy.mufinder", "Quantum dE")
    window._document = doc
    positive = "castep_positivemuon_relaxation"
    low = add_relaxed_muon_site(
        doc, label="low", charge_calc_type=positive, species=["Si", "H:mu"], total_energy=-100.0
    )
    high = add_relaxed_muon_site(
        doc, label="high", charge_calc_type=positive, species=["Si", "H:mu"], total_energy=-99.75
    )
    muonium = add_relaxed_muon_site(
        doc,
        label="mu0",
        charge_calc_type="castep_muonium_relaxation",
        species=["Si", "H:mu"],
        total_energy=-250.0,
    )
    supercell = add_relaxed_muon_site(
        doc,
        label="big",
        charge_calc_type=positive,
        species=["Si", "Si", "H:mu"],
        total_energy=-300.0,
    )

    relative = quantum_source_relative_energies(window._quantum_corrections_controller.candidates())

    assert relative[str(low.id)] == pytest.approx(0.0)
    assert relative[str(high.id)] == pytest.approx(0.25)
    assert relative[str(muonium.id)] == pytest.approx(0.0)
    assert relative[str(supercell.id)] == pytest.approx(0.0)

    choose_page_sites(
        window._quantum_corrections_controller,
        [str(site.id) for site in (low, high, muonium, supercell)],
    )
    table = window._quantum_corrections_view._sources_table
    assert table.horizontalHeaderItem(2).text() == "Mode"
    assert table.horizontalHeaderItem(3).text() == "Status"
    assert table.horizontalHeaderItem(4).text() == "ΔE (eV)"
    assert table.horizontalHeaderItem(6).text() == "Δ(E + ZPE) (eV)"
    shown = {
        table.item(row, 0).text(): table.item(row, 4).text() for row in range(table.rowCount())
    }
    assert shown == {"low": "0.000", "high": "+0.250", "mu0": "0.000", "big": "0.000"}

    endpoint_labels = {
        row.key: row.label for row in window._energy_barriers_controller.endpoint_rows()
    }
    assert endpoint_labels[str(high.id)] == "high · positive muon (+250 meV)"
    assert endpoint_labels[str(low.id)] == "low · positive muon"

    window.close()


def test_main_window_configures_neb_paths_through_the_dialog(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mufinder.app.workflow_config_codecs import workflow_row_configuration

    window = MainWindow()
    doc = ProjectService().create_project(tmp_path / "neb_configure.mufinder", "NEBConfigure")
    window._document = doc
    positive = "castep_positivemuon_relaxation"
    sites = [
        add_relaxed_muon_site(
            doc, label=label, charge_calc_type=positive, species=["Si", "H:mu"], total_energy=-1.0
        )
        for label in ("siteA", "siteB")
    ]
    source: dict[str, object] = {"key": "path-1", "label": "siteA_to_siteB_path1", "path_index": 1}
    for side, site in zip(("reactant", "product"), sites, strict=True):
        run = doc.runs[site.relaxation_run_id]
        source[f"{side}_site_id"] = str(site.id)
        source[f"{side}_run_id"] = str(run.id)
        source[f"{side}_job_id"] = str(run.job_id)
        source[f"{side}_structure_id"] = str(doc.results[run.result_id].derived_structure_ids[0])
    source.update(
        path_start_fractional=[0.25, 0.25, 0.25],
        path_end_fractional=[0.75, 0.25, 0.25],
        path_length_ang=2.5,
    )
    doc.ui_state["energy_barriers_form"] = {"generated_sources": [source]}

    opened: list[dict[str, object]] = []

    class _FakeNebDialog:
        def __init__(self, **kwargs) -> None:
            opened.append(dict(kwargs))

        def setWindowTitle(self, title: str) -> None:  # noqa: N802 - Qt API naming.
            opened[-1]["title"] = title

        def exec(self):
            return QDialog.DialogCode.Accepted

        def deleteLater(self) -> None:  # noqa: N802 - Qt API naming.
            opened[-1]["deleted"] = True

        def collect_values(self) -> dict[str, object]:
            return {"tssearch_max_path_points": 13}

        def advanced_names(self) -> tuple[str, ...]:
            return ()

        def untouched_mixed_names(self) -> set[str]:
            return set()

        def num_farms(self) -> int:
            return 4

    monkeypatch.setattr(
        energy_barriers_controller_module, "NudgedElasticBandConfigDialog", _FakeNebDialog
    )

    window._energy_barriers_controller.configure_paths(["path-1"])

    assert len(opened) == 1
    assert opened[0]["title"] == "Configure NEB parameters"
    assert opened[0]["intro_text"].startswith("Included paths: 'siteA → siteB · ")
    assert opened[0]["read_only"] is False
    assert opened[0]["values"]["tssearch_max_path_points"] == 11
    definition = window._energy_barriers_controller.active_definition()
    params, _advanced, extras = workflow_row_configuration(definition, "path-1")
    assert params == {"tssearch_max_path_points": 13}
    assert extras == {"num_farms": 4}
    assert opened[0]["deleted"] is True
    window.close()
