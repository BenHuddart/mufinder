"""Every visible control on every workflow page has a name a screen reader can announce.

The census opens each page of a project with the shared host structure, with
one row on every page that lists rows (a staged job, a stored field result, a
source or a result), and counts the visible
controls a screen reader could only announce by their kind ("button",
"edit", "table"). A control counts as unnamed when it is a button whose text
is empty or one character, a line edit, combo box, spin box, item view or
slider, and it has no accessible name and no ``QLabel`` buddy (a form-layout
row label is a buddy). Line edits inside a combo or spin box, and table
headers, are not counted.

``UNNAMED_CONTROL_BUDGET`` is a ratchet: a page may have at most its budget
of unnamed controls, a page that is not listed (every new page) has none, and
a budget above a page's count fails until it is lowered.

The Job Dashboard is counted like a page, with one job listed: the tray's
header strip and its jobs table.

The same count runs on every parameter dialog a workflow opens, and each must
have no unnamed control; each parameter's ⓘ and Reset buttons have names of
their own, which say the keyword. It also runs on the quantum
analysis dialog across its tabs, whose help buttons follow the same
``Info on <thing>`` naming pattern.
"""

from __future__ import annotations

from uuid import uuid4

import pytest
from PySide6.QtWidgets import (
    QAbstractButton,
    QComboBox,
    QDialog,
    QLabel,
    QLineEdit,
    QPushButton,
    QTabWidget,
    QToolButton,
    QWidget,
)

from mufinder.app.continue_relaxation_dialog import ContinueRelaxationDialog
from mufinder.app.energy_barriers_widget import EnergyBarrierSourceRow
from mufinder.app.hyperfine_coupling_widget import HyperfineSourceRow
from mufinder.app.magnetic_analysis_dialogs import NuclearRelaxationDialog
from mufinder.app.param_dialog import INFO_GLYPH, ParameterDialog
from mufinder.app.quantum_corrections_widget import QuantumSourceRow
from mufinder.app.workflow_controllers.energy_barriers import EnergyBarriersController
from mufinder.app.workflow_controllers.hyperfine_coupling import HyperfineCouplingController
from mufinder.app.workflow_controllers.quantum_corrections import QuantumCorrectionsController
from mufinder.app.workflow_dialogs import (
    HyperfineCouplingConfigDialog,
    NudgedElasticBandConfigDialog,
    QuantumCorrectionsConfigDialog,
)
from mufinder.domain.charge_states import MUONIUM_CHARGE_STATE, POSITIVE_MUON_CHARGE_STATE
from tests.support.accessible_names import buddy_addresses, counted_controls, unnamed_controls
from tests.support.dashboard import add_dashboard_job
from tests.support.energy_barriers import full_hop_card
from tests.support.field_results import field_result
from tests.support.main_window import flush_dashboard

PAGE_ROUTES = (
    "host_structure",
    "convergence",
    "convergence_cutoff",
    "convergence_kpoint",
    "pristine_relaxation",
    "uep",
    "muon_candidates",
    "muon_relaxations",
    "muon_analysis",
    "muon_sites",
    "magnetic_fields",
    "magnetic_fields:polarisation",
    "hyperfine_coupling",
    "quantum_corrections",
    "energy_barriers",
    "provenance_log",
)

#: The census's name for the Job Dashboard tray, counted after the pages.
DASHBOARD = "job_dashboard"

# Unnamed visible controls each page may still have. Lower an entry when a
# page's count falls; never raise one, and never add a page.
UNNAMED_CONTROL_BUDGET: dict[str, int] = {}


def _stage_rows(window, document) -> None:
    """Give every page that stages job rows one row, so its row controls are counted."""

    window._convergence_view._add_row(300.0)
    window._kpoint_convergence_view._add_row((2, 2, 2))
    window._pristine_relaxation_view._add_row()
    window._uep_view._add_row()
    window._muon_relaxation_view.add_staged_sites(
        [{"id": str(uuid4()), "label": "Manual Site 1", "fractional_position": [0.1, 0.2, 0.3]}],
        charge_states=(POSITIVE_MUON_CHARGE_STATE, MUONIUM_CHARGE_STATE),
    )
    # Magnetic Fields + Polarisation both list a completed durable row with stored field results.
    from mufinder.science.magnetic_structure import MagneticStructureModel
    from mufinder.services.magnetic_field_rows import add_manual_row, store_row_field_result
    from mufinder.services.magnetic_structures import create_magnetic_structure
    from tests.support.magnetic_fields import z_moment_component

    mag_struct = create_magnetic_structure(
        document,
        name="FM",
        model=MagneticStructureModel(components=(z_moment_component("c1", "FM", 0),)),
    )
    mf_row = add_manual_row(
        document,
        (0.5, 0.0, 0.0),
        label="Site 1",
        magnetic_structure_id=mag_struct.id,
    )
    store_row_field_result(
        document,
        mf_row.id,
        kind="commensurate",
        results=[field_result((0.0, 0.0, 0.01)).to_json()],
    )
    from mufinder.science.polarisation_simulation import PolarisationSettings
    from mufinder.services.magnetic_field_rows import magnetic_field_row_owner
    from mufinder.services.polarisation_simulations import (
        SimulationSource,
        run_polarisation_simulation,
        store_polarisation_simulation,
    )

    sim = run_polarisation_simulation(
        document,
        title="ZF powder",
        settings=PolarisationSettings(end_time_us=1.0, include_nuclear_fields=False),
        sources=[SimulationSource(magnetic_field_row_owner(mf_row.id), "", "Site 1", 1.0)],
    )
    store_polarisation_simulation(document, sim)
    window._magnetic_fields_controller.refresh_view()
    window._polarisation_controller.refresh_view()


def _show_hyperfine_rows(window) -> None:
    view = window._hyperfine_coupling_view
    view.set_sources([HyperfineSourceRow("mu1", "mu1", "Positive muon", "relax-mu1", "ready")])


def _show_quantum_rows(window) -> None:
    view = window._quantum_corrections_view
    view.set_sources(
        [QuantumSourceRow("mu1", "mu1", "Positive muon", "0.00", "9", "relax-mu1", "1", "ready")]
    )


def _show_energy_barrier_rows(window) -> None:
    view = window._energy_barriers_view
    view.set_sources(
        [EnergyBarrierSourceRow("mu1-mu2", "mu1 → mu2", "1.0 Å", "completed", band_key="neb-1")]
    )
    # The step card with every action shown, so each of its controls is named.
    view._sources_table.selectRow(0)
    view.set_hop_card(full_hop_card("mu1-mu2"))


# The source pages rebuild their rows from the project when they are shown, so
# their rows are put in after the page is showing.
_SHOW_ROWS = {
    "hyperfine_coupling": _show_hyperfine_rows,
    "quantum_corrections": _show_quantum_rows,
    "energy_barriers": _show_energy_barrier_rows,
}


def _census(
    window, qapp, routes=PAGE_ROUTES, show_rows=None, *, dashboard: bool = False
) -> dict[str, list[str]]:
    show_rows = show_rows or {}
    window.show()
    qapp.processEvents()
    unnamed: dict[str, list[str]] = {}
    try:
        for route in routes:
            nav_route = window._page_registry.navigator_route_for(route) or route
            assert window._project_navigator.has_route(nav_route), route
            window._set_active_route(route)
            if route in show_rows:
                show_rows[route](window)
            qapp.processEvents()
            page = window._main_stack.currentWidget()
            unnamed[route] = unnamed_controls(page, buddy_addresses(window))
        if dashboard:
            # The tray opens expanded with the window; nothing here changes its saved state.
            assert window._job_dashboard.table.isVisible()
            unnamed[DASHBOARD] = unnamed_controls(window._job_tray.dock, buddy_addresses(window))
    finally:
        # A shown window with a project asks to save on close; the census
        # changes nothing worth saving.
        window.hide()
    return unnamed


@pytest.fixture
def unnamed_controls_by_page(project_with_host, qapp) -> dict[str, list[str]]:
    window, service, document = project_with_host
    _stage_rows(window, document)
    # One job, so the dashboard row's buttons are counted too.
    add_dashboard_job(service, document, "Job 1", "failed")
    flush_dashboard(window)
    return _census(window, qapp, show_rows=_SHOW_ROWS, dashboard=True)


def test_no_page_has_more_unnamed_controls_than_its_budget(unnamed_controls_by_page) -> None:
    over = {
        route: controls
        for route, controls in unnamed_controls_by_page.items()
        if len(controls) > UNNAMED_CONTROL_BUDGET.get(route, 0)
    }

    assert not over, (
        "Name these controls where they are built (setAccessibleName, or setBuddy on the "
        f"visible label): {over}"
    )


def test_unnamed_control_budget_is_not_stale(unnamed_controls_by_page) -> None:
    stale = {
        route: (budget, len(unnamed_controls_by_page.get(route, ())))
        for route, budget in UNNAMED_CONTROL_BUDGET.items()
        if len(unnamed_controls_by_page.get(route, ())) < budget
    }

    assert not stale, f"Lower these budgets to the page's count (budget, count): {stale}"


def test_nuclear_relaxation_dialog_names_its_fields_and_combos(qapp) -> None:
    # A form-row buddy is not enough here: these report empty or their current value.
    dialog = NuclearRelaxationDialog(muon_site=None, distortion_available=False)
    dialog.show()
    qapp.processEvents()
    try:
        assert unnamed_controls(dialog) == []
        names = {
            widget.accessibleName()
            for widget in dialog.findChildren(QWidget)
            if isinstance(widget, (QLineEdit, QComboBox)) and widget.isVisible()
        }
        assert names == {
            "Field regime",
            "Sample",
            "Crystal-axis direction x",
            "Crystal-axis direction y",
            "Crystal-axis direction z",
        }
    finally:
        dialog.close()


def test_the_site_catalogue_names_every_control(qapp, tmp_path) -> None:
    from mufinder.app.muon_sites_dialog import (
        MARK_AS_STOPPING_SITE_TEXT,
        MARK_AS_TRANSITION_STATE_TEXT,
        MuonSitesDialog,
    )
    from mufinder.services.stopping_sites import SiteSelectionRequest, create_transition_state_site
    from tests.support.muon_sites import host_project, two_site_project

    _service, doc, host = host_project(tmp_path, "Catalogue")
    two_site_project(doc, host)
    ts = create_transition_state_site(doc, (0.5, 0.5, 0.5), name="TS 1")
    dialog = MuonSitesDialog(doc)
    dialog.show()
    qapp.processEvents()
    try:
        assert unnamed_controls(dialog, buddy_addresses(dialog)) == []
        assert dialog.kind_combo.accessibleName() == "Kind"
        assert dialog.reclassify_button.accessibleName() == MARK_AS_TRANSITION_STATE_TEXT
        assert dialog.select_site(ts.id)
        qapp.processEvents()
        assert unnamed_controls(dialog, buddy_addresses(dialog)) == []
        assert dialog.reclassify_button.accessibleName() == MARK_AS_STOPPING_SITE_TEXT
    finally:
        dialog.close()

    select_dialog = MuonSitesDialog(
        doc,
        select=SiteSelectionRequest(prompt="Select transition states", accepted_kinds="all"),
    )
    select_dialog.show()
    qapp.processEvents()
    try:
        assert unnamed_controls(select_dialog, buddy_addresses(select_dialog)) == []
        assert select_dialog.kind_combo.accessibleName() == "Kind"
    finally:
        select_dialog.close()


def test_magnetic_structure_manager_and_sample_editor_name_every_control(
    qapp, tmp_path, monkeypatch
) -> None:
    import mufinder.app.demagnetizing_dialogs as demag_mod
    from mufinder.app.magnetic_structure_manager_dialog import MagneticStructureManagerDialog
    from mufinder.app.sample_editor_dialog import SampleEditorDialog
    from mufinder.science.demagnetization import DemagnetizingSample
    from mufinder.services.magnetic_samples import create_sample
    from mufinder.services.magnetic_structures import create_magnetic_structure
    from tests.support.magnetic_fields import (
        fake_sample_preview_canvas_class,
        feo_host_project,
        two_row_helix_model,
    )

    monkeypatch.setattr(
        demag_mod, "_DemagnetizingPyVistaCanvas", fake_sample_preview_canvas_class()
    )
    _service, doc, host = feo_host_project(tmp_path, "AssetsA11y")
    create_magnetic_structure(doc, name="Helix", model=two_row_helix_model())
    create_sample(
        doc,
        name="Ellipsoid",
        sample=DemagnetizingSample(shape="ellipsoid", semi_axes=(2.0, 1.0, 1.0)),
    )

    mag_dialog = MagneticStructureManagerDialog(
        document=doc, source_structure=host, select_mode=True
    )
    mag_dialog.show()
    qapp.processEvents()
    try:
        assert unnamed_controls(mag_dialog, buddy_addresses(mag_dialog)) == []
    finally:
        mag_dialog.close()

    sample_dialog = SampleEditorDialog(document=doc, source_structure=host, select_mode=True)
    sample_dialog.show()
    qapp.processEvents()
    try:
        assert unnamed_controls(sample_dialog, buddy_addresses(sample_dialog)) == []
        for shape_key in (
            "sphere",
            "infinite_plate",
            "ellipsoid",
            "rectangular_prism",
            "image_plate",
        ):
            sample_dialog._shape.setCurrentIndex(sample_dialog._shape.findData(shape_key))
            if shape_key == "infinite_plate":
                sample_dialog._plate_normal_combo.setCurrentIndex(
                    sample_dialog._plate_normal_combo.findData("directions")
                )
            elif shape_key != "sphere":
                sample_dialog._orientation_mode.setCurrentIndex(
                    sample_dialog._orientation_mode.findData("directions")
                )
            qapp.processEvents()
            assert unnamed_controls(sample_dialog, buddy_addresses(sample_dialog)) == [], shape_key
    finally:
        sample_dialog._discard_confirmed = True
        sample_dialog.close()

    from mufinder.app.sample_photo_dialog import SamplePhotoDialog

    photo_dialog = SamplePhotoDialog()
    photo_dialog.show()
    qapp.processEvents()
    try:
        assert unnamed_controls(photo_dialog, buddy_addresses(photo_dialog)) == []
    finally:
        photo_dialog.close()


def test_the_relaxation_import_dialog_names_every_control(qapp, tmp_path) -> None:
    from mufinder.app.relaxation_import_dialog import RelaxationImportDialog
    from mufinder.services.relaxation_import import scan_relaxation_folder
    from tests.services.test_relaxation_import_scan import HOST_LATTICE, build_folder

    scan = scan_relaxation_folder(build_folder(tmp_path, sites=(1, 2)), host_lattice=HOST_LATTICE)
    dialog = RelaxationImportDialog(scan)
    dialog.show()
    qapp.processEvents()
    try:
        assert unnamed_controls(dialog) == []
        names = {
            widget.accessibleName()
            for widget in counted_controls(dialog)
            if isinstance(widget, QAbstractButton)
        }
        assert names == {"Select converged", "Select none", "Cancel", "Import 2 relaxations"}
    finally:
        dialog.close()


def test_the_cluster_setup_dialog_and_template_editor_name_every_control(qapp, tmp_path) -> None:
    from PySide6.QtCore import QSettings

    from mufinder.app.cluster_setup_dialog import ClusterSetupDialog
    from mufinder.app.template_editor_dialog import TemplateEditorDialog
    from mufinder.domain.cluster import ClusterConfig
    from mufinder.services.script_template import builtin_template_text

    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    editor = TemplateEditorDialog(
        text="",
        starting_text=builtin_template_text("", cluster_name="SCARF"),
        config=ClusterConfig(name="SCARF", hostname="login.example.org"),
        settings=settings,
    )
    editor.show()
    qapp.processEvents()
    try:
        assert unnamed_controls(editor, buddy_addresses(editor)) == []
        views = (editor.editor(), editor.preview(), editor._messages_area)
        assert [view.accessibleName() for view in views] == ["Template", "Preview", "Messages"]
    finally:
        editor.hide()
        editor.deleteLater()

    from tests.support.cluster_profiles import old_scarf_settings

    # An old saved SCARF profile shows the notice of its differences.
    setup = ClusterSetupDialog(settings=old_scarf_settings())
    setup.show()
    qapp.processEvents()
    try:
        assert setup._defaults_notice.isVisible()
        for index in range(setup._tabs.count()):
            setup._tabs.setCurrentIndex(index)
            qapp.processEvents()
            assert unnamed_controls(setup, buddy_addresses(setup)) == [], setup._tabs.tabText(index)
    finally:
        setup.close()


def test_the_detect_variables_dialog_names_every_control(qapp) -> None:
    from mufinder.app.detect_variables_dialog import DetectVariablesDialog
    from mufinder.services.script_template_detect import detect_template_variables

    dialog = DetectVariablesDialog(
        detect_template_variables("#!/bin/bash\n#SBATCH -n 8\nsrun -n 8 castep.mpi quartz\n")
    )
    dialog.show()
    qapp.processEvents()
    try:
        assert unnamed_controls(dialog, buddy_addresses(dialog)) == []
        assert dialog._area.accessibleName() == "Suggested changes"
    finally:
        dialog.hide()
        dialog.deleteLater()


def test_the_quantum_analysis_dialog_names_every_control(qapp, tmp_path, monkeypatch) -> None:
    from mufinder.app.quantum_analysis_dialog import (
        MuonCouplingPairDialog,
        QuantumAnalysisHelpDialog,
    )
    from tests.support.quantum_corrections import open_quantum_analysis_dialog

    dialog = open_quantum_analysis_dialog(tmp_path)
    dialog.show()
    qapp.processEvents()
    try:
        tabs = dialog.findChild(QTabWidget, "quantumAnalysisTabs")
        assert tabs is not None
        assert tabs.count() == 2
        help_buttons: list[QToolButton] = []
        other_pair_buttons: list[QPushButton] = []
        for index in range(tabs.count()):
            tabs.setCurrentIndex(index)
            qapp.processEvents()
            assert unnamed_controls(dialog, buddy_addresses(dialog)) == [], tabs.tabText(index)
            for widget in counted_controls(dialog):
                if (
                    isinstance(widget, QToolButton)
                    and widget.objectName() == "quantumAnalysisHelpButton"
                ):
                    help_buttons.append(widget)
                elif isinstance(widget, QPushButton) and widget.text() == "Other pair…":
                    other_pair_buttons.append(widget)
        assert [(b.text(), b.accessibleName()) for b in help_buttons] == [
            ("?", "Info on Muon's nearest atoms")
        ]
        assert len(other_pair_buttons) == 1
        assert dialog._phonon_amplitude_spin.accessibleName() == "Amplitude (Å)"
        assert dialog._phonon_cycle_spin.accessibleName() == "Cycle time (s)"
        assert dialog._phonon_mode_table.accessibleName() == "Phonon modes"

        # Open the help and other-pair dialogs through their visible buttons.
        opened: list[tuple[type[QDialog], list[str]]] = []

        def inspect_modal(child_dialog: QDialog) -> int:
            child_dialog.show()
            qapp.processEvents()
            try:
                opened.append(
                    (
                        type(child_dialog),
                        unnamed_controls(child_dialog, buddy_addresses(child_dialog)),
                    )
                )
            finally:
                child_dialog.close()
            return 0

        monkeypatch.setattr(QDialog, "exec", inspect_modal)
        help_buttons[0].click()
        other_pair_buttons[0].click()
        assert opened == [
            (QuantumAnalysisHelpDialog, []),
            (MuonCouplingPairDialog, []),
        ]
    finally:
        dialog.close()


def test_census_counts_an_unnamed_control_until_it_is_named_or_labelled(
    project_with_host, qapp
) -> None:
    window, _service, _document = project_with_host
    page = window._host_structure_view
    edit = QLineEdit(page)
    page.layout().addWidget(edit)
    button = QPushButton("x", page)
    page.layout().addWidget(button)

    assert len(_census(window, qapp, ("host_structure",))["host_structure"]) == 2

    edit.setAccessibleName("Example Value")
    label = QLabel("Example action", page)
    page.layout().addWidget(label)
    label.setBuddy(button)

    assert _census(window, qapp, ("host_structure",)) == {"host_structure": []}


def test_census_counts_the_row_controls_of_every_page_that_lists_rows(
    unnamed_controls_by_page, project_with_host
) -> None:
    window, _service, _document = project_with_host
    tables = {
        "convergence_cutoff": window._convergence_view._table,
        "convergence_kpoint": window._kpoint_convergence_view._table,
        "pristine_relaxation": window._pristine_relaxation_view._table,
        "uep": window._uep_view._table,
        "muon_relaxations": window._muon_relaxation_view._table,
        "magnetic_fields": window._magnetic_field_view.table,
        "magnetic_fields:polarisation": window._magnetic_field_view.polarisation_tab.table,
        "hyperfine_coupling": window._hyperfine_coupling_view._sources_table,
        "quantum_corrections": window._quantum_corrections_view._sources_table,
        "energy_barriers": window._energy_barriers_view._sources_table,
    }

    tables[DASHBOARD] = window._job_dashboard.table

    assert set(unnamed_controls_by_page) == {*PAGE_ROUTES, DASHBOARD}
    assert [route for route, table in tables.items() if table.rowCount() == 0] == []
    view = window._muon_relaxation_view
    assert view._table.cellWidget(0, view._REMOVE_COLUMN).accessibleName() == (
        "Remove Manual Site 1 (positive muon)"
    )


def _row_dialog(window, view_name: str, **options) -> ParameterDialog:
    """The dialog a row workflow's Configure opens: its own specs and locked values."""

    view = getattr(window, view_name)
    locked = (
        view._shared_locked_values()
        if hasattr(view, "_shared_locked_values")
        else view._dialog_locked_values(())
    )
    return ParameterDialog(
        specs=list(view._specs),
        workflow_stage=view._WORKFLOW_STAGE,
        locked_values=locked,
        species_options=view._parameter_species_options,
        **options,
    )


def _with_an_added_parameter(dialog: ParameterDialog) -> ParameterDialog:
    """Add the first advanced parameter, so its row's Remove button is counted."""

    dialog.set_advanced_names([dialog._available_advanced_specs()[0].name])
    return dialog


def _continue_relaxation_dialog(window) -> ContinueRelaxationDialog:
    from tests.app.test_continue_relaxation_dialog import _make_dialog

    dialog = _make_dialog(parameter_values={"basis_precision": "FINE"})
    # An edit shows the dialog's changes table, so it is counted too.
    dialog._rows["basis_precision"].editor.set_value("PRECISE")
    return dialog


# Every parameter dialog a workflow opens, built from the workflow's own
# parameter surface: the shared dialog each row workflow opens through
# ``run_row_parameter_dialog``, and the workflow-specific subclasses.
PARAMETER_DIALOGS = {
    "Cut-off convergence": lambda w: _row_dialog(w, "_convergence_view"),
    "Cut-off convergence (added parameter)": lambda w: _with_an_added_parameter(
        _row_dialog(w, "_convergence_view")
    ),
    "Cut-off convergence (read-only)": lambda w: _row_dialog(
        w, "_convergence_view", read_only=True
    ),
    "k-point convergence": lambda w: _row_dialog(w, "_kpoint_convergence_view"),
    "Pristine relaxation": lambda w: _row_dialog(w, "_pristine_relaxation_view"),
    "UEP": lambda w: _row_dialog(w, "_uep_view"),
    "Muon relaxation": lambda w: _row_dialog(w, "_muon_relaxation_view"),
    "Hyperfine coupling": lambda w: HyperfineCouplingConfigDialog(
        specs=HyperfineCouplingController.parameter_specs()
    ),
    "Quantum corrections": lambda w: QuantumCorrectionsConfigDialog(
        specs=QuantumCorrectionsController.parameter_specs(), num_farms=6
    ),
    "Energy barriers": lambda w: NudgedElasticBandConfigDialog(
        specs=EnergyBarriersController.parameter_specs(), num_farms=3
    ),
    "Continue relaxation": _continue_relaxation_dialog,
}


@pytest.mark.parametrize("name", sorted(PARAMETER_DIALOGS))
def test_every_parameter_dialog_names_every_control(main_window, qapp, name) -> None:
    dialog = PARAMETER_DIALOGS[name](main_window)
    dialog.show()
    qapp.processEvents()
    try:
        assert unnamed_controls(dialog, buddy_addresses(dialog)) == []
        # Every keyword has an ⓘ, and every row that can change a Reset (shown once changed);
        # each name says which keyword it acts on, a pair's Reset both of them.
        row_buttons = [
            widget.accessibleName()
            for widget in counted_controls(dialog)
            if isinstance(widget, QToolButton) and widget.text() == INFO_GLYPH
        ]
        infos = sorted(name.removeprefix("Info on ") for name in row_buttons)
        resets = sorted(
            label
            for button in dialog._reset_buttons.values()
            for label in button.accessibleName().removeprefix("Reset ").split(" or ")
        )
        assert len(infos) == len(dialog._rows) and set(resets) <= set(infos), row_buttons
        assert len(set(resets)) == len(resets), resets
        assert all(name.startswith("Info on ") for name in row_buttons), row_buttons
        assert len(set(row_buttons)) == len(row_buttons), row_buttons
        assert dialog._task_display.accessibleName() == "Task"
        assert dialog._search_input.accessibleName() == "Search"
        if isinstance(dialog, (QuantumCorrectionsConfigDialog, NudgedElasticBandConfigDialog)):
            assert dialog._num_farms_spin.accessibleName() == "Farms"
    finally:
        dialog.close()


def test_the_parameter_dialog_census_counts_an_added_parameter_and_the_changes_table(
    main_window, qapp
) -> None:
    added = PARAMETER_DIALOGS["Cut-off convergence (added parameter)"](main_window)
    changed = PARAMETER_DIALOGS["Continue relaxation"](main_window)
    added.show()
    changed.show()
    qapp.processEvents()
    try:
        assert [
            widget.accessibleName()
            for widget in counted_controls(added)
            if widget.accessibleName().startswith("Remove ")
        ] != []
        assert changed._diff_table in list(counted_controls(changed))
    finally:
        added.close()
        changed.close()


def test_magnetic_field_configure_and_manual_site_dialogs_name_every_control(
    qapp, tmp_path
) -> None:
    from mufinder.app.magnetic_field_configure_dialog import (
        HyperfineResultPickerDialog,
        MagneticFieldConfigureDialog,
        ManualMuonSiteDialog,
    )
    from mufinder.science.demagnetization import DemagnetizingSample
    from mufinder.services.hyperfine_results import HyperfinePrefillCandidate
    from mufinder.services.magnetic_field_rows import add_manual_row
    from mufinder.services.magnetic_samples import create_sample
    from mufinder.services.project_service import ProjectService
    from tests.support.magnetic_field_sites import feo_host_structure

    service = ProjectService()
    doc = service.create_project(tmp_path / "acc_cfg.mufinder", "AccCfg")
    host = feo_host_structure()
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    sample = create_sample(doc, name="Sphere", sample=DemagnetizingSample(shape="sphere"))
    row1 = add_manual_row(doc, (0.25, 0.25, 0.25), label="Manual 1", sample_id=sample.id)
    row2 = add_manual_row(doc, (0.25, 0.5, 0.25), label="Manual 2", sample_id=sample.id)

    dialogs = [
        ManualMuonSiteDialog(host, document=doc, initial_position=(0.25, 0.25, 0.25)),
        HyperfineResultPickerDialog(
            [
                HyperfinePrefillCandidate(
                    result_id=uuid4(), label="hf1 (0.1 Å⁻³)", coupling_angstrom3=0.1
                )
            ]
        ),
        MagneticFieldConfigureDialog(doc, [row1]),
        MagneticFieldConfigureDialog(doc, [row1, row2]),
    ]
    for dialog in dialogs:
        dialog.show()
        qapp.processEvents()
        try:
            assert unnamed_controls(dialog, buddy_addresses(dialog)) == [], type(dialog).__name__
        finally:
            dialog.close()


def test_magnetic_field_results_dialog_names_every_control(qapp, tmp_path) -> None:
    import numpy as np
    from mufinder.app.magnetic_field_results_dialog import MagneticFieldResultsDialog
    from mufinder.science.magnetic_fields import MagneticFieldDistributionResult
    from mufinder.services.magnetic_field_rows import add_manual_row, store_row_field_result
    from mufinder.services.project_service import ProjectService
    from tests.support.field_results import field_result
    from tests.support.magnetic_field_sites import feo_host_structure

    service = ProjectService()
    doc = service.create_project(tmp_path / "acc_res.mufinder", "AccRes")
    host = feo_host_structure()
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    comm_row = add_manual_row(doc, (0.25, 0.25, 0.25), label="Comm site")
    store_row_field_result(
        doc,
        comm_row.id,
        kind="commensurate",
        results=[field_result((0.0, 0.0, 0.12), label="site 1")],
    )
    dist_row = add_manual_row(doc, (0.25, 0.5, 0.25), label="Dist site")
    centres = np.linspace(0.05, 0.25, 20)
    counts = np.ones_like(centres) * 5.0
    fields = np.column_stack((np.zeros_like(centres), np.zeros_like(centres), centres))
    store_row_field_result(
        doc,
        dist_row.id,
        kind="distribution",
        results=[
            MagneticFieldDistributionResult(
                site_label="site 1",
                muon_position=(0.25, 0.5, 0.25),
                fields_T=fields,
                histogram_centres_T=centres,
                histogram_counts=counts,
            )
        ],
    )

    for row in (comm_row, dist_row):
        dialog = MagneticFieldResultsDialog(doc, row.id)
        dialog.show()
        qapp.processEvents()
        try:
            assert unnamed_controls(dialog, buddy_addresses(dialog)) == [], row.label
        finally:
            dialog.close()


def test_polarisation_results_dialog_names_every_control(qapp, tmp_path) -> None:
    from mufinder.app.polarisation_results_dialog import PolarisationResultsDialog
    from tests.support.polarisation import (
        polarisation_host_project,
        store_sample_polarisation_simulation,
    )

    _service, doc, _host, mag_struct = polarisation_host_project(tmp_path, "AccPolRes")
    osc_record = store_sample_polarisation_simulation(
        doc, mag_struct.id, oscillatory=True, row_label="Osc site", position=(0.25, 0.25, 0.25)
    )
    kt_record = store_sample_polarisation_simulation(
        doc, mag_struct.id, oscillatory=False, row_label="KT site", position=(0.25, 0.5, 0.25)
    )

    for record, expect_full_window_visible in ((osc_record, True), (kt_record, False)):
        dialog = PolarisationResultsDialog(doc, record.simulation_id)
        dialog.show()
        qapp.processEvents()
        try:
            assert unnamed_controls(dialog, buddy_addresses(dialog)) == [], record.title
            assert dialog._full_window_button.accessibleName() == "Full window"
            assert dialog._full_window_button.isVisibleTo(dialog) is expect_full_window_visible
        finally:
            dialog.close()


def test_magnetic_component_q_basis_and_atom_phase_dialogs_name_every_control(qapp) -> None:
    from mufinder.app.magnetic_component_dialogs import (
        AtomPhaseDialog,
        MagneticComponentDialog,
        QBasisDialog,
    )
    from tests.support.magnetic_field_sites import feo_host_structure
    from tests.support.magnetic_fields import coo_structure, select_combo_data, two_row_helix_model

    component_dialog = MagneticComponentDialog(feo_host_structure(), model=two_row_helix_model())
    component_dialog.show()
    qapp.processEvents()
    try:
        for kind in ("collinear", "spin_density_wave", "helix", "cycloid", "conical"):
            select_combo_data(component_dialog._kind_combo, kind)
            qapp.processEvents()
            assert unnamed_controls(component_dialog, buddy_addresses(component_dialog)) == [], kind
        select_combo_data(
            component_dialog._direction_combo, MagneticComponentDialog._DIRECTION_CUSTOM
        )
        for source in (
            "c*",
            MagneticComponentDialog._Q_SOURCE_VECTOR,
            MagneticComponentDialog._Q_SOURCE_COMBINATION,
        ):
            select_combo_data(component_dialog._q_source_combo, source)
            qapp.processEvents()
            assert unnamed_controls(component_dialog, buddy_addresses(component_dialog)) == [], (
                source
            )
    finally:
        component_dialog.close()

    for dialog in (
        QBasisDialog(two_row_helix_model()),
        AtomPhaseDialog(coo_structure(), (0, 2), {2: 0.25}),
    ):
        dialog.show()
        qapp.processEvents()
        try:
            assert unnamed_controls(dialog, buddy_addresses(dialog)) == [], type(dialog).__name__
        finally:
            dialog.close()


def test_magnetic_texture_dialog_names_every_control(qapp) -> None:
    from mufinder.app.magnetic_texture_dialog import MagneticTextureDialog
    from tests.support.magnetic_fields import coo_structure, select_combo_data

    dialog = MagneticTextureDialog(coo_structure())
    dialog.show()
    qapp.processEvents()
    try:
        for mode in ("hexagonal_skyrmion", "square_skyrmion", "custom"):
            select_combo_data(dialog._mode_combo, mode)
            qapp.processEvents()
            assert unnamed_controls(dialog, buddy_addresses(dialog)) == [], mode
        dialog._normalise_check.setChecked(True)
        for prune_mode in ("No pruning", "Coefficient threshold", "Keep strongest N"):
            dialog._prune_mode.setCurrentText(prune_mode)
            qapp.processEvents()
            assert unnamed_controls(dialog, buddy_addresses(dialog)) == [], prune_mode
        dialog._magnitude_map_check.setChecked(True)
        qapp.processEvents()
        assert unnamed_controls(dialog, buddy_addresses(dialog)) == []
    finally:
        dialog.close()


def test_polarisation_configure_dialog_names_every_control(qapp, tmp_path) -> None:
    from mufinder.app.polarisation_configure_dialog import PolarisationConfigureDialog
    from mufinder.science.nuclear_relaxation import clear_nuclear_width_tensors_cache
    from tests.support.field_results import feo_field_sources_project

    clear_nuclear_width_tensors_cache()
    try:
        doc, _host, _rows = feo_field_sources_project(tmp_path, "PolCfgA11y", count=1)

        for edit_mode in (False, True):
            dialog = PolarisationConfigureDialog(
                doc, title="Site A · ZF powder" if edit_mode else "", edit_mode=edit_mode
            )
            dialog.show()
            qapp.processEvents()
            try:
                # Stage 1: Field sources
                dialog.set_current_stage(0)
                qapp.processEvents()
                assert unnamed_controls(dialog, buddy_addresses(dialog)) == []

                # Stage 2: Experiment (TF single crystal reveals all orientation + field controls)
                dialog.set_current_stage(1)
                dialog._tf_radio.setChecked(True)
                dialog._single_crystal_radio.setChecked(True)
                qapp.processEvents()
                assert unnamed_controls(dialog, buddy_addresses(dialog)) == []

                # Stage 3: Relaxation and window (phenomenological and strong collision)
                dialog.set_current_stage(2)
                dialog._dynamics_phenom_radio.setChecked(True)
                qapp.processEvents()
                assert unnamed_controls(dialog, buddy_addresses(dialog)) == []

                dialog._zf_radio.setChecked(True)
                dialog._polycrystal_radio.setChecked(True)
                dialog._dynamics_strong_radio.setChecked(True)
                qapp.processEvents()
                assert unnamed_controls(dialog, buddy_addresses(dialog)) == []
            finally:
                dialog._discard_confirmed = True
                dialog.close()
    finally:
        clear_nuclear_width_tensors_cache()
