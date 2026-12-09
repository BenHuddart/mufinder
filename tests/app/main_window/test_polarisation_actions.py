"""MainWindow integration tests for the Polarisation tab inside Magnetic Fields."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QApplication, QDialog, QPushButton

from mufinder.app.polarisation_configure_dialog import PolarisationConfigureDialog
from mufinder.app.polarisation_results_dialog import PolarisationResultsDialog
from mufinder.services.journal import build_journal
from mufinder.services.magnetic_field_rows import (
    add_manual_row,
    magnetic_field_row_owner,
    store_row_field_result,
)
from mufinder.services.polarisation_simulations import polarisation_simulations
from tests.support.field_results import field_result
from tests.support.main_window import window_with_host
from tests.support.qt import find_control
from tests.support.structures import host_structure


def _field_entries(*totals: tuple[float, float, float]) -> list[dict[str, object]]:
    return [
        field_result(total, label=f"site {index}", position=(0.25, 0.25, 0.25)).to_json()
        for index, total in enumerate(totals, start=1)
    ]


def _window_with_fields(tmp_path: Path):
    from mufinder.science.magnetic_structure import (
        AtomSelector,
        MagneticStructureModel,
        build_collinear_component,
    )
    from mufinder.services.magnetic_structures import create_magnetic_structure

    window, service, document, host = window_with_host(tmp_path)
    struct = create_magnetic_structure(
        document,
        name="Test FM",
        model=MagneticStructureModel(
            components=(
                build_collinear_component(
                    label="Moment",
                    selector=AtomSelector.all(),
                    q_coeff=(0.0, 0.0, 0.0),
                    moment=(0.0, 0.0, 1.0),
                ),
            )
        ),
        host_structure_id=host.id,
    )
    row_1 = add_manual_row(
        document, (0.25, 0.25, 0.25), label="First site", magnetic_structure_id=struct.id
    )
    row_2 = add_manual_row(
        document, (0.5, 0.0, 0.0), label="Second site", magnetic_structure_id=struct.id
    )
    store_row_field_result(
        document, row_1.id, kind="commensurate", results=_field_entries((0.0, 0.0, 0.01))
    )
    store_row_field_result(
        document, row_2.id, kind="commensurate", results=_field_entries((0.02, 0.0, 0.0))
    )
    window._refresh_ui_after_project_change()
    return window, service, document, row_1, row_2


def test_polarisation_routes_open_magnetic_fields_tabs_and_highlight_navigator(
    qapp, tmp_path: Path
) -> None:
    window, _service, _document, _row_1, _row_2 = _window_with_fields(tmp_path)
    try:
        assert not window._project_navigator.has_route("polarisation")
        assert window._project_navigator.has_route("magnetic_fields")

        # magnetic_fields:polarisation opens the Polarisation tab and highlights Magnetic Fields.
        assert window.show_page("magnetic_fields:polarisation") is True
        assert window._main_stack.currentWidget() is window._magnetic_field_view
        assert window._magnetic_field_view.active_tab_key() == "polarisation"
        assert window._project_navigator.current_route() == "magnetic_fields"

        # Legacy "polarisation" route also opens Polarisation tab under Magnetic Fields.
        window.show_page("host_structure")
        assert window.show_page("polarisation") is True
        assert window._magnetic_field_view.active_tab_key() == "polarisation"
        assert window._project_navigator.current_route() == "magnetic_fields"

        # Plain "magnetic_fields" opens the Local fields tab.
        assert window.show_page("magnetic_fields") is True
        assert window._magnetic_field_view.active_tab_key() == "local_fields"
        assert window._project_navigator.current_route() == "magnetic_fields"
    finally:
        window.close()


def test_simulate_polarisation_handoff_runs_switches_tab_opens_dialog_and_persists(
    qapp, tmp_path: Path, monkeypatch
) -> None:
    from mufinder.app.main_window import MainWindow

    window, service, document, row_1, row_2 = _window_with_fields(tmp_path)
    opened_sources: list[list[str]] = []

    def _capture_and_accept(dialog_self: PolarisationConfigureDialog) -> int:
        opened_sources.append(dialog_self.selected_source_ids())
        dialog_self._end_time_spin.setValue(4.5)
        dialog_self._include_nuclear_check.setChecked(False)
        dialog_self._label_edit.setText("ZF single")
        dialog_self.accept()
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(PolarisationConfigureDialog, "exec", _capture_and_accept)

    try:
        window.show_page("magnetic_fields")
        mf_view = window._magnetic_field_view
        sim_button = find_control(mf_view, "Simulate polarisation…", QPushButton)
        assert sim_button.isEnabled()

        # Selecting row 2 hands off just row 2, runs simulation, switches tab, and opens plot.
        mf_view.select_rows_for_keys([str(row_2.id)])
        sim_button.click()
        QApplication.processEvents()

        assert opened_sources == [[magnetic_field_row_owner(row_2.id)]]
        assert mf_view.active_tab_key() == "polarisation"
        assert mf_view.polarisation_tab.row_count() == 1
        (record,) = polarisation_simulations(document)
        assert record.title == "ZF single"
        assert record.settings.end_time_us == 4.5
        assert mf_view.polarisation_tab.selected_simulation_ids() == (record.simulation_id,)

        open_dialogs = window._polarisation_controller.open_results_dialogs()
        assert list(open_dialogs) == [record.simulation_id]
        assert isinstance(open_dialogs[record.simulation_id], PolarisationResultsDialog)

        # Journal records the simulation with route magnetic_fields:polarisation.
        journal = build_journal(document.project.name, document.provenance)
        pol_entries = [
            entry
            for day in journal.days
            for entry in day.entries
            if entry.title == "Polarisation simulated"
        ]
        assert pol_entries
        assert pol_entries[0].workflow_label == "Magnetic Fields"
        assert pol_entries[0].route == "magnetic_fields:polarisation"
        assert pol_entries[0].open_label == "Open in Magnetic Fields"

        # Clearing selection on Local fields hands off all completed rows.
        mf_view.show_local_fields_tab()
        mf_view.table.clearSelection()
        monkeypatch.setattr(
            PolarisationConfigureDialog,
            "exec",
            lambda dlg: (
                opened_sources.append(dlg.selected_source_ids()),
                QDialog.DialogCode.Rejected,
            )[1],
        )
        sim_button.click()
        assert opened_sources[-1] == [
            magnetic_field_row_owner(row_1.id),
            magnetic_field_row_owner(row_2.id),
        ]

        # Reloading strips any retired polarisation_form and preserves simulations.
        assert "polarisation_form" not in document.ui_state
        reloaded = service.load_project(document.project_root)
        assert "polarisation_form" not in reloaded.ui_state
        assert len(polarisation_simulations(reloaded)) == 1

        reopened = MainWindow()
        reopened._document = reloaded
        reopened._refresh_ui_after_project_change()
        try:
            assert reopened._magnetic_field_view.polarisation_tab.row_count() == 1
        finally:
            reopened.close()
        assert reopened._polarisation_controller._shutting_down is True

        # Host switch closes open non-modal PolarisationResultsDialog windows.
        other_host = host_structure(label="Second host")
        service.add_structure(document, other_host)
        service.set_active_host_structure(document, other_host.id)
        window._refresh_host_structure_view()
        assert window._polarisation_controller.open_results_dialogs() == {}
    finally:
        window.close()


def test_magnetic_fields_tabs_have_no_horizontal_overflow_at_minimum_and_default_sizes(
    qapp, tmp_path: Path
) -> None:
    from mufinder.science.polarisation_simulation import PolarisationSettings
    from mufinder.services.polarisation_simulations import (
        SimulationSource,
        run_polarisation_simulation,
        store_polarisation_simulation,
    )

    window, _service, document, row_1, _row_2 = _window_with_fields(tmp_path)
    sim = run_polarisation_simulation(
        document,
        title="MnSi ZF powder",
        settings=PolarisationSettings(end_time_us=1.0, include_nuclear_fields=False),
        sources=[SimulationSource(magnetic_field_row_owner(row_1.id), "", "First site", 1.0)],
    )
    store_polarisation_simulation(document, sim)
    window._refresh_ui_after_project_change()

    try:
        window.show()
        QApplication.processEvents()
        assert window.minimumSizeHint().width() <= 1160

        for width, height in ((1280, 960), (1160, 776)):
            window.resize(width, height)
            window.show_page("magnetic_fields")
            QApplication.processEvents()
            assert window._magnetic_field_view.table.horizontalScrollBar().maximum() == 0, (
                f"Local fields overflowed at {width}x{height}"
            )

            window.show_page("magnetic_fields:polarisation")
            QApplication.processEvents()
            assert (
                window._magnetic_field_view.polarisation_tab.table.horizontalScrollBar().maximum()
                == 0
            ), f"Polarisation tab overflowed at {width}x{height}"
    finally:
        window.hide()
        window.close()
