"""MainWindow wiring of the Polarisation page."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QDoubleSpinBox, QLineEdit, QPushButton, QTableWidget

from mufinder.app.polarisation_widget import PolarisationWidget
from mufinder.services.magnetic_field_rows import (
    add_manual_row,
    magnetic_field_row_owner,
    store_row_field_result,
)
from mufinder.services.polarisation_simulations import polarisation_simulations
from mufinder.services.project_summary import COMPLETION_CHECKS
from tests.support.field_results import field_result
from tests.support.main_window import select_route, window_with_host
from tests.support.qt import find_control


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


def _polarisation_page(window) -> PolarisationWidget:
    (page,) = window.findChildren(PolarisationWidget)
    return page


def _checked_owners(page: PolarisationWidget) -> list[str]:
    return [source["owner"] for source in page.collect_state()["sources"]]


def test_polarisation_route_shows_the_page_with_the_projects_field_results(
    qapp, tmp_path: Path
) -> None:
    window, _service, _document, _row_1, _row_2 = _window_with_fields(tmp_path)

    select_route(window, "polarisation")

    page = _polarisation_page(window)
    assert page.isVisibleTo(window)
    assert find_control(page, "Field Results", QTableWidget).rowCount() == 2
    window.close()


def test_polarisation_buttons_open_the_page_with_their_fields_selected(
    qapp, tmp_path: Path
) -> None:
    window, _service, _document, row_1, row_2 = _window_with_fields(tmp_path)
    page = _polarisation_page(window)
    mf_view = window._magnetic_field_view
    pol_button = find_control(mf_view, "Polarisation →", QPushButton)
    assert pol_button.isEnabled()

    # Selecting the second row hands off just that row's field result.
    mf_view.select_rows_for_keys([str(row_2.id)])
    pol_button.click()

    assert page.isVisibleTo(window)
    assert _checked_owners(page) == [magnetic_field_row_owner(row_2.id)]

    # Clearing selection hands off all completed rows.
    mf_view.table.clearSelection()
    pol_button.click()
    assert _checked_owners(page) == [
        magnetic_field_row_owner(row_1.id),
        magnetic_field_row_owner(row_2.id),
    ]
    window.close()


def test_a_simulation_is_saved_marks_the_stage_and_its_form_reloads(qapp, tmp_path: Path) -> None:
    from mufinder.app.main_window import MainWindow

    window, service, document, _row_1, _row_2 = _window_with_fields(tmp_path)
    select_route(window, "polarisation")
    page = _polarisation_page(window)
    find_control(page, "End Time", QDoubleSpinBox).setValue(6.5)
    find_control(page, "Name", QLineEdit).setText("ZF")

    find_control(page, "Add simulation", QPushButton).click()

    assert COMPLETION_CHECKS["polarisation"](document)
    reloaded = service.load_project(document.project_root)
    (record,) = polarisation_simulations(reloaded)
    assert record.title == "ZF"
    assert reloaded.ui_state["polarisation_form"]["selected_simulation"] == record.simulation_id

    reopened = MainWindow()
    reopened._document = reloaded
    reopened._refresh_ui_after_project_change()
    assert _polarisation_page(reopened).selected_simulation_id() == record.simulation_id
    assert _polarisation_page(reopened).settings().end_time_us == 6.5
    window.close()
    reopened.close()
