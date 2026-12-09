"""Tests for the Polarisation page.

The tests reach the page's controls by the names a user sees (accessible
names, button texts and form-row labels) through ``find_control``.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QScrollArea,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
)

from mufinder.app import polarisation_widget as module
from mufinder.app import workflow_table_utils
from mufinder.app.blocking_call import BlockingCallCancelled
from mufinder.app.decimal_input import VectorInput
from mufinder.app.polarisation_widget import PolarisationWidget, export_table
from mufinder.app.theme import plot_series_colours
from mufinder.science.polarisation import PolarisationError
from mufinder.science.polarisation_simulation import DEFAULT_TIME_POINTS, PolarisationSettings
from mufinder.services.magnetic_field_results import (
    CALCULATION_METHOD_VERSION,
    CALCULATION_VERSION_KEY,
    MAGNETIC_FIELD_PAGE_OWNER,
    SPHERE_METHOD_VERSION,
    SPHERE_METHOD_VERSION_KEY,
    UEP_SITE_SOURCE,
    UNRELAXED_RESULTS_NOTE,
    remove_magnetic_field_results,
    store_magnetic_field_results,
)
from mufinder.services.polarisation_simulations import polarisation_simulations
from mufinder.services.project_service import ProjectService
from mufinder.services.tabular_export import (
    ExportProvenance,
    TableFormat,
    render_table_export,
)
from tests.support.controllers import muon_host_document
from tests.support.field_results import field_result
from tests.support.jobs import make_job
from tests.support.qt import find_control, press_key

# The title each source's row starts with.
_SOURCE_TITLES = {
    MAGNETIC_FIELD_PAGE_OWNER: "Magnetic Fields",
    "ws-lf": "In field",
    "ws-uep": "UEP site",
}


def _store_fields(
    document,
    owner: str,
    *results,
    site_source: str | None = None,
    version: int | None = CALCULATION_METHOD_VERSION,
) -> None:
    value: dict[str, object] = {
        "kind": "commensurate",
        "results": [result.to_json() for result in results],
    }
    if version is not None:
        value[CALCULATION_VERSION_KEY] = version
        value[SPHERE_METHOD_VERSION_KEY] = SPHERE_METHOD_VERSION
    if site_source:
        value["site_source"] = site_source
    store_magnetic_field_results(document, owner, {"magnetic_field_results": value})


@pytest.fixture
def document(tmp_path: Path):
    document, _host = muon_host_document(ProjectService(), tmp_path)
    _store_fields(
        document,
        MAGNETIC_FIELD_PAGE_OWNER,
        field_result((0.0, 0.0, 0.01), position=(0.25, 0.25, 0.25)),
    )
    document.ui_state["magnetic_field_workspaces"] = [
        {"id": "ws-lf", "title": "In field"},
        {"id": "ws-uep", "title": "UEP site"},
    ]
    _store_fields(
        document,
        "ws-lf",
        field_result((0.01, 0.0, 0.05), applied=(0.0, 0.0, 0.05), position=(0.5, 0.5, 0.5)),
    )
    _store_fields(
        document,
        "ws-uep",
        field_result((0.02, 0.0, 0.0), label="uep 1", position=(0.1, 0.2, 0.3)),
        site_source=UEP_SITE_SOURCE,
    )
    return document


@pytest.fixture
def page(qapp, document):
    widget = PolarisationWidget()
    widget.set_document(document)
    # A short end time keeps each simulation quick.
    find_control(widget, "End Time", QDoubleSpinBox).setValue(4.0)
    yield widget
    widget.close()


def _button(page: PolarisationWidget, text: str) -> QPushButton:
    return find_control(page, text, QPushButton)


def _combo(page: PolarisationWidget, name: str) -> QComboBox:
    return find_control(page, name, QComboBox)


def _choose(page: PolarisationWidget, name: str, data: object) -> None:
    combo = _combo(page, name)
    combo.setCurrentIndex(combo.findData(data))


def _check(page: PolarisationWidget, text: str) -> QCheckBox:
    return find_control(page, text, QCheckBox)


def _rate(page: PolarisationWidget, name: str) -> QDoubleSpinBox:
    return find_control(page, name, QDoubleSpinBox)


def _edit(page: PolarisationWidget, name: str) -> QLineEdit:
    return find_control(page, name, QLineEdit)


def _vector(page: PolarisationWidget, name: str) -> VectorInput:
    box = find_control(page, f"{name} x", QLineEdit).parentWidget()
    assert isinstance(box, VectorInput)
    return box


def _table(page: PolarisationWidget, name: str) -> QTableWidget:
    return find_control(page, name, QTableWidget)


def _column(table: QTableWidget, header: str) -> int:
    headers = [table.horizontalHeaderItem(column).text() for column in range(table.columnCount())]
    return headers.index(header)


def _note(page: PolarisationWidget, start: str) -> str | None:
    """The text of the shown label that starts with ``start``, or ``None``."""

    texts = [
        label.text()
        for label in page.findChildren(QLabel)
        if label.isVisibleTo(page) and label.text().startswith(start)
    ]
    assert len(texts) <= 1
    return texts[0] if texts else None


def _figure(page: PolarisationWidget):
    return page.findChild(FigureCanvasQTAgg).figure


def _checked_owners(page: PolarisationWidget) -> list[str]:
    return [source["owner"] for source in page.collect_state()["sources"]]


def _set_checked(page: PolarisationWidget, owners: set[str]) -> None:
    table = _table(page, "Field Results")
    use, title = _column(table, "Use"), _column(table, "Field result")
    titles = {_SOURCE_TITLES[owner] for owner in owners}
    for row in range(table.rowCount()):
        checked = table.item(row, title).text().split(" · ")[0] in titles
        table.item(row, use).setCheckState(
            Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        )


def _select(page: PolarisationWidget, title: str) -> None:
    table = _table(page, "Simulations")
    (row,) = (row for row in range(table.rowCount()) if table.item(row, 0).text() == title)
    table.selectRow(row)


def test_page_lists_each_stored_field_result_and_checks_the_first(page) -> None:
    table = _table(page, "Field Results")

    assert table.rowCount() == 3
    assert table.columnCount() == 3
    labels = [table.item(row, _column(table, "Field result")).text() for row in range(3)]
    assert labels == [
        "Magnetic Fields · 1 field at site 1",
        "In field · 1 field at site 1",
        "UEP site · 1 field at uep 1 (unrelaxed estimate)",
    ]
    assert _checked_owners(page) == [MAGNETIC_FIELD_PAGE_OWNER]
    assert not _button(page, "Go to Magnetic Fields →").isVisibleTo(page)


def test_page_without_field_results_points_to_magnetic_fields(qapp, tmp_path) -> None:
    document, _host = muon_host_document(ProjectService(), tmp_path)
    page = PolarisationWidget()
    page.set_document(document)
    requested: list[bool] = []
    page.open_magnetic_fields_requested.connect(lambda: requested.append(True))

    assert _table(page, "Field Results").rowCount() == 0
    assert _note(page, "No field results yet")
    assert _button(page, "Go to Magnetic Fields →").isVisibleTo(page)
    assert not _button(page, "Add simulation").isEnabled()
    _button(page, "Go to Magnetic Fields →").click()
    assert requested == [True]
    page.close()


def test_geometry_sample_and_dynamics_enable_only_the_controls_they_use(page) -> None:
    # Default is ZF polycrystal, dynamics = None; automatic numerics note is shown.
    assert page.settings().polycrystalline is True
    assert not _edit(page, "Applied field (mT)").isEnabled()
    assert not _vector(page, "Crystal [uvw] along beam").isEnabled()
    assert not _vector(page, "Crystal [uvw] along spin").isEnabled()
    assert not _rate(page, "λz").isEnabled()
    assert not _rate(page, "σ").isEnabled()
    assert not _rate(page, "Collision Rate ν").isEnabled()
    assert "automatically" in find_control(page, "Automatic numerics note", QLabel).text()

    # Longitudinal polycrystal enables applied field.
    _choose(page, "Geometry", "longitudinal")
    assert _edit(page, "Applied field (mT)").isEnabled()
    assert not _vector(page, "Crystal [uvw] along beam").isEnabled()
    assert not _vector(page, "Crystal [uvw] along spin").isEnabled()

    # Single crystal enables along beam; TF also enables along spin.
    _choose(page, "Sample", False)
    assert _vector(page, "Crystal [uvw] along beam").isEnabled()
    assert not _vector(page, "Crystal [uvw] along spin").isEnabled()

    _choose(page, "Geometry", "transverse")
    assert _vector(page, "Crystal [uvw] along beam").isEnabled()
    assert _vector(page, "Crystal [uvw] along spin").isEnabled()

    # Phenomenological enables lambda_z and sigma; Strong collision enables nu.
    _choose(page, "Dynamics", "phenomenological")
    assert _rate(page, "λz").isEnabled()
    assert _rate(page, "σ").isEnabled()
    assert not _rate(page, "Collision Rate ν").isEnabled()

    _choose(page, "Geometry", "zero_field")
    _choose(page, "Sample", True)
    _choose(page, "Dynamics", "strong_collision")
    assert not _rate(page, "λz").isEnabled()
    assert not _rate(page, "σ").isEnabled()
    assert _rate(page, "Collision Rate ν").isEnabled()
    _rate(page, "Collision Rate ν").setValue(1.0)
    assert page.settings().collision_rate_per_us == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("geometry", "polycrystal", "allowed"),
    [
        ("zero_field", True, True),
        ("longitudinal", True, True),
        ("zero_field", False, False),
        ("longitudinal", False, False),
        ("transverse", True, False),
        ("transverse", False, False),
    ],
)
def test_dynamics_are_offered_only_where_symmetry_allows_them(
    page, geometry: str, polycrystal: bool, allowed: bool
) -> None:
    _choose(page, "Geometry", "zero_field")
    _choose(page, "Sample", True)
    _choose(page, "Dynamics", "strong_collision")
    _rate(page, "Collision Rate ν").setValue(2.0)

    _choose(page, "Geometry", geometry)
    _choose(page, "Sample", polycrystal)

    assert _rate(page, "Collision Rate ν").isEnabled() is allowed
    assert page.settings().collision_rate_per_us == (2.0 if allowed else 0.0)
    assert page.settings().dynamics_model == ("strong_collision" if allowed else "none")
    if not allowed:
        assert "polycrystal" in _rate(page, "Collision Rate ν").toolTip()


def test_applied_field_summary_describes_geometry_and_legacy_field_sources(page) -> None:
    assert "Not used in zero field" in find_control(page, "Applied field summary", QLabel).text()

    _choose(page, "Geometry", "longitudinal")
    assert "Along the beam" in find_control(page, "Applied field summary", QLabel).text()

    _set_checked(page, {"ws-lf"})
    assert "50 mT" in find_control(page, "Applied field summary", QLabel).text()
    assert page.settings().applied_field_mT == 0.0

    _set_checked(page, {MAGNETIC_FIELD_PAGE_OWNER, "ws-lf"})
    assert "override legacy" in find_control(page, "Applied field summary", QLabel).text()
    _set_checked(page, set())
    assert find_control(page, "Applied field summary", QLabel).text() == "Select field results."


def test_adding_a_simulation_stores_shows_and_plots_it(page, document) -> None:
    changed: list[bool] = []
    page.simulations_changed.connect(lambda: changed.append(True))
    _set_checked(page, {MAGNETIC_FIELD_PAGE_OWNER, "ws-uep"})
    _edit(page, "Name").setText("ZF pair")
    _choose(page, "Dynamics", "phenomenological")
    _rate(page, "λz").setValue(0.1)

    _button(page, "Add simulation").click()

    (record,) = polarisation_simulations(document)
    assert record.title == "ZF pair"
    assert record.settings.dynamics_model == "phenomenological"
    assert record.settings.lambda_z_per_us == pytest.approx(0.1)
    assert [source.owner for source in record.sources] == [MAGNETIC_FIELD_PAGE_OWNER, "ws-uep"]
    assert changed == [True]
    table = _table(page, "Simulations")
    assert [table.item(0, column).text() for column in range(5)] == [
        "ZF pair",
        "Zero field",
        "Polycrystal",
        "Magnetic Fields, UEP site",
        "Current, estimate",
    ]
    assert page.selected_simulation_id() == record.simulation_id
    assert _note(page, UNRELAXED_RESULTS_NOTE)
    time_axis, spectrum_axis = _figure(page).axes[:2]
    # Two site traces and their average.
    assert len(time_axis.lines) == 3
    np.testing.assert_allclose(
        time_axis.lines[-1].get_ydata(), record.simulation.static.polarisation
    )
    series = plot_series_colours()
    assert [line.get_color() for line in time_axis.lines] == [
        series.categorical[0],
        series.categorical[1],
        series.total,
    ]
    assert spectrum_axis.lines
    assert _button(page, "Recalculate").isEnabled() and _button(page, "Export data…").isEnabled()


def test_a_failed_simulation_reports_why_and_stores_nothing(page, document) -> None:
    _choose(page, "Geometry", "longitudinal")
    _edit(page, "Applied field (mT)").setText("0")

    _button(page, "Add simulation").click()

    failure = _note(page, "Simulation failed:")
    assert failure is not None and "applied field" in failure
    assert polarisation_simulations(document) == []


def test_small_positive_applied_field_round_trips_without_rounding_to_zero(page, document) -> None:
    _choose(page, "Geometry", "longitudinal")
    for text, expected in (("0.0004", 0.0004), ("1e-9", 1e-9)):
        _edit(page, "Applied field (mT)").setText(text)
        assert page.settings().applied_field_mT == pytest.approx(expected, rel=1e-12, abs=0.0)
        state = page.collect_state()
        restored = PolarisationWidget()
        restored.set_document(document)
        restored.set_form_state(state)
        assert restored.settings().applied_field_mT == pytest.approx(expected, rel=1e-12, abs=0.0)
        restored.close()


def test_incomplete_applied_field_text_is_rejected_without_resetting_to_zero(
    page, document
) -> None:
    _set_checked(page, {"ws-lf"})
    _choose(page, "Geometry", "longitudinal")
    field_edit = _edit(page, "Applied field (mT)")
    field_edit.setFocus()
    field_edit.setText("1e")
    field_edit.clearFocus()

    assert field_edit.text() == "1e"
    _button(page, "Add simulation").click()

    failure = _note(page, "Invalid settings:")
    assert failure is not None
    assert polarisation_simulations(document) == []


def test_adopted_legacy_field_appears_in_export_and_equal_magnitude_hint_matches_science(
    page, document
) -> None:
    _set_checked(page, {"ws-lf"})
    _choose(page, "Geometry", "longitudinal")
    _edit(page, "Applied field (mT)").setText("0")
    _button(page, "Add simulation").click()

    (record,) = polarisation_simulations(document)
    assert record.settings.applied_field_mT == pytest.approx(50.0)
    exported = export_table(record)
    assert "applied_field_mT: 50.0" in exported.notes

    # A source whose sites have equal |applied| along orthogonal axes still advertises 50 mT.
    _store_fields(
        document,
        "ws-lf",
        field_result((0.05, 0.0, 0.0), applied=(0.05, 0.0, 0.0), label="x"),
        field_result((0.0, 0.05, 0.0), applied=(0.0, 0.05, 0.0), label="y"),
    )
    page.refresh()
    _set_checked(page, {"ws-lf"})
    _choose(page, "Geometry", "longitudinal")
    assert "50 mT" in find_control(page, "Applied field summary", QLabel).text()


def test_invalid_settings_are_reported_before_running(page, document) -> None:
    _choose(page, "Sample", False)
    _vector(page, "Crystal [uvw] along beam").set_value((0.0, 0.0, 0.0))

    _button(page, "Add simulation").click()

    assert _note(page, "Invalid settings:")
    assert polarisation_simulations(document) == []


def test_selecting_a_simulation_loads_its_settings_and_sources(page) -> None:
    _edit(page, "Name").setText("first")
    _button(page, "Add simulation").click()
    first = page.selected_simulation_id()
    _set_checked(page, {"ws-lf"})
    _choose(page, "Geometry", "transverse")
    _edit(page, "Name").setText("second")
    _button(page, "Add simulation").click()

    _select(page, "first")

    assert page.selected_simulation_id() == first
    assert _edit(page, "Name").text() == "first"
    assert _combo(page, "Geometry").currentData() == "zero_field"
    assert _checked_owners(page) == [MAGNETIC_FIELD_PAGE_OWNER]


def test_recalculate_replaces_the_selected_simulation(page, document) -> None:
    _choose(page, "Sample", True)
    _button(page, "Add simulation").click()
    simulation_id = page.selected_simulation_id()

    _choose(page, "Dynamics", "strong_collision")
    _rate(page, "Collision Rate ν").setValue(2.0)
    _button(page, "Recalculate").click()

    (record,) = polarisation_simulations(document)
    assert record.simulation_id == simulation_id
    assert record.simulation.dynamic is not None
    assert record.simulation.dynamic.collision_rate_per_us == pytest.approx(2.0)
    assert _figure(page).axes[0].lines[-1].get_label() == "dynamic, ν = 2 μs⁻¹"
    assert _note(page, "The sites' fields are not isotropic")


def test_recalculated_fields_mark_a_simulation_stale(page, document) -> None:
    _button(page, "Add simulation").click()

    _store_fields(document, MAGNETIC_FIELD_PAGE_OWNER, field_result((0.0, 0.0, 0.02)))
    page.refresh()

    assert _table(page, "Simulations").item(0, 4).text() == "Stale"
    stale = _note(page, "Stale:")
    assert stale is not None and "Magnetic Fields" in stale
    _button(page, "Recalculate").click()
    assert _table(page, "Simulations").item(0, 4).text() == "Current"
    assert _note(page, "Stale:") is None


def test_a_simulation_whose_fields_were_removed_says_it_cannot_be_recalculated(
    page, document, tmp_path, monkeypatch
) -> None:
    _store_fields(document, MAGNETIC_FIELD_PAGE_OWNER, field_result((0.0, 0.0, 0.01)), version=None)
    page.refresh()
    _button(page, "Add simulation").click()

    remove_magnetic_field_results(document, MAGNETIC_FIELD_PAGE_OWNER)
    page.refresh()

    until_back = "It cannot be recalculated until the removed fields exist again."
    assert _note(page, "Stale:") == (
        "Stale: the fields of Magnetic Fields were removed since this simulation ran. " + until_back
    )
    older = _note(page, "This simulation used fields")
    assert older is not None and older.endswith(until_back)
    target = tmp_path / "removed.dat"
    monkeypatch.setattr(module, "ask_save_path", lambda *_args, **_kwargs: target)
    monkeypatch.setattr(module, "report_export_saved", lambda *_args: None)
    _button(page, "Export data…").click()
    assert f"# Older method: {older}" in target.read_text(encoding="utf-8")


def test_a_stale_note_names_recalculated_and_removed_fields_apart(page, document) -> None:
    _set_checked(page, {MAGNETIC_FIELD_PAGE_OWNER, "ws-uep"})
    _button(page, "Add simulation").click()

    _store_fields(document, MAGNETIC_FIELD_PAGE_OWNER, field_result((0.0, 0.0, 0.02)))
    remove_magnetic_field_results(document, "ws-uep")
    page.refresh()

    assert _note(page, "Stale:") == (
        "Stale: the fields of Magnetic Fields were recalculated and the fields of UEP site were "
        "removed since this simulation ran. "
        "It cannot be recalculated until the removed fields exist again."
    )


def test_a_long_status_leaves_the_simulation_name_readable(page, document) -> None:
    _store_fields(
        document,
        MAGNETIC_FIELD_PAGE_OWNER,
        field_result((0.0, 0.0, 0.01)),
        site_source=UEP_SITE_SOURCE,
        version=None,
    )
    page.refresh()
    _button(page, "Add simulation").click()
    _store_fields(document, MAGNETIC_FIELD_PAGE_OWNER, field_result((0.0, 0.0, 0.02)))
    page.refresh()
    table = _table(page, "Simulations")
    table.setFixedWidth(420)
    page.show()
    QApplication.processEvents()
    table.horizontalHeader().resizeSections()

    assert table.item(0, 4).text() == "Stale, older method, estimate"
    assert table.columnWidth(0) >= table.sizeHintForColumn(0)
    assert table.columnWidth(4) >= table.sizeHintForColumn(4)
    page.close()


def test_a_simulation_of_fields_from_an_older_method_says_so_until_they_are_updated(
    page, document, tmp_path, monkeypatch
) -> None:
    older = "This simulation used fields of Magnetic Fields calculated with an older method."
    _store_fields(document, MAGNETIC_FIELD_PAGE_OWNER, field_result((0.0, 0.0, 0.01)), version=None)
    page.refresh()
    _button(page, "Add simulation").click()

    assert _table(page, "Simulations").item(0, 4).text() == "Current, older method"
    assert (_note(page, older) or "").endswith(
        "Calculate them to update, then recalculate this simulation."
    )

    target = tmp_path / "older.dat"
    monkeypatch.setattr(module, "ask_save_path", lambda *_args, **_kwargs: target)
    monkeypatch.setattr(module, "report_export_saved", lambda *_args: None)
    _button(page, "Export data…").click()
    assert f"# Older method: {older}" in target.read_text(encoding="utf-8")

    # The fields are recalculated: the traces are still old, so the page and export say so.
    _store_fields(document, MAGNETIC_FIELD_PAGE_OWNER, field_result((0.0, 0.0, 0.01)))
    page.refresh()
    assert _table(page, "Simulations").item(0, 4).text() == "Stale, older method"
    assert (_note(page, older) or "").endswith("Recalculate it to update.")
    _button(page, "Export data…").click()
    assert f"# Older method: {older} Recalculate it to update." in target.read_text(
        encoding="utf-8"
    )
    _button(page, "Recalculate").click()
    assert _table(page, "Simulations").item(0, 4).text() == "Current"
    assert _note(page, older) is None


def test_remove_asks_first_and_binds_delete_and_backspace(
    page, document, monkeypatch, confirmed_destructive_actions
) -> None:
    _button(page, "Add simulation").click()
    _button(page, "Add simulation").click()
    shortcuts = _table(page, "Simulations").findChildren(QShortcut)
    keys = {shortcut.key() for shortcut in shortcuts}
    assert keys == {
        QKeySequence(QKeySequence.StandardKey.Delete),
        QKeySequence(Qt.Key.Key_Backspace),
    }

    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_k: False)
    _button(page, "Delete…").click()
    assert len(polarisation_simulations(document)) == 2

    monkeypatch.undo()
    monkeypatch.setattr(
        workflow_table_utils,
        "confirm_destructive",
        lambda *args, **kwargs: confirmed_destructive_actions.append({"text": args[2]}) or True,
    )
    shortcuts[0].activated.emit()
    assert len(polarisation_simulations(document)) == 1
    _select(page, polarisation_simulations(document)[0].title)
    shortcuts[1].activated.emit()
    assert polarisation_simulations(document) == []
    assert confirmed_destructive_actions[-1]["text"].startswith("Delete the simulation")
    assert not _button(page, "Delete…").isEnabled()


def test_form_state_round_trips_settings_sources_and_selection(page, document) -> None:
    _set_checked(page, {"ws-lf"})
    _choose(page, "Geometry", "longitudinal")
    _choose(page, "Sample", True)
    _rate(page, "End Time").setValue(7.5)
    _edit(page, "Name").setText("LF powder")
    _button(page, "Add simulation").click()
    state = page.collect_state()

    restored = PolarisationWidget()
    restored.set_document(document)
    restored.set_form_state(state)

    assert restored.selected_simulation_id() == page.selected_simulation_id()
    assert restored.settings() == page.settings()
    assert restored.settings().end_time_us == pytest.approx(7.5)
    assert _checked_owners(restored) == ["ws-lf"]
    assert _edit(restored, "Name").text() == "LF powder"
    restored.set_form_state({"settings": {"end_time_us": "lots"}, "sources": [{"bad": 1}]})
    assert restored.settings().end_time_us == PolarisationSettings().end_time_us
    assert _checked_owners(restored) == []
    restored.close()


def test_select_sources_checks_exactly_those_owners(page) -> None:
    emitted: list[dict] = []
    page.form_state_changed.connect(emitted.append)

    page.select_sources(["ws-lf"])

    assert _checked_owners(page) == ["ws-lf"]
    assert emitted[-1]["sources"][0]["owner"] == "ws-lf"


def _without_time(text: str) -> list[str]:
    return [line for line in text.splitlines() if not line.startswith("# Exported: ")]


def test_export_writes_the_traces_and_spectrum(page, document, tmp_path, monkeypatch) -> None:
    service = ProjectService()
    relaxation = make_job("mu_relax_01", service=service, document=document)
    uep_job = make_job("uep_01", service=service, document=document)
    # The sites the two sources' fields were calculated at, as their forms saved them.
    document.ui_state["magnetic_field_form"] = {
        "selected_muon_site": {
            "properties": {"cluster": {"representative_job_id": str(relaxation.id)}}
        }
    }
    document.ui_state["magnetic_field_workspaces"][1]["form"] = {
        "selected_muon_site": {"properties": {"source_job_id": str(uep_job.id)}}
    }
    _set_checked(page, {MAGNETIC_FIELD_PAGE_OWNER, "ws-uep"})
    _choose(page, "Sample", True)
    _choose(page, "Dynamics", "strong_collision")
    _rate(page, "Collision Rate ν").setValue(0.5)
    _edit(page, "Name").setText("ZF pair")
    _button(page, "Add simulation").click()
    target = tmp_path / "out.dat"
    monkeypatch.setattr(module, "ask_save_path", lambda *_args, **_kwargs: target)
    saved: list[Path] = []
    monkeypatch.setattr(module, "report_export_saved", lambda _parent, path: saved.append(path))

    _button(page, "Export data…").click()

    text = target.read_text(encoding="utf-8")
    assert saved == [target]
    lines = text.splitlines()
    assert lines[:3] == [
        "# MuFinder polarisation export",
        f"# Project: {document.project.name}",
        f"# Source jobs: mu_relax_01 (id {relaxation.id}); uep_01 (id {uep_job.id})",
    ]
    assert lines[3].startswith("# Exported: ")
    assert "# Simulation: ZF pair" in text
    assert "# Estimate:" in text
    time_block, spectrum_block = text.split("\n\n")
    time_header = [line for line in time_block.splitlines() if line.startswith("#")]
    assert time_header[-3:] == [
        "# Time domain",
        "# Columns: t_us P_site_1 P_uep_1 P_average P_dynamic",
        "# Units: μs - - - -",
    ]
    time_rows = [line for line in time_block.splitlines() if not line.startswith("#")]
    assert len(time_rows) == DEFAULT_TIME_POINTS
    assert len(time_rows[0].split()) == 5
    assert spectrum_block.splitlines()[:3] == [
        "# Spectrum",
        "# Columns: f_MHz B_T amplitude_per_MHz",
        "# Units: MHz T MHz⁻¹",
    ]
    # Each block reads back on its own.
    times = np.loadtxt(time_block.splitlines(), encoding="utf-8")
    spectrum = np.loadtxt(spectrum_block.splitlines(), encoding="utf-8")
    record = polarisation_simulations(document)[0]
    np.testing.assert_allclose(times[:, 0], record.simulation.static.times_us, rtol=1e-11)
    np.testing.assert_allclose(
        spectrum[:, 2], record.simulation.spectrum.amplitudes, rtol=1e-11, atol=1e-300
    )
    expected = render_table_export(
        export_table(
            record,
            provenance=ExportProvenance(
                document.project.name,
                (f"mu_relax_01 (id {relaxation.id})", f"uep_01 (id {uep_job.id})"),
            ),
        ),
        TableFormat.DAT,
        written_at=datetime.now(UTC),
    )
    assert _without_time(text) == _without_time(expected)


def test_an_export_into_a_missing_folder_creates_it_and_saves(page, tmp_path, monkeypatch) -> None:
    _button(page, "Add simulation").click()
    target = tmp_path / "new" / "deeper" / "out.dat"
    monkeypatch.setattr(
        "mufinder.app.export_dialogs.QFileDialog.getSaveFileName",
        lambda *_args: (str(target), "DAT files (*.dat)"),
    )
    shown: list[tuple[str, str]] = []
    for kind in ("information", "warning"):
        monkeypatch.setattr(
            f"mufinder.app.export_dialogs.QMessageBox.{kind}",
            lambda _parent, title, text: shown.append((title, text)),
        )

    _button(page, "Export data…").click()

    assert shown == [("Export complete", f"Saved to:\n{target}")]
    assert target.read_text(encoding="utf-8").startswith("# MuFinder polarisation export")


def test_a_stale_source_names_no_jobs_in_the_export(page, document, tmp_path, monkeypatch) -> None:
    relaxation = make_job("mu_relax_01", service=ProjectService(), document=document)
    document.ui_state["magnetic_field_form"] = {
        "selected_muon_site": {"properties": {"source_job_id": str(relaxation.id)}}
    }
    _button(page, "Add simulation").click()
    # Recalculated fields may be at another site, so the simulation no longer names its job.
    _store_fields(document, MAGNETIC_FIELD_PAGE_OWNER, field_result((0.0, 0.0, 0.02)))
    page.refresh()
    target = tmp_path / "stale.dat"
    monkeypatch.setattr(module, "ask_save_path", lambda *_args, **_kwargs: target)
    monkeypatch.setattr(module, "report_export_saved", lambda *_args: None)

    _button(page, "Export data…").click()

    assert "# Source jobs: none" in target.read_text(encoding="utf-8").splitlines()


def test_an_unsaved_form_keeps_the_first_field_result_ticked(page) -> None:
    page.set_form_state({})

    assert _checked_owners(page) == [MAGNETIC_FIELD_PAGE_OWNER]


def test_greyed_out_directions_do_not_block_a_polycrystal_or_lf_simulation(page, document) -> None:
    _set_checked(page, {"ws-lf"})
    _choose(page, "Sample", False)
    _vector(page, "Crystal [uvw] along beam").set_value((0.0, 0.0, 0.0))
    _choose(page, "Sample", True)
    _choose(page, "Geometry", "longitudinal")

    _button(page, "Add simulation").click()

    assert len(polarisation_simulations(document)) == 1
    _choose(page, "Sample", False)
    with pytest.raises(PolarisationError, match="crystal_along_beam_uvw"):
        page.settings()


def test_an_invalid_box_keeps_the_last_valid_settings_in_the_form(page) -> None:
    _choose(page, "Geometry", "longitudinal")
    _rate(page, "End Time").setValue(7.0)
    _edit(page, "Applied field (mT)").setText("25")
    assert page.collect_state()["settings"]["applied_field_mT"] == 25.0

    _edit(page, "Applied field (mT)").setText("1e")

    state = page.collect_state()
    assert state["settings"]["end_time_us"] == 7.0
    assert state["settings"]["applied_field_mT"] == 25.0


def test_unnamed_simulations_take_the_first_unused_number(page, document) -> None:
    for _ in range(3):
        _edit(page, "Name").setText("")
        _button(page, "Add simulation").click()
    first = next(r for r in polarisation_simulations(document) if r.title == "Simulation 1")
    _select(page, first.title)
    _button(page, "Delete…").click()

    _edit(page, "Name").setText("")
    _button(page, "Add simulation").click()

    titles = sorted(record.title for record in polarisation_simulations(document))
    assert titles == ["Simulation 1", "Simulation 2", "Simulation 3"]


def _count_decodes(monkeypatch) -> list[bool]:
    """Record each simulation whose traces are decoded."""

    from mufinder.services import polarisation_simulations as services

    decoded: list[bool] = []
    real = services.PolarisationSimulation.from_json
    monkeypatch.setattr(
        services.PolarisationSimulation,
        "from_json",
        staticmethod(lambda payload, settings: decoded.append(True) or real(payload, settings)),
    )
    return decoded


def _count_draws(page: PolarisationWidget, monkeypatch) -> list[bool]:
    """Record each time the plot is drawn afresh."""

    figure = _figure(page)
    drawn: list[bool] = []
    real = figure.clear
    monkeypatch.setattr(figure, "clear", lambda *a, **k: drawn.append(True) or real(*a, **k))
    return drawn


def test_the_table_lists_simulations_without_decoding_their_traces(page, monkeypatch) -> None:
    _button(page, "Add simulation").click()
    _button(page, "Add simulation").click()
    decoded = _count_decodes(monkeypatch)

    page.refresh()

    # The selected simulation was decoded when it was added, and nothing else is.
    assert decoded == []


def test_showing_the_page_twice_decodes_and_draws_the_record_once(
    qapp, page, document, monkeypatch
) -> None:
    _button(page, "Add simulation").click()
    state = page.collect_state()
    shown = PolarisationWidget()
    decoded = _count_decodes(monkeypatch)
    drawn = _count_draws(shown, monkeypatch)

    # Opening the project shows its simulations with the saved form and its selection.
    shown.set_document(document, state)
    assert shown.selected_simulation_id() == state["selected_simulation"]
    assert decoded == [True] and drawn == [True]
    # Showing the page re-reads the project.
    shown.refresh()
    shown.refresh()

    assert decoded == [True] and drawn == [True]
    shown.close()


def test_a_changed_record_or_theme_is_decoded_and_drawn_again(page, document, monkeypatch) -> None:
    from mufinder.app import theme

    _choose(page, "Sample", True)
    _button(page, "Add simulation").click()
    decoded = _count_decodes(monkeypatch)
    drawn = _count_draws(page, monkeypatch)

    _choose(page, "Dynamics", "strong_collision")
    _rate(page, "Collision Rate ν").setValue(2.0)
    _button(page, "Recalculate").click()

    assert decoded == [True] and drawn == [True]
    assert _figure(page).axes[0].lines[-1].get_label() == "dynamic, ν = 2 μs⁻¹"
    other = (
        theme.light_palette() if module.current_palette().mode == "dark" else theme.dark_palette()
    )
    monkeypatch.setattr(module, "current_palette", lambda: other)
    page.refresh()
    assert decoded == [True] and drawn == [True, True]


def test_cancel_leaves_the_project_alone_while_the_worker_runs(page, document, monkeypatch) -> None:
    before = dict(document.results)
    started: list = []
    captured_kwargs: dict[str, object] = {}

    def _cancelled(_parent, op, **kwargs):
        started.append(op)
        captured_kwargs.update(kwargs)
        raise BlockingCallCancelled("cancelled")

    monkeypatch.setattr(module, "run_blocking_call", _cancelled)
    _button(page, "Add simulation").click()

    assert _note(page, "Simulation cancelled.")
    assert document.results == before
    # Cancel callback confirms via confirm_destructive with DONT_CANCEL_TEXT as reject label.
    confirm_cancel = captured_kwargs.get("confirm_cancel")
    assert callable(confirm_cancel)
    seen_confirms: list[dict[str, object]] = []
    monkeypatch.setattr(
        workflow_table_utils,
        "confirm_destructive",
        lambda *args, **kwargs: seen_confirms.append({"args": args, "kwargs": kwargs}) or False,
    )
    assert confirm_cancel(page) is False
    assert seen_confirms[-1]["kwargs"].get("reject_label") == workflow_table_utils.DONT_CANCEL_TEXT
    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_k: True)
    assert confirm_cancel(page) is True

    # The abandoned worker carries on with the project gone from under it.
    (worker,) = started
    document.results.clear()
    document.structures.clear()
    record = worker()
    assert record.simulation.static.polarisation.size == DEFAULT_TIME_POINTS
    assert document.results == {} and document.structures == {}


def test_switching_away_from_strong_collision_clears_model_and_keeps_legacy_form_loadable(
    page, document
) -> None:
    _choose(page, "Sample", True)
    _choose(page, "Dynamics", "strong_collision")
    _rate(page, "Collision Rate ν").setValue(2.0)
    _choose(page, "Sample", False)
    assert page.settings().dynamics_model == "none"
    assert page.settings().collision_rate_per_us == 0.0

    # Restoring a legacy form with non-default spin and detector maps cleanly and notes the change.
    restored = PolarisationWidget()
    restored.set_document(document)
    restored.set_form_state(
        {
            "settings": {
                "geometry": "zero_field",
                "polycrystalline": False,
                "polarisation_direction": [1.0, 1.0, 1.0],
                "detector_direction": [1.0, 0.0, 0.0],
                "collision_rate_per_us": 2.0,
            }
        }
    )
    assert restored.settings().crystal_along_beam_uvw == (1.0, 1.0, 1.0)
    assert restored.settings().dynamics_model == "none"
    assert restored.settings().collision_rate_per_us == 0.0
    assert _note(restored, "Loaded legacy settings:")
    restored.close()


def test_each_vector_component_is_named_after_its_row(page) -> None:
    names = [edit.accessibleName() for edit in _vector(page, "Crystal [uvw] along beam").edits]

    assert names == [
        "Crystal [uvw] along beam x",
        "Crystal [uvw] along beam y",
        "Crystal [uvw] along beam z",
    ]


def test_settings_scroll_area_is_not_a_tab_stop(page) -> None:
    scroll = page.findChild(QScrollArea)

    assert not scroll.focusPolicy() & Qt.FocusPolicy.TabFocus


@pytest.mark.parametrize("target", ["use box", "label"])
def test_tab_after_a_click_on_a_field_result_goes_to_its_weight(page, target) -> None:
    """A click on a row's Use box or its label makes that row the one Tab goes through.

    A click on a check box is taken by the item delegate, which leaves Qt's current
    cell where it was.
    """

    table = find_control(page, "Field Results", QTableWidget)
    assert table.rowCount() >= 1
    page.show()
    page.activateWindow()
    QTest.qWaitForWindowActive(page)
    use = table.item(0, 0)
    before = use.checkState()
    if target == "use box":
        rect = table.visualRect(table.model().index(0, 0))
        position = QPoint(rect.left() + 10, rect.center().y())
    else:
        position = table.visualRect(table.model().index(0, 1)).center()
    QTest.mouseClick(table.viewport(), Qt.MouseButton.LeftButton, pos=position)
    QApplication.processEvents()
    assert (use.checkState() != before) == (target == "use box")

    assert press_key(Qt.Key.Key_Tab) is table.cellWidget(0, 2)


def test_polarisation_plot_follows_theme_switches_empty_and_plotted(
    restore_app_theme, document, monkeypatch
) -> None:
    from matplotlib.colors import to_hex, to_rgba

    from mufinder.app import theme as theme_module

    qapp = restore_app_theme
    theme_module.apply_theme(qapp, theme_module.THEME_DARK)
    qapp.processEvents()

    widget = PolarisationWidget()
    widget.set_document(document)
    find_control(widget, "End Time", QDoubleSpinBox).setValue(4.0)
    widget.show()
    qapp.processEvents()

    drawn = _count_draws(widget, monkeypatch)
    restyled: list[bool] = []
    real_restyle = widget._restyle_plot

    def _counting_restyle() -> None:
        restyled.append(True)
        real_restyle()

    monkeypatch.setattr(widget, "_restyle_plot", _counting_restyle)

    def _assert_axis_theme(fig, *, plotted: bool) -> None:
        palette = theme_module.current_palette()
        series = theme_module.plot_series_colours()
        time_ax, spectrum_ax = fig.axes
        field_ax = spectrum_ax.child_axes[0]

        assert to_hex(fig.get_facecolor()) == palette.bg_surface.lower()
        assert to_hex(time_ax.get_facecolor()) == palette.bg_surface_alt.lower()
        assert to_hex(spectrum_ax.get_facecolor()) == palette.bg_surface_alt.lower()
        assert to_hex(time_ax.xaxis.label.get_color()) == palette.text_primary.lower()
        assert to_hex(spectrum_ax.xaxis.label.get_color()) == palette.text_primary.lower()
        assert to_hex(field_ax.xaxis.label.get_color()) == palette.text_primary.lower()
        assert to_hex(field_ax.spines["top"].get_edgecolor()) == palette.border.lower()
        assert (
            to_hex(field_ax.xaxis.get_tick_params(which="major")["color"])
            == palette.text_primary.lower()
        )
        assert (
            to_hex(field_ax.xaxis.get_tick_params(which="major")["labelcolor"])
            == palette.text_primary.lower()
        )
        if not plotted:
            assert to_hex(time_ax.texts[0].get_color()) == palette.text_muted.lower()
        else:
            assert to_hex(time_ax.lines[-1].get_color()) == series.total.lower()
            assert to_hex(spectrum_ax.lines[0].get_color()) == series.total.lower()
            assert spectrum_ax.collections[0].get_facecolor()[0] == pytest.approx(
                to_rgba(series.total, 0.12)
            )
            legend = time_ax.get_legend()
            assert legend is not None
            assert to_hex(legend.get_frame().get_facecolor()) == palette.bg_surface.lower()
            assert to_hex(legend.get_frame().get_edgecolor()) == palette.border.lower()
            assert all(
                to_hex(text.get_color()) == palette.text_primary.lower()
                for text in legend.get_texts()
            )
            assert to_hex(legend.legend_handles[-1].get_color()) == series.total.lower()

    try:
        # Empty state: dark -> light -> dark restyles in place without rebuilding axes.
        empty_time_before, empty_spectrum_before = _figure(widget).axes
        for mode in (theme_module.THEME_LIGHT, theme_module.THEME_DARK):
            drawn.clear()
            restyled.clear()
            theme_module.apply_theme(qapp, mode)
            qapp.processEvents()
            assert drawn == []
            assert len(restyled) == 1
            assert _figure(widget).axes[0] is empty_time_before
            assert _figure(widget).axes[1] is empty_spectrum_before
            _assert_axis_theme(_figure(widget), plotted=False)

        # Plotted simulation, docked: dark -> light -> dark.
        _button(widget, "Add simulation").click()
        qapp.processEvents()
        time_axis_before, spectrum_axis_before = _figure(widget).axes
        for mode in (theme_module.THEME_LIGHT, theme_module.THEME_DARK):
            drawn.clear()
            restyled.clear()
            theme_module.apply_theme(qapp, mode)
            qapp.processEvents()
            assert drawn == []
            assert len(restyled) == 1
            assert _figure(widget).axes[0] is time_axis_before
            assert _figure(widget).axes[1] is spectrum_axis_before
            _assert_axis_theme(_figure(widget), plotted=True)

        # Plotted simulation, popped out in PlotFrame: preserve zoom and Back history.
        widget._plot_frame.pop_out()
        qapp.processEvents()
        assert widget._plot_frame.is_popped_out()
        popout_window = widget._plot_frame.popped_out_window
        assert popout_window is not None
        toolbar = popout_window.toolbar

        pre_zoom_time_xlim = time_axis_before.get_xlim()
        pre_zoom_spec_xlim = spectrum_axis_before.get_xlim()
        toolbar.push_current()
        time_axis_before.set_xlim(0.5, 2.5)
        spectrum_axis_before.set_xlim(0.2, 1.8)
        toolbar.push_current()

        for mode in (theme_module.THEME_LIGHT, theme_module.THEME_DARK):
            drawn.clear()
            restyled.clear()
            theme_module.apply_theme(qapp, mode)
            qapp.processEvents()
            assert drawn == []
            assert len(restyled) == 1
            assert widget._plot_frame.is_popped_out()
            assert _figure(widget).axes[0] is time_axis_before
            assert _figure(widget).axes[1] is spectrum_axis_before
            assert time_axis_before.get_xlim() == pytest.approx((0.5, 2.5))
            assert spectrum_axis_before.get_xlim() == pytest.approx((0.2, 1.8))
            _assert_axis_theme(_figure(widget), plotted=True)

        toolbar.back()
        assert time_axis_before.get_xlim() == pytest.approx(pre_zoom_time_xlim)
        assert spectrum_axis_before.get_xlim() == pytest.approx(pre_zoom_spec_xlim)
    finally:
        widget._plot_frame.show_here()
        widget.close()


def test_select_sources_and_form_restore_resolve_legacy_owners_to_migrated_rows(
    qapp, tmp_path
) -> None:
    from mufinder.domain.models import MagneticFieldRow, magnetic_field_row_owner
    from mufinder.science.magnetic_structure import MagneticStructureModel
    from mufinder.services.magnetic_field_results import MAGNETIC_FIELD_PAGE_OWNER
    from mufinder.services.magnetic_field_rows import store_row_field_result
    from mufinder.services.magnetic_structures import create_magnetic_structure
    from mufinder.services.project_service import ProjectService
    from tests.support.field_results import field_result
    from tests.support.magnetic_fields import coo_structure, z_moment_component

    service = ProjectService()
    doc = service.create_project(tmp_path / "pol_legacy_owner.mufinder", "PolLegacyOwner")
    host = coo_structure()
    service.add_structure(doc, host)
    mag = create_magnetic_structure(
        doc,
        name="FM",
        model=MagneticStructureModel(components=(z_moment_component("c1", "Co1", 0),)),
    )
    row = MagneticFieldRow(
        label="Migrated page",
        host_structure_id=host.id,
        manual_fractional_position=(0.5, 0.0, 0.0),
        magnetic_structure_id=mag.id,
        legacy_owner=MAGNETIC_FIELD_PAGE_OWNER,
    )
    doc.magnetic_field_rows[row.id] = row
    store_row_field_result(
        doc,
        row.id,
        kind="commensurate",
        results=[field_result((0.0, 0.0, 0.25), label="Migrated page", position=(0.5, 0.0, 0.0))],
    )
    row_owner = magnetic_field_row_owner(row.id)

    widget = PolarisationWidget()
    try:
        widget.set_document(doc)

        # Selecting via legacy page owner checks the canonical migrated row.
        widget.select_sources([MAGNETIC_FIELD_PAGE_OWNER])
        checked = widget.collect_state()["sources"]
        assert [src["owner"] for src in checked] == [row_owner]

        # Restoring a form saved with a legacy owner also checks the migrated row with its weight.
        widget.set_form_state(
            {
                "sources": [
                    {
                        "owner": MAGNETIC_FIELD_PAGE_OWNER,
                        "record_id": "",
                        "title": "Magnetic Fields",
                        "weight": 0.4,
                    }
                ]
            }
        )
        restored = widget.collect_state()["sources"]
        assert [(src["owner"], src["weight"]) for src in restored] == [(row_owner, 0.4)]
    finally:
        widget.close()
