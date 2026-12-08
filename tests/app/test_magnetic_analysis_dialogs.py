"""Tests for the Magnetic Fields dipolar-tensor and nuclear-width dialogs."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QGroupBox

from mufinder.app.blocking_call import BlockingCallCancelled
from mufinder.app.magnetic_analysis_dialogs import DipolarTensorDialog, NuclearRelaxationDialog
from mufinder.app.magnetic_field_widget import MagneticFieldWidget
from mufinder.domain.constants import MUON_GAMMA_OVER_2PI_MHZ_T
from mufinder.science.magnetic_fields import (
    CONTACT_FIELD_T_PER_ANGSTROM_MINUS3_PER_MUB,
    MagneticFieldDependencyError,
    MagneticFieldError,
)
from mufinder.science.magnetic_structure import AtomSelector, MagneticStructureModel
from mufinder.science.nuclear_relaxation import NuclearRelaxationError
from mufinder.services.magnetic_field_results import (
    CALCULATION_METHOD_VERSION,
    CALCULATION_VERSION_KEY,
    HOST_MOMENT_METHOD_VERSION,
    HOST_MOMENT_METHOD_VERSION_KEY,
    MAGNETIC_FIELD_PAGE_OWNER,
    OLDER_METHOD_RESULTS_NOTE,
    SPHERE_METHOD_VERSION,
    SPHERE_METHOD_VERSION_KEY,
    attach_magnetic_field_results,
    store_magnetic_field_results,
)
from mufinder.services.magnetic_field_sites import MagneticMuonSiteOption
from mufinder.services.project_service import ProjectService
from tests.support.magnetic_field_sites import feo_host_structure, uep_cluster_document
from tests.support.magnetic_fields import custom_muon_site, z_moment_component


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (
            MagneticFieldDependencyError("muesr is required"),
            "Result unavailable: muesr is required",
        ),
        (MagneticFieldError("no ions"), "Calculation failed: no ions"),
        (TypeError("bad sample"), "Calculation failed: bad sample"),
    ],
)
def test_dipolar_tensor_dialog_reports_a_failed_calculation(
    qapp, error: Exception, status: str
) -> None:
    def _calculate(_dialog):
        raise error

    dialog = DipolarTensorDialog(
        feo_host_structure(),
        MagneticStructureModel(components=(z_moment_component("one", "One", 0),)),
        custom_muon_site((0.25, 0.25, 0.25)),
        include_equivalent_sites=False,
        calculate_callback=_calculate,
    )

    dialog._calculate()

    assert dialog._status.text() == status
    assert dialog.results_state() == []
    dialog.close()


def test_nuclear_relaxation_dialog_reports_a_failed_calculation(qapp) -> None:
    def _calculate(_dialog):
        raise NuclearRelaxationError("No isotope data available for element 'Xx'")

    dialog = NuclearRelaxationDialog(
        muon_site=custom_muon_site((0.25, 0.25, 0.25)),
        distortion_available=False,
        calculate_callback=_calculate,
    )

    dialog._calculate()

    assert dialog._status.text() == (
        "Calculation failed: No isotope data available for element 'Xx'"
    )
    assert dialog.results_state() == {}
    dialog.close()


@pytest.mark.parametrize(("radius", "shown"), [(30.093759, "30.1"), (20.0, "20"), (219.96, "220")])
def test_explicit_sum_radius_reads_short_and_explains_itself(
    qapp, radius: float, shown: str
) -> None:
    dialog = NuclearRelaxationDialog(
        muon_site=None,
        distortion_available=False,
        results_state={"mode": "zf_polycrystal", "convergence_radius_a": radius},
    )
    table = dialog._summary_table
    row = next(
        index
        for index in range(table.rowCount())
        if table.item(index, 0).text() == "Explicit sum radius (Å)"
    )

    assert table.item(row, 1).text() == shown
    assert "each element" in table.item(row, 0).toolTip().lower()
    assert "largest" in table.item(row, 0).toolTip().lower()
    # Only the display is rounded.
    assert dialog.results_state()["convergence_radius_a"] == radius
    dialog.close()


def _site_from(source: str) -> MagneticMuonSiteOption:
    return replace(custom_muon_site((0.25, 0.25, 0.25)), source=source, label=f"{source} site")


def _tensor_dialog(site, results_state=(), **options) -> DipolarTensorDialog:
    tensor = {
        "site_label": "site 1",
        "muon_position": [0.25, 0.25, 0.25],
        "dipolar_tensor_T_per_muB": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -2.0]],
    }
    return DipolarTensorDialog(
        feo_host_structure(),
        MagneticStructureModel(components=(z_moment_component("one", "One", 0),)),
        site,
        include_equivalent_sites=False,
        results_state=results_state,
        calculate_callback=lambda _dialog: (tensor,),
        **options,
    )


def test_nuclear_relaxation_dialog_loads_saved_options_with_the_retired_keys(qapp) -> None:
    dialog = NuclearRelaxationDialog(
        muon_site=None,
        distortion_available=False,
        options_state={
            "mode": "tf_single_crystal",
            "direction": [0.0, 1.0, 0.0],
            "radius": 12.0,
            "convergence_rtol": 1e-5,
        },
    )

    state = dialog.options_state()

    assert state["mode"] == "tf_single_crystal"
    assert state["direction"] == [0.0, 1.0, 0.0]
    assert not {"radius", "convergence_rtol"} & set(state)
    dialog.close()


def _nuclear_dialog(site, results_state=None) -> NuclearRelaxationDialog:
    return NuclearRelaxationDialog(
        muon_site=site,
        distortion_available=False,
        results_state=results_state,
        calculate_callback=lambda _dialog: {
            "site_label": "site 1",
            "mode": "zf_polycrystal",
            "sigma": 0.2,
        },
    )


@pytest.mark.parametrize(
    ("source", "estimate"),
    [("uep_clustering", True), ("relaxation_clustering", False), ("custom", False)],
)
def test_tensor_and_nuclear_dialogs_mark_results_at_a_uep_site_as_estimates(
    qapp, source, estimate
) -> None:
    tensor_dialog = _tensor_dialog(_site_from(source))
    tensor_dialog._calculate()

    assert tensor_dialog.results_state()[0]["site_source"] == source
    assert (not tensor_dialog._estimate_note.isHidden()) is estimate
    title = tensor_dialog._result_content.findChildren(QGroupBox)[0].title()
    assert title == ("site 1 (unrelaxed estimate)" if estimate else "site 1")
    assert ("unrelaxed UEP site" in tensor_dialog._status.text()) is estimate
    tensor_dialog.close()

    nuclear_dialog = _nuclear_dialog(_site_from(source))
    nuclear_dialog._calculate()

    assert nuclear_dialog.results_state()["site_source"] == source
    assert (not nuclear_dialog._estimate_note.isHidden()) is estimate
    assert ("unrelaxed UEP site" in nuclear_dialog._status.text()) is estimate
    nuclear_dialog.close()


def test_tensor_and_nuclear_estimates_survive_a_reload_whatever_site_is_selected(
    qapp, tmp_path
) -> None:
    service = ProjectService()
    document = uep_cluster_document(tmp_path)
    widget = MagneticFieldWidget()
    widget.set_document(document)
    site = widget.selected_muon_site()
    assert site.source == "uep_clustering"
    tensor_dialog = _tensor_dialog(site)
    tensor_dialog._calculate()
    nuclear_dialog = _nuclear_dialog(site)
    nuclear_dialog._calculate()
    widget._dipolar_tensor_results_state = tensor_dialog.results_state()
    widget._nuclear_relaxation_results_state = nuclear_dialog.results_state()
    document.ui_state["magnetic_field_form"] = store_magnetic_field_results(
        document, MAGNETIC_FIELD_PAGE_OWNER, widget.collect_state()
    )
    service.save_project(document)
    for closed in (tensor_dialog, nuclear_dialog, widget):
        closed.close()

    reloaded = service.load_project(document.project_root)
    restored = MagneticFieldWidget()
    restored.set_document(reloaded)
    restored.set_form_state(
        attach_magnetic_field_results(
            reloaded, MAGNETIC_FIELD_PAGE_OWNER, reloaded.ui_state["magnetic_field_form"]
        )
    )
    # The results keep their own source after another site is chosen.
    other_site = _site_from("custom")
    restored_tensor = _tensor_dialog(other_site, restored._dipolar_tensor_results_state)
    restored_nuclear = _nuclear_dialog(other_site, restored._nuclear_relaxation_results_state)
    assert not restored_tensor._estimate_note.isHidden()
    assert not restored_nuclear._estimate_note.isHidden()
    for closed in (restored_tensor, restored_nuclear, restored):
        closed.close()


_OLD_TENSOR = {
    "site_label": "site 1",
    "dipolar_tensor_T_per_muB": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -2.0]],
}
_OLD_NUCLEAR = {"mode": "zf_polycrystal", "sigma": 0.2}


@pytest.mark.parametrize(
    "version",
    [{}, {CALCULATION_VERSION_KEY: 0}, {CALCULATION_VERSION_KEY: "1"}],
    ids=["none", "lower", "unreadable"],
)
def test_older_tensor_and_nuclear_results_say_so_and_calculate_clears_it(qapp, version) -> None:
    site = _site_from("custom")
    tensor_dialog = _tensor_dialog(site, [{**_OLD_TENSOR, **version}])
    nuclear_dialog = _nuclear_dialog(site, {**_OLD_NUCLEAR, **version})

    for dialog in (tensor_dialog, nuclear_dialog):
        assert not dialog._older_method_note.isHidden()
        assert dialog._older_method_note.text() == OLDER_METHOD_RESULTS_NOTE
        dialog._calculate()
        assert dialog._older_method_note.isHidden()
        dialog.close()
    assert tensor_dialog.results_state()[0][CALCULATION_VERSION_KEY] == CALCULATION_METHOD_VERSION
    assert nuclear_dialog.results_state()[CALCULATION_VERSION_KEY] == CALCULATION_METHOD_VERSION


def test_tensor_and_nuclear_dialogs_with_no_result_or_a_current_one_show_no_older_note(
    qapp,
) -> None:
    site = _site_from("custom")
    current_nuclear = {CALCULATION_VERSION_KEY: CALCULATION_METHOD_VERSION}
    current_tensor = {
        **current_nuclear,
        SPHERE_METHOD_VERSION_KEY: SPHERE_METHOD_VERSION,
    }
    for dialog in (
        _tensor_dialog(site),
        _nuclear_dialog(site),
        _tensor_dialog(site, [{**_OLD_TENSOR, **current_tensor}]),
        _nuclear_dialog(site, {**_OLD_NUCLEAR, **current_nuclear}),
    ):
        assert dialog._older_method_note.isHidden()
        dialog.close()

    # A box-era tensor (without sphere_method_version) shows the older-method note until recalculated.
    box_era_tensor = _tensor_dialog(site, [{**_OLD_TENSOR, **current_nuclear}])
    assert not box_era_tensor._older_method_note.isHidden()
    assert box_era_tensor._older_method_note.text() == OLDER_METHOD_RESULTS_NOTE
    assert box_era_tensor._settings_summary.text().startswith("New calculations use a 100 Å sphere")
    box_era_tensor._calculate()
    assert box_era_tensor._older_method_note.isHidden()
    assert box_era_tensor.results_state()[0][SPHERE_METHOD_VERSION_KEY] == SPHERE_METHOD_VERSION
    box_era_tensor.close()


@pytest.mark.parametrize(
    ("selector_state", "older"),
    [
        (None, True),
        ({"mode": "assigned"}, True),
        ({"mode": "selector", "selector": AtomSelector.species("O").to_json()}, False),
    ],
    ids=["unsaved", "assigned", "chosen-atoms"],
)
def test_a_tensor_from_a_moved_host_moment_says_so_until_calculate(
    qapp, selector_state, older
) -> None:
    row = {
        **_OLD_TENSOR,
        CALCULATION_VERSION_KEY: CALCULATION_METHOD_VERSION,
        SPHERE_METHOD_VERSION_KEY: SPHERE_METHOD_VERSION,
    }
    dialog = _tensor_dialog(
        _site_from("custom"), [row], selector_state=selector_state, host_moments_moved=True
    )

    assert dialog._older_method_note.isHidden() is not older
    dialog._calculate_button.click()

    assert dialog._older_method_note.isHidden()
    assert dialog.results_state()[0][HOST_MOMENT_METHOD_VERSION_KEY] == HOST_MOMENT_METHOD_VERSION
    dialog.close()
    unmoved = _tensor_dialog(_site_from("custom"), [row], selector_state=selector_state)
    assert unmoved._older_method_note.isHidden()
    unmoved.close()


def test_a_moved_tensor_keeps_its_status_when_the_selection_changes_without_calculating(
    qapp,
) -> None:
    row = {
        **_OLD_TENSOR,
        CALCULATION_VERSION_KEY: CALCULATION_METHOD_VERSION,
        SPHERE_METHOD_VERSION_KEY: SPHERE_METHOD_VERSION,
    }
    site = _site_from("custom")
    dialog = _tensor_dialog(
        site, [row], selector_state={"mode": "assigned"}, host_moments_moved=True
    )
    assert not dialog._older_method_note.isHidden()

    dialog._all_atoms_radio.setChecked(True)
    selector_state, results_state = dialog.selector_state(), dialog.results_state()
    dialog.close()

    reopened = _tensor_dialog(
        site, results_state, selector_state=selector_state, host_moments_moved=True
    )
    assert not reopened._older_method_note.isHidden()
    reopened.close()


def test_a_failed_or_cancelled_calculation_keeps_the_older_note(qapp) -> None:
    def cancelled(_dialog):
        raise BlockingCallCancelled

    dialog = _nuclear_dialog(_site_from("custom"), dict(_OLD_NUCLEAR))
    dialog._calculate_callback = cancelled
    dialog._calculate()

    assert not dialog._older_method_note.isHidden()
    assert dialog.results_state() == _OLD_NUCLEAR
    dialog.close()


def test_older_tensor_and_nuclear_results_keep_their_note_and_numbers_through_save_and_reopen(
    qapp, tmp_path
) -> None:
    service = ProjectService()
    document = uep_cluster_document(tmp_path)
    store_magnetic_field_results(
        document,
        MAGNETIC_FIELD_PAGE_OWNER,
        {"dipolar_tensor_results": [_OLD_TENSOR], "nuclear_relaxation_results": _OLD_NUCLEAR},
    )
    service.save_project(document)

    site = _site_from("custom")
    for _reopen in range(2):
        document = service.load_project(document.project_root)
        form = attach_magnetic_field_results(document, MAGNETIC_FIELD_PAGE_OWNER, {})
        assert form["dipolar_tensor_results"] == [_OLD_TENSOR]
        assert form["nuclear_relaxation_results"] == _OLD_NUCLEAR
        tensor_dialog = _tensor_dialog(site, form["dipolar_tensor_results"])
        nuclear_dialog = _nuclear_dialog(site, form["nuclear_relaxation_results"])
        assert not tensor_dialog._older_method_note.isHidden()
        assert not nuclear_dialog._older_method_note.isHidden()
        tensor_dialog.close()
        nuclear_dialog.close()
        store_magnetic_field_results(document, MAGNETIC_FIELD_PAGE_OWNER, form)
        service.save_project(document)

    # Calculate, save and reopen: the new results carry the current version and no note.
    tensor_dialog = _tensor_dialog(site, form["dipolar_tensor_results"])
    nuclear_dialog = _nuclear_dialog(site, form["nuclear_relaxation_results"])
    tensor_dialog._calculate()
    nuclear_dialog._calculate()
    store_magnetic_field_results(
        document,
        MAGNETIC_FIELD_PAGE_OWNER,
        {
            "dipolar_tensor_results": tensor_dialog.results_state(),
            "nuclear_relaxation_results": nuclear_dialog.results_state(),
        },
    )
    service.save_project(document)
    tensor_dialog.close()
    nuclear_dialog.close()

    reloaded = service.load_project(document.project_root)
    form = attach_magnetic_field_results(reloaded, MAGNETIC_FIELD_PAGE_OWNER, {})
    tensor_dialog = _tensor_dialog(site, form["dipolar_tensor_results"])
    nuclear_dialog = _nuclear_dialog(site, form["nuclear_relaxation_results"])
    assert tensor_dialog._older_method_note.isHidden()
    assert nuclear_dialog._older_method_note.isHidden()
    tensor_dialog.close()
    nuclear_dialog.close()


def test_tensor_and_nuclear_results_without_a_source_show_no_estimate(qapp) -> None:
    uep_site = _site_from("uep_clustering")
    tensor_dialog = _tensor_dialog(
        uep_site,
        [
            {
                "site_label": "site 1",
                "dipolar_tensor_T_per_muB": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -2.0]],
            }
        ],
    )
    nuclear_dialog = _nuclear_dialog(uep_site, {"mode": "zf_polycrystal", "sigma": 0.2})

    assert tensor_dialog._estimate_note.isHidden()
    assert nuclear_dialog._estimate_note.isHidden()
    tensor_dialog.close()
    nuclear_dialog.close()


def test_nuclear_relaxation_dialog_controls_follow_mode_and_distortion_state(qapp) -> None:
    dialog = NuclearRelaxationDialog(
        muon_site=custom_muon_site((0.25, 0.25, 0.25)),
        distortion_available=False,
    )

    assert not dialog._distortion.isEnabled()
    assert dialog._quadrupolar.isEnabled()
    assert dialog._direction_x.objectName() == "nuclearDirectionInput"
    # The app stylesheet styles these inputs (see test_theme), so they follow theme changes.
    assert dialog.styleSheet() == ""
    dialog._regime_combo.setCurrentIndex(dialog._regime_combo.findData("tf"))

    assert not dialog._quadrupolar.isEnabled()
    assert not dialog._quadrupolar.isChecked()
    assert dialog.options().mode == "tf_polycrystal"
    dialog.close()


def test_nuclear_relaxation_dialog_filters_elements(qapp) -> None:
    calls: list[object] = []
    dialog = NuclearRelaxationDialog(
        muon_site=custom_muon_site((0.25, 0.25, 0.25)),
        distortion_available=False,
        elements=("Fe", "O"),
        calculate_callback=lambda d: calls.append(d.options()) or {"mode": "zf_polycrystal"},
    )
    checks = dialog._element_checks

    assert list(checks) == ["Fe", "O"]
    assert all(check.isChecked() for check in checks.values())
    assert dialog.options().elements is None

    checks["Fe"].setChecked(False)
    assert dialog.options().elements == ("O",)
    assert dialog.options_state()["elements"] == ["O"]

    checks["O"].setChecked(False)
    dialog._calculate_button.click()
    assert not calls
    assert dialog._status.text() == "Tick at least one element to include in the sum."

    checks["O"].setChecked(True)
    dialog._calculate_button.click()
    assert calls[-1].elements == ("O",)
    dialog.close()


def test_nuclear_relaxation_dialog_records_the_element_filter_with_the_result(qapp) -> None:
    dialog = NuclearRelaxationDialog(
        muon_site=custom_muon_site((0.25, 0.25, 0.25)),
        distortion_available=False,
        elements=("Fe", "O"),
        calculate_callback=lambda _d: {"mode": "zf_polycrystal", "sigma": 0.2},
    )

    def _elements_row() -> str:
        table = dialog._summary_table
        row = next(r for r in range(table.rowCount()) if table.item(r, 0).text() == "Elements")
        return table.item(row, 1).text()

    dialog._calculate_button.click()
    assert "elements" not in dialog.results_state()
    assert _elements_row() == "All"

    dialog._element_checks["O"].setChecked(False)
    dialog._calculate_button.click()
    assert dialog.results_state()["elements"] == ["Fe"]
    assert _elements_row() == "Fe"
    dialog.close()


def test_nuclear_relaxation_dialog_without_elements_keeps_a_saved_filter(qapp) -> None:
    dialog = NuclearRelaxationDialog(
        muon_site=custom_muon_site((0.25, 0.25, 0.25)),
        distortion_available=False,
        options_state={"mode": "zf_polycrystal", "elements": ["Fe"]},
    )

    assert dialog.options().elements == ("Fe",)
    assert dialog.options_state()["elements"] == ["Fe"]
    dialog.close()


def test_nuclear_relaxation_dialog_restores_the_element_filter(qapp) -> None:
    restored = NuclearRelaxationDialog(
        muon_site=custom_muon_site((0.25, 0.25, 0.25)),
        distortion_available=False,
        elements=("Fe", "O"),
        options_state={"mode": "zf_polycrystal", "elements": ["Fe"]},
    )
    every = NuclearRelaxationDialog(
        muon_site=custom_muon_site((0.25, 0.25, 0.25)),
        distortion_available=False,
        elements=("Fe", "O"),
        options_state={"mode": "zf_polycrystal", "elements": None},
    )

    assert restored._element_checks["Fe"].isChecked()
    assert not restored._element_checks["O"].isChecked()
    assert restored.options().elements == ("Fe",)
    assert every.options().elements is None
    restored.close()
    every.close()


def test_dipolar_tensor_dialog_defaults_to_assigned_magnetic_atoms(qapp) -> None:
    dialog = DipolarTensorDialog(
        feo_host_structure(),
        MagneticStructureModel(components=(z_moment_component("one", "One", 0),)),
        custom_muon_site((0.25, 0.25, 0.25)),
        include_equivalent_sites=True,
    )

    assert dialog._assigned_radio.isChecked()
    assert dialog.selected_ion_indices() == (0,)
    assert dialog.selector_state()["mode"] == "assigned"
    assert dialog.selector_state()["include_equivalent_sites"] is True
    assert dialog._calculate_button.isEnabled()
    dialog.close()


def test_dipolar_tensor_dialog_requires_explicit_ions_without_assigned_atoms(qapp) -> None:
    dialog = DipolarTensorDialog(
        feo_host_structure(),
        MagneticStructureModel(),
        custom_muon_site((0.25, 0.25, 0.25)),
        include_equivalent_sites=False,
    )

    assert not dialog._assigned_radio.isEnabled()
    assert not dialog._calculate_button.isEnabled()

    dialog._species_radio.setChecked(True)

    assert dialog.selected_ion_indices() == (0,)
    assert dialog.selector_state()["selector"] == AtomSelector.species("Fe").to_json()
    assert dialog._calculate_button.isEnabled()
    dialog.close()


def test_dipolar_tensor_dialog_atom_indices_count_from_one(qapp) -> None:
    dialog = DipolarTensorDialog(
        feo_host_structure(),
        MagneticStructureModel(),
        custom_muon_site((0.25, 0.25, 0.25)),
        include_equivalent_sites=False,
    )

    dialog._indices_radio.setChecked(True)
    dialog._indices_edit.setText("2")

    # The box counts from 1; the stored selector keeps zero-based indices.
    assert dialog.selected_ion_indices() == (1,)
    assert dialog.selector_state()["selector"] == AtomSelector.indices([1]).to_json()
    assert dialog._calculate_button.isEnabled()

    dialog._indices_edit.setText("0")
    assert not dialog._calculate_button.isEnabled()
    # Closing on invalid input keeps the selection the dialog opened with.
    assert dialog.selector_state()["selector"] == AtomSelector.indices([]).to_json()
    dialog.close()

    restored = DipolarTensorDialog(
        feo_host_structure(),
        MagneticStructureModel(),
        custom_muon_site((0.25, 0.25, 0.25)),
        include_equivalent_sites=False,
        selector_state={"mode": "selector", "selector": AtomSelector.indices([0]).to_json()},
    )
    assert restored._indices_radio.isChecked()
    assert restored._indices_edit.text() == "1"
    assert restored.selected_ion_indices() == (0,)
    restored._indices_edit.setText("x")
    assert restored.selector_state()["selector"] == AtomSelector.indices([0]).to_json()
    restored.close()


def test_dipolar_tensor_dialog_shows_and_updates_recent_results(qapp) -> None:
    class _Result:
        site_label = "site 2"
        muon_position = (0.5, 0.5, 0.5)
        tensor_T_per_muB = ((2.0, 0.0, 0.0), (0.0, 2.0, 0.0), (0.0, 0.0, 2.0))

        def to_json(self):
            return {
                "site_label": self.site_label,
                "muon_position": list(self.muon_position),
                "dipolar_tensor_T_per_muB": np.asarray(self.tensor_T_per_muB, dtype=float).tolist(),
            }

    calls: list[tuple[int, ...]] = []

    def _calculate(dialog):
        calls.append(dialog.selected_ion_indices())
        return (_Result(),)

    dialog = DipolarTensorDialog(
        feo_host_structure(),
        MagneticStructureModel(components=(z_moment_component("one", "One", 0),)),
        custom_muon_site((0.25, 0.25, 0.25)),
        include_equivalent_sites=False,
        results_state=[
            {
                "site_label": "site 1",
                "muon_position": [0.25, 0.25, 0.25],
                "dipolar_tensor_T_per_muB": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            }
        ],
        calculate_callback=_calculate,
    )

    assert "100 Å sphere" in dialog._settings_summary.text()
    assert dialog._result_tables[0].item(0, 0).text() == "1"

    dialog._calculate()

    assert calls == [(0,)]
    assert dialog._result_tables[0].item(0, 0).text() == "2"
    assert dialog.results_state()[0]["site_label"] == "site 2"
    dialog.close()


def _dipolar_dialog_with_result(tensor) -> DipolarTensorDialog:
    return DipolarTensorDialog(
        feo_host_structure(),
        MagneticStructureModel(components=(z_moment_component("one", "One", 0),)),
        custom_muon_site((0.25, 0.25, 0.25)),
        include_equivalent_sites=False,
        results_state=[
            {
                "site_label": "site 1",
                "muon_position": [0.25, 0.25, 0.25],
                "dipolar_tensor_T_per_muB": tensor,
            }
        ],
    )


def test_dipolar_tensor_dialog_converts_results_to_megahertz(qapp) -> None:
    dialog = _dipolar_dialog_with_result([[1.0, 0.1, 0.2], [0.1, 2.0, 0.3], [0.2, 0.3, 3.0]])
    combo = dialog._result_unit_combo

    assert dialog._result_tables[0].item(1, 1).text() == "2"
    assert [combo.itemData(index) for index in range(combo.count())] == [
        "angstrom^-3",
        "T_per_muB",
        "MHz_per_muB",
    ]
    assert combo.currentData() == "T_per_muB"
    combo.setCurrentIndex(combo.findData("MHz_per_muB"))

    assert float(dialog._result_tables[0].item(1, 1).text()) == pytest.approx(
        2.0 * MUON_GAMMA_OVER_2PI_MHZ_T
    )
    dialog.close()


def test_dipolar_tensor_dialog_converts_results_to_angstrom_units(qapp) -> None:
    dialog = _dipolar_dialog_with_result([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    combo = dialog._result_unit_combo
    combo.setCurrentIndex(combo.findData("angstrom^-3"))

    assert float(dialog._result_tables[0].item(0, 0).text()) == pytest.approx(
        1.0 / CONTACT_FIELD_T_PER_ANGSTROM_MINUS3_PER_MUB
    )
    dialog.close()


def test_dipolar_tensor_dialog_shows_zeros_for_a_malformed_stored_tensor(qapp) -> None:
    dialog = _dipolar_dialog_with_result([[1.0, 2.0]])

    assert [dialog._result_tables[0].item(0, column).text() for column in range(3)] == ["0"] * 3
    dialog.close()


def _cancelled(_dialog):
    raise BlockingCallCancelled("Calculating…")


def test_cancelling_a_tensor_calculation_keeps_the_shown_tensors(qapp) -> None:
    dialog = _tensor_dialog(custom_muon_site((0.25, 0.25, 0.25)))
    dialog._calculate()
    shown = dialog.results_state()
    dialog._calculate_callback = _cancelled

    dialog._calculate()

    assert dialog._status.text() == "Calculation cancelled; the earlier results are kept"
    assert dialog.results_state() == shown
    dialog.close()


def test_cancelling_a_nuclear_calculation_keeps_the_shown_widths(qapp) -> None:
    dialog = _nuclear_dialog(custom_muon_site((0.25, 0.25, 0.25)))
    dialog._calculate()
    shown = dialog.results_state()
    dialog._calculate_callback = _cancelled

    dialog._calculate()

    assert dialog._status.text() == "Calculation cancelled; the earlier results are kept"
    assert dialog.results_state() == shown
    dialog.close()


def test_cancelling_a_first_calculation_says_only_that_it_was_cancelled(qapp) -> None:
    dialog = NuclearRelaxationDialog(
        muon_site=custom_muon_site((0.25, 0.25, 0.25)),
        distortion_available=False,
        calculate_callback=_cancelled,
    )

    dialog._calculate()

    assert dialog._status.text() == "Calculation cancelled"
    assert dialog.results_state() == {}
    dialog.close()


def test_dipolar_tensor_result_scroll_area_is_not_a_tab_stop(qapp) -> None:
    dialog = DipolarTensorDialog(
        feo_host_structure(),
        MagneticStructureModel(components=(z_moment_component("one", "One", 0),)),
        custom_muon_site((0.25, 0.25, 0.25)),
        include_equivalent_sites=False,
    )

    assert not dialog._result_scroll.focusPolicy() & Qt.FocusPolicy.TabFocus

    dialog.deleteLater()
