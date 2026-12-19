"""Tests for the Magnetic Structure Builder component, atom-phase and q-basis dialogs."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from PySide6.QtCore import QRect, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QLineEdit,
    QMessageBox,
    QTableWidget,
)

import mufinder.app.magnetic_component_dialogs as magnetic_component_dialogs_module
import mufinder.app.screen_utils as screen_utils_module
from mufinder.app import workflow_table_utils
from mufinder.app.magnetic_component_dialogs import (
    AtomPhaseDialog,
    AtomTargetCombo,
    MagneticComponentDialog,
    QBasisDialog,
    _bounded_decimal,
    component_kind_label,
    component_moment_label,
    component_moment_tooltip,
    selector_label,
    selector_tooltip,
)
from mufinder.app.theme import scaled_to_text
from mufinder.domain.models import Structure
from mufinder.science.magnetic_structure import (
    AtomSelector,
    MagneticComponent,
    MagneticStructureModel,
    MagneticTexture,
    MagneticTextureTerm,
    build_collinear_component,
    build_conical_component,
    build_helix_component,
    build_magnetic_preset_component,
    build_spin_density_wave_component,
    build_texture_component,
    magnetic_model_from_host_spins,
)
from tests.support.magnetic_field_sites import feo_host_structure
from tests.support.magnetic_fields import (
    coo_structure,
    host_with_spin_record,
    select_combo_data,
    set_direction_inputs_text,
    two_row_helix_model,
)


def _phased_cobalt_component(phases: dict[int, float]) -> MagneticComponent:
    return replace(
        build_collinear_component(
            label="AFM", selector=AtomSelector.all(), q_coeff=(0.0, 0.0, 0.0), moment=(0, 0, 1)
        ),
        atom_phase_turns=phases,
    )


# --- AtomTargetCombo ------------------------------------------------------------


def test_atom_target_combo_labels_defaults_and_tooltips(qapp) -> None:
    structure = coo_structure()

    default_combo = AtomTargetCombo(structure)
    assert default_combo.minimumWidth() == scaled_to_text(160)
    assert default_combo.itemText(0) == "All atoms"
    assert default_combo.itemText(1) == "Element: Co"
    assert default_combo.itemText(2) == "Element: O"
    assert default_combo.itemText(3).startswith("Equivalent site: ")
    # With no selected_indices, defaults to the first element.
    assert default_combo.selector() == AtomSelector.species("Co")
    assert default_combo.toolTip() == "Element: Co"

    default_combo.setCurrentIndex(3)
    assert default_combo.toolTip() == default_combo.currentText()
    assert default_combo.toolTip().startswith("Equivalent site: ")

    selected_combo = AtomTargetCombo(structure, selected_indices=(2, 0))
    assert selected_combo.selector() == AtomSelector.indices((0, 2))
    assert selected_combo.currentText() == "Selected atoms: 1, 3"
    assert selected_combo.toolTip() == "Selected atoms: 1, 3"


def test_atom_target_combo_set_selector_matches_and_appends_unlisted(qapp) -> None:
    structure = coo_structure()
    combo = AtomTargetCombo(structure)

    combo.set_selector(AtomSelector.all())
    assert combo.selector() == AtomSelector.all()

    combo.set_selector(AtomSelector.species("O"))
    assert combo.selector() == AtomSelector.species("O")
    assert combo.currentText() == "Element: O"

    # Unlisted indices selector is added cleanly so round-trip editing preserves it.
    combo.set_selector(AtomSelector.indices([2, 0]))
    assert combo.selector() == AtomSelector.indices((0, 2))
    assert combo.currentText() == "Selected atoms: 1, 3"

    # Symmetry-equivalent selector using another atom in the same orbit matches the listed site.
    fe_bcc = Structure(
        label="Fe",
        lattice_vectors=[[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]],
        species=["Fe", "Fe"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    fe_combo = AtomTargetCombo(fe_bcc)
    before_count = fe_combo.count()
    fe_combo.set_selector(AtomSelector.symmetry_equivalent(1))
    assert fe_combo.count() == before_count
    assert fe_combo.selector().kind == "symmetry_equivalent"


def test_atom_target_combo_falls_back_to_all_atoms_without_species(qapp) -> None:
    empty = Structure(
        label="Empty",
        lattice_vectors=[[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]],
        species=[],
        fractional_positions=[],
    )
    combo = AtomTargetCombo(empty)
    assert combo.count() == 1
    assert combo.selector() == AtomSelector.all()
    assert combo.currentText() == "All atoms"


# --- QBasisDialog ---------------------------------------------------------------


def test_q_basis_dialog_shows_tooltips_and_edits_valid_rows(qapp) -> None:
    helix = build_helix_component(
        label="Fe helix",
        selector=AtomSelector.all(),
        q_coeff=(1.0, 0.0, 0.0),
        real_axis_vector=(1.0, 0.0, 0.0),
        imaginary_axis_vector=(0.0, 1.0, 0.0),
    )
    sdw = build_spin_density_wave_component(
        label="Fe SDW",
        selector=AtomSelector.all(),
        q_coeff=(0.0, 1.0, 0.0),
        amplitude_vector=(0.0, 0.0, 1.0),
    )
    model = MagneticStructureModel(
        q_basis_rlu=((0.0, 0.0, 0.25), (0.5, 0.0, 0.0), (0.0, 0.0, 0.0)),
        components=(helix, sdw),
    )

    dialog = QBasisDialog(model)
    table = dialog._table

    assert dialog.windowTitle() == "Edit propagation-vector basis"
    assert table.accessibleName() == "Propagation-vector basis"
    assert table.rowCount() == 3
    assert "wavelength" in table.item(0, 1).toolTip()
    assert "every component that uses this row" in table.item(1, 1).toolTip()
    assert table.item(2, 1).toolTip().startswith("Unused:")
    assert table.item(0, 1).flags() & Qt.ItemFlag.ItemIsEditable
    assert table.item(1, 1).flags() & Qt.ItemFlag.ItemIsEditable
    assert table.item(2, 1).flags() & Qt.ItemFlag.ItemIsEditable

    # Rescaling a helix row keeps its direction and updates the model.
    table.item(0, 1).setText("0, 0, 0.125")
    assert dialog.model().q_basis_rlu[0] == (0.0, 0.0, 0.125)
    assert table.item(0, 1).text() == "0, 0, 0.125"

    # Arbitrary non-zero edit on an SDW row updates cleanly.
    table.item(1, 1).setText("(0.25, 0.25, 0)")
    assert dialog.model().q_basis_rlu[1] == (0.25, 0.25, 0.0)
    assert table.item(1, 1).text() == "0.25, 0.25, 0"
    dialog.close()


def test_q_basis_dialog_marks_texture_rows_read_only(qapp) -> None:
    texture = build_texture_component(
        label="Skyrmion",
        selector=AtomSelector.all(),
        texture=MagneticTexture(
            terms=(MagneticTextureTerm.from_vector((1.0, 0.0, 0.0), (1.0, 0.0, 0.0)),)
        ),
    )
    model = MagneticStructureModel(
        q_basis_rlu=((0.1, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        components=(texture,),
    )

    dialog = QBasisDialog(model)
    table = dialog._table

    assert not (table.item(0, 1).flags() & Qt.ItemFlag.ItemIsEditable)
    assert "texture" in table.item(0, 1).toolTip().lower()
    dialog.close()


@pytest.mark.parametrize(
    ("row", "bad_text", "expected_message"),
    [
        (0, "not a vector", "three numbers"),
        (0, "0, 0, 0", "cannot be zero"),
        (0, "0.25, 0, 0", "turn the q"),
        (2, "0, 0, 0.25", "already holds"),
    ],
)
def test_q_basis_dialog_warns_and_reverts_invalid_edit(
    qapp, monkeypatch, row: int, bad_text: str, expected_message: str
) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, _title, body: warnings.append(body),
    )
    model = two_row_helix_model()
    dialog = QBasisDialog(model)
    before_text = dialog._table.item(row, 1).text()

    dialog._table.item(row, 1).setText(bad_text)

    assert len(warnings) == 1
    assert expected_message in warnings[0]
    assert dialog.model() == model
    assert dialog._table.item(row, 1).text() == before_text
    dialog.close()


# --- Unified MagneticComponentDialog --------------------------------------------


def test_component_dialog_defaults_compact_collinear_and_fits_without_scrolling(qapp) -> None:
    dialog = MagneticComponentDialog(coo_structure())

    assert dialog.windowTitle() == "Add magnetic component"
    titles = [label.text() for label in dialog.findChildren(QLabel)]
    assert "Add magnetic component" in titles
    assert dialog.findChildren(QTableWidget) == []
    assert dialog._kind_combo.currentData() == "collinear"
    assert dialog._target_combo.selector() == AtomSelector.species("Co")
    assert dialog._direction_combo.currentData() == "+c"
    assert dialog._q_source_combo.currentData() == MagneticComponentDialog._Q_SOURCE_NONE
    assert dialog.q_vector() == (0.0, 0.0, 0.0)
    assert dialog.q_basis_coefficients() is None
    assert dialog._label_edit.text() == "Collinear Co along +c"
    assert dialog._custom_direction_group.isHidden()
    assert dialog._wavevector_group.isHidden()
    assert dialog._typed_q_group.isHidden()
    assert dialog._q_coeff_group.isHidden()
    assert dialog._handedness_combo.isHidden()
    assert dialog._cone_angle.isHidden()
    assert dialog._atom_phase_summary.isHidden()
    assert dialog._component_info_button.objectName() == "mufinderHelpButton"
    assert dialog._component_info_button.accessibleName() == "Info on component representation"
    assert not dialog._component_info_button.icon().isNull()
    assert "Uniform 1 μB moment along axis +c (q = 0)." == dialog._summary.text()

    # Dialog fits comfortably inside 1160x776 (< 640 px height) across all 5 component types
    # and never clips the inline help or per-atom phase buttons.
    dialog.show()
    qapp.processEvents()
    for kind in ("collinear", "spin_density_wave", "helix", "cycloid", "conical"):
        select_combo_data(dialog._kind_combo, kind)
        qapp.processEvents()
        assert dialog.sizeHint().height() < 640, (kind, dialog.sizeHint().height())
        assert (
            dialog._component_info_button.parentWidget().height()
            >= dialog._component_info_button.sizeHint().height()
        ), kind
        assert (
            dialog._atom_phase_button.parentWidget().height()
            >= dialog._atom_phase_button.sizeHint().height()
        ), kind
    dialog.close()


def test_component_dialog_builds_all_five_types_and_matches_preset_science(qapp) -> None:
    structure = feo_host_structure()
    dialog = MagneticComponentDialog(structure, selected_indices=(0,))

    # 1. Collinear along -b
    select_combo_data(dialog._direction_combo, "-b")
    dialog._amplitude.setText("2.5")
    collinear = dialog.component((0.0, 0.0, 0.0))
    assert collinear.kind == "collinear"
    assert collinear.selector == AtomSelector.indices((0,))
    np.testing.assert_allclose(collinear.terms[0].coefficient.to_array(), [0.0, -2.5, 0.0])

    # 2. Spin-density wave along crystal axis c with q along a*
    select_combo_data(dialog._kind_combo, "spin_density_wave")
    select_combo_data(dialog._q_source_combo, "a*")
    dialog._wavevector.setText("0.2")
    select_combo_data(dialog._direction_combo, "c")
    sdw = dialog.component((1.0, 0.0, 0.0))
    expected_sdw = build_magnetic_preset_component(
        "spin_density_wave",
        lattice_vectors=structure.lattice_vectors,
        q_rlu=(0.2, 0.0, 0.0),
        q_coeff=(1.0, 0.0, 0.0),
        moment=2.5,
        reference_axis="c",
        selector=AtomSelector.indices((0,)),
        label=sdw.label,
    )
    np.testing.assert_allclose(
        sdw.terms[0].coefficient.to_array(), expected_sdw.terms[0].coefficient.to_array()
    )

    # 3. Helix along c* (default reference axis auto-picks a)
    select_combo_data(dialog._kind_combo, "helix")
    select_combo_data(dialog._q_source_combo, "c*")
    dialog._wavevector.setText("0.25")
    assert dialog._direction_combo.currentData() == "a"
    helix = dialog.component((1.0, 0.0, 0.0))
    expected_helix = build_magnetic_preset_component(
        "helix",
        lattice_vectors=structure.lattice_vectors,
        q_rlu=(0.0, 0.0, 0.25),
        q_coeff=(1.0, 0.0, 0.0),
        moment=2.5,
        reference_axis="a",
        selector=AtomSelector.indices((0,)),
        label=helix.label,
    )
    np.testing.assert_allclose(
        helix.terms[0].coefficient.to_array(), expected_helix.terms[0].coefficient.to_array()
    )

    # 4. Cycloid along c*
    select_combo_data(dialog._kind_combo, "cycloid")
    cycloid = dialog.component((1.0, 0.0, 0.0))
    expected_cycloid = build_magnetic_preset_component(
        "cycloid",
        lattice_vectors=structure.lattice_vectors,
        q_rlu=(0.0, 0.0, 0.25),
        q_coeff=(1.0, 0.0, 0.0),
        moment=2.5,
        reference_axis="a",
        selector=AtomSelector.indices((0,)),
        label=cycloid.label,
    )
    np.testing.assert_allclose(
        cycloid.terms[0].coefficient.to_array(), expected_cycloid.terms[0].coefficient.to_array()
    )

    # 5. Conical along c* with 60 deg cone angle
    select_combo_data(dialog._kind_combo, "conical")
    dialog._cone_angle.setText("60")
    conical = dialog.component((1.0, 0.0, 0.0))
    expected_conical = build_magnetic_preset_component(
        "conical",
        lattice_vectors=structure.lattice_vectors,
        q_rlu=(0.0, 0.0, 0.25),
        q_coeff=(1.0, 0.0, 0.0),
        moment=2.5,
        reference_axis="a",
        selector=AtomSelector.indices((0,)),
        label=conical.label,
        cone_angle_degrees=60.0,
    )
    assert len(conical.terms) == 2
    for actual_term, expected_term in zip(conical.terms, expected_conical.terms, strict=True):
        np.testing.assert_allclose(
            actual_term.coefficient.to_array(), expected_term.coefficient.to_array(), atol=1e-12
        )
    dialog.close()


def test_component_dialog_custom_vector_and_handedness(qapp) -> None:
    dialog = MagneticComponentDialog(coo_structure(), selected_indices=(0,))
    select_combo_data(dialog._kind_combo, "helix")
    select_combo_data(dialog._q_source_combo, MagneticComponentDialog._Q_SOURCE_VECTOR)
    set_direction_inputs_text(dialog._typed_q, (0.0, 0.0, 0.5))
    select_combo_data(dialog._direction_combo, MagneticComponentDialog._DIRECTION_CUSTOM)
    assert not dialog._custom_direction_group.isHidden()
    set_direction_inputs_text(dialog._primary_direction, (1.0, 1.0, 1.0))

    helix = dialog.component((1.0, 0.0, 0.0))
    real = np.asarray(helix.terms[0].coefficient.real, dtype=float)
    imag = np.asarray(helix.terms[0].coefficient.imaginary, dtype=float)
    assert real[2] == pytest.approx(0.0)
    assert imag[2] == pytest.approx(0.0)
    assert float(real @ imag) == pytest.approx(0.0)

    select_combo_data(dialog._handedness_combo, -1)
    left_handed = dialog.component((1.0, 0.0, 0.0))
    np.testing.assert_allclose(
        left_handed.terms[0].coefficient.real, helix.terms[0].coefficient.real
    )
    np.testing.assert_allclose(left_handed.terms[0].coefficient.imaginary, -imag)
    dialog.close()


def test_component_dialog_loads_and_round_trips_axis_and_custom_components(qapp) -> None:
    # 1. Helix along [111] created with Crystal axis a (projected primary is (2,-1,-1)/sqrt(6)).
    structure = coo_structure()
    q_111 = (0.0147, 0.0147, 0.0147)
    helix = build_magnetic_preset_component(
        "helix",
        lattice_vectors=structure.lattice_vectors,
        q_rlu=q_111,
        q_coeff=(1.0, 0.0, 0.0),
        moment=0.385,
        reference_axis="a",
        selector=AtomSelector.species("Co"),
        label="MnSi-like helix",
        handedness=-1,
        phase_turns=0.25,
        component_id="helix-111",
    )
    model = MagneticStructureModel(
        q_basis_rlu=(q_111, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        components=(helix,),
    )
    dialog = MagneticComponentDialog(
        structure,
        component=helix,
        q_vector=q_111,
        model=model,
        q_coeff=(1.0, 0.0, 0.0),
    )

    assert dialog.windowTitle() == "Edit magnetic component"
    assert "Edit magnetic component" in [label.text() for label in dialog.findChildren(QLabel)]
    assert dialog._label_edit.text() == "MnSi-like helix"
    assert dialog._kind_combo.currentData() == "helix"
    assert dialog._target_combo.selector() == AtomSelector.species("Co")
    assert dialog._direction_combo.currentData() == "a"
    assert dialog._custom_direction_group.isHidden()
    assert dialog._q_source_combo.currentData() == 0
    assert dialog._handedness_combo.currentData() == -1
    assert dialog._phase.text() == "0.25"
    round_trip = dialog.component((1.0, 0.0, 0.0))
    assert round_trip.component_id == "helix-111"
    np.testing.assert_allclose(
        round_trip.terms[0].coefficient.to_array(),
        helix.terms[0].coefficient.to_array(),
        atol=1e-7,
    )
    dialog.close()

    # 2. Helix with q along a* and primary along b must match axis b (not parallel axis a!).
    helix_a = build_magnetic_preset_component(
        "helix",
        lattice_vectors=structure.lattice_vectors,
        q_rlu=(0.25, 0.0, 0.0),
        q_coeff=(1.0, 0.0, 0.0),
        moment=1.5,
        reference_axis="b",
        selector=AtomSelector.all(),
        label="a* helix",
    )
    dialog_a = MagneticComponentDialog(structure, component=helix_a, q_vector=(0.25, 0.0, 0.0))
    assert dialog_a._direction_combo.currentData() == "b"
    dialog_a.close()

    # 3. Helix with an off-axis custom direction restores Custom vector (x, y, z).
    custom_dir = np.asarray((1.0, 1.0, 0.0)) / np.sqrt(2.0)
    custom_helix = build_helix_component(
        label="Custom helix",
        selector=AtomSelector.all(),
        q_coeff=(1.0, 0.0, 0.0),
        real_axis_vector=2.0 * custom_dir,
        imaginary_axis_vector=2.0 * np.cross((0.0, 0.0, 1.0), custom_dir),
    )
    dialog_custom = MagneticComponentDialog(
        structure, component=custom_helix, q_vector=(0.0, 0.0, 0.25)
    )
    assert dialog_custom._direction_combo.currentData() == MagneticComponentDialog._DIRECTION_CUSTOM
    assert not dialog_custom._custom_direction_group.isHidden()
    rebuilt = dialog_custom.component((1.0, 0.0, 0.0))
    np.testing.assert_allclose(
        rebuilt.terms[0].coefficient.to_array(),
        custom_helix.terms[0].coefficient.to_array(),
        atol=1e-6,
    )
    dialog_custom.close()


def test_component_dialog_loads_legacy_moment_and_collinear_negative_axis(qapp) -> None:
    host = host_with_spin_record(species=("F", "Co"), spins=(0.0, -3.0), atom_index=True)
    legacy_model = magnetic_model_from_host_spins(host)
    legacy = legacy_model.components[0]

    dialog = MagneticComponentDialog(
        host,
        component=legacy,
        q_vector=(0.0, 0.0, 0.0),
        model=legacy_model,
        q_coeff=(0.0, 0.0, 0.0),
    )

    assert dialog.windowTitle() == "Edit magnetic component"
    assert dialog._kind_combo.currentData() == "collinear"
    assert dialog._direction_combo.currentData() == "-c"
    assert dialog._q_source_combo.currentData() == MagneticComponentDialog._Q_SOURCE_NONE
    assert dialog._target_combo.selector() == AtomSelector.indices((1,))
    assert float(dialog._amplitude.text()) == pytest.approx(3.0)
    rebuilt = dialog.component((0.0, 0.0, 0.0))
    assert rebuilt.component_id == legacy.component_id
    np.testing.assert_allclose(rebuilt.terms[0].coefficient.real, [0.0, 0.0, -3.0])
    dialog.close()


def test_component_dialog_loads_signed_conical_static_component(qapp) -> None:
    component = build_conical_component(
        label="Signed cone",
        selector=AtomSelector.species("Co"),
        q_coeff=(1.0, 0.0, 0.0),
        total_moment=2.0,
        real_axis_direction=(1.0, 0.0, 0.0),
        imaginary_axis_direction=(0.0, 1.0, 0.0),
        static_axis_direction=(0.0, 0.0, 1.0),
        cone_angle_degrees=120.0,
        component_id="signed-cone",
    )

    dialog = MagneticComponentDialog(
        coo_structure(), component=component, q_vector=(0.0, 0.0, 0.25)
    )

    assert dialog._direction_combo.currentData() == "a"
    assert float(dialog._cone_angle.text()) == pytest.approx(120.0)
    round_trip = dialog.component((1.0, 0.0, 0.0))
    assert round_trip.terms[0].coefficient.real[2] < 0.0
    dialog.close()


def test_component_dialog_starts_without_atom_phases(qapp) -> None:
    dialog = MagneticComponentDialog(coo_structure())

    assert dialog._atom_phase_summary.isHidden()
    assert dialog._atom_phase_summary.text() == ""
    assert dialog._atom_phase_button.text() == "Per-atom phases…"
    assert dialog.component((0.0, 0.0, 0.0)).atom_phase_turns == {}
    dialog.close()


def test_component_dialog_atom_phases_follow_the_target(qapp) -> None:
    dialog = MagneticComponentDialog(
        coo_structure(),
        component=_phased_cobalt_component({1: 0.5, 2: 0.25}),
        q_vector=(0.0, 0.0, 0.0),
        q_coeff=(0.0, 0.0, 0.0),
    )
    assert not dialog._atom_phase_summary.isHidden()
    assert dialog._atom_phase_summary.text() == "Per-atom: atom 2 +0.5 turns, atom 3 +0.25 turns"

    dialog._target_combo.set_selector(AtomSelector.species("Co"))
    assert dialog._atom_phase_summary.text() == "Per-atom: atom 3 +0.25 turns"
    assert dialog.component((0.0, 0.0, 0.0)).atom_phase_turns == {2: 0.25}

    # Phases of atoms the target drops come back when the target covers them again.
    dialog._target_combo.set_selector(AtomSelector.all())
    assert dialog.component((0.0, 0.0, 0.0)).atom_phase_turns == {1: 0.5, 2: 0.25}
    dialog.close()


@pytest.mark.parametrize("accepted", [True, False])
def test_component_dialog_edits_atom_phases_in_the_phase_dialog(
    qapp, monkeypatch, accepted
) -> None:
    opened: list[tuple[tuple[int, ...], dict[int, float]]] = []

    class _PhaseDialog:
        def __init__(self, _structure, atom_indices, phases, *, parent=None):
            opened.append((tuple(atom_indices), dict(phases)))

        def exec(self):
            return QDialog.DialogCode.Accepted if accepted else QDialog.DialogCode.Rejected

        def atom_phase_turns(self):
            return {0: 0.5}

    monkeypatch.setattr(magnetic_component_dialogs_module, "AtomPhaseDialog", _PhaseDialog)
    dialog = MagneticComponentDialog(
        coo_structure(),
        component=_phased_cobalt_component({1: 0.5, 2: 0.25}),
        q_vector=(0.0, 0.0, 0.0),
        q_coeff=(0.0, 0.0, 0.0),
    )
    dialog._target_combo.set_selector(AtomSelector.species("Co"))

    dialog._atom_phase_button.click()

    assert opened == [((0, 2), {2: 0.25})]
    if accepted:
        # The cobalt phases are replaced; the oxygen phase outside the target is kept.
        assert dialog._atom_phase_summary.text() == "Per-atom: atom 1 +0.5 turns"
        dialog._target_combo.set_selector(AtomSelector.all())
        assert dialog.component((0.0, 0.0, 0.0)).atom_phase_turns == {0: 0.5, 1: 0.5}
    else:
        assert dialog._atom_phase_summary.text() == "Per-atom: atom 3 +0.25 turns"
    dialog.close()


def test_atom_phase_dialog_lists_the_target_atoms_and_reads_phases(qapp) -> None:
    dialog = AtomPhaseDialog(coo_structure(), (0, 2), {2: 0.25})
    table = dialog._table

    assert table.accessibleName() == "Per-atom phases"
    assert table.rowCount() == 2
    assert [table.item(row, 0).text() for row in range(2)] == ["1", "3"]
    assert table.item(1, 1).text() == "Co"
    assert table.item(1, 2).text() == "0.25, 0.25, 0.25"
    assert table.item(0, 3).text() == ""
    assert table.item(1, 3).text() == "0.25"
    assert not table.item(0, 0).flags() & Qt.ItemFlag.ItemIsEditable
    assert (table.currentRow(), table.currentColumn()) == (0, 3)
    assert dialog.atom_phase_turns() == {2: 0.25}

    table.item(0, 3).setText("-0.5")
    table.item(1, 3).setText("0")

    assert dialog.atom_phase_turns() == {0: -0.5}
    dialog.close()


@pytest.mark.parametrize(
    ("text", "message"),
    [("half", "must be a decimal number"), ("11", "between -10 and 10"), ("nan", "between")],
)
def test_atom_phase_dialog_refuses_an_invalid_phase(qapp, monkeypatch, text, message) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, _title, body: warnings.append(body),
    )
    dialog = AtomPhaseDialog(coo_structure(), (0, 2), {})
    dialog._table.item(1, 3).setText(text)

    dialog.accept()

    assert dialog.result() != QDialog.DialogCode.Accepted
    assert "atom 3" in warnings[-1]
    assert message in warnings[-1]
    dialog.close()


@pytest.mark.parametrize("confirmed", [False, True])
def test_atom_phase_dialog_clear_asks_first(qapp, monkeypatch, confirmed) -> None:
    asked: list[str] = []

    def _confirm(_parent, title, *_args, **_kwargs):
        asked.append(title)
        return confirmed

    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", _confirm)
    dialog = AtomPhaseDialog(coo_structure(), (0, 2), {0: 0.5, 2: 0.25})

    dialog._clear_button.click()

    assert asked == ["Clear per-atom phases"]
    assert dialog.atom_phase_turns() == ({} if confirmed else {0: 0.5, 2: 0.25})
    dialog.close()


def test_equivalent_site_labels_include_species_position_and_group_size() -> None:
    structure = Structure(
        label="Fe",
        lattice_vectors=[[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]],
        species=["Fe", "Fe"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )

    label = selector_label(AtomSelector.symmetry_equivalent(0), structure)
    assert label == "Fe site: atom 1 at (0, 0, 0); 2 equivalent atoms (1, 2)"

    compact = selector_label(AtomSelector.symmetry_equivalent(0), structure, compact=True)
    assert compact == "Fe site (2 atoms)"
    tooltip = selector_tooltip(AtomSelector.symmetry_equivalent(0), structure)
    assert "Equivalent site: Fe at (0, 0, 0) (2 atoms)" in tooltip
    assert "Atom 1 (Fe) at (0, 0, 0)" in tooltip
    assert "Atom 2 (Fe) at (0.5, 0.5, 0.5)" in tooltip


def test_selector_label_and_tooltip_format_every_selector_kind() -> None:
    structure = coo_structure()

    assert selector_label(AtomSelector.all(), structure, compact=True) == "All atoms"
    assert "Atom 1 (Co) at (0, 0, 0)" in selector_tooltip(AtomSelector.all(), structure)

    assert selector_label(AtomSelector.species("Co"), structure, compact=True) == "Element: Co"
    species_tip = selector_tooltip(AtomSelector.species("Co"), structure)
    assert "Element: Co (2 atoms)" in species_tip
    assert "Atom 1 (Co) at (0, 0, 0)" in species_tip

    assert selector_label(AtomSelector.indices([0]), structure, compact=True) == "Atom 1 (Co)"
    assert selector_tooltip(AtomSelector.indices([0]), structure) == "Atom 1 (Co) at (0, 0, 0)"

    assert (
        selector_label(AtomSelector.indices([0, 2]), structure, compact=True)
        == "2 atoms (Co 1, Co 3)"
    )
    multi_tip = selector_tooltip(AtomSelector.indices([0, 2]), structure)
    assert "2 selected atoms" in multi_tip
    assert "Atom 3 (Co) at (0.25, 0.25, 0.25)" in multi_tip

    mcif_structure = replace(
        structure,
        properties={
            "magnetic_structure": {
                "atom_labels": ["Co1", "O1", "Co2", "O2"],
            }
        },
    )
    mcif_tip = selector_tooltip(AtomSelector.indices([2]), mcif_structure)
    assert mcif_tip == "Atom 3 (Co, Co2) at (0.25, 0.25, 0.25)"


def test_component_moment_label_and_tooltip_cover_all_kinds(qapp) -> None:
    structure = coo_structure()

    collinear_up = build_collinear_component(
        label="Up", selector=AtomSelector.indices([0]), q_coeff=(0.0, 0.0, 0.0), moment=(0, 0, 2.64)
    )
    collinear_down = build_collinear_component(
        label="Down",
        selector=AtomSelector.indices([2]),
        q_coeff=(0.0, 0.0, 0.0),
        moment=(0, 0, -2.64),
    )
    collinear_half_turn = build_collinear_component(
        label="Half turn",
        selector=AtomSelector.indices([0]),
        q_coeff=(0.0, 0.0, 0.0),
        moment=(0, 0, 2.64),
        phase_turns=0.5,
    )
    collinear_quarter_turn = build_collinear_component(
        label="Quarter turn",
        selector=AtomSelector.indices([0]),
        q_coeff=(0.0, 0.0, 0.0),
        moment=(0, 0, 2.64),
        phase_turns=0.25,
    )
    collinear_afm = replace(
        build_collinear_component(
            label="Co AFM",
            selector=AtomSelector.species("Co"),
            q_coeff=(0.0, 0.0, 0.0),
            moment=(0, 0, 2.64),
        ),
        atom_phase_turns={2: 0.5},
    )
    collinear_shifted_afm = replace(
        build_collinear_component(
            label="Co shifted AFM",
            selector=AtomSelector.species("Co"),
            q_coeff=(0.0, 0.0, 0.0),
            moment=(0, 0, 2.64),
            phase_turns=0.125,
        ),
        atom_phase_turns={2: 0.25},
    )
    collinear_general_phase = replace(
        build_collinear_component(
            label="Co phased",
            selector=AtomSelector.species("Co"),
            q_coeff=(0.0, 0.0, 0.0),
            moment=(0, 0, 2.64),
            phase_turns=0.125,
        ),
        atom_phase_turns={2: 0.125},
    )
    collinear_finite_q = build_collinear_component(
        label="Finite q",
        selector=AtomSelector.species("Co"),
        q_coeff=(1.0, 0.0, 0.0),
        moment=(0, 0, 2.64),
    )
    global_half_turn_model = MagneticStructureModel(
        q_basis_rlu=((0.5, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        global_phase_turns=0.5,
    )

    assert component_moment_label(collinear_up, structure) == "2.64 μB along +c"
    assert component_moment_label(collinear_up) == "2.64 μB along +z"
    assert component_moment_label(collinear_down, structure) == "2.64 μB along −c"
    assert component_moment_label(collinear_half_turn, structure) == "2.64 μB along −c"
    assert component_moment_label(collinear_half_turn) == "2.64 μB along −z"
    assert component_moment_label(collinear_quarter_turn, structure) == "0 μB"
    out_of_range_indices = build_collinear_component(
        label="Out of range",
        selector=AtomSelector.indices((999,)),
        q_coeff=(0.0, 0.0, 0.0),
        moment=(0, 0, 2.64),
    )
    assert component_moment_label(out_of_range_indices, structure) == "2.64 μB along +c"
    assert component_moment_label(out_of_range_indices) == "2.64 μB along +z"
    assert (
        component_moment_label(collinear_up, structure, global_half_turn_model)
        == "2.64 μB along −c"
    )
    assert component_moment_label(collinear_afm, structure) == "2.64 μB along ±c"
    assert component_moment_label(collinear_afm) == "2.64 μB along ±z"
    assert component_moment_label(collinear_shifted_afm, structure) == "1.87 μB along ±c"
    assert component_moment_label(collinear_general_phase, structure) == "2.64 μB along c (phased)"
    assert (
        component_moment_label(collinear_finite_q, structure, global_half_turn_model)
        == "2.64 μB along c"
    )
    phased_tip = component_moment_tooltip(
        collinear_general_phase, structure, global_half_turn_model
    )
    assert "[0, 0, 2.64] μB" in phased_tip
    assert "Global phase: 0.5 turns" in phased_tip
    assert "Phase: 0.125 turns" in phased_tip
    assert "Per-atom phases: atom 3 +0.125 turns" in phased_tip

    sdw = build_spin_density_wave_component(
        label="SDW",
        selector=AtomSelector.species("Co"),
        q_coeff=(1.0, 0.0, 0.0),
        amplitude_vector=(2.64, 0.0, 0.0),
    )
    assert component_kind_label(sdw) == "Spin-density wave"
    assert component_moment_label(sdw, structure) == "2.64 μB along a (SDW)"

    helix_model = MagneticStructureModel(
        q_basis_rlu=((0.0, 0.0, 0.25), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    )
    helix = build_helix_component(
        label="Helix",
        selector=AtomSelector.species("Co"),
        q_coeff=(1.0, 0.0, 0.0),
        real_axis_vector=(0.385, 0.0, 0.0),
        imaginary_axis_vector=(0.0, -0.385, 0.0),
    )
    assert component_moment_label(helix, structure, helix_model) == "0.385 μB, left-handed"
    helix_tip = component_moment_tooltip(helix, structure, helix_model)
    assert "Re [0.385, 0, 0], Im [0, -0.385, 0] μB" in helix_tip

    dialog = MagneticComponentDialog(structure, selected_indices=(0,))
    select_combo_data(dialog._kind_combo, "conical")
    select_combo_data(dialog._q_source_combo, "c*")
    dialog._wavevector.setText("0.5")
    dialog._amplitude.setText("2.5")
    dialog._cone_angle.setText("60")
    conical = dialog.component((1.0, 0.0, 0.0))
    conical_model = MagneticStructureModel(
        q_basis_rlu=((0.0, 0.0, 0.5), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        components=(conical,),
    )
    assert component_moment_label(conical) == "2.5 μB, cone 60°"
    assert component_moment_label(conical, structure, conical_model) == (
        "2.5 μB, cone 60°, right-handed"
    )
    conical_quarter_turn = replace(conical, phase_turns=0.25)
    assert component_moment_label(conical_quarter_turn) == "2.17 μB, cone 90°"
    assert component_moment_label(conical_quarter_turn, structure, conical_model) == (
        "2.17 μB, cone 90°, right-handed"
    )
    conical_half_turn = replace(conical, phase_turns=0.5)
    assert component_moment_label(conical_half_turn, structure, conical_model) == (
        "2.5 μB, cone 120°, right-handed"
    )
    conical_flipped_atoms = replace(
        conical, selector=AtomSelector.species("Co"), atom_phase_turns={2: 0.5}
    )
    assert component_moment_label(conical_flipped_atoms, structure, conical_model) == (
        "2.5 μB, cone 60°, right-handed (phased)"
    )
    conical_varying_atoms = replace(
        conical, selector=AtomSelector.species("Co"), atom_phase_turns={2: 0.25}
    )
    varying_label = component_moment_label(conical_varying_atoms, structure, conical_model)
    assert varying_label == "2.17 μB rotating, right-handed (phased)"
    assert "cone 60°" not in varying_label
    conical_tip = component_moment_tooltip(conical, structure, conical_model)
    assert "static 1.25 μB" in conical_tip
    assert "rotating 2.17 μB" in conical_tip
    assert "Re [" in conical_tip
    dialog.close()

    texture = build_texture_component(
        label="Skyrmion",
        selector=AtomSelector.all(),
        texture=MagneticTexture(
            terms=(
                MagneticTextureTerm.from_vector((1, 0, 0), (1, 0, 0)),
                MagneticTextureTerm.from_vector((0, 1, 0), (0, 1, 0)),
                MagneticTextureTerm.from_vector((-1, -1, 0), (0, 0, 1)),
            )
        ),
        q_coeff_transform=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 0.0)),
        metadata={"texture_mode": "hexagonal_skyrmion"},
    )
    assert component_moment_label(texture, structure) == "Hexagonal skyrmion (3 terms)"
    texture_tip = component_moment_tooltip(texture, structure)
    assert "3 Fourier terms" in texture_tip
    assert "Largest Fourier coefficient norm: 1 μB" in texture_tip
    assert "max |S|" not in texture_tip
    assert "q1:" in texture_tip


def test_component_dialog_validates_moment_ranges_and_zero_collinear_vs_modulated(qapp) -> None:
    dialog = MagneticComponentDialog(coo_structure(), selected_indices=(0,))

    # Collinear allows zero moment; modulated types require positive moment.
    dialog._amplitude.setText("0")
    assert dialog.component((0.0, 0.0, 0.0)).kind == "collinear"
    assert "Cannot build" not in dialog._summary.text()

    select_combo_data(dialog._kind_combo, "helix")
    assert "moment must be positive" in dialog._summary.text()
    with pytest.raises(ValueError, match="moment must be positive"):
        dialog.component((1.0, 0.0, 0.0))

    dialog._amplitude.setText("1001")
    with pytest.raises(ValueError, match="moment"):
        dialog.component((1.0, 0.0, 0.0))
    dialog.close()


def test_component_dialog_rejects_zero_q_and_parallel_direction_for_modulated_types(
    qapp, monkeypatch
) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, _title, text: warnings.append(text),
    )
    dialog = MagneticComponentDialog(feo_host_structure())
    select_combo_data(dialog._kind_combo, "helix")

    # Parallel crystal axis (c with q along c*).
    select_combo_data(dialog._direction_combo, "c")
    assert "parallel to q" in dialog._summary.text()
    dialog.accept()
    assert dialog.result() != QDialog.DialogCode.Accepted
    assert "parallel to q" in warnings[-1]

    # Parallel custom vector.
    select_combo_data(dialog._direction_combo, MagneticComponentDialog._DIRECTION_CUSTOM)
    set_direction_inputs_text(dialog._primary_direction, (0.0, 0.0, 1.0))
    assert "parallel to q" in dialog._summary.text()
    dialog.accept()
    assert "parallel to q" in warnings[-1]

    # Zero typed q.
    select_combo_data(dialog._direction_combo, "a")
    select_combo_data(dialog._q_source_combo, MagneticComponentDialog._Q_SOURCE_VECTOR)
    set_direction_inputs_text(dialog._typed_q, (0.0, 0.0, 0.0))
    assert "q must be non-zero" in dialog._summary.text()
    dialog.accept()
    assert "q must be non-zero" in warnings[-1]
    dialog.close()


def test_component_dialog_ignores_hidden_cone_angle(qapp) -> None:
    dialog = MagneticComponentDialog(feo_host_structure())
    select_combo_data(dialog._kind_combo, "conical")
    dialog._cone_angle.setText("")
    assert "Cannot build this component" in dialog._summary.text()

    select_combo_data(dialog._kind_combo, "helix")
    assert dialog._cone_angle.isHidden()
    assert "Cannot build this component" not in dialog._summary.text()
    assert dialog.component((1.0, 0.0, 0.0)).kind == "helix"
    dialog.close()


def test_component_dialog_keeps_an_edited_label(qapp) -> None:
    dialog = MagneticComponentDialog(feo_host_structure())
    select_combo_data(dialog._kind_combo, "helix")
    dialog._label_edit.setText("My helix")
    dialog._label_edit.textEdited.emit("My helix")
    select_combo_data(dialog._kind_combo, "cycloid")

    assert dialog._label_edit.text() == "My helix"
    assert dialog._direction_row_label.text() == "Reference direction"
    dialog.close()


def test_component_dialog_lists_stored_basis_rows_and_combinations(qapp) -> None:
    dialog = MagneticComponentDialog(feo_host_structure(), model=two_row_helix_model())
    combo = dialog._q_source_combo

    assert [combo.itemText(index) for index in range(combo.count())] == [
        "None (q = 0)",
        "Along a*",
        "Along b*",
        "Along c*",
        "Enter a vector (r.l.u.)",
        "q1 = (0, 0, 0.25)",
        "q2 = (0.5, 0, 0)",
        "Combination of basis rows",
    ]
    assert dialog.q_basis_coefficients() is None
    assert dialog._q_coeff_group.isHidden()

    select_combo_data(combo, 1)
    assert dialog.q_basis_coefficients() == (0.0, 1.0, 0.0)
    assert dialog.q_vector() == (0.5, 0.0, 0.0)
    assert dialog._typed_q_group.isHidden()
    assert dialog._wavevector_group.isHidden()

    select_combo_data(combo, MagneticComponentDialog._Q_SOURCE_COMBINATION)
    assert not dialog._q_coeff_group.isHidden()
    assert not dialog._q_coeff_inputs[2].isEnabled()
    dialog._q_coeff_inputs[0].setText("1")
    dialog._q_coeff_inputs[1].setText("-1")
    assert dialog.q_basis_coefficients() == (1.0, -1.0, 0.0)
    assert dialog.q_vector() == (-0.5, 0.0, 0.25)
    assert "q = q1 − q2 = (-0.5, 0, 0.25)" in dialog._q_expression.text()
    dialog.close()


def test_component_dialog_rejects_an_empty_basis_combination(qapp, monkeypatch) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, _title, text: warnings.append(text),
    )
    dialog = MagneticComponentDialog(feo_host_structure(), model=two_row_helix_model())
    select_combo_data(dialog._q_source_combo, MagneticComponentDialog._Q_SOURCE_COMBINATION)

    dialog.accept()

    assert dialog.result() != QDialog.DialogCode.Accepted
    assert "at least one q-basis row" in warnings[-1]
    assert "at least one q-basis row" in dialog._q_expression.text()
    dialog.close()


def test_component_dialog_without_stored_rows_omits_basis_options(qapp) -> None:
    dialog = MagneticComponentDialog(feo_host_structure(), model=MagneticStructureModel())

    assert [
        dialog._q_source_combo.itemText(index) for index in range(dialog._q_source_combo.count())
    ] == [
        "None (q = 0)",
        "Along a*",
        "Along b*",
        "Along c*",
        "Enter a vector (r.l.u.)",
    ]
    assert dialog.q_basis_coefficients() is None
    dialog.close()


@pytest.mark.parametrize(
    ("q_coeff", "expected_source", "expected_coefficients"),
    [
        ((0.0, 1.0, 0.0), 1, (0.0, 1.0, 0.0)),
        ((1.0, 1.0, 0.0), MagneticComponentDialog._Q_SOURCE_COMBINATION, (1.0, 1.0, 0.0)),
        (None, MagneticComponentDialog._Q_SOURCE_VECTOR, None),
    ],
)
def test_component_dialog_reopens_a_component_on_its_basis_rows(
    qapp, q_coeff, expected_source, expected_coefficients
) -> None:
    model = two_row_helix_model()
    component = model.components[0]

    dialog = MagneticComponentDialog(
        feo_host_structure(),
        component=component,
        q_vector=(0.0, 0.0, 0.25),
        model=model,
        q_coeff=q_coeff,
    )

    assert dialog._q_source_combo.currentData() == expected_source
    assert dialog.q_basis_coefficients() == expected_coefficients
    dialog.close()


def test_component_dialog_wavevector_in_inverse_angstrom_and_lossless_switch(qapp) -> None:
    dialog = MagneticComponentDialog(feo_host_structure())
    select_combo_data(dialog._kind_combo, "helix")
    assert dialog._wavevector_unit.currentData() == "rlu"
    assert dialog._wavevector_row_label.text() == "Wavevector δ (r.l.u.)"

    select_combo_data(dialog._wavevector_unit, "inverse_angstrom")
    assert dialog._wavevector_row_label.text() == "Wavevector k (Å⁻¹)"
    assert float(dialog._wavevector.text()) == pytest.approx(0.25 * 2.0 * np.pi / 3.0, rel=1e-5)
    assert dialog.q_vector() == pytest.approx((0.0, 0.0, 0.25), abs=1e-14)

    select_combo_data(dialog._wavevector_unit, "rlu")
    assert dialog._wavevector.text() == "0.25"
    assert dialog.q_vector() == pytest.approx((0.0, 0.0, 0.25), abs=1e-14)
    dialog.close()


@pytest.mark.parametrize("delta", [-0.5, 4.0, -4.0, 0.137])
def test_component_dialog_unit_switch_keeps_every_valid_wavevector(qapp, delta) -> None:
    dialog = MagneticComponentDialog(feo_host_structure())
    select_combo_data(dialog._kind_combo, "helix")
    dialog._wavevector.setText(f"{delta:g}")

    select_combo_data(dialog._wavevector_unit, "inverse_angstrom")
    assert "Cannot build" not in dialog._summary.text()
    assert dialog.q_vector() == pytest.approx((0.0, 0.0, delta), abs=1e-14)

    select_combo_data(dialog._wavevector_unit, "rlu")
    assert "Cannot build" not in dialog._summary.text()
    assert dialog.q_vector() == pytest.approx((0.0, 0.0, delta), abs=1e-14)
    dialog.close()


def test_component_dialog_k_range_follows_the_axis_and_refuses_bad_wavevectors(qapp) -> None:
    structure = feo_host_structure(lattice=[[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 6.0]])
    dialog = MagneticComponentDialog(structure)
    select_combo_data(dialog._kind_combo, "helix")
    select_combo_data(dialog._wavevector_unit, "inverse_angstrom")

    dialog._wavevector.setText("-5")
    assert "between -4.18879 and 4.18879" in dialog._summary.text()

    select_combo_data(dialog._q_source_combo, "a*")
    assert "Cannot build" not in dialog._summary.text()
    assert dialog.q_vector() == pytest.approx((-5.0 * 3.0 / (2.0 * np.pi), 0.0, 0.0))

    dialog._wavevector.setText("0")
    assert "non-zero number of Å⁻¹" in dialog._summary.text()

    select_combo_data(dialog._wavevector_unit, "rlu")
    dialog._wavevector.setText("nan")
    assert "between -4 and 4" in dialog._summary.text()
    dialog.close()


def test_component_dialog_auto_picks_reference_axis_until_user_chooses(qapp) -> None:
    dialog = MagneticComponentDialog(feo_host_structure())
    select_combo_data(dialog._kind_combo, "helix")
    assert dialog._direction_combo.currentData() == "a"

    # Propagation change auto-picks perpendicular axis while direction was not manually chosen.
    select_combo_data(dialog._q_source_combo, "a*")
    assert dialog._direction_combo.currentData() == "b"

    select_combo_data(dialog._q_source_combo, MagneticComponentDialog._Q_SOURCE_VECTOR)
    set_direction_inputs_text(dialog._typed_q, (0.0147, 0.0147, 0.0147))
    assert dialog._label_edit.text() == "Helix along (0.0147, 0.0147, 0.0147)"

    # Manual choice is preserved across subsequent q edits.
    select_combo_data(dialog._direction_combo, "c")
    dialog._direction_combo.activated.emit(dialog._direction_combo.currentIndex())
    set_direction_inputs_text(dialog._typed_q, (0.2, 0.2, 0.2))
    assert dialog._direction_combo.currentData() == "c"
    set_direction_inputs_text(dialog._typed_q, (0.0, 0.0, 0.2))
    assert dialog._direction_combo.currentData() == "c"
    assert "parallel to q" in dialog._summary.text()
    dialog.close()


def test_component_dialog_typed_vector_ignores_wavevector_unit(qapp) -> None:
    dialog = MagneticComponentDialog(feo_host_structure())
    select_combo_data(dialog._kind_combo, "helix")
    select_combo_data(dialog._wavevector_unit, "inverse_angstrom")
    select_combo_data(dialog._q_source_combo, MagneticComponentDialog._Q_SOURCE_VECTOR)
    set_direction_inputs_text(dialog._typed_q, (0.25, 0.0, 0.0))

    assert dialog.q_vector() == (0.25, 0.0, 0.0)
    assert dialog._wavevector_row_label.isHidden()
    dialog.close()


def test_component_dialog_help_documents_current_component_parameters(qapp) -> None:
    dialog = MagneticComponentDialog(coo_structure(), selected_indices=(0,))
    dialog._amplitude.setText("2.5")
    dialog._phase.setText("0.25")
    select_combo_data(dialog._q_source_combo, MagneticComponentDialog._Q_SOURCE_VECTOR)
    set_direction_inputs_text(dialog._typed_q, (0.0, 0.0, 0.5))

    collinear = dialog._component_help_html()
    assert "Collinear" in collinear
    assert "<b>q</b> = (0, 0, 0.5)" in collinear
    assert "φ = <b>0.25</b> turns" in collinear
    assert "2.5 μ<sub>B</sub> <b>u</b><sub>1</sub>" in collinear
    assert "<b>u</b><sub>1</sub> = (0, 0, 1)" in collinear
    assert "Selected atoms: 1" in collinear

    select_combo_data(dialog._kind_combo, "helix")
    helix = dialog._component_help_html()
    assert "Helix" in helix
    assert "<b>u</b><sub>1</sub> + i <b>u</b><sub>2</sub>" in helix
    assert "perpendicular to" in helix
    assert "selected handedness" in helix

    select_combo_data(dialog._kind_combo, "conical")
    conical = dialog._component_help_html()
    assert "Conical" in conical
    assert "q=0" in conical
    assert "cone axis" in conical
    dialog.close()


@pytest.mark.parametrize(
    ("field", "typed", "message"),
    [
        ("_q_x", "4.5", "must be between -4 and 4"),
        ("_phase", "10.5", "must be between -10 and 10"),
        ("_cone_angle", "200", "must be between 0 and 180"),
    ],
)
def test_an_out_of_range_component_value_is_refused_and_not_clamped(
    qapp, field: str, typed: str, message: str
) -> None:
    dialog = MagneticComponentDialog(coo_structure())
    select_combo_data(dialog._kind_combo, "conical")
    select_combo_data(dialog._q_source_combo, MagneticComponentDialog._Q_SOURCE_VECTOR)
    edit = getattr(dialog, field)
    dialog.show()
    dialog.activateWindow()
    edit.setEnabled(True)
    edit.setFocus()
    edit.selectAll()
    qapp.processEvents()

    QTest.keyClicks(edit, typed)
    QTest.keyClick(edit, Qt.Key.Key_Tab)
    qapp.processEvents()

    assert edit.text() == typed
    with pytest.raises(ValueError, match=message):
        _bounded_decimal(edit.text(), "value", edit.minimum(), edit.maximum())
    dialog.close()


def test_component_dialog_allows_repairing_unresolved_symmetry_target(qapp, monkeypatch) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, _title, text: warnings.append(text),
    )
    broken = replace(
        build_collinear_component(
            label="Broken target",
            selector=AtomSelector.symmetry_equivalent(99),
            q_coeff=(0.0, 0.0, 0.0),
            moment=(0.0, 0.0, 1.0),
        ),
        atom_phase_turns={0: 0.5},
    )

    dialog = MagneticComponentDialog(
        coo_structure(),
        component=broken,
        q_vector=(0.0, 0.0, 0.0),
        q_coeff=(0.0, 0.0, 0.0),
    )

    assert dialog._target_combo.selector() == AtomSelector.symmetry_equivalent(99)
    assert not dialog._atom_phase_button.isEnabled()
    assert dialog._summary.text().startswith("Cannot build this component:")

    dialog.accept()
    assert dialog.result() != QDialog.DialogCode.Accepted
    assert len(warnings) == 1

    # Selecting a valid target clears the error, re-enables per-atom phases and allows OK.
    dialog._target_combo.set_selector(AtomSelector.species("Co"))
    assert dialog._atom_phase_button.isEnabled()
    assert "Cannot build" not in dialog._summary.text()
    dialog.accept()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert dialog.component((0.0, 0.0, 0.0)).selector == AtomSelector.species("Co")
    dialog.close()


def test_component_dialog_preserves_signed_direction_across_type_changes(qapp) -> None:
    dialog = MagneticComponentDialog(coo_structure())
    select_combo_data(dialog._direction_combo, "-c")

    select_combo_data(dialog._kind_combo, "spin_density_wave")
    assert dialog._direction_combo.currentData() == MagneticComponentDialog._DIRECTION_CUSTOM
    sdw = dialog.component((1.0, 0.0, 0.0))
    np.testing.assert_allclose(sdw.terms[0].coefficient.real, [0.0, 0.0, -1.0], atol=1e-12)

    select_combo_data(dialog._kind_combo, "collinear")
    assert dialog._direction_combo.currentData() == "-c"
    collinear = dialog.component((0.0, 0.0, 0.0))
    np.testing.assert_allclose(collinear.terms[0].coefficient.real, [0.0, 0.0, -1.0], atol=1e-12)
    dialog.close()


@pytest.mark.parametrize("cone_angle", [0.0, 180.0])
def test_component_dialog_reopens_zero_and_180_degree_conical_with_valid_reference(
    qapp, cone_angle: float
) -> None:
    conical = build_conical_component(
        label="Degenerate cone",
        selector=AtomSelector.species("Co"),
        q_coeff=(1.0, 0.0, 0.0),
        total_moment=2.0,
        real_axis_direction=(1.0, 0.0, 0.0),
        imaginary_axis_direction=(0.0, 1.0, 0.0),
        static_axis_direction=(0.0, 0.0, 1.0),
        cone_angle_degrees=cone_angle,
        component_id="degenerate-cone",
    )

    dialog = MagneticComponentDialog(
        coo_structure(),
        component=conical,
        q_vector=(0.0, 0.0, 0.25),
    )

    assert dialog._direction_combo.currentData() == "a"
    assert "Cannot build" not in dialog._summary.text()
    dialog._label_edit.setText("Renamed cone")
    dialog.accept()
    assert dialog.result() == QDialog.DialogCode.Accepted

    round_trip = dialog.component((1.0, 0.0, 0.0))
    assert round_trip.label == "Renamed cone"
    np.testing.assert_allclose(
        round_trip.terms[0].coefficient.to_array(),
        conical.terms[0].coefficient.to_array(),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        round_trip.terms[1].coefficient.to_array(),
        [0.0, 0.0, 0.0],
        atol=1e-12,
    )
    dialog.close()


def test_component_dialog_clamps_expansion_on_short_screen_with_buttons_visible(
    qapp, monkeypatch
) -> None:
    monkeypatch.setattr(
        screen_utils_module, "_available_geometry", lambda _w: QRect(0, 0, 1024, 533)
    )
    dialog = MagneticComponentDialog(feo_host_structure(), model=two_row_helix_model())
    dialog.show()
    qapp.processEvents()

    select_combo_data(dialog._kind_combo, "conical")
    select_combo_data(dialog._direction_combo, MagneticComponentDialog._DIRECTION_CUSTOM)
    select_combo_data(dialog._q_source_combo, MagneticComponentDialog._Q_SOURCE_COMBINATION)
    qapp.processEvents()

    assert dialog.height() <= int(533 * 0.9)
    assert not dialog._scroll_area.isAncestorOf(dialog._button_box)
    assert dialog.rect().contains(dialog._button_box.geometry())
    assert dialog._scroll_area.verticalScrollBar().maximum() > 0
    dialog.close()

    # On a standard desktop screen, all 5 component types fit with zero vertical scrollbar.
    monkeypatch.setattr(
        screen_utils_module, "_available_geometry", lambda _w: QRect(0, 0, 1280, 960)
    )
    desktop_dialog = MagneticComponentDialog(feo_host_structure(), model=two_row_helix_model())
    desktop_dialog.show()
    qapp.processEvents()
    for kind in ("collinear", "spin_density_wave", "helix", "cycloid", "conical"):
        select_combo_data(desktop_dialog._kind_combo, kind)
        qapp.processEvents()
        assert desktop_dialog._scroll_area.verticalScrollBar().maximum() == 0, kind
    desktop_dialog.close()


def test_component_dialog_resets_reference_axis_when_propagation_source_changes(qapp) -> None:
    dialog = MagneticComponentDialog(feo_host_structure())
    select_combo_data(dialog._kind_combo, "helix")
    select_combo_data(dialog._direction_combo, "a")
    dialog._direction_combo.activated.emit(dialog._direction_combo.currentIndex())

    # Editing δ keeps the explicitly chosen axis.
    dialog._wavevector.setText("0.3")
    assert dialog._direction_combo.currentData() == "a"

    # Switching Propagation to Along a* resets the reference axis to a perpendicular one.
    select_combo_data(dialog._q_source_combo, "a*")
    assert dialog._direction_combo.currentData() == "b"
    assert "Cannot build" not in dialog._summary.text()
    dialog.close()


def test_component_dialog_keeps_out_of_range_wavevector_invalid_across_unit_switch(
    qapp, monkeypatch
) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, _title, text: warnings.append(text),
    )
    dialog = MagneticComponentDialog(feo_host_structure())
    select_combo_data(dialog._kind_combo, "helix")
    dialog._wavevector.setText("4.00000001")
    assert "between -4 and 4" in dialog._summary.text()

    select_combo_data(dialog._wavevector_unit, "inverse_angstrom")
    assert "Cannot build this component" in dialog._summary.text()
    dialog.accept()
    assert dialog.result() != QDialog.DialogCode.Accepted
    assert len(warnings) == 1

    select_combo_data(dialog._wavevector_unit, "rlu")
    assert "Cannot build this component" in dialog._summary.text()
    dialog.accept()
    assert dialog.result() != QDialog.DialogCode.Accepted
    assert len(warnings) == 2
    dialog.close()


def test_q_basis_dialog_stays_open_when_invalid_cell_committed_by_ok(qapp, monkeypatch) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, _title, text: warnings.append(text),
    )
    model = two_row_helix_model()
    dialog = QBasisDialog(model)
    dialog.show()
    dialog.activateWindow()
    qapp.processEvents()

    item = dialog._table.item(0, 1)
    dialog._table.setCurrentItem(item)
    dialog._table.editItem(item)
    qapp.processEvents()
    editor = dialog._table.viewport().findChild(QLineEdit)
    assert editor is not None
    editor.setText("0, 0, 0")

    ok_button = dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok)
    ok_button.click()

    assert len(warnings) == 1
    assert "cannot be zero" in warnings[0]
    assert dialog.result() != QDialog.DialogCode.Accepted
    assert dialog.model() == model
    assert dialog._table.item(0, 1).text() == "0, 0, 0.25"

    # Once the event turn settles, a deliberate OK click accepts normally.
    qapp.processEvents()
    ok_button.click()
    assert dialog.result() == QDialog.DialogCode.Accepted
    dialog.close()


def test_component_dialog_preserves_near_axis_custom_direction_on_edit(qapp) -> None:
    structure = coo_structure()
    tilted = np.asarray((1.0, 9e-6, 0.0), dtype=float)
    tilted /= np.linalg.norm(tilted)

    collinear = build_collinear_component(
        label="Tilted collinear",
        selector=AtomSelector.species("Co"),
        q_coeff=(0.0, 0.0, 0.0),
        moment=2.0 * tilted,
    )
    col_dialog = MagneticComponentDialog(
        structure, component=collinear, q_vector=(0.0, 0.0, 0.0), q_coeff=(0.0, 0.0, 0.0)
    )
    assert col_dialog._direction_combo.currentData() == MagneticComponentDialog._DIRECTION_CUSTOM
    col_dialog._label_edit.setText("Tilted collinear renamed")
    rebuilt_col = col_dialog.component((0.0, 0.0, 0.0))
    np.testing.assert_allclose(
        rebuilt_col.terms[0].coefficient.real,
        collinear.terms[0].coefficient.real,
        atol=1e-7,
    )
    col_dialog.close()

    helix = build_helix_component(
        label="Tilted helix",
        selector=AtomSelector.species("Co"),
        q_coeff=(1.0, 0.0, 0.0),
        real_axis_vector=2.0 * tilted,
        imaginary_axis_vector=2.0 * np.cross((0.0, 0.0, 1.0), tilted),
    )
    helix_dialog = MagneticComponentDialog(structure, component=helix, q_vector=(0.0, 0.0, 0.25))
    assert helix_dialog._direction_combo.currentData() == MagneticComponentDialog._DIRECTION_CUSTOM
    helix_dialog._label_edit.setText("Tilted helix renamed")
    rebuilt_helix = helix_dialog.component((1.0, 0.0, 0.0))
    np.testing.assert_allclose(
        rebuilt_helix.terms[0].coefficient.to_array(),
        helix.terms[0].coefficient.to_array(),
        atol=1e-7,
    )
    helix_dialog.close()


def test_component_dialog_shifts_on_screen_when_expanding_on_800x600(qapp, monkeypatch) -> None:
    available = QRect(0, 0, 800, 600)
    monkeypatch.setattr(screen_utils_module, "_available_geometry", lambda _w: available)

    dialog = MagneticComponentDialog(feo_host_structure(), model=two_row_helix_model())
    dialog.show()
    dialog.move(20, 88)
    qapp.processEvents()

    select_combo_data(dialog._kind_combo, "conical")
    select_combo_data(dialog._direction_combo, MagneticComponentDialog._DIRECTION_CUSTOM)
    select_combo_data(dialog._q_source_combo, MagneticComponentDialog._Q_SOURCE_COMBINATION)
    qapp.processEvents()

    assert dialog.frameGeometry().top() >= available.top()
    assert dialog.frameGeometry().bottom() <= available.bottom()
    buttons_bottom = dialog.mapToGlobal(dialog._button_box.geometry().bottomRight()).y()
    assert buttons_bottom <= available.bottom()
    dialog.close()


def test_q_basis_dialog_stays_open_on_mouse_press_release_commit_of_invalid_cell(
    qapp, monkeypatch
) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, _title, text: (warnings.append(text), QMessageBox.StandardButton.Ok)[1],
    )
    model = two_row_helix_model()
    dialog = QBasisDialog(model)
    dialog.show()
    dialog.activateWindow()
    qapp.processEvents()

    item = dialog._table.item(0, 1)
    dialog._table.setCurrentItem(item)
    dialog._table.editItem(item)
    qapp.processEvents()
    editor = dialog._table.viewport().findChild(QLineEdit)
    assert editor is not None
    editor.setText("0, 0, 0")

    ok_button = dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok)
    QTest.mousePress(ok_button, Qt.MouseButton.LeftButton)
    qapp.processEvents()
    qapp.processEvents()
    QTest.mouseRelease(ok_button, Qt.MouseButton.LeftButton)
    qapp.processEvents()

    assert len(warnings) == 1
    assert "cannot be zero" in warnings[0]
    assert dialog.result() != QDialog.DialogCode.Accepted
    assert dialog.model() == model
    assert dialog._table.item(0, 1).text() == "0, 0, 0.25"

    # A subsequent deliberate mouse click on OK accepts cleanly.
    QTest.mouseClick(ok_button, Qt.MouseButton.LeftButton)
    qapp.processEvents()
    assert dialog.result() == QDialog.DialogCode.Accepted
    dialog.close()


def test_component_dialog_rejects_empty_species_target_until_repaired(qapp, monkeypatch) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, _title, text: warnings.append(text),
    )
    stale = build_collinear_component(
        label="Missing Fe",
        selector=AtomSelector.species("Fe"),
        q_coeff=(0.0, 0.0, 0.0),
        moment=(0.0, 0.0, 1.0),
    )

    dialog = MagneticComponentDialog(
        coo_structure(),
        component=stale,
        q_vector=(0.0, 0.0, 0.0),
        q_coeff=(0.0, 0.0, 0.0),
    )

    assert dialog._target_combo.selector() == AtomSelector.species("Fe")
    assert dialog._target_combo.currentText() == "Element: Fe"
    assert not dialog._atom_phase_button.isEnabled()
    assert "matches no atoms" in dialog._summary.text()

    dialog.accept()
    assert dialog.result() != QDialog.DialogCode.Accepted
    assert len(warnings) == 1
    assert "matches no atoms" in warnings[0]

    # Switching to an existing element restores validity and allows OK.
    dialog._target_combo.set_selector(AtomSelector.species("Co"))
    assert dialog._atom_phase_button.isEnabled()
    assert "Cannot build" not in dialog._summary.text()
    dialog.accept()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert dialog.component((0.0, 0.0, 0.0)).selector == AtomSelector.species("Co")
    dialog.close()


@pytest.mark.parametrize(
    ("bad_indices", "preview_selection"),
    [
        ((999,), ()),
        ((999,), (0, 2)),
        ((0, 999), (0,)),
    ],
)
def test_component_dialog_preserves_and_rejects_out_of_range_indices_until_repaired(
    qapp, monkeypatch, bad_indices: tuple[int, ...], preview_selection: tuple[int, ...]
) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, _title, text: warnings.append(text),
    )
    stale = build_collinear_component(
        label="Stale indices",
        selector=AtomSelector.indices(bad_indices),
        q_coeff=(0.0, 0.0, 0.0),
        moment=(0.0, 0.0, 1.0),
    )

    dialog = MagneticComponentDialog(
        coo_structure(),
        selected_indices=preview_selection,
        component=stale,
        q_vector=(0.0, 0.0, 0.0),
        q_coeff=(0.0, 0.0, 0.0),
    )

    assert dialog._target_combo.selector() == AtomSelector.indices(bad_indices)
    assert "(out of range)" in dialog._target_combo.currentText()
    assert not dialog._atom_phase_button.isEnabled()
    assert "out-of-range" in dialog._summary.text()

    dialog.accept()
    assert dialog.result() != QDialog.DialogCode.Accepted
    assert len(warnings) == 1
    assert "out-of-range" in warnings[0]

    # Selecting a valid target clears the error, re-enables per-atom phases and allows OK.
    dialog._target_combo.set_selector(AtomSelector.species("Co"))
    assert dialog._atom_phase_button.isEnabled()
    assert "Cannot build" not in dialog._summary.text()
    dialog.accept()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert dialog.component((0.0, 0.0, 0.0)).selector == AtomSelector.species("Co")
    dialog.close()


def test_component_dialog_clears_converted_wavevector_cache_on_edit(qapp, monkeypatch) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, _title, text: warnings.append(text),
    )
    dialog = MagneticComponentDialog(feo_host_structure())
    select_combo_data(dialog._kind_combo, "helix")
    dialog.show()
    dialog.activateWindow()
    qapp.processEvents()

    dialog._wavevector.setText("4.00000001")
    select_combo_data(dialog._wavevector_unit, "inverse_angstrom")
    select_combo_data(dialog._wavevector_unit, "rlu")
    assert dialog._wavevector.text() == "4"
    assert "Cannot build this component" in dialog._summary.text()

    # Typing a new value and then typing 4 clears the stale out-of-range conversion cache.
    dialog._wavevector.setFocus()
    dialog._wavevector.selectAll()
    QTest.keyClicks(dialog._wavevector, "3.9")
    qapp.processEvents()
    dialog._wavevector.selectAll()
    QTest.keyClicks(dialog._wavevector, "4")
    qapp.processEvents()

    assert "Cannot build" not in dialog._summary.text()
    assert dialog.q_vector() == pytest.approx((0.0, 0.0, 4.0))
    dialog.accept()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert not warnings
    dialog.close()


def test_component_dialog_caches_resolved_target_across_field_edits(qapp, monkeypatch) -> None:
    calls = 0
    original_resolve = magnetic_component_dialogs_module.resolve_atom_selector

    def counting_resolve(structure, selector):
        nonlocal calls
        calls += 1
        return original_resolve(structure, selector)

    monkeypatch.setattr(
        magnetic_component_dialogs_module, "resolve_atom_selector", counting_resolve
    )

    dialog = MagneticComponentDialog(coo_structure())
    dialog._target_combo.set_selector(AtomSelector.symmetry_equivalent(0))
    qapp.processEvents()
    calls_after_target_pick = calls

    dialog._amplitude.setText("1.5")
    dialog._amplitude.setText("2.0")
    dialog._phase.setText("0.1")
    dialog._phase.setText("0.25")
    dialog._label_edit.setText("Edited label")
    select_combo_data(dialog._kind_combo, "helix")
    dialog._wavevector.setText("0.3")
    qapp.processEvents()

    assert calls == calls_after_target_pick

    # Changing the atom target invalidates the cache and resolves once.
    dialog._target_combo.set_selector(AtomSelector.species("Co"))
    qapp.processEvents()
    assert calls == calls_after_target_pick + 1
    dialog.close()


def test_component_dialog_names_accept_button_for_add_and_edit(qapp) -> None:
    structure = coo_structure()
    add_dialog = MagneticComponentDialog(structure)
    add_ok = add_dialog._button_box.button(QDialogButtonBox.StandardButton.Ok)
    assert add_ok is not None
    assert add_ok.text() == "Add component"
    assert add_ok.isDefault() is True
    component = add_dialog.component((0.0, 0.0, 0.0))
    add_dialog.close()

    edit_dialog = MagneticComponentDialog(structure, component=component)
    edit_ok = edit_dialog._button_box.button(QDialogButtonBox.StandardButton.Ok)
    assert edit_ok is not None
    assert edit_ok.text() == "Save component"
    assert edit_ok.isDefault() is True
    edit_dialog.close()
