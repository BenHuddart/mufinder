"""Tests for typed CASTEP parameter editor widgets."""

from __future__ import annotations

import pytest
from PySide6.QtWidgets import QComboBox, QSpinBox

from mufinder.app.hubbard_u_editor import (
    HubbardUDialog,
    HubbardUEntry,
    hubbard_block_from_entries,
    hubbard_entries_from_block,
    summarize_hubbard_u,
)
from mufinder.app.param_widgets import HubbardUParamEditor, create_param_editor
from mufinder.castep_io.schema import KeywordSpec
from mufinder.castep_io.types import BlockSection, ValueWithUnit


def test_create_param_editor_for_enum_and_roundtrip(qapp) -> None:
    spec = KeywordSpec(
        name="task",
        file="param",
        kind="scalar",
        value_type="enum",
        allowed_values=("SINGLEPOINT", "GEOMETRYOPTIMIZATION"),
        widget_hint="dropdown",
        default_value="SINGLEPOINT",
    )

    editor = create_param_editor(spec)
    assert editor.value() == "SINGLEPOINT"
    editor.set_value("GEOMETRYOPTIMIZATION")
    assert editor.value() == "GEOMETRYOPTIMIZATION"


def test_create_param_editor_names_its_control_after_the_keyword_label(qapp) -> None:
    spec = KeywordSpec(
        name="task",
        file="param",
        kind="scalar",
        value_type="enum",
        widget_hint="dropdown",
        label="Task",
        allowed_values=("SINGLEPOINT", "GEOMETRYOPTIMIZATION"),
        default_value="SINGLEPOINT",
    )

    editor = create_param_editor(spec)

    assert editor.findChild(QComboBox).accessibleName() == "Task"


def test_create_param_editor_for_unit_float(qapp) -> None:
    spec = KeywordSpec(
        name="cut_off_energy",
        file="param",
        kind="scalar",
        value_type="positive_float_with_optional_unit",
        unit="eV",
        widget_hint="unit_float",
        default_value=300.0,
    )

    editor = create_param_editor(spec)
    assert isinstance(editor.value(), ValueWithUnit)

    editor.set_value(ValueWithUnit(450.0, "eV"))
    value = editor.value()
    assert isinstance(value, ValueWithUnit)
    assert value.value == 450.0
    assert value.unit == "eV"


def test_create_param_editor_for_int_triplet(qapp) -> None:
    spec = KeywordSpec(
        name="kpoint_mp_grid",
        file="cell",
        kind="scalar",
        value_type="int_triplet",
        widget_hint="int_triplet",
        default_value=(4, 4, 4),
    )

    editor = create_param_editor(spec)
    assert editor.value() == (4, 4, 4)
    editor.set_value((6, 8, 10))
    assert editor.value() == (6, 8, 10)
    assert [spin.accessibleName() for spin in editor.findChildren(QSpinBox)] == [
        "KPOINT_MP_GRID 1",
        "KPOINT_MP_GRID 2",
        "KPOINT_MP_GRID 3",
    ]


def test_create_param_editor_for_block_roundtrip(qapp) -> None:
    spec = KeywordSpec(
        name="species_pot",
        file="cell",
        kind="block",
        value_type="block",
        widget_hint="block",
    )

    editor = create_param_editor(spec)
    value = BlockSection(name="species_pot", rows=(("Si", "Si_00PBE.usp"),))
    editor.set_value(value)
    assert editor.value() == value


def test_create_param_editor_for_hubbard_u_roundtrip(qapp) -> None:
    spec = KeywordSpec(
        name="hubbard_u",
        file="cell",
        kind="block",
        value_type="hubbard_u_block",
        widget_hint="hubbard_u",
    )

    editor = create_param_editor(spec, species_options=("La", "Mn", "O"))
    value = BlockSection(name="hubbard_u", rows=(("Ni", "d:", 2.4),), unit="eV")
    editor.set_value(value)

    assert isinstance(editor, HubbardUParamEditor)
    assert editor._species_options == ("La", "Mn", "O")
    assert editor.value() == value
    assert summarize_hubbard_u(value) == "1 entry (eV)"


def test_hubbard_u_helpers_write_species_orbital_rows(qapp) -> None:
    block = hubbard_block_from_entries(
        (
            HubbardUEntry(species="Sm", orbital="f", value=6.1),
            HubbardUEntry(species="Ni", orbital="d", value=2.4),
            HubbardUEntry(species="U", orbital="d", value=1.2),
            HubbardUEntry(species="U", orbital="f", value=2.1),
        ),
        unit="eV",
    )

    assert block == BlockSection(
        name="hubbard_u",
        rows=(
            ("Sm", "f:", 6.1),
            ("Ni", "d:", 2.4),
            ("U", "d:", 1.2),
            ("U", "f:", 2.1),
        ),
        unit="eV",
    )
    assert hubbard_entries_from_block(block) == (
        HubbardUEntry(species="Sm", orbital="f", value=6.1),
        HubbardUEntry(species="Ni", orbital="d", value=2.4),
        HubbardUEntry(species="U", orbital="d", value=1.2),
        HubbardUEntry(species="U", orbital="f", value=2.1),
    )


def test_hubbard_u_parser_expands_legacy_atom_specific_rows(qapp) -> None:
    legacy = BlockSection(name="hubbard_u", rows=(("U", 2, "d:", 1.2, "f:", 2.1),), unit="eV")

    assert hubbard_entries_from_block(legacy) == (
        HubbardUEntry(species="U", orbital="d", value=1.2),
        HubbardUEntry(species="U", orbital="f", value=2.1),
    )


def test_hubbard_u_dialog_uses_species_and_orbital_dropdowns(qapp) -> None:
    dialog = HubbardUDialog(species_options=("La", "Mn", "O"))

    species = dialog._table.cellWidget(0, dialog._SPECIES_COLUMN)
    orbital = dialog._table.cellWidget(0, dialog._ORBITAL_COLUMN)

    assert isinstance(species, QComboBox)
    assert [species.itemText(index) for index in range(species.count())] == ["La", "Mn", "O"]
    assert not species.isEditable()
    assert isinstance(orbital, QComboBox)
    assert [orbital.itemText(index) for index in range(orbital.count())] == ["s", "p", "d", "f"]
    assert orbital.currentText() == "d"


def test_create_param_editor_ignores_malformed_real_vector_default(qapp) -> None:
    spec = KeywordSpec(
        name="quantization_axis",
        file="cell",
        kind="scalar",
        value_type="real_vector",
        widget_hint="real_vector",
        default_value="D",
    )

    editor = create_param_editor(spec)

    assert editor.value() == (0.0, 0.0, 0.0)


def test_optional_bool_param_editor_supports_unspecified_true_false_and_mixed(qapp) -> None:
    from mufinder.app.param_widgets import OptionalBoolParamEditor

    spec = KeywordSpec(
        name="spin_polarized",
        file="param",
        kind="scalar",
        value_type="bool",
        widget_hint="optional_bool",
        label="Spin Polarized",
        default_value=None,
    )

    editor = create_param_editor(spec)

    assert isinstance(editor, OptionalBoolParamEditor)
    assert editor._combo.accessibleName() == "Spin Polarized"
    assert [editor._combo.itemText(i) for i in range(editor._combo.count())] == [
        "Unspecified",
        "True",
        "False",
    ]
    assert editor._combo.currentIndex() == 0
    assert editor._combo.currentText() == "Unspecified"
    assert editor._combo.placeholderText() == ""
    assert editor.value() is None

    changes: list[object] = []
    editor.value_changed.connect(lambda: changes.append(editor.value()))

    editor.set_value(True)
    assert editor.value() is True
    editor.set_value(False)
    assert editor.value() is False
    editor.set_value(None)
    assert editor.value() is None
    editor.set_value("TRUE")
    assert editor.value() is True
    editor.set_value("FALSE")
    assert editor.value() is False
    editor.set_value("Unspecified")
    assert editor.value() is None
    assert changes == [True, False, None, True, False, None]

    with pytest.raises(ValueError):
        editor.set_value("maybe")

    # Mixed mode clears the selection so the combo shows its "Mixed" placeholder
    # without emitting a change, and picking Unspecified emits value_changed.
    changes.clear()
    editor.set_mixed(True)
    assert editor._combo.currentIndex() == -1
    assert editor._combo.placeholderText() == "Mixed"
    assert editor._combo.count() == 3
    assert changes == []

    editor._combo.setCurrentIndex(0)
    assert editor.value() is None
    assert changes == [None]
