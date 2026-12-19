"""Tests for GUI metadata helpers over CASTEP keyword schema."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
import json
from pathlib import Path

import pytest

from mufinder.castep_io.gui_metadata import (
    default_assignments,
    differing_parameter_names,
    exclusive_partner_labels,
    keyword_default_gui_value,
    get_gui_keyword_specs,
    gui_flag_is_explicitly_off,
    gui_flag_is_unset,
    gui_value_is_active,
    infer_task,
    keyword_category_label,
    keyword_locked_in_workflow,
    keyword_visible_for_task,
    make_block_section,
    make_keyword_assignment,
    normalize_gui_value,
    unit_display_text,
    validate_gui_values,
)
from mufinder.castep_io.catalog_overrides import KEYWORD_OVERRIDES
from mufinder.castep_io.cell_writer import write_cell
from mufinder.castep_io.param_writer import write_param
from mufinder.castep_io.schema import (
    CASTEP_EXACT_UNIT_DISPLAY_TEXT,
    CASTEP_UNIT_DISPLAY_TEXT,
    KeywordSpec,
    get_keyword_spec,
    keyword_catalog_revision,
    keyword_catalog_status,
    keyword_specs,
    refresh_keyword_catalog,
)
from mufinder.castep_io.types import (
    AtomicPosition,
    BlockSection,
    CellFile,
    LatticeABC,
    KeywordAssignment,
    ParamFile,
    PositionBlock,
    ValueWithUnit,
)
from tests.support.golden_inputs import pinned_starter_catalog


@pytest.fixture
def starter_catalog() -> Iterator[None]:
    """Read keyword specs from the bundled starter catalog, whatever is installed locally."""

    with pinned_starter_catalog():
        yield


def test_iteration_window_error_is_reported_alongside_unrelated_errors(starter_catalog) -> None:
    errors = validate_gui_values(
        {"geom_force_tol": 0, "geom_max_iter": 1},
        keyword_specs("param"),
        task="GEOMETRYOPTIMIZATION",
    )
    assert any("GEOM_FORCE_TOL" in error for error in errors)
    assert any("GEOM_MAX_ITER" in error for error in errors)


def test_get_gui_keyword_specs_respects_basic_vs_advanced() -> None:
    basic_specs = get_gui_keyword_specs(
        file="param",
        workflow_stage="convergence_cutoff",
        include_advanced=False,
    )
    advanced_specs = get_gui_keyword_specs(
        file="param",
        workflow_stage="convergence_cutoff",
        include_advanced=True,
    )

    basic_names = {spec.name for spec in basic_specs}
    advanced_names = {spec.name for spec in advanced_specs}

    assert "task" in basic_names
    assert "max_scf_cycles" in basic_names
    assert "basis_precision" not in basic_names
    assert "basis_precision" in advanced_names


def test_make_keyword_assignment_unitized_float() -> None:
    spec = get_keyword_spec("param", "cut_off_energy")
    assert spec is not None

    assignment = make_keyword_assignment(spec, 340.0)

    assert assignment is not None
    assert assignment.name == "cut_off_energy"
    assert isinstance(assignment.value, ValueWithUnit)
    assert assignment.value.value == 340.0
    assert assignment.value.unit == "eV"


def test_default_assignments_include_declared_defaults() -> None:
    specs = [
        spec
        for spec in get_gui_keyword_specs(
            file="param",
            workflow_stage="convergence_cutoff",
            include_advanced=False,
        )
        if spec.default_value is not None
    ]

    assignments = default_assignments(specs)
    names = {item.name for item in assignments}

    assert "task" in names
    assert "xc_functional" in names


def test_infer_task_from_workflow_stage() -> None:
    assert infer_task("convergence_cutoff") == "SINGLEPOINT"
    assert infer_task("convergence_kpoint") == "SINGLEPOINT"
    assert infer_task("uep") == "SINGLEPOINT"
    assert infer_task("pristine_relaxation") == "GEOMETRYOPTIMIZATION"
    assert infer_task("muon_relaxation") == "GEOMETRYOPTIMIZATION"
    assert infer_task("energy_barriers") == "TRANSITIONSTATESEARCH"


def test_keyword_locked_in_workflow() -> None:
    cut_off = get_keyword_spec("param", "cut_off_energy")
    assert cut_off is not None
    assert keyword_locked_in_workflow(cut_off, workflow_stage="convergence_cutoff") is True
    assert keyword_locked_in_workflow(cut_off, workflow_stage="convergence_kpoint") is False

    formatted_density = get_keyword_spec("param", "write_formatted_density")
    assert formatted_density is not None
    assert keyword_locked_in_workflow(formatted_density, workflow_stage="uep") is True


def test_keyword_visible_for_task_filters_task_specific_keywords() -> None:
    geom_force_tol = get_keyword_spec("param", "geom_force_tol")
    assert geom_force_tol is not None

    assert keyword_visible_for_task(geom_force_tol, task="GEOMETRYOPTIMIZATION") is True
    assert keyword_visible_for_task(geom_force_tol, task="SINGLEPOINT") is False


def test_structure_controlled_blocks_are_not_exposed_in_gui_specs() -> None:
    names = {
        spec.name
        for spec in get_gui_keyword_specs(
            file="cell",
            workflow_stage="convergence_cutoff",
            include_advanced=True,
        )
    }

    assert "lattice_cart" not in names
    assert "lattice_abc" not in names
    assert "positions_frac" not in names
    assert "positions_abs" not in names


def test_xc_functional_spec_exposes_enum_allowed_values() -> None:
    spec = get_keyword_spec("param", "xc_functional")

    assert spec is not None
    assert spec.value_type == "enum"
    assert "PBE" in spec.allowed_values
    assert "LDA" in spec.allowed_values


@pytest.mark.usefixtures("starter_catalog")
def test_normalize_gui_value_coerces_each_value_type_and_builds_assignments() -> None:
    block_spec = get_keyword_spec("cell", "species_pot")
    assert block_spec is not None
    block = BlockSection("not_canonical", (("Si", "Si.recpot"),))
    normalized_block = normalize_gui_value(block_spec, block)
    assert isinstance(normalized_block, BlockSection)
    assert normalized_block.name == "species_pot"

    physical_spec = get_keyword_spec("param", "cut_off_energy")
    assert physical_spec is not None
    assert normalize_gui_value(physical_spec, 450.0) == ValueWithUnit(450.0, "eV")
    assert normalize_gui_value(physical_spec, ValueWithUnit(400.0, "eV")) == ValueWithUnit(
        400.0, "eV"
    )

    triplet_spec = get_keyword_spec("cell", "kpoint_mp_grid")
    assert triplet_spec is not None
    assert normalize_gui_value(triplet_spec, [2, 2, 2]) == (2, 2, 2)
    with pytest.raises(ValueError, match="requires exactly 3 integer components"):
        normalize_gui_value(triplet_spec, [2, 2])

    vector_spec = get_keyword_spec("cell", "kpoint_mp_offset")
    assert vector_spec is not None
    assert normalize_gui_value(vector_spec, [0, 0.5, 0]) == (0.0, 0.5, 0.0)
    with pytest.raises(ValueError, match="requires exactly 3 numeric components"):
        normalize_gui_value(vector_spec, [0, 0.5])

    int_spec = get_keyword_spec("param", "max_scf_cycles")
    number_spec = get_keyword_spec("param", "spin")
    bool_spec = get_keyword_spec("param", "spin_polarized")
    enum_spec = get_keyword_spec("param", "basis_precision")
    assert (
        int_spec is not None
        and number_spec is not None
        and bool_spec is not None
        and enum_spec is not None
    )
    assert normalize_gui_value(int_spec, "12") == 12
    assert normalize_gui_value(number_spec, "1.5") == pytest.approx(1.5)
    assert normalize_gui_value(bool_spec, 1) is True
    assert normalize_gui_value(enum_spec, "fine") == "FINE"

    flag_spec = get_keyword_spec("cell", "symmetry_generate")
    assert flag_spec is not None
    assert make_keyword_assignment(flag_spec, True) == KeywordAssignment(
        name="symmetry_generate", value=None
    )
    assert make_keyword_assignment(flag_spec, False) is None
    with pytest.raises(ValueError, match="block keyword"):
        make_keyword_assignment(block_spec, "bad")
    with pytest.raises(ValueError, match="is not a block keyword"):
        make_block_section(enum_spec, "FINE")
    assert make_block_section(block_spec, block) == normalized_block


@pytest.mark.usefixtures("starter_catalog")
def test_gui_values_report_activity_task_and_conflict_errors_and_defaults() -> None:
    flag_spec = get_keyword_spec("cell", "symmetry_generate")
    bool_spec = get_keyword_spec("param", "spin_polarized")
    enum_spec = get_keyword_spec("param", "basis_precision")
    requires_spec = get_keyword_spec("param", "geom_force_tol")
    conflict_spec = get_keyword_spec("param", "cut_off_energy")
    assert flag_spec is not None
    assert bool_spec is not None
    assert enum_spec is not None
    assert requires_spec is not None
    assert conflict_spec is not None

    assert gui_value_is_active(flag_spec, True) is True
    assert gui_value_is_active(flag_spec, False) is False
    assert gui_flag_is_explicitly_off(flag_spec, False) is True
    assert gui_flag_is_explicitly_off(flag_spec, True) is False
    assert gui_flag_is_explicitly_off(flag_spec, None) is False
    assert gui_flag_is_explicitly_off(replace(flag_spec, default_value=None), False) is False
    assert gui_flag_is_explicitly_off(bool_spec, False) is False
    assert gui_flag_is_unset(flag_spec, False) is False
    assert gui_flag_is_unset(flag_spec, True) is False
    assert gui_flag_is_unset(replace(flag_spec, default_value=None), False) is True
    assert gui_flag_is_unset(bool_spec, False) is False
    assert gui_value_is_active(bool_spec, False) is False
    assert gui_value_is_active(enum_spec, "") is False

    specs_by_name = {
        spec.name: spec for spec in (flag_spec, bool_spec, enum_spec, requires_spec, conflict_spec)
    }
    errors = validate_gui_values(
        {
            "task": "SINGLEPOINT",
            "geom_force_tol": 0.05,
            "cut_off_energy": 340.0,
            "basis_precision": "FINE",
            "symmetry_generate": False,
        },
        specs_by_name,
        task="SINGLEPOINT",
    )
    tasks = "task" if len(requires_spec.allowed_tasks) == 1 else "tasks"
    assert any(f"only available for {tasks}: " in error for error in errors)
    assert any("conflicts with" in error for error in errors)

    default_specs = [
        get_keyword_spec("cell", "symmetry_generate"),
        get_keyword_spec("param", "max_scf_cycles"),
        get_keyword_spec("param", "cut_off_energy"),
    ]
    assignments = default_assignments(spec for spec in default_specs if spec is not None)
    names = {assignment.name for assignment in assignments}
    assert {"symmetry_generate", "max_scf_cycles", "cut_off_energy"} <= names


@pytest.mark.parametrize(
    ("category", "label"),
    [
        ("kpoints", "K-points"),
        ("io", "Input and output"),
        ("scf", "SCF"),
        ("tssearch", "Transition-state search"),
        ("molecular_dynamics", "Molecular dynamics"),
        ("new_area", "New area"),
        (None, "General"),
        ("", "General"),
    ],
)
def test_keyword_category_label_is_sentence_case(category, label) -> None:
    assert keyword_category_label(category) == label


def test_exclusive_partner_labels_use_the_schema_labels() -> None:
    cutoff = get_keyword_spec("param", "cut_off_energy")
    precision = get_keyword_spec("param", "basis_precision")
    assert cutoff is not None and precision is not None

    assert exclusive_partner_labels(cutoff) == (precision.label,)
    assert exclusive_partner_labels(precision) == (cutoff.label,)


def test_exclusive_partner_labels_fall_back_to_the_keyword_name() -> None:
    spec = KeywordSpec(
        name="test_choice",
        file="param",
        kind="scalar",
        value_type="int",
        mutually_exclusive_with=("not_in_schema", "test_choice"),
    )

    assert exclusive_partner_labels(spec) == ("NOT_IN_SCHEMA",)


def test_exclusive_partner_labels_are_empty_without_a_choice() -> None:
    spec = get_keyword_spec("param", "max_scf_cycles")
    assert spec is not None

    assert exclusive_partner_labels(spec) == ()


def test_exclusive_partner_labels_include_a_one_sided_exclusion() -> None:
    cutoff = get_keyword_spec("param", "cut_off_energy")
    assert cutoff is not None and "basis_precision" in cutoff.mutually_exclusive_with
    # Only the other keyword declares the exclusion.
    spec = KeywordSpec(name="basis_precision", file="param", kind="scalar", value_type="enum")

    assert exclusive_partner_labels(spec) == (cutoff.label,)


def test_rows_differ_in_values_set_differently_or_by_some_rows_only_less_those_left_out() -> None:
    rows = [
        {"task": "SINGLEPOINT", "max_scf_cycles": 100, "nextra_bands": None},
        {"task": "GEOMETRYOPTIMIZATION", "max_scf_cycles": 200},
    ]

    assert differing_parameter_names(rows) == {"task", "max_scf_cycles", "nextra_bands"}
    assert differing_parameter_names(rows, exclude={"task"}) == {"max_scf_cycles", "nextra_bands"}
    assert differing_parameter_names(rows[:1]) == set()
    assert differing_parameter_names([]) == set()


def test_a_keyword_left_out_runs_with_its_metadata_default() -> None:
    # A flag off by default reads as unchecked; an optional bool with no default
    # and an unknown keyword both return None.
    assert keyword_default_gui_value("calculate_stress") is False
    assert keyword_default_gui_value("CALCULATE_STRESS") is False
    assert keyword_default_gui_value("spin_polarized") is None
    assert keyword_default_gui_value("SPIN_POLARIZED") is None
    assert keyword_default_gui_value("not_a_castep_keyword") is None


@pytest.mark.parametrize(
    ("unit", "shown"),
    [
        ("ang", "Å"),
        ("angstrom", "Å"),
        ("ang**2", "Å²"),
        ("ang^3", "Å³"),
        ("a0", "bohr"),
        ("1/ang", "Å⁻¹"),
        ("ang**-1", "Å⁻¹"),
        ("ang^-1", "Å⁻¹"),
        ("ang-1", "Å⁻¹"),
        ("1/A", "Å⁻¹"),
        ("bohr**-1", "bohr⁻¹"),
        ("1/cm", "cm⁻¹"),
        ("cm**-1", "cm⁻¹"),
        ("eV/ang", "eV/Å"),
        ("ev/ang**2", "eV/Å²"),
        ("eV/ang^2", "eV/Å²"),
        ("eV/A**2", "eV/Å²"),
        ("eV/ang/ang", "eV/Å²"),
        ("Ha/bohr**2", "Ha/bohr²"),
        ("J/m**2", "J/m²"),
        ("cm-1", "cm⁻¹"),
        ("eV", "eV"),
        ("ha", "Ha"),
        ("ha/bohr", "Ha/bohr"),
        (" GPa ", "GPa"),
        ("ps**-1", "ps⁻¹"),
        ("us", "μs"),
        ("deg", "°"),
        ("muB", "μB"),
        ("hbar", "ħ"),
        # Case-sensitive physical symbols keep their meaning and unsupported
        # uppercase/lowercase variants stay unchanged rather than aliasing.
        ("G", "G"),
        ("g", "g"),
        ("gauss", "G"),
        ("S", "S"),
        ("s", "s"),
        ("M", "M"),
        ("m", "m"),
        ("A", "Å"),
        ("a", "a"),
        ("K", "K"),
        ("k", "k"),
        ("mbar", "mbar"),
        ("Mbar", "Mbar"),
        ("ms", "ms"),
        ("mS", "mS"),
        ("MPa", "MPa"),
        ("mPa", "mPa"),
        ("me", "mₑ"),
        ("ME", "ME"),
        # CASTEP's geometry table writes the angstrom as ``A``.
        ("eV/A", "eV/Å"),
        ("furlong", "furlong"),
    ],
)
def test_unit_display_text_shows_castep_units_in_the_ui_form(unit, shown) -> None:
    assert unit_display_text(unit) == shown


def test_every_unit_mufinder_writes_has_a_ui_form() -> None:
    units = {
        str(entry["unit"])
        for overrides in KEYWORD_OVERRIDES.values()
        for entry in overrides.values()
        if entry.get("unit")
    }
    assert {"1/ang", "eV/ang", "ang", "cm-1"} <= units
    for unit in units | set(CASTEP_EXACT_UNIT_DISPLAY_TEXT) | set(CASTEP_UNIT_DISPLAY_TEXT):
        shown = unit_display_text(unit)
        assert shown, unit
        assert "ang" not in shown.lower() and "**" not in shown and "^" not in shown, unit
        assert "-1" not in shown and "-2" not in shown and "-3" not in shown, unit


@pytest.mark.parametrize(
    ("name", "value", "written"),
    [
        ("cut_off_energy", 500.0, "CUT_OFF_ENERGY : 500 eV"),
        ("geom_force_tol", 0.05, "GEOM_FORCE_TOL : 0.05 eV/ang"),
        ("geom_disp_tol", 0.001, "GEOM_DISP_TOL : 0.001 ang"),
        ("geom_frequency_est", 50.0, "GEOM_FREQUENCY_EST : 50 cm-1"),
        ("geom_stress_tol", 0.1, "GEOM_STRESS_TOL : 0.1 GPa"),
        ("md_delta_t", 1.0, "MD_DELTA_T : 1 fs"),
        ("md_temperature", 300.0, "MD_TEMPERATURE : 300 K"),
    ],
)
def test_written_param_keeps_the_castep_unit_token(name, value, written) -> None:
    """The display form is the screen's only: ``.param`` files keep CASTEP's token."""

    spec = get_keyword_spec("param", name)
    assert spec is not None
    assignment = make_keyword_assignment(spec, value)
    assert assignment is not None

    assert written in write_param(ParamFile(keywords=(assignment,))).splitlines()


def test_written_cell_keeps_the_castep_spacing_unit() -> None:
    spec = get_keyword_spec("cell", "kpoint_mp_spacing")
    assert spec is not None
    assignment = make_keyword_assignment(spec, 0.04)
    assert assignment is not None and isinstance(assignment.value, ValueWithUnit)

    cell = CellFile(
        lattice_abc=LatticeABC(lengths=(5.43, 5.43, 5.43), angles=(90.0, 90.0, 90.0)),
        positions_frac=PositionBlock(positions=(AtomicPosition("Si", (0.0, 0.0, 0.0)),)),
        kpoint_mp_spacing=assignment.value,
    )

    assert "KPOINT_MP_SPACING 0.04 1/ang" in write_cell(cell).splitlines()


def test_unmarked_test_after_starter_catalog_still_reads_configured_catalog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ``starter_catalog`` fixture must not leak into unmarked tests in the same module."""

    catalog_path = tmp_path / "castep_keywords.json"
    catalog_path.write_text(
        json.dumps(
            {
                "castep_version": "99.9",
                "cell": {
                    "custom_cell_key": {
                        "option_type": "Text",
                        "level": "Basic",
                        "docstring": "Custom test cell keyword.",
                    }
                },
                "param": {
                    "task": {
                        "option_type": "Text",
                        "level": "Basic",
                        "docstring": "Calculation task.",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("MUFINDER_CASTEP_KEYWORDS_JSON", str(catalog_path))

    refresh_keyword_catalog()

    status = keyword_catalog_status()
    assert not status.is_starter
    assert status.castep_version == "99.9"
    assert get_keyword_spec("cell", "custom_cell_key") is not None

    before_pin = keyword_catalog_revision()
    with pinned_starter_catalog():
        assert keyword_catalog_status().is_starter
        assert get_keyword_spec("cell", "custom_cell_key") is None
        assert keyword_catalog_revision() > before_pin
        # In-place mutation of the installed schema dict must not pollute the cached snapshot.
        keyword_specs("cell").pop("symmetry_generate", None)

    assert not keyword_catalog_status().is_starter
    assert get_keyword_spec("cell", "custom_cell_key") is not None
    with pinned_starter_catalog():
        assert get_keyword_spec("cell", "symmetry_generate") is not None
