"""Tests for comprehensive CASTEP schema coverage and alias normalization."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mufinder.assets import starter_keyword_catalog_path
from mufinder.castep_io import (
    AtomicPosition,
    CellFile,
    CastepValidationError,
    ConflictingKeywordError,
    KEYWORD_LABEL_ACRONYMS,
    KEYWORD_LABEL_PROPER_NOUNS,
    KeywordAssignment,
    LatticeCart,
    ParamFile,
    PositionBlock,
    UnknownKeywordError,
    write_cell,
    write_param,
)
import mufinder.castep_io.schema as schema_module
from mufinder.castep_io.schema import (
    BlockSchema,
    CatalogSourceInfo,
    KeywordSpec,
    SOURCE_KEYWORDS,
    canonical_keyword_name,
    get_keyword_spec,
    keyword_catalog_source_info,
    refresh_keyword_catalog,
    serialization_order,
)
from mufinder.castep_io.starter_catalog import (
    _starter_alias_map,
    _starter_parse_requirements,
    _starter_sequence,
)
from tests.support.keyword_catalogs import (
    catalog_entry,
    isolate_catalog_sources,
    refresh_from_catalog,
    write_complete_catalog,
)


def test_repo_does_not_vendor_castep_keyword_json_copy() -> None:
    assert not Path("src/mufinder/castep_io/base_catalog.json").exists()


def test_packaged_starter_catalog_matches_docs_copy() -> None:
    docs_catalog = Path("docs/castep/keyword_catalog.yaml")
    packaged_catalog = starter_keyword_catalog_path()

    assert packaged_catalog.name == "keyword_catalog.yaml"
    assert packaged_catalog.read_text(encoding="utf-8") == docs_catalog.read_text(encoding="utf-8")


@pytest.mark.parametrize("seed", ["singlepoint", "geom_opt"])
def test_starter_examples_round_trip_without_external_potentials(seed, monkeypatch) -> None:
    from mufinder.castep_io import parse_cell_file, parse_param_file

    isolate_catalog_sources(monkeypatch)
    example = Path("docs/castep/examples") / seed
    cell = parse_cell_file(example.with_suffix(".cell")).cell_file
    param = parse_param_file(example.with_suffix(".param"))
    assert not param.unmapped
    assert write_param(param.param_file) == example.with_suffix(".param").read_text(
        encoding="utf-8"
    )
    assert not cell.species_pot
    assert write_cell(cell) == example.with_suffix(".cell").read_text(encoding="utf-8")


def test_geometry_window_only_applies_when_in_catalog(tmp_path, monkeypatch) -> None:
    from mufinder.castep_io import parse_param_text

    isolate_catalog_sources(monkeypatch)
    assert get_keyword_spec("param", "geom_convergence_win") is None
    refresh_from_catalog(
        tmp_path,
        monkeypatch,
        cell={},
        param={
            "geom_max_iter": catalog_entry("Integer"),
            "geom_convergence_win": catalog_entry("Integer", "Default value: 2"),
        },
    )
    assert _param("geom_convergence_win").default_value == 2
    # CASTEP 26.11 dry runs of Si with LBFGS accepted equality, including zero.
    for window, cap in [(0, 0), (1, 1), (3, 3), (3, 2), (-1, 3)]:
        parsed = parse_param_text(
            f"TASK : GEOMETRYOPTIMIZATION\nGEOM_MAX_ITER : {cap}\nGEOM_CONVERGENCE_WIN : {window}\n"
        )
        assert not parsed.unmapped
        if window < 0 or window > cap:
            with pytest.raises(CastepValidationError, match="GEOM_CONVERGENCE_WIN"):
                write_param(parsed.param_file)
        else:
            rendered = write_param(parsed.param_file)
            assert f"GEOM_MAX_ITER : {cap}\n" in rendered
            assert f"GEOM_CONVERGENCE_WIN : {window}\n" in rendered


def test_runtime_schema_covers_every_keyword_from_source_catalog() -> None:
    for file_kind, source_names in SOURCE_KEYWORDS.items():
        missing = [name for name in source_names if get_keyword_spec(file_kind, name) is None]
        assert missing == []


def test_aliases_canonicalize_to_single_runtime_keyword() -> None:
    assert canonical_keyword_name("param", "spin_polarised") == "spin_polarized"
    assert canonical_keyword_name("cell", "kpoints_mp_grid") == "kpoint_mp_grid"

    cell_spec = get_keyword_spec("cell", "kpoints_mp_grid")
    assert cell_spec is not None
    assert cell_spec.name == "kpoint_mp_grid"


def test_refresh_keyword_catalog_uses_updated_env_json(
    tmp_path: Path,
    monkeypatch,
) -> None:
    custom_catalog = tmp_path / "custom_keywords.json"
    custom_catalog.write_text(
        (
            "{\n"
            '  "castep_version": "test",\n'
            '  "cell": {"abc": {"option_type": "Text", "level": "Basic", "docstring": "Example"}},\n'
            '  "param": {"task": {"option_type": "Text", "level": "Basic", "docstring": "Example"}}\n'
            "}\n"
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("MUFINDER_CASTEP_KEYWORDS_JSON", str(custom_catalog))
    refresh_keyword_catalog()

    source = keyword_catalog_source_info()
    assert source is not None
    assert source.origin == "env_json:MUFINDER_CASTEP_KEYWORDS_JSON"
    assert source.path == custom_catalog


def test_refresh_keyword_catalog_falls_back_to_bundled_starter_catalog_when_missing(
    tmp_path: Path,
) -> None:
    original_candidate_sources = schema_module._candidate_catalog_sources

    try:
        schema_module._candidate_catalog_sources = lambda: (
            CatalogSourceInfo(path=tmp_path / "missing.json", origin="test_missing"),
        )

        source = refresh_keyword_catalog(allow_fallback=True)

        assert source is not None
        assert source.origin == "bundled_starter_catalog"
        assert source.path.name == "keyword_catalog.yaml"
        assert get_keyword_spec("param", "task") is not None
        assert get_keyword_spec("cell", "kpoints_mp_grid") is not None
    finally:
        schema_module._candidate_catalog_sources = original_candidate_sources
        refresh_keyword_catalog(allow_fallback=True)


def test_refresh_keyword_catalog_stays_strict_without_fallback_when_missing(
    tmp_path: Path,
) -> None:
    original_candidate_sources = schema_module._candidate_catalog_sources

    try:
        schema_module._candidate_catalog_sources = lambda: (
            CatalogSourceInfo(path=tmp_path / "missing.json", origin="test_missing"),
        )

        with pytest.raises(FileNotFoundError, match=r"Open Setup > CASTEP"):
            refresh_keyword_catalog()
    finally:
        schema_module._candidate_catalog_sources = original_candidate_sources
        refresh_keyword_catalog(allow_fallback=True)


def test_corrupt_configured_catalog_falls_back_and_reports_why(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """A corrupt configured catalog used to abort startup with JSONDecodeError."""

    corrupt = tmp_path / "castep_keywords.json"
    corrupt.write_text("{bad", encoding="utf-8")
    monkeypatch.setattr(
        schema_module,
        "_candidate_catalog_sources",
        lambda: (CatalogSourceInfo(path=corrupt, origin="setup"),),
    )

    refresh_keyword_catalog(allow_fallback=True)

    status = schema_module.keyword_catalog_status()
    assert status.is_starter is True
    assert status.origin == "bundled_starter_catalog"
    assert status.castep_version == ""
    assert status.issue is not None and "is not valid JSON" in status.issue
    assert get_keyword_spec("param", "task") is not None


def test_setup_catalog_is_used_but_exported_env_var_overrides_it(
    tmp_path: Path,
    monkeypatch,
) -> None:
    def _write(name: str, version: str) -> Path:
        path = tmp_path / name
        path.write_text(
            '{"castep_version": "%s", "cell": {}, '
            '"param": {"task": {"option_type": "String", "level": "Basic", "docstring": "Example"}}}'
            % version,
            encoding="utf-8",
        )
        return path

    managed = _write("managed.json", "25.1")
    override = _write("override.json", "26.1")
    monkeypatch.delenv("MUFINDER_CASTEP_KEYWORDS_JSON", raising=False)
    monkeypatch.setenv(schema_module.SETUP_KEYWORDS_JSON_ENV_VAR, str(managed))

    refresh_keyword_catalog()
    status = schema_module.keyword_catalog_status()
    assert (status.origin, status.path, status.castep_version) == ("setup", managed, "25.1")
    assert status.is_starter is False
    assert status.issue is None

    monkeypatch.setenv("MUFINDER_CASTEP_KEYWORDS_JSON", str(override))
    refresh_keyword_catalog()
    status = schema_module.keyword_catalog_status()
    assert status.origin == "env_json:MUFINDER_CASTEP_KEYWORDS_JSON"
    assert status.castep_version == "26.1"


def test_retired_catalog_sources_are_ignored_and_starter_catalog_is_used(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Only the override and the installed catalog are sources; nothing is discovered."""

    tree_catalog = Path("share/castep_keywords.json")
    castep_root = tmp_path / "castep-root"
    write_complete_catalog(castep_root / tree_catalog)
    home = tmp_path / "home"
    write_complete_catalog(home / "Source" / "CASTEP-26.1" / tree_catalog)
    legacy_json = write_complete_catalog(tmp_path / "legacy" / "castep_keywords.json")

    monkeypatch.delenv("MUFINDER_CASTEP_KEYWORDS_JSON", raising=False)
    monkeypatch.delenv(schema_module.SETUP_KEYWORDS_JSON_ENV_VAR, raising=False)
    monkeypatch.setenv("CASTEP_KEYWORDS_JSON", str(legacy_json))
    monkeypatch.setenv("MUFINDER_CASTEP_ROOT", str(castep_root))
    monkeypatch.setenv("CASTEP_ROOT", str(castep_root))
    monkeypatch.setenv("HOME", str(home))

    assert schema_module._candidate_catalog_sources() == ()

    refresh_keyword_catalog(allow_fallback=True)
    status = schema_module.keyword_catalog_status()
    assert status.is_starter is True
    assert status.origin == "bundled_starter_catalog"
    assert status.issue is None

    with pytest.raises(FileNotFoundError, match=r"Open Setup > CASTEP") as excinfo:
        refresh_keyword_catalog()
    assert "no catalogue is configured" in str(excinfo.value)


def test_override_and_installed_catalog_are_tried_in_that_order(
    tmp_path: Path,
    monkeypatch,
) -> None:
    override = tmp_path / "override.json"
    installed = tmp_path / "installed.json"
    monkeypatch.setenv("MUFINDER_CASTEP_KEYWORDS_JSON", str(override))
    monkeypatch.setenv(schema_module.SETUP_KEYWORDS_JSON_ENV_VAR, str(installed))

    assert schema_module._candidate_catalog_sources() == (
        CatalogSourceInfo(path=override, origin="env_json:MUFINDER_CASTEP_KEYWORDS_JSON"),
        CatalogSourceInfo(path=installed, origin="setup"),
    )

    # The same file named twice is tried once, as the override.
    monkeypatch.setenv(schema_module.SETUP_KEYWORDS_JSON_ENV_VAR, str(override))
    assert schema_module._candidate_catalog_sources() == (
        CatalogSourceInfo(path=override, origin="env_json:MUFINDER_CASTEP_KEYWORDS_JSON"),
    )


def test_unknown_keyword_error_points_at_castep_setup_on_starter_catalog(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Regression: CASTEP writes QUANTISATION_AXIS into -out.cell after a Hubbard U run."""

    from mufinder.castep_io.cell_parser import CellParseError, parse_cell_text

    cell_text = (
        "%BLOCK lattice_cart\n5 0 0\n0 5 0\n0 0 5\n%ENDBLOCK lattice_cart\n"
        "%BLOCK positions_frac\nH 0 0 0 SPIN= 1.000\n%ENDBLOCK positions_frac\n"
        "QUANTISATION_AXIS :     0.000000    0.000000    1.000000\n"
    )
    monkeypatch.setattr(schema_module, "_candidate_catalog_sources", lambda: ())
    refresh_keyword_catalog(allow_fallback=True)

    with pytest.raises(CellParseError) as excinfo:
        parse_cell_text(cell_text)
    message = str(excinfo.value)
    assert message.startswith("Unsupported CASTEP cell keyword 'quantisation_axis'.")
    assert "Setup > CASTEP" in message
    assert "schema.py" not in message

    full = tmp_path / "castep_keywords.json"
    full.write_text(
        '{"castep_version": "26.11", "cell": {'
        '"quantisation_axis": {"option_type": "Real Vector", "level": "Basic", "docstring": "Axis"},'
        '"quantization_axis": {"option_type": "Real Vector", "level": "Basic", "docstring": "Axis"}'
        '}, "param": {}}',
        encoding="utf-8",
    )
    monkeypatch.setattr(
        schema_module,
        "_candidate_catalog_sources",
        lambda: (CatalogSourceInfo(path=full, origin="setup"),),
    )
    refresh_keyword_catalog()

    assert parse_cell_text(cell_text).atomic_spins == (1.0,)


def _stub_param_catalog(order: tuple[str, ...]) -> str:
    entries = ", ".join(
        f'"{name}": {{"option_type": "String", "level": "Basic", "docstring": "Example"}}'
        for name in order
    )
    return f'{{\n  "castep_version": "test",\n  "cell": {{}},\n  "param": {{{entries}}}\n}}\n'


def test_param_writer_follows_serialization_order_after_runtime_refresh(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """write_param must reflect a catalog order set by a *runtime* refresh, not a stale copy.

    Regression for the writers binding ``PARAM_SERIALIZATION_ORDER`` by value at import time:
    reconfiguring the CASTEP location at runtime reassigns the module global, and the writer
    must pick up the new order rather than the order discovered when it was first imported.
    """

    # Input order is the opposite of the first catalog order, so a stale by-value binding
    # (under which neither keyword is found and both fall through to write_param's
    # input-order tail) renders them in input order and fails the very first assertion.
    param_file = ParamFile(
        keywords=(
            KeywordAssignment("beta", "B"),
            KeywordAssignment("alpha", "A"),
        )
    )

    first = tmp_path / "first.json"
    first.write_text(_stub_param_catalog(("alpha", "beta")), encoding="utf-8")
    monkeypatch.setenv("MUFINDER_CASTEP_KEYWORDS_JSON", str(first))
    refresh_keyword_catalog()
    order = serialization_order("param")
    assert order.index("alpha") < order.index("beta")
    assert write_param(param_file).splitlines() == ["ALPHA : A", "BETA : B"]

    second = tmp_path / "second.json"
    second.write_text(_stub_param_catalog(("beta", "alpha")), encoding="utf-8")
    monkeypatch.setenv("MUFINDER_CASTEP_KEYWORDS_JSON", str(second))
    refresh_keyword_catalog()
    order = serialization_order("param")
    assert order.index("beta") < order.index("alpha")
    assert write_param(param_file).splitlines() == ["BETA : B", "ALPHA : A"]


def test_cell_writer_follows_serialization_order_after_runtime_refresh(
    monkeypatch,
) -> None:
    """write_cell must consult the live serialization order after a runtime refresh."""

    cell_file = CellFile(
        lattice_cart=LatticeCart(
            vectors=((5.43, 0.0, 0.0), (0.0, 5.43, 0.0), (0.0, 0.0, 5.43)),
            unit="ang",
        ),
        positions_frac=PositionBlock(positions=(AtomicPosition("Si", (0.0, 0.0, 0.0)),)),
        kpoint_mp_grid=(4, 4, 4),
    )

    default_lines = write_cell(cell_file).splitlines()
    default_lattice = next(
        i for i, line in enumerate(default_lines) if line == "%BLOCK LATTICE_CART"
    )
    default_grid = next(
        i for i, line in enumerate(default_lines) if line.startswith("KPOINT_MP_GRID")
    )
    assert default_lattice < default_grid

    # Simulate the module-global reassignment that refresh_keyword_catalog performs, moving
    # kpoint_mp_grid ahead of lattice_cart. The autouse conftest fixture restores the global.
    reordered = (
        "kpoint_mp_grid",
        *(name for name in serialization_order("cell") if name != "kpoint_mp_grid"),
    )
    monkeypatch.setattr(schema_module, "CELL_SERIALIZATION_ORDER", reordered)

    reordered_lines = write_cell(cell_file).splitlines()
    reordered_lattice = next(
        i for i, line in enumerate(reordered_lines) if line == "%BLOCK LATTICE_CART"
    )
    reordered_grid = next(
        i for i, line in enumerate(reordered_lines) if line.startswith("KPOINT_MP_GRID")
    )
    assert reordered_grid < reordered_lattice


def test_starter_catalog_offers_spin_polarized_but_not_net_spin_in_every_workflow() -> None:
    from mufinder.castep_io.catalog_overrides import (
        ALL_WORKFLOWS,
        KEYWORD_OVERRIDES,
        KNOWN_WORKFLOWS,
    )
    from mufinder.castep_io.gui_metadata import keyword_visible_in_workflow

    _cell, param_specs, _source_names = schema_module._build_starter_schema()

    for workflow in KNOWN_WORKFLOWS:
        # Hyperfine Coupling always runs spin polarised, so it does not offer the choice.
        assert keyword_visible_in_workflow(
            param_specs["spin_polarized"], workflow_stage=workflow, include_advanced=True
        ) == (workflow != "hyperfine_coupling"), workflow
        # SPIN is the net spin of the cell; MuFinder sets spins per atom instead,
        # and CASTEP stops when an explicit SPIN disagrees with their sum.
        assert not keyword_visible_in_workflow(
            param_specs["spin"], workflow_stage=workflow, include_advanced=True
        ), workflow
    # With a full castep_keywords.json, SPIN stays addable but is never a default row.
    spin_override = KEYWORD_OVERRIDES["param"]["spin"]
    assert spin_override["advanced_workflows"] == ALL_WORKFLOWS
    assert not spin_override.get("basic_workflows")
    # SPIN_POLARIZED is an optional tri-state boolean with no default in any workflow.
    assert param_specs["spin_polarized"].widget_hint == "optional_bool"
    assert param_specs["spin_polarized"].default_value is None
    assert param_specs["spin_polarized"].basic_workflows == ()
    spin_pol_override = KEYWORD_OVERRIDES["param"]["spin_polarized"]
    assert spin_pol_override["widget_hint"] == "optional_bool"
    assert spin_pol_override["default_value"] is None
    assert spin_pol_override["basic_workflows"] == ()


@pytest.mark.parametrize("catalog", ["starter", "loaded"])
def test_the_uep_page_shows_the_basis_pair_and_scf_tolerance_in_its_basic_view(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, catalog: str
) -> None:
    from mufinder.castep_io.gui_metadata import keyword_visible_in_workflow

    names = ("basis_precision", "cut_off_energy", "elec_energy_tol")
    isolate_catalog_sources(monkeypatch)
    if catalog == "loaded":
        refresh_from_catalog(
            tmp_path,
            monkeypatch,
            cell={},
            param={name: catalog_entry("String") for name in names},
        )
    assert schema_module.keyword_catalog_status().is_starter == (catalog == "starter")

    for name in names:
        assert keyword_visible_in_workflow(
            get_keyword_spec("param", name),
            workflow_stage="uep",
            include_advanced=False,
        ), name


# --- Keyword specs inferred from a CASTEP catalog ------------------------------


def _param(name: str) -> KeywordSpec:
    spec = get_keyword_spec("param", name)
    assert spec is not None
    return spec


def test_catalog_docstrings_populate_labels_examples_and_allowed_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    docstring = (
        "First sentence. Second sentence.\n"
        "Allowed values: TRUE or FALSE, AUTO\n"
        "Default value: TRUE\n"
        "Example: FLAG : TRUE\n"
    )
    refresh_from_catalog(
        tmp_path,
        monkeypatch,
        cell={},
        param={
            "xc_test_flag": catalog_entry("String", docstring),
            "test_free_text": catalog_entry(
                "String", "Allowed values: libxc-backed supported values; see docs"
            ),
        },
    )

    spec = _param("xc_test_flag")
    assert spec.label == "XC test flag"
    assert spec.description == "First sentence."
    assert spec.example == "FLAG : TRUE"
    assert spec.allowed_values == ("TRUE", "FALSE", "AUTO")
    assert spec.value_type == "enum"
    assert spec.default_value == "TRUE"
    assert _param("test_free_text").allowed_values == ()
    assert _param("test_free_text").value_type == "text"


def test_catalog_docstrings_set_typed_defaults_and_units(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refresh_from_catalog(
        tmp_path,
        monkeypatch,
        cell={},
        param={
            "test_true": catalog_entry("Boolean (Logical)", "Default value: TRUE"),
            "test_false": catalog_entry("Boolean (Logical)", "Default value: false"),
            "test_enum": catalog_entry("String", "Allowed values: PBE, LDA\nDefault value: pbe"),
            "test_int": catalog_entry("Integer", "Default value: 42"),
            "test_physical": catalog_entry("Physical", "Default value: 0.05 eV"),
            "test_leading_dot_fortran": catalog_entry("Physical", "Default value: .5D-3 eV"),
            "test_example_unit": catalog_entry("Physical", "Example: CUT_OFF_ENERGY : 340 eV"),
            "test_real": catalog_entry("Real", "Default value: 1e-6"),
            "test_text": catalog_entry("String", "Default value: text-value"),
            "test_workflow_text": catalog_entry("String", "Default value: set by workflow"),
        },
    )

    assert _param("test_true").default_value is True
    assert _param("test_false").default_value is False
    assert _param("test_enum").default_value == "PBE"
    assert _param("test_int").default_value == 42
    assert _param("test_physical").default_value == pytest.approx(0.05)
    assert _param("test_physical").unit == "eV"
    assert _param("test_leading_dot_fortran").default_value == pytest.approx(0.0005)
    assert _param("test_leading_dot_fortran").unit == "eV"
    assert _param("test_example_unit").unit == "eV"
    assert _param("test_real").unit is None
    assert _param("test_real").value_type == "float"
    assert _param("test_text").default_value == "text-value"
    assert _param("test_workflow_text").default_value is None


@pytest.mark.parametrize(
    ("docstring", "expected_unit"),
    [
        # Keyword names and stray descriptive prose must never become units.
        (
            "Tolerance inherited from another setting.\nDefault value: Determined from OTHER_TOL",
            None,
        ),
        ("Set automatically.\nDefault value: Same as GEOM_ENERGY_TOL", None),
        ("Limit value.\nDefault value: 0.0 (no limit)", None),
        ("Dimensionless control.\nDefault value: 0.5 dimensionless", None),
        ("Unitless scaling factor.\nDefault value: 1.0 (unitless)", None),
        ("No default unit.\nDefault value: 1.0 none", None),
        ("Prose starting with indefinite article.\nDefault value: 1.0 a small step", None),
        ("Count in prose.\nDefault value: 4 steps", None),
        ("Plain number without unit.\nDefault value: 0.25", None),
        # When Default value names another keyword, a recognised Example unit still applies.
        (
            "Tolerance for pathway forces.\n"
            "Default value: Determined from OTHER_FORCE_TOL\n"
            "Example: PATH_FORCE_TOL : 0.05 eV/ang",
            "eV/ang",
        ),
        # Recognised physical forms including inverse-length, energy-per-area,
        # scientific/Fortran exponents and surrounding punctuation.
        ("Reciprocal spacing.\nDefault value: 0.04 ang**-1", "ang**-1"),
        ("Reciprocal spacing.\nDefault value: 0.04 ang^-1.", "ang^-1"),
        ("Spring constant.\nDefault value: 5.0 eV/ang**2 (default)", "eV/ang**2"),
        ("Surface energy.\nDefault value: 0.1 Ha/bohr^2;", "Ha/bohr^2"),
        ("Length in parens.\nDefault value: 0.001 (ang)", "ang"),
        ("Length with trailing paren.\nDefault value: 0.001 ang)", "ang"),
        ("Capital A symbol.\nDefault value: 0.5 A", "A"),
        ("Fortran exponent.\nDefault value: 1.0d-5 eV", "eV"),
        ("Power of ten notation.\nDefault value: 1.0 x 10^-5 eV", "eV"),
        ("Compact assignment example.\nExample: MY_TOL:0.02 1/bohr", "1/bohr"),
        ("Numeric-only example.\nDefault value: Set automatically\nExample: -2.5E-4 Ha", "Ha"),
        ("Multiline example.\nExample:\nMY_KEY = 2.5 fs\n", "fs"),
        # Case-sensitive single-letter symbols: exact symbols match, ambiguous uppercase does not.
        ("Magnetic field in gauss.\nDefault value: 100 G", "G"),
        ("Mass in grams.\nDefault value: 2.0 g", "g"),
        ("Electron mass unit.\nDefault value: 1.0 me", "me"),
        ("Unsupported uppercase ME.\nDefault value: 1.0 ME", None),
        ("Unsupported single uppercase letter.\nDefault value: 1.0 M", None),
        ("Unsupported lowercase kelvin.\nDefault value: 300 k", None),
        ("Unsupported uppercase F.\nDefault value: 1.0 F", None),
    ],
)
def test_infer_unit_accepts_only_recognised_physical_unit_tokens(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    docstring: str,
    expected_unit: str | None,
) -> None:
    refresh_from_catalog(
        tmp_path,
        monkeypatch,
        cell={},
        param={"test_phys_param": catalog_entry("Physical", docstring)},
    )

    assert _param("test_phys_param").unit == expected_unit


def test_catalog_keyword_names_set_value_types_categories_and_tasks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refresh_from_catalog(
        tmp_path,
        monkeypatch,
        cell={
            "test_kpoint_grid": catalog_entry("Integer Vector"),
            "symmetry_test": catalog_entry("Defined"),
            "species_test": catalog_entry("Block"),
        },
        param={
            "geom_test_tol": catalog_entry("Physical"),
            "smearing_test": catalog_entry("Physical"),
            "md_test_temperature": catalog_entry("Physical"),
            "phonon_test_grid": catalog_entry("Integer Vector"),
            "test_general": catalog_entry("String"),
        },
    )

    grid = get_keyword_spec("cell", "test_kpoint_grid")
    flag = get_keyword_spec("cell", "symmetry_test")
    block = get_keyword_spec("cell", "species_test")
    assert grid is not None and (grid.kind, grid.value_type, grid.category) == (
        "scalar",
        "int_triplet",
        "kpoints",
    )
    assert flag is not None and (flag.kind, flag.value_type, flag.category) == (
        "flag",
        "bool",
        "symmetry",
    )
    assert block is not None and (block.kind, block.category) == ("block", "pseudopotentials")
    # A block with no curated layout keeps raw rows.
    assert block.block_schema is None

    assert _param("geom_test_tol").category == "geometry"
    assert _param("geom_test_tol").allowed_tasks == ("GEOMETRYOPTIMIZATION",)
    assert _param("smearing_test").category == "electronic"
    assert _param("md_test_temperature").allowed_tasks == ("MOLECULARDYNAMICS",)
    assert _param("phonon_test_grid").allowed_tasks == ("PHONON", "PHONON+EFIELD", "THERMODYNAMICS")
    assert _param("test_general").allowed_tasks == ()
    assert _param("test_general").category == "general"


def test_a_vector_editor_override_sets_the_value_type_whatever_the_catalog_type(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mufinder.castep_io.catalog_overrides import KEYWORD_OVERRIDES
    from mufinder.castep_io.validators import validate_keyword_value

    vector_hints = {"int_triplet", "real_vector"}
    overridden = {
        file: {
            name: str(override["widget_hint"])
            for name, override in overrides.items()
            if override.get("widget_hint") in vector_hints
        }
        for file, overrides in KEYWORD_OVERRIDES.items()
    }
    assert "kpoint_mp_offset" in overridden["cell"]
    # CASTEP types a keyword as a string when it also takes a word, as the
    # Monkhorst-Pack offsets do; the override still decides MuFinder's editor.
    refresh_from_catalog(
        tmp_path,
        monkeypatch,
        cell={
            name: catalog_entry("String", "Default value: Determined from another keyword")
            for name in overridden.get("cell", {})
        },
        param={
            "task": catalog_entry("String"),
            **{name: catalog_entry("String") for name in overridden.get("param", {})},
        },
    )

    for file, names in overridden.items():
        for name, hint in names.items():
            spec = get_keyword_spec(file, name)
            assert spec is not None
            assert (spec.kind, spec.value_type, spec.vector_length) == ("scalar", hint, 3), name
            # A word parsed out of the help text is no default for a vector.
            assert spec.default_value == KEYWORD_OVERRIDES[file][name].get("default_value"), name
    validate_keyword_value("cell", "kpoint_mp_offset", (0.0, 0.0, 0.0))


def test_a_tuple_default_in_the_help_text_is_no_default_for_a_text_keyword(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refresh_from_catalog(
        tmp_path,
        monkeypatch,
        cell={
            "test_offset": catalog_entry("String", "An offset.  Default value: (0, 0, 0)."),
            "test_word": catalog_entry("String", "A word.  Default value: GAMMA"),
        },
        param={"task": catalog_entry("String")},
    )

    offset = get_keyword_spec("cell", "test_offset")
    word = get_keyword_spec("cell", "test_word")
    assert offset is not None and offset.value_type == "text"
    assert offset.default_value is None
    assert word is not None and word.default_value == "GAMMA"


def test_catalog_blocks_pick_up_curated_layouts_and_aliases_resolve(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refresh_from_catalog(
        tmp_path,
        monkeypatch,
        cell={"positions_frac": catalog_entry("Block"), "lattice_abc": catalog_entry("Block")},
        param={
            "test_polarisation": catalog_entry(
                "String", "Default value: Determined from TEST_POLARIZATION"
            ),
            "test_polarization": catalog_entry("String"),
            "test_isation": catalog_entry("String"),
            "test_ization": catalog_entry("String"),
            "spin_polarised": catalog_entry("Boolean (Logical)"),
            "spin_polarized": catalog_entry("Boolean (Logical)"),
            "test_polarised": catalog_entry("String"),
            "test_polarized": catalog_entry("String"),
        },
    )

    positions = get_keyword_spec("cell", "positions_frac")
    lattice_abc = get_keyword_spec("cell", "lattice_abc")
    assert positions is not None and isinstance(positions.block_schema, BlockSchema)
    assert lattice_abc is not None and isinstance(lattice_abc.block_schema, BlockSchema)
    assert lattice_abc.block_schema.fixed_row_count == 2
    assert lattice_abc.block_schema.row_labels == ("Lengths", "Angles")

    assert canonical_keyword_name("param", "test_polarisation") == "test_polarization"
    assert canonical_keyword_name("param", "test_isation") == "test_ization"
    assert canonical_keyword_name("param", "spin_polarised") == "spin_polarized"
    assert canonical_keyword_name("param", "test_polarised") == "test_polarized"
    assert "test_polarisation" in _param("test_polarization").aliases


def test_refresh_skips_unusable_catalogs_and_reports_explicit_ones(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    custom_catalog = tmp_path / "custom.json"
    custom_catalog.write_text(
        json.dumps(
            {
                "castep_version": "test",
                "cell": {"ABC": catalog_entry("Text")},
                "param": {"TASK": catalog_entry("String")},
            }
        ),
        encoding="utf-8",
    )
    # A file that is not a keyword catalog is skipped, not fatal: the next
    # candidate is used and the reason is kept for the UI.
    broken_catalog = tmp_path / "broken.json"
    broken_catalog.write_text(json.dumps({"cell": [], "param": {}}), encoding="utf-8")
    monkeypatch.setattr(
        schema_module,
        "_candidate_catalog_sources",
        lambda: (
            CatalogSourceInfo(path=broken_catalog, origin="env_json:test"),
            CatalogSourceInfo(path=custom_catalog, origin="setup"),
        ),
    )

    refresh_keyword_catalog()

    status = schema_module.keyword_catalog_status()
    assert (status.origin, status.path, status.castep_version) == ("setup", custom_catalog, "test")
    assert get_keyword_spec("cell", "abc") is not None
    assert status.issue is not None
    assert "broken.json" in status.issue
    assert "no 'cell' keyword section" in status.issue

    corrupt_catalog = tmp_path / "corrupt.json"
    corrupt_catalog.write_text("{not json", encoding="utf-8")
    monkeypatch.setattr(
        schema_module,
        "_candidate_catalog_sources",
        lambda: (
            CatalogSourceInfo(path=corrupt_catalog, origin="setup"),
            CatalogSourceInfo(path=tmp_path / "missing.json", origin="env_json:test"),
        ),
    )

    with pytest.raises(FileNotFoundError, match=r"Open Setup > CASTEP"):
        refresh_keyword_catalog()
    issue = schema_module.keyword_catalog_status().issue
    assert issue is not None
    assert "is not valid JSON" in issue
    assert "missing.json' no longer exists" in issue


def test_starter_catalog_entries_parse_requirement_strings_and_renamed_keywords() -> None:
    # The bundled starter catalog lists requirements as YAML lists and has no
    # renamed entries, so these spellings are exercised on the entry parsers.
    alias_map = {
        "spin_polarised": "spin_polarized",
        "calculate_polarisation": "calculate_polarization",
    }

    assert _starter_sequence("TASK=GEOMETRYOPTIMIZATION") == ("TASK=GEOMETRYOPTIMIZATION",)
    requires, requires_any_of, allowed_tasks = _starter_parse_requirements(
        "param",
        ["TASK=GEOMETRYOPTIMIZATION", "spin_polarised", "calculate_polarisation or spin_polarised"],
        alias_map=alias_map,
    )
    assert requires == ("spin_polarized",)
    assert requires_any_of == ("calculate_polarization", "spin_polarized")
    assert allowed_tasks == ("GEOMETRYOPTIMIZATION",)

    starter_aliases = _starter_alias_map(
        "param",
        [
            {"source_name": "calculate_polarisation", "canonical_name": "calculate_polarization"},
            {"source_name": "calculate_polarization", "canonical_name": "calculate_polarization"},
            {"source_name": "spin_polarised", "canonical_name": "spin_polarised"},
            {"source_name": "spin_polarized", "canonical_name": "spin_polarized"},
        ],
    )
    assert starter_aliases["calculate_polarisation"] == "calculate_polarization"
    assert starter_aliases["spin_polarised"] == "spin_polarized"


# --- Keywords kept out of Add Parameter ----------------------------------------

_HIDDEN_KEYWORDS = (
    ("cell", "unit_cell"),
    ("param", "num_farms"),
    ("param", "magres_task"),
    ("param", "phonon_sum_rule_method"),
    ("param", "devel_code"),
    ("param", "tssearch_lst_max_iter"),
)


@pytest.mark.parametrize(("file_kind", "name"), _HIDDEN_KEYWORDS)
def test_starter_catalog_marks_internal_keywords_hidden(file_kind: str, name: str) -> None:
    spec = get_keyword_spec(file_kind, name)

    assert spec is not None
    assert spec.user_visible is False


def test_keywords_are_user_visible_unless_an_override_hides_them() -> None:
    hidden = set(_HIDDEN_KEYWORDS)
    for file_kind in ("cell", "param"):
        for name in SOURCE_KEYWORDS[file_kind]:
            spec = get_keyword_spec(file_kind, name)
            assert spec is not None
            if (file_kind, spec.name) not in hidden:
                assert spec.user_visible, (file_kind, spec.name)


def test_full_catalog_applies_the_hidden_flag_without_adding_keywords(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # This catalog lacks MAGRES_TASK and the TSSEARCH keywords; their
    # visibility-only and label-only overrides must not invent them.
    refresh_from_catalog(
        tmp_path,
        monkeypatch,
        cell={"unit_cell": catalog_entry("String")},
        param={
            "num_farms": catalog_entry("Integer"),
            "devel_code": catalog_entry("Block"),
            "iprint": catalog_entry("Integer"),
        },
    )

    assert _param("num_farms").user_visible is False
    assert _param("devel_code").user_visible is False
    assert _param("iprint").user_visible is True
    unit_cell = get_keyword_spec("cell", "unit_cell")
    assert unit_cell is not None and unit_cell.user_visible is False
    assert get_keyword_spec("param", "magres_task") is None
    assert get_keyword_spec("param", "phonon_sum_rule_method") is None
    assert get_keyword_spec("param", "tssearch_lst_max_iter") is None
    assert get_keyword_spec("param", "tssearch_force_tol") is None
    assert get_keyword_spec("param", "tssearch_disp_tol") is None
    assert get_keyword_spec("param", "tssearch_energy_tol") is None
    assert get_keyword_spec("param", "tssearch_qst_max_iter") is None
    assert get_keyword_spec("param", "fine_cut_off_energy") is None


def test_starter_catalog_registers_ionic_constraints_and_phonon_sum_rule_method(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    isolate_catalog_sources(monkeypatch)

    ionic = get_keyword_spec("cell", "ionic_constraints")
    assert ionic is not None
    assert ionic.kind == "block"
    assert ionic.category == "constraints"
    assert ionic.user_visible is True
    assert ionic.block_schema is not None
    assert len(ionic.block_schema.columns) == 6
    assert "ionic_constraints" in schema_module.SOURCE_KEYWORDS["cell"]

    sum_rule = get_keyword_spec("param", "phonon_sum_rule_method")
    assert sum_rule is not None
    assert sum_rule.kind == "scalar"
    assert sum_rule.value_type == "enum"
    assert sum_rule.allowed_values == ("NONE", "REALSPACE", "RECIPROCAL", "REAL-RECIP")
    assert sum_rule.allowed_tasks == ("PHONON", "PHONON+EFIELD", "THERMODYNAMICS")
    assert sum_rule.category == "phonon"
    assert sum_rule.user_visible is False
    assert "phonon_sum_rule_method" in schema_module.SOURCE_KEYWORDS["param"]


def test_full_catalog_hides_phonon_sum_rule_method_when_present(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refresh_from_catalog(
        tmp_path,
        monkeypatch,
        cell={},
        param={
            "phonon_sum_rule_method": catalog_entry(
                "String",
                "Acoustic sum rule method.\nAllowed values: NONE, REALSPACE, RECIPROCAL, REAL-RECIP",
            )
        },
    )

    spec = _param("phonon_sum_rule_method")
    assert spec.user_visible is False
    assert spec.value_type == "enum"
    assert spec.allowed_values == ("NONE", "REALSPACE", "RECIPROCAL", "REAL-RECIP")


def test_full_catalog_validates_phonon_sum_rule_method_even_without_docstring_enum_list(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mufinder.castep_io.param_parser import parse_param_text
    from mufinder.castep_io.validators import CastepValidationError, validate_keyword_value

    refresh_from_catalog(
        tmp_path,
        monkeypatch,
        cell={},
        param={
            "phonon_sum_rule_method": catalog_entry(
                "String", "Method without enum list.\nDefault value: real-recip"
            )
        },
    )
    spec = _param("phonon_sum_rule_method")
    assert spec.user_visible is False
    assert spec.value_type == "enum"
    assert spec.allowed_values == ("NONE", "REALSPACE", "RECIPROCAL", "REAL-RECIP")
    assert spec.default_value == "REAL-RECIP"

    parsed = parse_param_text("PHONON_SUM_RULE_METHOD : real-recip\n")
    assert parsed.unmapped == ()
    assert parsed.param_file.keywords == (
        KeywordAssignment("phonon_sum_rule_method", "REAL-RECIP"),
    )
    assert "PHONON_SUM_RULE_METHOD : REAL-RECIP" in write_param(parsed.param_file)

    validate_keyword_value("param", "phonon_sum_rule_method", "NONE")
    with pytest.raises(CastepValidationError, match="PHONON_SUM_RULE_METHOD"):
        validate_keyword_value("param", "phonon_sum_rule_method", "BOGUS")


def test_hidden_keywords_still_parse_but_unit_cell_is_read_only() -> None:
    from mufinder.castep_io.cell_parser import parse_cell_text
    from mufinder.castep_io.param_parser import parse_param_text

    parsed = parse_param_text(
        "NUM_FARMS : 2\nPHONON_SUM_RULE_METHOD : real-recip\nTSSEARCH_LST_MAX_ITER : 20\n"
        "%BLOCK DEVEL_CODE\nfoo=1\n%ENDBLOCK DEVEL_CODE\n"
    )
    names = {item.name for item in parsed.param_file.keywords}
    assert {"num_farms", "phonon_sum_rule_method", "tssearch_lst_max_iter"} <= names
    assert [block.name for block in parsed.param_file.blocks] == ["devel_code"]
    assert parsed.unmapped == ()
    rendered = write_param(ParamFile(keywords=parsed.param_file.keywords))
    assert "NUM_FARMS : 2" in rendered
    assert "PHONON_SUM_RULE_METHOD : REAL-RECIP" in rendered

    cell = parse_cell_text(
        "%BLOCK LATTICE_CART\n5 0 0\n0 5 0\n0 0 5\n%ENDBLOCK LATTICE_CART\n"
        "%BLOCK POSITIONS_FRAC\nSi 0 0 0\n%ENDBLOCK POSITIONS_FRAC\n"
        "UNIT_CELL 0.0 0.0 0.0\n"
    )
    assert any(item.name == "unit_cell" for item in cell.cell_file.scalars)
    with pytest.raises(ConflictingKeywordError, match="UNIT_CELL.*lattice.*positions"):
        write_cell(cell.cell_file)


def _refresh_with_retired_keywords(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    refresh_from_catalog(
        tmp_path,
        monkeypatch,
        cell={
            "bs_kpoint_mp_grid": catalog_entry("Integer Vector", level="Dummy"),
            "kpoint_mp_grid": catalog_entry("Integer Vector"),
        },
        param={
            "md_nose_t": catalog_entry(
                "Physical",
                "This is an OBSOLETE form; MD_ION_T replaces it.",
                level="Intermediate",
            ),
            "bs_max_iter": catalog_entry("Integer", level="Dummy"),
            # Naming another keyword as obsolete does not hide this one.
            "md_ion_t": catalog_entry(
                "Physical", "Replaces the OBSOLETE MD_NOSE_T.", level="Intermediate"
            ),
            "iprint": catalog_entry("Integer", "Replaces an obsolete verbosity flag."),
            "xc_vxc_deriv_epsilon": catalog_entry(
                "Real", "OBSOLETE: This keyword was once used.", level="Expert"
            ),
            "nlxc_exchange_fraction": catalog_entry(
                "Real", "The keyword has been removed.", level="Expert"
            ),
            # The word "removed" alone is not the marker.
            "nlxc_exchange_reflect_kpts": catalog_entry(
                "Logical", "Whether duplicate k-points are removed.", level="Expert"
            ),
        },
    )


def test_full_catalog_hides_obsolete_removed_and_dummy_level_keywords(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _refresh_with_retired_keywords(tmp_path, monkeypatch)

    assert _param("md_nose_t").user_visible is False
    assert _param("xc_vxc_deriv_epsilon").user_visible is False
    assert _param("nlxc_exchange_fraction").user_visible is False
    assert _param("bs_max_iter").user_visible is False
    assert _param("nlxc_exchange_reflect_kpts").user_visible is True
    assert _param("md_ion_t").user_visible is True
    assert _param("iprint").user_visible is True
    dummy_cell = get_keyword_spec("cell", "bs_kpoint_mp_grid")
    assert dummy_cell is not None and dummy_cell.user_visible is False
    kpoint_grid = get_keyword_spec("cell", "kpoint_mp_grid")
    assert kpoint_grid is not None and kpoint_grid.user_visible is True


def test_obsolete_removed_and_dummy_level_keywords_still_parse_and_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mufinder.castep_io.param_parser import parse_param_text

    _refresh_with_retired_keywords(tmp_path, monkeypatch)

    parsed = parse_param_text(
        "MD_NOSE_T : 0.1 ps\nBS_MAX_ITER : 40\nNLXC_EXCHANGE_FRACTION : 0.25\n"
    )

    assert parsed.unmapped == ()
    assert {item.name for item in parsed.param_file.keywords} == {
        "md_nose_t",
        "bs_max_iter",
        "nlxc_exchange_fraction",
    }
    rendered = write_param(ParamFile(keywords=parsed.param_file.keywords))
    assert "MD_NOSE_T : 0.1 ps" in rendered
    assert "BS_MAX_ITER : 40" in rendered
    assert "NLXC_EXCHANGE_FRACTION : 0.25" in rendered


def test_an_override_can_show_a_keyword_the_catalog_marks_hidden(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        schema_module.KEYWORD_OVERRIDES["param"], "bs_max_iter", {"user_visible": True}
    )

    _refresh_with_retired_keywords(tmp_path, monkeypatch)

    assert _param("bs_max_iter").user_visible is True


# --- CALCULATE_POLARIZATION is outside the starter catalog ----------------------


def test_starter_catalog_does_not_offer_calculate_polarization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    isolate_catalog_sources(monkeypatch)

    assert get_keyword_spec("param", "calculate_polarization") is None
    assert get_keyword_spec("param", "calculate_polarisation") is None
    assert "calculate_polarization" not in SOURCE_KEYWORDS["param"]


def test_starter_catalog_reads_calculate_polarization_as_unmapped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mufinder.castep_io.param_parser import parse_param_text

    isolate_catalog_sources(monkeypatch)

    parsed = parse_param_text("TASK : SINGLEPOINT\nCALCULATE_POLARIZATION : TRUE\n")

    assert [item.name for item in parsed.param_file.keywords] == ["task"]
    assert [item.canonical_name for item in parsed.unmapped] == ["calculate_polarization"]
    with pytest.raises(UnknownKeywordError, match="Setup > CASTEP"):
        write_param(
            ParamFile(keywords=(KeywordAssignment(name="calculate_polarization", value=True),))
        )


def test_full_catalog_keeps_calculate_polarization_and_its_english_spelling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    docstring = "Specifies whether or not to perform a polarisation analysis."
    refresh_from_catalog(
        tmp_path,
        monkeypatch,
        cell={},
        param={
            "calculate_polarisation": catalog_entry("Boolean (Logical)", docstring),
            "calculate_polarization": catalog_entry("Boolean (Logical)", docstring),
        },
    )

    spec = _param("calculate_polarization")
    assert spec.user_visible is True
    assert spec.aliases == ("calculate_polarisation",)
    assert canonical_keyword_name("param", "calculate_polarisation") == "calculate_polarization"


def test_full_catalog_keeps_spin_polarized_as_optional_bool_without_parsed_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    docstring = "Controls whether spin polarisation is treated explicitly.\n\nDefault: FALSE"
    refresh_from_catalog(
        tmp_path,
        monkeypatch,
        cell={},
        param={
            "spin_polarized": catalog_entry("Boolean (Logical)", docstring),
            "spin_polarised": catalog_entry("Boolean (Logical)", docstring),
        },
    )

    spec = _param("spin_polarized")
    assert spec.widget_hint == "optional_bool"
    assert spec.default_value is None
    assert spec.basic_workflows == ()


# --- Parameter display labels in sentence case --------------------------------


def _label_sentence_case_errors(label: str) -> list[str]:
    """Return words in ``label`` that break sentence case for parameter names."""

    import re

    stripped = re.sub(r"\s+\([^)]+\)$", "", label.strip())
    words = stripped.split()
    if not words:
        return ["<empty>"]
    errors: list[str] = []
    first = words[0]
    if not (
        first in KEYWORD_LABEL_ACRONYMS
        or first in KEYWORD_LABEL_PROPER_NOUNS
        or first in {"K-point", "K-points"}
        or re.fullmatch(r"[A-Z][a-z]*", first)
    ):
        errors.append(first)
    for word in words[1:]:
        if not (
            word in KEYWORD_LABEL_ACRONYMS
            or word in KEYWORD_LABEL_PROPER_NOUNS
            or word in {"k-point", "k-points"}
            or re.fullmatch(r"[a-z]+", word)
        ):
            errors.append(word)
    return errors


def test_every_override_and_starter_catalog_label_is_sentence_case(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mufinder.castep_io.catalog_overrides import KEYWORD_OVERRIDES
    from mufinder.castep_io.starter_catalog import load_starter_catalog_entries

    isolate_catalog_sources(monkeypatch)

    for file_kind, overrides in KEYWORD_OVERRIDES.items():
        for name, override in overrides.items():
            label = override.get("label")
            if label is None:
                continue
            assert isinstance(label, str)
            assert _label_sentence_case_errors(label) == [], (file_kind, name, label)

    starter_entries = load_starter_catalog_entries(starter_keyword_catalog_path())
    for file_kind in ("cell", "param"):
        for entry in starter_entries[file_kind]:
            canonical = str(entry["canonical_name"])
            humanized = schema_module._humanize(canonical)
            assert _label_sentence_case_errors(humanized) == [], (file_kind, canonical, humanized)

            gui = entry["payload"].get("gui") or {}
            yaml_label = gui.get("label")
            if yaml_label is not None:
                assert _label_sentence_case_errors(str(yaml_label)) == [], (
                    file_kind,
                    canonical,
                    yaml_label,
                )
                override_label = (
                    KEYWORD_OVERRIDES.get(file_kind, {}).get(canonical, {}).get("label")
                )
                if override_label is not None:
                    assert yaml_label == override_label, (file_kind, canonical)

            spec = get_keyword_spec(file_kind, canonical)
            assert spec is not None and spec.label is not None
            assert _label_sentence_case_errors(spec.label) == [], (file_kind, canonical, spec.label)


@pytest.mark.parametrize(
    ("name", "expected_label", "expected_visible"),
    [
        ("tssearch_disp_tol", "TS search displacement tolerance", True),
        ("tssearch_energy_tol", "TS search energy tolerance", True),
        ("tssearch_lst_max_iter", "TS search max LST iterations", False),
        ("tssearch_qst_max_iter", "TS search max QST iterations", True),
        ("fine_cut_off_energy", "Fine grid cutoff energy", True),
    ],
)
def test_label_overrides_apply_on_starter_and_full_catalogs_and_preserve_visibility(
    name: str,
    expected_label: str,
    expected_visible: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    isolate_catalog_sources(monkeypatch)
    starter = get_keyword_spec("param", name)
    assert starter is not None
    assert starter.label == expected_label
    assert starter.user_visible is expected_visible
    assert starter.basic_workflows == ()
    assert starter.advanced_workflows == schema_module.ALL_WORKFLOWS

    refresh_from_catalog(tmp_path, monkeypatch, cell={}, param={name: catalog_entry("Real")})
    full = get_keyword_spec("param", name)
    assert full is not None
    assert full.label == expected_label
    assert full.user_visible is expected_visible
    assert full.basic_workflows == ()
    assert full.advanced_workflows == schema_module.ALL_WORKFLOWS


@pytest.mark.parametrize(
    ("keyword", "expected"),
    [
        # Whole-token acronyms at start and mid-label.
        ("xc_functional", "XC functional"),
        ("max_scf_cycles", "Max SCF cycles"),
        ("fix_com", "Fix COM"),
        ("lattice_abc", "Lattice ABC"),
        ("hubbard_u", "Hubbard U"),
        ("md_temperature", "MD temperature"),
        ("tssearch_neb_method", "Tssearch NEB method"),
        ("tssearch_lst_max_iter", "Tssearch LST max iter"),
        ("tssearch_qst_max_iter", "Tssearch QST max iter"),
        ("bs_kpoint_mp_grid", "BS k-point MP grid"),
        ("elnes_kpoints_list", "ELNES k-points list"),
        ("tddft_num_states", "TDDFT num states"),
        ("sedc_apply", "SEDC apply"),
        # Hyphenated k-point forms at start and mid-label.
        ("kpoint_mp_grid", "K-point MP grid"),
        ("kpoint_mp_spacing", "K-point MP spacing"),
        ("kpoints_list", "K-points list"),
        ("phonon_kpoint_mp_grid", "Phonon k-point MP grid"),
        # Words containing ``mp`` as a substring are never mangled to ``MP``.
        ("damping_factor", "Damping factor"),
        ("md_temp_control", "MD temp control"),
        ("comp_tol", "Comp tol"),
        ("compression_factor", "Compression factor"),
    ],
)
def test_humanize_produces_sentence_case_with_whole_token_acronyms(
    keyword: str, expected: str
) -> None:
    assert schema_module._humanize(keyword) == expected
    assert _label_sentence_case_errors(expected) == []
