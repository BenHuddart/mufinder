"""Tests for CASTEP ``.cell`` serialization."""

from __future__ import annotations

from math import sqrt
from pathlib import Path

import numpy as np
import pytest

from mufinder.castep_io import (
    AtomicPosition,
    BlockSection,
    CellFile,
    KeywordAssignment,
    KPoint,
    LatticeABC,
    LatticeCart,
    PositionBlock,
    SpeciesPotential,
    ValueWithUnit,
    parse_cell_text,
    write_cell,
)
from mufinder.domain.constants import BOHR_RADIUS_ANGSTROM


def test_write_cell_serializes_basic_lattice_positions_and_scalars() -> None:
    cell_file = CellFile(
        lattice_cart=LatticeCart(
            vectors=((5.43, 0.0, 0.0), (0.0, 5.43, 0.0), (0.0, 0.0, 5.43)),
            unit="ang",
        ),
        positions_frac=PositionBlock(
            positions=(
                AtomicPosition("Si", (0.0, 0.0, 0.0)),
                AtomicPosition("Si", (0.25, 0.25, 0.25)),
            )
        ),
        species_pot=(SpeciesPotential("Si", "Si_00.recpot"),),
        kpoint_mp_grid=(4, 4, 4),
        symmetry_generate=True,
    )

    rendered = write_cell(cell_file)

    assert "%BLOCK LATTICE_CART" in rendered
    assert "%BLOCK POSITIONS_FRAC" in rendered
    assert "KPOINT_MP_GRID 4 4 4" in rendered
    assert "SYMMETRY_GENERATE" in rendered
    assert "SYMMETRY_GENERATE : TRUE" not in rendered


def test_write_cell_serializes_bool_scalars_explicitly() -> None:
    cell_file = CellFile(
        lattice_cart=LatticeCart(
            vectors=((5.43, 0.0, 0.0), (0.0, 5.43, 0.0), (0.0, 0.0, 5.43)),
            unit="ang",
        ),
        positions_frac=PositionBlock(positions=(AtomicPosition("Si", (0.0, 0.0, 0.0)),)),
        scalars=(
            # FIX_ALL_CELL is a valued boolean keyword, unlike presence-only
            # flags such as SYMMETRY_GENERATE.
            KeywordAssignment("fix_all_cell", True),
        ),
    )

    rendered = write_cell(cell_file)

    assert "FIX_ALL_CELL : TRUE" in rendered
    assert "FIX_CELL" not in rendered


def test_write_cell_keeps_presence_flags_bare_when_extra_scalar() -> None:
    cell_file = CellFile(
        lattice_cart=LatticeCart(
            vectors=((5.43, 0.0, 0.0), (0.0, 5.43, 0.0), (0.0, 0.0, 5.43)),
            unit="ang",
        ),
        positions_frac=PositionBlock(positions=(AtomicPosition("Si", (0.0, 0.0, 0.0)),)),
        scalars=(KeywordAssignment("symmetry_generate", True),),
    )

    rendered = write_cell(cell_file)

    assert "SYMMETRY_GENERATE" in rendered
    assert "SYMMETRY_GENERATE : TRUE" not in rendered


def test_write_cell_supports_alternative_blocks() -> None:
    cell_file = CellFile(
        lattice_abc=LatticeABC(lengths=(5.43, 5.43, 5.43), angles=(90.0, 90.0, 90.0), unit="ang"),
        positions_abs=PositionBlock(
            positions=(AtomicPosition("Si", (0.0, 0.0, 0.0)),),
            unit="ang",
        ),
        kpoint_mp_spacing=ValueWithUnit(0.05, "1/ang"),
    )

    rendered = write_cell(cell_file)

    assert "%BLOCK LATTICE_ABC" in rendered
    assert "%BLOCK POSITIONS_ABS" in rendered
    assert "KPOINT_MP_SPACING 0.05 1/ang" in rendered


def test_write_cell_matches_golden_file() -> None:
    cell_file = CellFile(
        lattice_cart=LatticeCart(
            vectors=((5.43, 0.0, 0.0), (0.0, 5.43, 0.0), (0.0, 0.0, 5.43)),
            unit="ang",
        ),
        positions_frac=PositionBlock(
            positions=(
                AtomicPosition("Si", (0.0, 0.0, 0.0)),
                AtomicPosition("Si", (0.25, 0.25, 0.25)),
            )
        ),
        species_pot=(SpeciesPotential("Si", "Si_00.recpot"),),
        kpoint_mp_grid=(4, 4, 4),
        symmetry_generate=True,
    )

    rendered = write_cell(cell_file)
    golden = Path("tests/golden/si_geom_opt.cell").read_text(encoding="utf-8")
    assert rendered == golden


def test_write_cell_supports_explicit_kpoints_list() -> None:
    cell_file = CellFile(
        lattice_abc=LatticeABC(lengths=(5.43, 5.43, 5.43), angles=(90.0, 90.0, 90.0), unit="ang"),
        positions_frac=PositionBlock(
            positions=(
                AtomicPosition("Si", (0.0, 0.0, 0.0)),
                AtomicPosition("Si", (0.25, 0.25, 0.25)),
            )
        ),
        kpoints_list=(
            KPoint((0.25, 0.25, 0.25), 0.25),
            KPoint((0.25, -0.25, 0.25), 0.25),
            KPoint((0.25, 0.25, -0.25), 0.25),
            KPoint((0.25, -0.25, -0.25), 0.25),
        ),
    )

    rendered = write_cell(cell_file)

    assert "%BLOCK KPOINTS_LIST" in rendered
    assert rendered.count("0.25") >= 8


def test_write_cell_serializes_inline_spins_in_positions_frac() -> None:
    cell_file = CellFile(
        lattice_cart=LatticeCart(
            vectors=((5.43, 0.0, 0.0), (0.0, 5.43, 0.0), (0.0, 0.0, 5.43)),
            unit="ang",
        ),
        positions_frac=PositionBlock(
            positions=(
                AtomicPosition("Fe", (0.0, 0.0, 0.0)),
                AtomicPosition("Fe", (0.5, 0.5, 0.5)),
            )
        ),
        atomic_spins=(2.0, -2.0),
    )

    rendered = write_cell(cell_file)

    assert "Fe 0 0 0 SPIN=2" in rendered
    assert "Fe 0.5 0.5 0.5 SPIN=-2" in rendered


def test_write_cell_serializes_hubbard_u_block() -> None:
    cell_file = CellFile(
        lattice_cart=LatticeCart(
            vectors=((5.0, 0.0, 0.0), (0.0, 5.0, 0.0), (0.0, 0.0, 5.0)),
            unit="ang",
        ),
        positions_frac=PositionBlock(
            positions=(
                AtomicPosition("Sm", (0.0, 0.0, 0.0)),
                AtomicPosition("Ni", (0.5, 0.5, 0.5)),
            )
        ),
        blocks=(
            BlockSection(
                "hubbard_u",
                (
                    ("Sm", 1, "f:", 6.1),
                    ("Ni", "d:", 2.4),
                ),
                unit="eV",
            ),
        ),
    )

    rendered = write_cell(cell_file)

    assert "%BLOCK HUBBARD_U" in rendered
    assert "eV" in rendered
    assert "Sm 1 f: 6.1" in rendered
    assert "Ni d: 2.4" in rendered


def test_write_cell_omits_zero_spins_and_matches_golden() -> None:
    cell_file = CellFile(
        lattice_cart=LatticeCart(
            vectors=((5.0, 0.0, 0.0), (0.0, 5.0, 0.0), (0.0, 0.0, 5.0)),
            unit="ang",
        ),
        positions_frac=PositionBlock(
            positions=(
                AtomicPosition("Fe", (0.0, 0.0, 0.0)),
                AtomicPosition("Fe", (0.5, 0.5, 0.5)),
            )
        ),
        atomic_spins=(2.0, 0.0),
    )

    rendered = write_cell(cell_file)
    golden = Path("tests/golden/fe_spin.cell").read_text(encoding="utf-8")
    assert rendered == golden


def test_write_cell_serializes_ionic_constraints_and_fix_com_roundtrip() -> None:
    n1 = (1.0 / sqrt(3.0), 1.0 / sqrt(3.0), 1.0 / sqrt(3.0))
    n2 = (-1.0 / sqrt(2.0), 1.0 / sqrt(2.0), 0.0)
    constraints = BlockSection(
        "ionic_constraints",
        (
            (1, "H:mu", 1, *n1),
            (2, "H:mu", 1, *n2),
            (3, "Si", 1, 1, 0, 0),
            (3, "Si", 2, 1, 0, 0),
        ),
    )
    cell_file = CellFile(
        lattice_cart=LatticeCart(
            vectors=((5.43, 0.0, 0.0), (0.0, 5.43, 0.0), (0.0, 0.0, 5.43)),
            unit="ang",
        ),
        positions_frac=PositionBlock(
            positions=(
                AtomicPosition("Si", (0.0, 0.0, 0.0)),
                AtomicPosition("Si", (0.25, 0.25, 0.25)),
                AtomicPosition("H:mu", (0.5, 0.5, 0.5)),
            )
        ),
        scalars=(KeywordAssignment("fix_com", False),),
        blocks=(constraints,),
    )

    rendered = write_cell(cell_file)
    assert "%BLOCK IONIC_CONSTRAINTS" in rendered
    assert "FIX_COM : FALSE" in rendered
    assert "3 Si 1 1 0 0" in rendered
    assert "3 Si 2 1 0 0" in rendered

    reparsed = parse_cell_text(rendered)
    scalar_map = {item.name: item.value for item in reparsed.cell_file.scalars}
    assert scalar_map["fix_com"] is False
    block_map = {block.name: block for block in reparsed.cell_file.blocks}
    parsed_rows = block_map["ionic_constraints"].rows
    assert len(parsed_rows) == 4
    v1 = np.array(parsed_rows[0][3:], dtype=float)
    v2 = np.array(parsed_rows[1][3:], dtype=float)
    assert np.linalg.norm(v1 - np.array(n1)) < 1e-11
    assert np.linalg.norm(v2 - np.array(n2)) < 1e-11
    assert abs(float(np.linalg.norm(v1)) - 1.0) < 1e-11
    assert abs(float(np.dot(v1, v2))) < 1e-11
    assert parsed_rows[2] == (3, "Si", 1, 1, 0, 0)
    assert parsed_rows[3] == (3, "Si", 2, 1, 0, 0)


def test_write_cell_roundtrip_preserves_symmetry_precision_below_1e_11_bohr() -> None:
    """Keeping .12g formatting preserves lattice and fractional symmetry within 1e-11 Bohr."""

    a = 5.43
    c = 8.76
    lattice = (
        (a, 0.0, 0.0),
        (-0.5 * a, 0.5 * sqrt(3.0) * a, 0.0),
        (0.0, 0.0, c),
    )
    frac_positions = (
        (1.0 / 3.0, 2.0 / 3.0, 0.25),
        (2.0 / 3.0, 1.0 / 3.0, 0.75),
        (1.0 / 6.0, 5.0 / 6.0, 1.0 / 3.0),
    )
    cell_file = CellFile(
        lattice_cart=LatticeCart(vectors=lattice, unit="ang"),
        positions_frac=PositionBlock(
            positions=(
                AtomicPosition("Si", frac_positions[0]),
                AtomicPosition("Si", frac_positions[1]),
                AtomicPosition("H:mu", frac_positions[2]),
            )
        ),
    )

    reparsed = parse_cell_text(write_cell(cell_file))

    orig_lattice = np.asarray(lattice, dtype=float)
    parsed_lattice = np.asarray(reparsed.lattice_vectors, dtype=float)
    max_lattice_err_bohr = (
        float(np.max(np.abs(parsed_lattice - orig_lattice))) / BOHR_RADIUS_ANGSTROM
    )
    assert max_lattice_err_bohr < 1e-11

    orig_cart = np.asarray(frac_positions, dtype=float) @ orig_lattice
    parsed_cart = np.asarray(reparsed.fractional_positions, dtype=float) @ parsed_lattice
    max_pos_err_bohr = (
        float(np.max(np.linalg.norm(parsed_cart - orig_cart, axis=1))) / BOHR_RADIUS_ANGSTROM
    )
    assert max_pos_err_bohr < 1e-11

    # Hexagonal a == b length and inversion-pair symmetry stay below 1e-11 Bohr.
    length_a = float(np.linalg.norm(parsed_lattice[0]))
    length_b = float(np.linalg.norm(parsed_lattice[1]))
    assert abs(length_a - length_b) / BOHR_RADIUS_ANGSTROM < 1e-11
    inv_residual_frac = (
        np.asarray(reparsed.fractional_positions[0]) + np.asarray(reparsed.fractional_positions[1])
    ) - np.array([1.0, 1.0, 1.0])
    inv_residual_bohr = float(np.linalg.norm(inv_residual_frac @ parsed_lattice)) / (
        BOHR_RADIUS_ANGSTROM
    )
    assert inv_residual_bohr < 1e-11
    assert parsed_cart[0] == pytest.approx(orig_cart[0], abs=1e-11 * BOHR_RADIUS_ANGSTROM)
