"""Representative host structures for symmetry-sensitive science tests.

Each host exercises a different corner of the symmetry code: many operations
(BCC), none (triclinic), non-orthogonal axes (HCP), screw/glide operations
without fixed points (rutile), and rotations that are not signed permutation
matrices (primitive FCC).
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cache
from pathlib import Path
from uuid import UUID

from mufinder.castep_io.cell_parser import parse_cell_file
from mufinder.domain.models import Structure
from mufinder.science.quantum_phonons import PhononCalculation, parse_phonon_path


def bcc_host() -> Structure:
    # Two Si atoms in a 5 Å cube: spglib finds Im-3m with 96 operations.
    return Structure(
        label="BCC",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "Si"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )


def triclinic_host() -> Structure:
    return Structure(
        label="Triclinic",
        lattice_vectors=[[10.0, 0.0, 0.0], [0.1, 9.0, 0.0], [0.2, 0.3, 8.0]],
        species=["Si", "O", "C"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.31, 0.23, 0.19], [0.67, 0.41, 0.83]],
    )


def hcp_host() -> Structure:
    a, c = 3.21, 5.21
    return Structure(
        label="HCP",
        lattice_vectors=[[a, 0.0, 0.0], [-a / 2.0, a * 3.0**0.5 / 2.0, 0.0], [0.0, 0.0, c]],
        species=["Mg", "Mg"],
        fractional_positions=[[1.0 / 3.0, 2.0 / 3.0, 0.25], [2.0 / 3.0, 1.0 / 3.0, 0.75]],
    )


def rutile_host() -> Structure:
    # P4_2/mnm has screw and glide operations without fixed points.
    a, c, u = 4.594, 2.959, 0.305
    return Structure(
        label="Rutile",
        lattice_vectors=[[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, c]],
        species=["Ti", "Ti", "O", "O", "O", "O"],
        fractional_positions=[
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5],
            [u, u, 0.0],
            [1.0 - u, 1.0 - u, 0.0],
            [0.5 + u, 0.5 - u, 0.5],
            [0.5 - u, 0.5 + u, 0.5],
        ],
    )


def fcc_primitive_host() -> Structure:
    # A primitive FCC cell: rotations are not signed permutation matrices.
    h = 3.61 / 2.0
    return Structure(
        label="FCC",
        lattice_vectors=[[0.0, h, h], [h, 0.0, h], [h, h, 0.0]],
        species=["Cu"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )


def diamond_si_host() -> Structure:
    # Conventional diamond Si: Fd-3m with 192 operations (48 point operations x 4 centring translations).
    a = 5.43
    fcc = [(0.0, 0.0, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0)]
    positions = [
        list(point) for corner in fcc for point in (corner, tuple(value + 0.25 for value in corner))
    ]
    return Structure(
        label="Diamond Si",
        lattice_vectors=[[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]],
        species=["Si"] * len(positions),
        fractional_positions=positions,
    )


def zno_host(*, cif_rounded: bool = False) -> Structure:
    # Wurtzite ZnO, P6_3mc (12 operations). ``cif_rounded`` writes 1/3 and 2/3 to four
    # decimals, as most CIF files do.
    a, c, u = 3.25, 5.207, 0.382
    third, two_thirds = (0.3333, 0.6667) if cif_rounded else (1.0 / 3.0, 2.0 / 3.0)
    return Structure(
        label="ZnO",
        lattice_vectors=[[a, 0.0, 0.0], [-a / 2.0, a * 3.0**0.5 / 2.0, 0.0], [0.0, 0.0, c]],
        species=["Zn", "Zn", "O", "O"],
        fractional_positions=[
            [third, two_thirds, 0.0],
            [two_thirds, third, 0.5],
            [third, two_thirds, u],
            [two_thirds, third, 0.5 + u],
        ],
    )


def si_primitive_host() -> Structure:
    # Diamond Si in its primitive FCC cell: Fd-3m with 48 operations, axes at 60 degrees.
    h = 5.43 / 2.0
    return Structure(
        label="Si primitive",
        lattice_vectors=[[0.0, h, h], [h, 0.0, h], [h, h, 0.0]],
        species=["Si", "Si"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
    )


def cof2_host(
    *,
    cobalt_label: str = "Co",
    a: float = 4.695,
    b: float | None = None,
    c: float = 3.18,
    u: float = 0.303,
    **fields: object,
) -> Structure:
    """Rutile CoF2, P4_2/mnm (16 operations); every F is on one 4f orbit.

    ``a``, ``b`` (``a`` when not given), ``c`` and the fluorine coordinate ``u``
    strain or distort it, as a relaxation would; ``fields`` go to the structure.
    """

    fields.setdefault("label", "CoF2")
    return Structure(
        lattice_vectors=[[a, 0.0, 0.0], [0.0, a if b is None else b, 0.0], [0.0, 0.0, c]],
        species=[cobalt_label, cobalt_label, "F", "F", "F", "F"],
        fractional_positions=[
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5],
            [u, u, 0.0],
            [1.0 - u, 1.0 - u, 0.0],
            [0.5 + u, 0.5 - u, 0.5],
            [0.5 - u, 0.5 + u, 0.5],
        ],
        **fields,
    )


def magnetic_cof2_host(cobalt_spins: Sequence[float] | None) -> Structure:
    """:func:`cof2_host` with ``cobalt_spins`` on its two Co (no spins when ``None``) and
    none on F: (3, -3) is the antiferromagnet, (3, -1) a ferrimagnet."""

    host = cof2_host()
    if cobalt_spins is not None:
        host.properties["atomic_spins"] = [
            *(float(spin) for spin in cobalt_spins),
            0.0,
            0.0,
            0.0,
            0.0,
        ]
    return host


def gdru2si2_host() -> Structure:
    """GdRu2Si2's conventional I4/mmm cell with ferromagnetic Gd, as the worked example has it.

    a = 4.1634 Å and c = 9.6102 Å (Hiebl et al. 1983), Si at 4e (0, 0, 0.3682), and a
    spin of 7 on each Gd: the host of the real outputs under ``tests/fixtures/gdru2si2``.
    """

    z = 0.3682
    return Structure(
        label="GdRu2Si2",
        lattice_vectors=[[4.1634, 0.0, 0.0], [0.0, 4.1634, 0.0], [0.0, 0.0, 9.6102]],
        species=["Gd", "Gd", "Ru", "Ru", "Ru", "Ru", "Si", "Si", "Si", "Si"],
        fractional_positions=[
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5],
            [0.0, 0.5, 0.25],
            [0.5, 0.0, 0.25],
            [0.0, 0.5, 0.75],
            [0.5, 0.0, 0.75],
            [0.0, 0.0, z],
            [0.0, 0.0, 1.0 - z],
            [0.5, 0.5, 0.5 + z],
            [0.5, 0.5, 0.5 - z],
        ],
        properties={"atomic_spins": [7.0, 7.0, *[0.0] * 8]},
    )


GDRU2SI2_FIXTURES = Path(__file__).parents[1] / "fixtures" / "gdru2si2"


@cache
def _gdru2si2_relaxed_cell(number: int):
    return parse_cell_file(GDRU2SI2_FIXTURES / f"GdRu2Si2_site{number}-out.cell")


def gdru2si2_relaxed_site(number: int, *, parent_structure_id: UUID | None = None) -> Structure:
    """The relaxed muon cell of GdRu2Si2 site ``number`` (1 or 2) from the fixture outputs."""

    cell = _gdru2si2_relaxed_cell(number)
    return Structure(
        label=f"site {number} relaxed",
        lattice_vectors=[list(row) for row in cell.lattice_vectors],
        species=list(cell.species),
        fractional_positions=[list(row) for row in cell.fractional_positions],
        parent_structure_id=parent_structure_id,
    )


@cache
def gdru2si2_phonon(number: int) -> PhononCalculation:
    """The parsed CASTEP ``.phonon`` calculation of GdRu2Si2 site ``number`` (1 or 2)."""

    calculation = parse_phonon_path(GDRU2SI2_FIXTURES / f"GdRu2Si2_site{number}.phonon")
    for qpoint in calculation.qpoints:
        qpoint.eigenvectors.flags.writeable = False
    return calculation
