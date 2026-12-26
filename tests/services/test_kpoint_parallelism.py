"""Tests for the initial-SCF k-point count and the balanced process counts.

Every expected count in ``OBSERVED`` was observed in a CASTEP dry run of the
same synthetic cell (``Number of kpoints used``); the cells are built here, so
no test needs CASTEP.
"""

from __future__ import annotations

import pytest

from mufinder.castep_io import CellFile, ValueWithUnit, write_cell
from mufinder.science.kpoint_grids import spacing_from_grid
from mufinder.services.kpoint_parallelism import (
    InitialKpoints,
    JobKpoints,
    balanced_process_counts,
    core_split_text,
    clear_initial_scf_kpoints_cache,
    initial_scf_kpoints,
    is_balanced,
)
from mufinder.workflow.bridge import structure_to_spec
from tests.support.structures import si_pair_host

Atom = tuple  # (label, x, y, z) or (label, x, y, z, spin)

_X, _Y, _Z = 0.21, 0.08, 0.13
_RUTILE_ABC = (4.59, 4.59, 2.96, 90, 90, 90)
_MNF2_ABC = (4.87, 4.87, 3.31, 90, 90, 90)


def _rutile(metal_1: str, metal_2: str, anion: str = "O", *, spins=(0, 0), dx: float = 0.0):
    return [
        (metal_1, 0, 0, 0, spins[0]),
        (metal_2, 0.5, 0.5, 0.5, spins[1]),
        (anion, 0.305 + dx, 0.305, 0, 0),
        (anion, 0.695, 0.695, 0, 0),
        (anion, 0.195, 0.805, 0.5, 0),
        (anion, 0.805, 0.195, 0.5, 0),
    ]


def _fe16(*, antiferro: bool, muon: bool):
    atoms = []
    for i in range(2):
        for j in range(2):
            for k in range(2):
                for x, y, z in ((0, 0, 0), (0.5, 0.5, 0.5)):
                    spin = -2 if antiferro and (x, y, z) != (0, 0, 0) else 2
                    atoms.append(("Fe", (x + i) / 2, (y + j) / 2, (z + k) / 2, spin))
    if muon:
        atoms.append(("H", 0.27, 0.13, 0.31, 0))
    return atoms


_SI_DIAMOND = [
    ("Si", *position)
    for position in (
        (0, 0, 0),
        (0, 0.5, 0.5),
        (0.5, 0, 0.5),
        (0.5, 0.5, 0),
        (0.25, 0.25, 0.25),
        (0.25, 0.75, 0.75),
        (0.75, 0.25, 0.75),
        (0.75, 0.75, 0.25),
    )
]

CELLS = {
    "si_fcc": ((3.84, 3.84, 3.84, 60, 60, 60), [("Si", 0, 0, 0), ("Si", 0.25, 0.25, 0.25)]),
    "mg_hcp": (
        (3.21, 3.21, 5.21, 90, 90, 120),
        [("Mg", 1 / 3, 2 / 3, 0.25), ("Mg", 2 / 3, 1 / 3, 0.75)],
    ),
    "rutile": (_RUTILE_ABC, _rutile("Ti", "Ti")),
    "si8_h": ((5.431, 5.431, 5.431, 90, 90, 90), [*_SI_DIAMOND, ("H", 0.13, 0.21, 0.37)]),
    "fe_ferro": ((2.87, 2.87, 2.87, 90, 90, 90), [("Fe", 0, 0, 0, 2), ("Fe", 0.5, 0.5, 0.5, 2)]),
    "fe_antiferro": (
        (2.87, 2.87, 2.87, 90, 90, 90),
        [("Fe", 0, 0, 0, 2), ("Fe", 0.5, 0.5, 0.5, -2)],
    ),
    "mnf2_ferro": (_MNF2_ABC, _rutile("Mn", "Mn", "F", spins=(5, 5))),
    "mnf2_antiferro": (_MNF2_ABC, _rutile("Mn", "Mn", "F", spins=(5, -5))),
    "fe16_h": ((5.74, 5.74, 5.74, 90, 90, 90), _fe16(antiferro=False, muon=True)),
    "fe16_antiferro": ((5.74, 5.74, 5.74, 90, 90, 90), _fe16(antiferro=True, muon=False)),
    "threefold": (
        (4.1, 4.1, 5.3, 90, 90, 120),
        [
            ("Si", _X, _Y, _Z),
            ("Si", -_Y % 1, (_X - _Y) % 1, _Z),
            ("Si", (-_X + _Y) % 1, -_X % 1, _Z),
            ("O", 0, 0, 0),
        ],
    ),
    "fourfold": (
        (4.3, 4.3, 5.1, 90, 90, 90),
        [
            ("Si", _X, _Y, _Z),
            ("Si", -_Y % 1, _X, _Z),
            ("Si", -_X % 1, -_Y % 1, _Z),
            ("Si", _Y, -_X % 1, _Z),
            ("O", 0, 0, 0.4),
        ],
    ),
    "monoclinic": (
        (4.2, 3.7, 5.5, 90, 110, 90),
        [("Si", _X, _Y, _Z), ("Si", -_X % 1, _Y, -_Z % 1), ("O", 0, 0.3, 0)],
    ),
    "rhombohedral_1": ((3.9, 3.9, 3.9, 70, 70, 70), [("Si", 0, 0, 0)]),
    "rhombohedral_2": (
        (4.4, 4.4, 4.4, 70, 70, 70),
        [("Si", 0.1, 0.1, 0.1), ("O", 0.6, 0.6, 0.6)],
    ),
    "triclinic": (
        (3.9, 4.4, 5.1, 80, 75, 100),
        [("Si", 0, 0, 0), ("Si", 0.3, 0.4, 0.2), ("Si", 0.7, 0.6, 0.8)],
    ),
    "rutile_h_h": (_RUTILE_ABC, _rutile("H", "H")),
    "rutile_h_hmu": (_RUTILE_ABC, _rutile("H", "H:mu")),
    **{
        f"rutile_moved_{shift:g}": (_RUTILE_ABC, _rutile("Ti", "Ti", dx=shift / 4.59))
        for shift in (1e-5, 2e-4, 6e-4, 2e-3, 6e-3, 2e-2, 6e-2)
    },
}

# (cell, k-point line, SYMMETRY_GENERATE, extra cell text, CASTEP's count)
OBSERVED = [
    ("si_fcc", "KPOINT_MP_GRID 6 6 6", True, "", 28),
    ("si_fcc", "KPOINT_MP_GRID 5 5 5", True, "", 10),
    ("si_fcc", "KPOINT_MP_GRID 4 4 4", False, "", 32),
    ("si_fcc", "KPOINT_MP_GRID 5 5 5", False, "", 63),
    ("mg_hcp", "KPOINT_MP_GRID 6 6 4", True, "", 24),
    ("mg_hcp", "KPOINT_MP_GRID 5 5 3", True, "", 10),
    ("mg_hcp", "KPOINT_MP_GRID 4 4 2", False, "", 16),
    ("rutile", "KPOINT_MP_GRID 4 4 6", True, "", 9),
    ("rutile", "KPOINT_MP_GRID 3 3 5", True, "", 9),
    ("rutile", "KPOINT_MP_GRID 3 4 5", False, "", 30),
    ("si8_h", "KPOINT_MP_GRID 3 3 3", True, "", 10),
    ("si8_h", "KPOINT_MP_GRID 2 2 2", False, "", 4),
    ("fe_ferro", "KPOINT_MP_GRID 4 4 4", True, "", 4),
    ("fe_ferro", "KPOINT_MP_GRID 5 5 5", True, "", 10),
    ("fe_ferro", "KPOINT_MP_GRID 4 4 4", False, "", 32),
    ("fe_antiferro", "KPOINT_MP_GRID 4 4 4", True, "", 4),
    ("fe_antiferro", "KPOINT_MP_GRID 5 5 5", True, "", 10),
    ("mnf2_ferro", "KPOINT_MP_GRID 4 4 6", True, "", 9),
    ("mnf2_antiferro", "KPOINT_MP_GRID 4 4 6", True, "", 18),
    ("mnf2_antiferro", "KPOINT_MP_GRID 3 3 5", True, "", 12),
    ("mnf2_antiferro", "KPOINT_MP_GRID 3 3 5", False, "", 23),
    ("fe16_h", "KPOINT_MP_GRID 3 3 3", False, "", 14),
    ("fe16_h", "KPOINT_MP_GRID 2 2 2", True, "", 4),
    ("fe16_antiferro", "KPOINT_MP_GRID 3 3 3", True, "", 4),
    ("fe16_antiferro", "KPOINT_MP_GRID 4 4 4", True, "", 4),
    ("si_fcc", "KPOINT_MP_SPACING 0.05 1/ang", True, "", 20),
    ("rutile", "KPOINT_MP_SPACING 0.07 1/ang", False, "", 40),
    ("mnf2_antiferro", "KPOINT_MP_SPACING 0.04 1/ang", True, "", 48),
    ("threefold", "KPOINT_MP_GRID 4 4 3", True, "", 24),
    ("threefold", "KPOINT_MP_GRID 5 5 2", True, "", 9),
    ("threefold", "KPOINT_MP_GRID 3 3 4", True, "", 10),
    ("fourfold", "KPOINT_MP_GRID 3 3 2", True, "", 3),
    ("fourfold", "KPOINT_MP_GRID 4 4 3", True, "", 8),
    ("monoclinic", "KPOINT_MP_GRID 3 4 5", True, "", 16),
    ("monoclinic", "KPOINT_MP_GRID 4 3 2", True, "", 8),
    ("rhombohedral_1", "KPOINT_MP_GRID 4 4 4", True, "", 10),
    ("rhombohedral_1", "KPOINT_MP_GRID 5 5 5", True, "", 19),
    ("rhombohedral_2", "KPOINT_MP_GRID 4 4 4", True, "", 10),
    ("rhombohedral_2", "KPOINT_MP_GRID 3 3 3", True, "", 6),
    ("triclinic", "KPOINT_MP_GRID 3 4 2", True, "", 12),
    ("triclinic", "KPOINT_MP_GRID 4 3 5", True, "", 30),
    ("rutile_h_h", "KPOINT_MP_GRID 4 4 6", True, "", 9),
    ("rutile_h_hmu", "KPOINT_MP_GRID 4 4 6", True, "", 18),
    ("rutile_h_hmu", "KPOINT_MP_GRID 3 3 5", True, "", 12),
    ("rutile_moved_1e-05", "KPOINT_MP_GRID 4 4 6", True, "", 9),
    ("rutile_moved_0.0002", "KPOINT_MP_GRID 4 4 6", True, "", 9),
    ("rutile_moved_0.0006", "KPOINT_MP_GRID 4 4 6", True, "", 9),
    ("rutile_moved_0.002", "KPOINT_MP_GRID 4 4 6", True, "", 24),
    ("rutile_moved_0.006", "KPOINT_MP_GRID 4 4 6", True, "", 24),
    ("rutile_moved_0.02", "KPOINT_MP_GRID 4 4 6", True, "", 24),
    ("rutile_moved_0.06", "KPOINT_MP_GRID 4 4 6", True, "", 24),
    ("rutile_moved_0.0002", "KPOINT_MP_GRID 4 4 6", True, "SYMMETRY_TOL : 0.001 ang\n", 9),
    ("rutile_moved_0.002", "KPOINT_MP_GRID 4 4 6", True, "SYMMETRY_TOL : 0.001 ang\n", 24),
    (
        "rutile",
        "KPOINT_MP_GRID 4 4 6",
        True,
        "%BLOCK IONIC_CONSTRAINTS\n1 Ti 1 1.0 0.0 0.0\n2 Ti 1 0.0 1.0 0.0\n"
        "3 Ti 1 0.0 0.0 1.0\n%ENDBLOCK IONIC_CONSTRAINTS\n",
        9,
    ),
    (
        "rutile",
        "KPOINT_MP_GRID 4 4 6",
        True,
        "%BLOCK CELL_CONSTRAINTS\n1 2 3\n0 0 0\n%ENDBLOCK CELL_CONSTRAINTS\n",
        9,
    ),
    ("rutile", "KPOINT_MP_GRID 4 4 6", True, "FIX_ALL_CELL : true\nFIX_COM : false\n", 9),
    (
        "mnf2_antiferro",
        "KPOINT_MP_GRID 4 4 6",
        True,
        "%BLOCK HUBBARD_U\neV\nMn 1 d: 4.0\n%ENDBLOCK HUBBARD_U\n",
        18,
    ),
]


def cell_text(
    name: str,
    kpoints: str = "KPOINT_MP_GRID 4 4 4",
    *,
    symmetry: bool = False,
    extra: str = "",
) -> str:
    """Return the ``.cell`` text of a synthetic cell in ``CELLS``."""

    (a, b, c, alpha, beta, gamma), atoms = CELLS[name]
    lines = [
        "%BLOCK LATTICE_ABC",
        f"{a} {b} {c}",
        f"{alpha} {beta} {gamma}",
        "%ENDBLOCK LATTICE_ABC",
        "%BLOCK POSITIONS_FRAC",
    ]
    for atom in atoms:
        label, x, y, z = atom[:4]
        spin = atom[4] if len(atom) > 4 else 0
        lines.append(f"{label} {x:.10f} {y:.10f} {z:.10f}" + (f" SPIN={spin}" if spin else ""))
    lines += ["%ENDBLOCK POSITIONS_FRAC", kpoints]
    if symmetry:
        lines.append("SYMMETRY_GENERATE")
    return "\n".join(lines) + "\n" + extra


def param_text(name: str = "", extra: str = "") -> str:
    """Return a single-point ``.param``, spin-polarised for a cell with spins."""

    text = "TASK : SINGLEPOINT\nCUT_OFF_ENERGY : 300 eV\nXC_FUNCTIONAL : PBE\n"
    if name and any(len(atom) > 4 and atom[4] for atom in CELLS[name][1]):
        text += "SPIN_POLARIZED : TRUE\n"
    return text + extra


@pytest.fixture(autouse=True)
def _fresh_cache():
    clear_initial_scf_kpoints_cache()
    yield
    clear_initial_scf_kpoints_cache()


@pytest.mark.parametrize(("name", "kpoints", "symmetry", "extra", "expected"), OBSERVED)
def test_count_matches_castep(name, kpoints, symmetry, extra, expected) -> None:
    result = initial_scf_kpoints(
        cell_text(name, kpoints, symmetry=symmetry, extra=extra), param_text(name)
    )

    assert result.count == expected, result.reason
    assert result.reason == ""


@pytest.mark.parametrize(
    "n, supplied, observed, target",
    [
        (3, 0.0920810313076, 4, 14),
        (4, 0.061387354205, 32, 32),
        (5, 0.0460405156538, 32, 63),
        (5, 0.0460405156537, 63, 63),
        (8, 0.0263088660879, 172, 256),
    ],
)
def test_initial_count_for_supplied_and_suggested_spacings(n, supplied, observed, target):
    # CASTEP 26.11 dry runs on this cell without symmetry generation. The
    # target is the reduced count for the explicit grid, observed is for the
    # supplied spacing. The writer must leave that supplied spacing alone.
    structure = structure_to_spec(si_pair_host(5.43))
    cell = CellFile(
        lattice_cart=structure.lattice_cart,
        positions_frac=structure.positions_frac,
        kpoint_mp_spacing=ValueWithUnit(supplied, "1/ang"),
    )
    rendered = write_cell(cell)
    assert f"KPOINT_MP_SPACING {supplied} 1/ang" in rendered
    assert initial_scf_kpoints(rendered, param_text()).count == observed

    # Both the Configure and compact examiner values gave the explicit
    # grid's count in CASTEP 26.11 dry runs.
    for compact in (False, True):
        suggestion = spacing_from_grid(structure.lattice_cart.vectors, (n, n, n), compact=compact)
        cell.kpoint_mp_spacing = ValueWithUnit(suggestion, "1/ang")
        rendered = write_cell(cell)
        written = float(rendered.split("KPOINT_MP_SPACING ")[1].split()[0])
        assert 1 / (5.43 * n) < written <= 1 / (5.43 * (n - 1))
        assert initial_scf_kpoints(rendered, param_text()).count == target


def test_a_kpoints_list_counts_its_points_without_reduction() -> None:
    # Observed in a CASTEP dry run: 5 listed points with SYMMETRY_GENERATE give 5.
    listed = "".join(f"{0.1 * j:.3f} {0.05 * j:.3f} 0.25 0.2\n" for j in range(5))
    text = cell_text(
        "rutile", f"%BLOCK KPOINTS_LIST\n{listed}%ENDBLOCK KPOINTS_LIST", symmetry=True
    )

    assert initial_scf_kpoints(text, param_text()).count == 5


def test_spins_count_only_when_the_run_is_spin_polarised() -> None:
    text = cell_text("mnf2_antiferro", "KPOINT_MP_GRID 4 4 6", symmetry=True)

    polarised = initial_scf_kpoints(text, param_text("mnf2_antiferro"))
    unpolarised = initial_scf_kpoints(text, param_text(extra="SPIN_POLARIZED : FALSE\n"))

    assert polarised.count == 18
    # With spin polarisation off the spins are ignored: the ferromagnetic count.
    assert unpolarised.count == 9


def test_species_labels_are_told_apart_by_their_full_label() -> None:
    same = initial_scf_kpoints(
        cell_text("rutile_h_h", "KPOINT_MP_GRID 4 4 6", symmetry=True), param_text()
    )
    labelled = initial_scf_kpoints(
        cell_text("rutile_h_hmu", "KPOINT_MP_GRID 4 4 6", symmetry=True), param_text()
    )

    assert (same.count, labelled.count) == (9, 18)


@pytest.mark.parametrize(
    ("cell", "param", "reason"),
    [
        (
            cell_text("fe_ferro", symmetry=True),
            param_text("fe_ferro", "SPIN_TREATMENT : VECTOR\n"),
            "the spins are non-collinear",
        ),
        (
            cell_text("rutile", symmetry=True),
            param_text(extra="SPIN_ORBIT_COUPLING : TRUE\n"),
            "spin-orbit coupling is on",
        ),
        (
            cell_text("rutile", symmetry=True, extra="SYMMETRY_TOL : 0.01 ang\n"),
            param_text(),
            "SYMMETRY_TOL is not 0.001 Å",
        ),
        (
            cell_text("rutile", symmetry=True, extra="SYMMETRY_TOL : 0.001 bohr\n"),
            param_text(),
            "SYMMETRY_TOL is not 0.001 Å",
        ),
        (
            cell_text("si_fcc", extra="KPOINT_MP_OFFSET 0.125 0.125 0.125\n"),
            param_text(),
            "the cell sets KPOINT_MP_OFFSET",
        ),
        (
            cell_text(
                "rutile",
                extra="%BLOCK SYMMETRY_OPS\n1 0 0\n0 1 0\n0 0 1\n0 0 0\n%ENDBLOCK SYMMETRY_OPS\n",
            ),
            param_text(),
            "the cell sets SYMMETRY_OPS",
        ),
        (
            cell_text("rutile", kpoints=""),
            param_text(),
            "the cell sets no k-point grid, spacing or list",
        ),
        (
            cell_text("rutile", kpoints="KPOINT_MP_SPACING 0.03 1/bohr"),
            param_text(),
            "KPOINT_MP_SPACING is not in Å⁻¹",
        ),
        (
            cell_text("rutile_h_hmu").replace("H:mu", "Qq"),
            param_text(),
            "species 'Qq' is not an element symbol",
        ),
        (
            cell_text("rutile", kpoints="KPOINT_MP_GRID 70 70 70"),
            param_text(),
            "the k-point grid is too dense to count",
        ),
        ("%BLOCK LATTICE_CART\n", param_text(), "the cell could not be read"),
        (
            "%BLOCK LATTICE_CART\n4.87 0 0\n0 4.87 0\n0 0 3.31\n%ENDBLOCK LATTICE_CART\n"
            "%BLOCK POSITIONS_ABS\nMn 0 0 0 SPIN=5\nMn 2.435 2.435 1.655 SPIN=-5\n"
            "%ENDBLOCK POSITIONS_ABS\nKPOINT_MP_GRID 4 4 6\nSYMMETRY_GENERATE\n",
            param_text(extra="SPIN_POLARIZED : TRUE\n"),
            "the cell sets spins in POSITIONS_ABS",
        ),
        (
            cell_text("rutile").replace("90 90 90", "30 30 90"),
            param_text(),
            "the inputs could not be read",
        ),
        (
            cell_text("rutile", kpoints="KPOINT_MP_SPACING 1e-320 1/ang"),
            param_text(),
            "the inputs could not be read",
        ),
    ],
)
def test_what_the_count_does_not_model_gives_a_reason(cell, param, reason) -> None:
    result = initial_scf_kpoints(cell, param)

    assert result.count is None
    assert result.known is False
    assert result.reason == reason


def test_an_unknown_cell_entry_gives_no_count_only_with_symmetry() -> None:
    extra = "%BLOCK EXTERNAL_EFIELD\n0.0 0.0 0.1\n%ENDBLOCK EXTERNAL_EFIELD\n"

    with_symmetry = initial_scf_kpoints(
        cell_text("rutile", symmetry=True, extra=extra), param_text()
    )

    assert with_symmetry.count is None
    assert with_symmetry.reason == "the cell sets EXTERNAL_EFIELD with SYMMETRY_GENERATE"


def test_an_unknown_cell_entry_without_symmetry_needs_a_readable_cell() -> None:
    # The keyword catalog decides whether the cell reads; the entry itself does
    # not change a count made from time reversal alone.
    extra = "%BLOCK EXTERNAL_EFIELD\n0.0 0.0 0.1\n%ENDBLOCK EXTERNAL_EFIELD\n"

    result = initial_scf_kpoints(cell_text("rutile", "KPOINT_MP_GRID 3 4 5", extra=extra), "")

    assert (result.count, result.reason) in {(30, ""), (None, "the cell could not be read")}


def test_another_task_kpoint_set_leaves_the_scf_count_alone() -> None:
    text = cell_text(
        "rutile", "KPOINT_MP_GRID 4 4 6", symmetry=True, extra="PHONON_KPOINT_MP_GRID 2 2 2\n"
    )

    assert initial_scf_kpoints(text, param_text()).count == 9


def test_a_failed_symmetry_search_gives_no_count(monkeypatch: pytest.MonkeyPatch) -> None:
    import mufinder.services.kpoint_parallelism as module

    monkeypatch.setattr(module, "symmetry_operations", lambda *_a, **_k: None)

    result = initial_scf_kpoints(cell_text("rutile", symmetry=True), param_text())

    assert (result.count, result.reason) == (None, "the cell's symmetry could not be found")


def test_the_same_inputs_are_counted_once(monkeypatch: pytest.MonkeyPatch) -> None:
    import mufinder.services.kpoint_parallelism as module

    calls: list[object] = []
    count = module.irreducible_kpoint_count
    monkeypatch.setattr(
        module, "irreducible_kpoint_count", lambda *a, **k: calls.append(a) or count(*a, **k)
    )
    text = cell_text("rutile", "KPOINT_MP_GRID 4 4 6", symmetry=True)

    first = initial_scf_kpoints(text, param_text())
    second = initial_scf_kpoints(text, param_text())

    assert first == second
    assert len(calls) == 1


# Balanced process counts


@pytest.mark.parametrize(
    ("total", "job", "balanced"),
    [
        (12, JobKpoints(12), True),
        (4, JobKpoints(12), True),
        (24, JobKpoints(12), True),
        (8, JobKpoints(12), False),
        (36, JobKpoints(12), True),
        (18, JobKpoints(12), False),
        (12, JobKpoints(6, farms=2), True),
        (6, JobKpoints(6, farms=2), True),
        (10, JobKpoints(6, farms=2), False),
        (9, JobKpoints(6, farms=2), False),
        (1, JobKpoints(4, farms=2), False),
    ],
)
def test_is_balanced(total, job, balanced) -> None:
    assert is_balanced(total, job) is balanced


def test_balanced_counts_for_one_job_are_divisors_and_multiples() -> None:
    assert balanced_process_counts([JobKpoints(12)], maximum=4096) == (
        1,
        2,
        3,
        4,
        6,
        12,
        24,
        36,
        48,
    )


def test_balanced_counts_take_the_farms_into_account() -> None:
    assert balanced_process_counts([JobKpoints(4, farms=3)], maximum=4096) == (
        3,
        6,
        12,
        24,
        36,
        48,
    )


def test_balanced_counts_suit_every_job_of_a_mixed_batch() -> None:
    counts = balanced_process_counts([JobKpoints(4), JobKpoints(6)], maximum=4096)

    assert counts == (1, 2, 12, 24)
    assert all(is_balanced(total, JobKpoints(4)) for total in counts)
    assert all(is_balanced(total, JobKpoints(6)) for total in counts)


def test_balanced_counts_stop_at_the_maximum() -> None:
    assert balanced_process_counts([JobKpoints(12)], maximum=10) == (1, 2, 3, 4, 6)


def test_no_jobs_give_no_balanced_counts() -> None:
    assert balanced_process_counts([], maximum=4096) == ()


def test_farms_alone_give_the_totals_that_divide_into_all_of_them() -> None:
    assert balanced_process_counts([], maximum=4096, farms=[4, 6]) == tuple(range(12, 97, 12))
    assert balanced_process_counts([], maximum=10, farms=[4]) == (4, 8)
    assert balanced_process_counts([], maximum=4096, farms=[1]) == ()


@pytest.mark.parametrize(
    ("total", "farms", "kpoints", "text"),
    [
        (24, 4, 6, "4 farms × 6 cores, 1 k-point per core"),
        (4, 4, 6, "4 farms × 1 core, 6 k-points per core"),
        (48, 4, 6, "4 farms × 12 cores, 2 cores per k-point"),
        (12, 1, 6, "2 cores per k-point"),
        (8, 4, None, "4 farms × 2 cores"),
        (8, 1, None, ""),
        (8, None, 4, ""),
    ],
)
def test_core_split_text(total, farms, kpoints, text) -> None:
    assert core_split_text(total, farms=farms, kpoints=kpoints) == text


def test_a_new_keyword_catalog_counts_again(monkeypatch: pytest.MonkeyPatch) -> None:
    import mufinder.services.kpoint_parallelism as module

    text = cell_text("rutile", "KPOINT_MP_GRID 3 4 5")
    first = initial_scf_kpoints(text, param_text())
    monkeypatch.setattr(module, "keyword_catalog_revision", lambda: 10_000)
    monkeypatch.setattr(module, "_count", lambda *_a: module.InitialKpoints(count=7))

    assert first.count == 30
    assert initial_scf_kpoints(text, param_text()).count == 7


@pytest.mark.parametrize("label", ["ti", "22", "Ti1"])
def test_a_species_not_spelt_as_its_element_symbol_gives_no_count(label: str) -> None:
    text = cell_text("rutile", symmetry=True).replace("\nTi ", f"\n{label} ", 1)

    assert initial_scf_kpoints(text, param_text()) == InitialKpoints(
        None, f"species '{label}' is not an element symbol"
    )


@pytest.mark.parametrize("word", ["FALSE", "NO", "F"])
def test_spin_orbit_coupling_turned_off_keeps_the_count(word: str) -> None:
    text = cell_text("rutile", "KPOINT_MP_GRID 4 4 6", symmetry=True)

    assert initial_scf_kpoints(
        text, param_text(extra=f"SPIN_ORBIT_COUPLING : {word}\n")
    ) == initial_scf_kpoints(text, param_text())


def test_a_tagged_species_in_absolute_positions_is_not_a_spin() -> None:
    text = (
        "%BLOCK LATTICE_CART\n3 0 0\n0 3 0\n0 0 3\n%ENDBLOCK LATTICE_CART\n"
        "%BLOCK POSITIONS_ABS\nFe:spin 0 0 0\n%ENDBLOCK POSITIONS_ABS\n"
        "KPOINT_MP_GRID 2 2 2\nSYMMETRY_GENERATE\n"
    )

    assert initial_scf_kpoints(text, param_text()).known


def test_balanced_counts_leave_out_totals_another_jobs_farms_cannot_use() -> None:
    assert balanced_process_counts([JobKpoints(2)], maximum=4096, farms=[8]) == (8,)
    assert balanced_process_counts([JobKpoints(2)], maximum=4096, farms=[1]) == (1, 2, 4, 6, 8)
