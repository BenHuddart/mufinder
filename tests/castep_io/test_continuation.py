"""Tests for input changes MuFinder permits on continuation."""

from __future__ import annotations

import pytest

from mufinder.castep_io.continuation import setting_name, settings_kept_from_checkpoint
from mufinder.castep_io.input_diff import JobInputTexts
from mufinder.domain.constants import HARTREE_EV

_CELL = """\
%BLOCK LATTICE_CART
ang
5 0 0
0 5 0
0 0 5
%ENDBLOCK LATTICE_CART

%BLOCK POSITIONS_FRAC
Si 0 0 0
H:mu 0.1 0.2 0.3 SPIN=1
%ENDBLOCK POSITIONS_FRAC

KPOINT_MP_GRID : 3 3 3
FIX_ALL_CELL : TRUE
"""

_RELAX_PARAM = """\
TASK : GEOMETRYOPTIMIZATION
CONTINUATION : DEFAULT
CUT_OFF_ENERGY : 500 eV
GEOM_MAX_ITER : 120
SMEARING_WIDTH : 0.1 eV
MAX_SCF_CYCLES : 30
"""

_PHONON_PARAM = """\
TASK : PHONON
CONTINUATION : DEFAULT
CUT_OFF_ENERGY : 500 eV
SMEARING_WIDTH : 0.1 eV
MAX_SCF_CYCLES : 30
"""


def _relaxation(cell: str = _CELL, param: str = _RELAX_PARAM) -> JobInputTexts:
    return JobInputTexts(cell=cell, param=param)


def _edit(text: str, old: str, new: str) -> str:
    assert old in text
    return text.replace(old, new)


@pytest.mark.parametrize(
    ("param", "cell", "expected"),
    [
        # Allowed settings changed or added with a value.
        (_edit(_RELAX_PARAM, "GEOM_MAX_ITER : 120", "GEOM_MAX_ITER : 300"), _CELL, ()),
        (_RELAX_PARAM + "GEOM_FORCE_TOL : 0.01 eV/ang\nMIXING_SCHEME : PULAY\n", _CELL, ()),
        (_edit(_RELAX_PARAM, "SMEARING_WIDTH : 0.1 eV", "SMEARING_WIDTH : 0.2 eV"), _CELL, ()),
        (_RELAX_PARAM, _edit(_CELL, "FIX_ALL_CELL : TRUE", "FIX_ALL_CELL : FALSE"), ()),
        # The cutoff and grid both require a fresh run.
        (
            _edit(_RELAX_PARAM, "500 eV", "600 eV"),
            _edit(_CELL, "3 3 3", "4 4 4"),
            ("k-point grid", "cutoff energy"),
        ),
        # Removing even an allowed setting requires a fresh run.
        (_edit(_RELAX_PARAM, "SMEARING_WIDTH : 0.1 eV\n", ""), _CELL, ("smearing width",)),
        # Changes outside the list require a fresh run, including unknown keywords.
        (_RELAX_PARAM + "IPRINT : 2\n", _CELL, ("iprint",)),
        (_RELAX_PARAM + "NOT_A_KEYWORD : 2\n", _CELL, ("not a keyword",)),
        (_RELAX_PARAM + "XC_FUNCTIONAL : PBE\n", _CELL, ("functional",)),
        # Formatting, case, comments, order, aliases and units are no difference.
        (
            "! the same settings, written differently\n"
            "geom_max_iter = 120\n"
            "smearing_width : 0.10\n"
            "Task : GeometryOptimisation\n"
            f"cut_off_energy : {500 / HARTREE_EV!r} ha\n"
            "max_scf_cycles 30\n"
            "continuation : default\n",
            _CELL.replace("FIX_ALL_CELL : TRUE", "fix_all_cell true").replace(
                "KPOINT_MP_GRID", "kpoints_mp_grid"
            ),
            (),
        ),
        # One member of an either-or pair replacing the other is named once.
        (
            _RELAX_PARAM,
            _edit(_CELL, "KPOINT_MP_GRID : 3 3 3", "KPOINT_MP_SPACING : 0.05 1/ang"),
            ("k-point spacing",),
        ),
        # Structural changes require a fresh run.
        (
            _RELAX_PARAM,
            _edit(_CELL, "H:mu 0.1 0.2 0.3 SPIN=1", "H:mu 0.1 0.25 0.3 SPIN=1"),
            ("atomic positions",),
        ),
        (
            _RELAX_PARAM,
            _edit(_CELL, "H:mu 0.1 0.2 0.3 SPIN=1", "H:mu 0.1 0.2 0.3 SPIN=-1"),
            ("initial spins",),
        ),
        (_RELAX_PARAM, _edit(_CELL, "0 0 5", "0 0 5.5"), ("lattice",)),
        (_RELAX_PARAM, _edit(_CELL, "0 0 5", "0 0 5.000"), ()),
    ],
    ids=[
        "geometry-iterations",
        "added-with-a-value",
        "smearing",
        "cell-constraint",
        "cutoff-and-grid",
        "removed",
        "untested",
        "unknown",
        "functional",
        "formatting-units-aliases",
        "grid-to-spacing",
        "positions",
        "spins",
        "lattice",
        "lattice-formatting",
    ],
)
def test_a_relaxation_continues_only_with_permitted_changes(
    param: str, cell: str, expected: tuple[str, ...]
) -> None:
    assert settings_kept_from_checkpoint(_relaxation(), _relaxation(cell, param)) == expected


@pytest.mark.parametrize(
    ("param", "expected"),
    [
        (_edit(_PHONON_PARAM, "MAX_SCF_CYCLES : 30", "MAX_SCF_CYCLES : 60"), ()),
        (
            _PHONON_PARAM
            + "MIX_CHARGE_AMP : 0.3\nMIX_HISTORY_LENGTH : 12\nMIXING_SCHEME : BROYDEN\n",
            (),
        ),
        # Only relaxation jobs permit changes to smearing.
        (
            _edit(_PHONON_PARAM, "SMEARING_WIDTH : 0.1 eV", "SMEARING_WIDTH : 0.2 eV"),
            ("smearing width",),
        ),
        (_edit(_PHONON_PARAM, "MAX_SCF_CYCLES : 30\n", ""), ("maximum SCF cycles",)),
        (_PHONON_PARAM + "NUM_FARMS : 4\n", ("task farms",)),
    ],
    ids=["scf-cycles", "mixing", "smearing", "removed", "task-farms"],
)
def test_a_phonon_job_continues_only_with_scf_cycles_and_mixing(
    param: str, expected: tuple[str, ...]
) -> None:
    old = JobInputTexts(cell=_CELL, param=_PHONON_PARAM)

    assert settings_kept_from_checkpoint(old, JobInputTexts(cell=_CELL, param=param)) == expected


def test_a_run_of_another_task_permits_no_change() -> None:
    old = JobInputTexts(cell=_CELL, param="TASK : SINGLEPOINT\nMAX_SCF_CYCLES : 30\n")
    new = JobInputTexts(cell=_CELL, param="TASK : SINGLEPOINT\nMAX_SCF_CYCLES : 60\n")

    assert settings_kept_from_checkpoint(old, new) == ("maximum SCF cycles",)
    assert settings_kept_from_checkpoint(old, old) == ()


@pytest.mark.parametrize(
    ("file", "keyword", "expected"),
    [
        ("param", "cut_off_energy", "cutoff energy"),
        ("param", "XC_FUNCTIONAL", "functional"),
        ("param", "geom_force_tol", "geometry force tolerance"),
        ("param", "not_a_keyword", "not a keyword"),
    ],
)
def test_setting_name_uses_the_users_words(file: str, keyword: str, expected: str) -> None:
    assert setting_name(file, keyword) == expected
