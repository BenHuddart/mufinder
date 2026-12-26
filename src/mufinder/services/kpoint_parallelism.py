"""How many k-points a job's initial SCF uses, and process counts that share them evenly.

MuFinder estimates load balance from the k-point and task-farm counts.
:func:`initial_scf_kpoints` works out, without running CASTEP, how
many k-points CASTEP uses in a job's initial SCF from the ``.cell`` and
``.param`` text that will be written for it. :func:`balanced_process_counts`
lists the process counts that suit every job of a submission at once.

The count follows rules that reproduced CASTEP dry runs of synthetic cells:

- ``KPOINTS_LIST`` gives its length, with no reduction;
- ``KPOINT_MP_GRID``, or ``KPOINT_MP_SPACING`` in 1/Å through
  :func:`~mufinder.science.kpoint_grids.grid_from_spacing`, gives a
  Monkhorst-Pack grid, reduced by
  :func:`~mufinder.science.kpoint_grids.irreducible_kpoint_count`;
- without ``SYMMETRY_GENERATE`` only time reversal reduces it;
- with ``SYMMETRY_GENERATE`` spglib's operations at
  :data:`~mufinder.science.spglib_compat.SYMMETRY_TOLERANCE_ANG` reduce it too,
  with atoms told apart by their full species label (``H`` and ``H:mu`` differ)
  and, when the run is spin-polarised, by their ``SPIN=`` value.

Anything these rules do not model gives no count, with a short reason
(:class:`InitialKpoints`): non-collinear spins, spin-orbit coupling, a
``SYMMETRY_TOL`` other than 0.001 Å, a k-point or symmetry entry other than
those above (``KPOINT_MP_OFFSET``, ``SYMMETRY_OPS`` …), a cell entry not known
to leave CASTEP's symmetry alone when symmetry is generated, ``SPIN=`` values
on ``POSITIONS_ABS`` rows, no k-point specification, a species not written as
its element symbol (optionally with a ``:`` tag), a symmetry search that fails, or inputs that cannot be read (any error
while counting gives that reason). The count is a hint for choosing processes and never blocks anything.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
import math
import re

import numpy as np

from mufinder.castep_io import CellParseError, parse_cell_text, parse_param_assignments
from mufinder.castep_io.input_diff import split_input_sections
from mufinder.castep_io.param_parser import run_is_spin_polarized
from mufinder.castep_io.schema import keyword_catalog_revision
from mufinder.castep_io.types import ValueWithUnit
from mufinder.domain.text import plural
from mufinder.science.kpoint_grids import (
    MAX_COUNTED_GRID_POINTS,
    grid_from_spacing,
    irreducible_kpoint_count,
)
from mufinder.science.spglib_compat import (
    SYMMETRY_TOLERANCE_ANG,
    species_element_symbol,
    symmetry_operations,
)


#: How many multiples of the farm count are offered when no job has a k-point count.
FARM_ONLY_CHOICES = 8


@dataclass(frozen=True, slots=True)
class InitialKpoints:
    """The k-points of one job's initial SCF, or why there is no count.

    ``count`` is ``None`` when the inputs hold something the count does not
    model; ``reason`` then says what, as a phrase that completes "No k-point
    count: …".
    """

    count: int | None
    reason: str = ""

    @property
    def known(self) -> bool:
        return self.count is not None


@dataclass(frozen=True, slots=True)
class JobKpoints:
    """One job's initial-SCF k-point count and its CASTEP task-farm count."""

    kpoints: int
    farms: int = 1


#: The cell entries the count reads.
_MODELLED_CELL_ENTRIES = frozenset(
    {
        "lattice_cart",
        "lattice_abc",
        "positions_frac",
        "positions_abs",
        "kpoint_mp_grid",
        "kpoint_mp_spacing",
        "kpoints_list",
        "symmetry_generate",
        "symmetry_tol",
    }
)

#: Cell entries that leave CASTEP's generated symmetry, and so the count, as it
#: is: each was observed to in a CASTEP dry run, or names per-species data that
#: the species labels already tell apart.
_SYMMETRY_NEUTRAL_CELL_ENTRIES = frozenset(
    {
        "species_pot",
        "species_mass",
        "species_gamma",
        "hubbard_u",
        "fix_all_cell",
        "fix_com",
        "cell_constraints",
        "ionic_constraints",
        "positions_frac_product",
        "positions_abs_product",
        "positions_frac_intermediate",
        "positions_abs_intermediate",
    }
)

#: Prefixes of the k-point sets of other tasks (phonons, band structures …),
#: which the initial SCF does not use.
_OTHER_TASK_KPOINT_PREFIXES = (
    "phonon_",
    "bs_",
    "spectral_",
    "optics_",
    "magres_",
    "supercell_",
    "elnes_",
)

_SPACING_UNITS = frozenset({"1/ang"})
_LENGTH_UNITS = frozenset({"ang"})
_COLLINEAR_SPIN_TREATMENTS = frozenset({"none", "scalar"})
_FALSE_WORDS = frozenset({"false", "f", ".false.", "0"})
#: A ``SPIN=`` assignment on a position row.
_SPIN_ASSIGNMENT = re.compile(r"\bspin\s*=", re.IGNORECASE)


def initial_scf_kpoints(cell_text: str, param_text: str) -> InitialKpoints:
    """Return the k-points CASTEP uses in the initial SCF of a job with these inputs.

    ``cell_text`` and ``param_text`` are the ``.cell`` and ``.param`` files as
    they will be written. Results are cached on the two texts, so a batch of
    jobs with the same inputs counts once. See the module docstring for the
    rules and for what gives no count.
    """

    return _initial_scf_kpoints(str(cell_text), str(param_text), keyword_catalog_revision())


@lru_cache(maxsize=256)
def _initial_scf_kpoints(cell_text: str, param_text: str, catalog_revision: int) -> InitialKpoints:
    """Count once per inputs and keyword catalog: a catalog installed since may read the cell."""

    del catalog_revision
    try:
        return _count(cell_text, param_text)
    except Exception:  # noqa: BLE001 - a hint never stops a submission
        return _unavailable("the inputs could not be read")


def _count(cell_text: str, param_text: str) -> InitialKpoints:
    param_sections = split_input_sections(param_text, "param")
    spin_treatment = param_sections.scalars.get("spin_treatment")
    if spin_treatment is not None and spin_treatment.strip().lower() not in (
        _COLLINEAR_SPIN_TREATMENTS
    ):
        return _unavailable("the spins are non-collinear")
    if "spin_orbit_coupling" in param_sections.scalars:
        spin_orbit = parse_param_assignments(param_text, strict=False).get("spin_orbit_coupling")
        if spin_orbit is not False:
            return _unavailable("spin-orbit coupling is on")

    # Read before the cell is parsed, which refuses entries the keyword catalog lacks.
    cell_sections = split_input_sections(cell_text, "cell")
    entries = [*cell_sections.scalars, *cell_sections.blocks]
    for name in entries:
        if name not in _MODELLED_CELL_ENTRIES and name.startswith(("kpoint", "symmetry")):
            return _unavailable(f"the cell sets {name.upper()}")
    tolerance = cell_sections.scalars.get("symmetry_tol")
    if tolerance is not None and not _is_default_symmetry_tolerance(tolerance):
        return _unavailable(f"SYMMETRY_TOL is not {SYMMETRY_TOLERANCE_ANG:g} Å")
    generate = cell_sections.scalars.get("symmetry_generate")
    if generate is not None and generate.strip().lower() not in _FALSE_WORDS:
        for name in entries:
            if (
                name not in _MODELLED_CELL_ENTRIES
                and name not in _SYMMETRY_NEUTRAL_CELL_ENTRIES
                and not _is_other_task_kpoint_entry(name)
            ):
                return _unavailable(f"the cell sets {name.upper()} with SYMMETRY_GENERATE")

    # The cell parser keeps ``SPIN=`` only on fractional positions.
    if any(_SPIN_ASSIGNMENT.search(line) for line in cell_sections.blocks.get("positions_abs", ())):
        return _unavailable("the cell sets spins in POSITIONS_ABS")

    try:
        parsed = parse_cell_text(cell_text)
    except (CellParseError, ValueError):
        return _unavailable("the cell could not be read")
    cell = parsed.cell_file

    # Atoms are told apart by label, so only the spelling MuFinder writes is
    # counted: the element symbol, optionally followed by ``:`` and a tag.
    unwritten = [label for label in parsed.species if not _is_element_symbol_label(str(label))]
    if unwritten:
        return _unavailable(f"species '{unwritten[0]}' is not an element symbol")

    if cell.kpoints_list:
        return InitialKpoints(count=len(cell.kpoints_list))
    if cell.kpoint_mp_grid is not None:
        grid = tuple(int(value) for value in cell.kpoint_mp_grid)
    elif cell.kpoint_mp_spacing is not None:
        spacing = _spacing_inverse_angstrom(cell.kpoint_mp_spacing)
        if spacing is None:
            return _unavailable("KPOINT_MP_SPACING is not in Å⁻¹")
        try:
            grid = grid_from_spacing(parsed.lattice_vectors, spacing)
        except ValueError:
            return _unavailable("the k-point spacing could not be read")
    else:
        return _unavailable("the cell sets no k-point grid, spacing or list")
    if math.prod(grid) > MAX_COUNTED_GRID_POINTS:
        return _unavailable("the k-point grid is too dense to count")

    rotations: Sequence[np.ndarray] = ()
    if cell.symmetry_generate:
        found = _symmetry_rotations(parsed, param_text)
        if found is None:
            return _unavailable("the cell's symmetry could not be found")
        rotations = found
    try:
        return InitialKpoints(count=irreducible_kpoint_count(grid, rotations))
    except ValueError:
        return _unavailable("the cell's symmetry could not be used")


def _is_element_symbol_label(label: str) -> bool:
    symbol = species_element_symbol(label)
    return symbol is not None and (label == symbol or label.startswith(f"{symbol}:"))


def _unavailable(reason: str) -> InitialKpoints:
    return InitialKpoints(count=None, reason=reason)


def _is_other_task_kpoint_entry(name: str) -> bool:
    return name.startswith(_OTHER_TASK_KPOINT_PREFIXES) and "kpoint" in name


def _is_default_symmetry_tolerance(text: str) -> bool:
    """Return whether a ``SYMMETRY_TOL`` value is the 0.001 Å the count uses."""

    words = text.split()
    if not words or len(words) > 2:
        return False
    try:
        value = float(words[0].lower().replace("d", "e"))
    except ValueError:
        return False
    unit = words[1].lower() if len(words) == 2 else "ang"
    return unit in _LENGTH_UNITS and math.isclose(value, SYMMETRY_TOLERANCE_ANG, rel_tol=1e-9)


def _spacing_inverse_angstrom(value: float | ValueWithUnit) -> float | None:
    """Return a ``KPOINT_MP_SPACING`` in 1/Å, or ``None`` for a unit the count does not convert."""

    if isinstance(value, ValueWithUnit):
        if str(value.unit).strip().lower() not in _SPACING_UNITS:
            return None
        value = value.value  # type: ignore[assignment]
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _symmetry_rotations(parsed, param_text: str) -> Sequence[np.ndarray] | None:
    """Return the rotations CASTEP generates for the cell, or ``None`` when spglib finds none.

    Atoms are the same species only when their full labels match and, for a
    spin-polarised run, their ``SPIN=`` values too.
    """

    spins = parsed.atomic_spins
    try:
        assignments = parse_param_assignments(param_text, strict=False)
    except ValueError:
        assignments = {}
    spin_polarised = run_is_spin_polarized(assignments, spins)
    identities: dict[tuple[str, float], int] = {}
    numbers = [
        identities.setdefault(
            (
                str(label),
                round(float(spins[index]), 6)
                if spin_polarised and spins is not None and index < len(spins)
                else 0.0,
            ),
            len(identities) + 1,
        )
        for index, label in enumerate(parsed.species)
    ]
    operations = symmetry_operations(
        (
            np.asarray(parsed.lattice_vectors, dtype=float),
            np.asarray(parsed.fractional_positions, dtype=float).reshape(-1, 3),
            np.asarray(numbers, dtype=int),
        ),
        symprec=SYMMETRY_TOLERANCE_ANG,
    )
    if operations is None or len(operations[0]) == 0:
        return None
    return list(operations[0])


def is_balanced(total: int, job: JobKpoints) -> bool:
    """Return whether ``total`` processes share ``job``'s k-points evenly.

    The processes must divide evenly into the job's farms, and the processes of
    each farm must divide its k-point count or be a whole multiple of it.
    """

    farms = max(1, int(job.farms))
    total = int(total)
    if total < farms or total % farms:
        return False
    per_farm = total // farms
    kpoints = int(job.kpoints)
    return kpoints % per_farm == 0 or per_farm % kpoints == 0


def balanced_process_counts(
    jobs: Iterable[JobKpoints], *, maximum: int, farms: Iterable[int] = ()
) -> tuple[int, ...]:
    """Return the process counts balanced for every job, smallest first.

    ``farms`` are the farm counts of every job in the batch, counted or not: a
    total must also divide evenly into each of them, so a job with no k-point
    count still rules out the totals its farms cannot use. The list stops at
    four times the largest k-point count times its farms, or at ``maximum``,
    whichever is smaller. With no k-point count at all it is the first
    ``FARM_ONLY_CHOICES`` totals that divide evenly into every job's farms, and
    empty when no job is farmed.
    """

    known = [job for job in jobs if int(job.kpoints) > 0]
    farm_counts = {int(count) for count in farms if int(count) > 1}
    if not known:
        if not farm_counts:
            return ()
        step = math.lcm(*farm_counts)
        return tuple(range(step, min(step * FARM_ONLY_CHOICES, int(maximum)) + 1, step))
    limit = min(4 * max(int(job.kpoints) * max(1, int(job.farms)) for job in known), int(maximum))
    return tuple(
        total
        for total in range(1, limit + 1)
        if all(is_balanced(total, job) for job in known)
        and all(total % count == 0 for count in farm_counts)
    )


def core_split_text(total: int, *, farms: int | None, kpoints: int | None) -> str:
    """Describe how balanced ``total`` cores divide: ``4 farms × 6 cores, 1 k-point per core``.

    ``farms`` and ``kpoints`` are the counts every job shares, or ``None`` when
    the jobs differ or a count is unknown; that part is then left out, as the
    farms are for a job without farming. With different farm counts no one
    division holds for every job, so the text is empty.
    """

    if farms is None:
        return ""
    farms = max(1, int(farms))
    per_farm = int(total) // farms
    parts = [f"{farms} farms × {plural(per_farm, 'core')}"] if farms > 1 else []
    if kpoints is not None:
        if kpoints >= per_farm:
            parts.append(f"{plural(kpoints // per_farm, 'k-point')} per core")
        else:
            parts.append(f"{plural(per_farm // kpoints, 'core')} per k-point")
    return ", ".join(parts)


def clear_initial_scf_kpoints_cache() -> None:
    """Forget every cached :func:`initial_scf_kpoints` result."""

    _initial_scf_kpoints.cache_clear()


__all__ = [
    "InitialKpoints",
    "JobKpoints",
    "balanced_process_counts",
    "clear_initial_scf_kpoints_cache",
    "core_split_text",
    "initial_scf_kpoints",
    "is_balanced",
]
