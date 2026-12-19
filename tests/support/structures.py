"""Host-structure factory shared by the app, science, services and workflow tests.

``host_structure`` builds a :class:`~mufinder.domain.models.Structure` from a
lattice, species and fractional positions. Every call returns fresh lists and a
deep copy of ``properties``, so a test that mutates its structure cannot leak
into another test, even when a module binds its own values once with
``functools.partial``. The presets cover the hosts many modules share.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
from datetime import datetime
from typing import Any

import numpy as np

from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.models import CalculationDefinition, CalculationRun, Job, Result, Structure
from mufinder.science.ase_bridge import is_muon_label

Vector = Sequence[float]

#: Two-atom basis with the second atom at the body centre.
BODY_CENTRE: tuple[Vector, ...] = ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5))
#: Two-atom basis with the second atom a quarter of the way along the diagonal.
QUARTER_DIAGONAL: tuple[Vector, ...] = ((0.0, 0.0, 0.0), (0.25, 0.25, 0.25))


def cubic_lattice(a: float) -> list[list[float]]:
    """Lattice vectors of a cube with edge ``a`` (Å)."""

    return [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]


def host_structure(
    *,
    label: str = "Host",
    lattice: float | Sequence[Vector] = 5.0,
    species: Sequence[str] = ("Si", "Si"),
    positions: Sequence[Vector] = BODY_CENTRE,
    properties: Mapping[str, Any] | None = None,
    **fields: Any,
) -> Structure:
    """Build a host structure; the defaults are two Si atoms in a 5 Å cube.

    ``lattice`` is either a cubic edge length or explicit lattice vectors.
    ``fields`` passes any other ``Structure`` field (``id``, ``origin``,
    ``source_file``, ``parent_structure_id``) through unchanged.
    """

    if len(species) != len(positions):
        raise ValueError(f"{len(species)} species but {len(positions)} positions")
    if isinstance(lattice, (int, float)):
        lattice_vectors = cubic_lattice(lattice)
    else:
        lattice_vectors = [list(vector) for vector in lattice]
    return Structure(
        label=label,
        lattice_vectors=lattice_vectors,
        species=list(species),
        fractional_positions=[list(position) for position in positions],
        properties={} if properties is None else copy.deepcopy(dict(properties)),
        **fields,
    )


def si_pair_host(
    a: float = 4.0,
    *,
    label: str = "Si",
    positions: Sequence[Vector] = QUARTER_DIAGONAL,
    **overrides: Any,
) -> Structure:
    """Two Si atoms in an ``a`` Å cube, the second on the quarter diagonal."""

    return host_structure(label=label, lattice=a, positions=positions, **overrides)


def relaxation_import_host(lattice: Sequence[Vector]) -> Structure:
    """The single Si atom at the origin used by the relaxation import fixtures."""

    return host_structure(
        lattice=lattice, species=("Si",), positions=((0.0, 0.0, 0.0),), origin="imported"
    )


def silicon_oxide_host(**overrides: Any) -> Structure:
    """Three-atom O-Si-O host in a 10 Å cube."""

    values: dict[str, Any] = {
        "lattice": 10.0,
        "species": ("O", "Si", "O"),
        "positions": ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5), (0.25, 0.25, 0.25)),
    }
    values.update(overrides)
    return host_structure(**values)


def hydrogen_host(a: float = 2.0, *, label: str = "H host", **overrides: Any) -> Structure:
    """A single H atom at the origin of an ``a`` Å cube."""

    return host_structure(
        label=label,
        lattice=a,
        species=("H",),
        positions=((0.0, 0.0, 0.0),),
        **overrides,
    )


def fcc_cu_host(a: float = 3.615, *, label: str = "Cu", **overrides: Any) -> Structure:
    """Conventional 4-atom fcc Cu cell with lattice parameter ``a`` Å."""

    return host_structure(
        label=label,
        lattice=a,
        species=("Cu", "Cu", "Cu", "Cu"),
        positions=((0.0, 0.0, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0)),
        **overrides,
    )


def magnetic_silicon_oxide_host(**overrides: Any) -> Structure:
    """Si and O in a 5 x 6 x 7 Å box with spins ``[1.0, -1.5]`` and ``k = (0, 0, 1/4)``."""

    values: dict[str, Any] = {
        "lattice": [[5.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 7.0]],
        "species": ("Si", "O"),
        "positions": ((0.0, 0.0, 0.0), (0.25, 0.5, 0.75)),
        "source_file": "imports/host.cif",
        "properties": {
            "pbc": [True, True, True],
            "atomic_spins": [1.0, -1.5],
            "propagation_vector": [0.0, 0.0, 0.25],
        },
    }
    values.update(overrides)
    return host_structure(**values)


def hexagonal_magnesium_oxide_host(**overrides: Any) -> Structure:
    """Mg and O in a hexagonal cell (a = 4.2 Å, c = 6.8 Å, gamma = 120°)."""

    a = 4.2
    c = 6.8
    values: dict[str, Any] = {
        "label": "Hex",
        "lattice": [[a, 0.0, 0.0], [-0.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0], [0.0, 0.0, c]],
        "species": ("Mg", "O"),
        "positions": ((0.0, 0.0, 0.0), (1.0 / 3.0, 2.0 / 3.0, 0.25)),
        "source_file": "imports/hex.cif",
        "properties": {"pbc": [True, True, True]},
    }
    values.update(overrides)
    return host_structure(**values)


def relaxed_muon_supercell(
    host: Structure,
    repeats: Sequence[int],
    muon_position: Vector,
    displacements: Mapping[tuple[float, float, float], Vector] | None = None,
    *,
    label: str = "Relaxed muon supercell",
) -> Structure:
    """A diagonal ``repeats`` supercell of ``host`` with an ``H:mu`` and displaced host atoms.

    ``muon_position`` is in host fractional coordinates. ``displacements`` maps a
    host-frame fractional site, taken modulo the supercell, to a Cartesian
    displacement in Å. Atoms are listed cell by cell, then in host order, and
    the muon comes last.
    """

    counts = [int(value) for value in repeats]
    lattice = [
        [float(value) * counts[row] for value in host.lattice_vectors[row]] for row in range(3)
    ]
    moves = {
        tuple(
            round(float(value) % counts[axis], 6) for axis, value in enumerate(site)
        ): displacement
        for site, displacement in (displacements or {}).items()
    }
    species: list[str] = []
    positions: list[list[float]] = []
    for i in range(counts[0]):
        for j in range(counts[1]):
            for k in range(counts[2]):
                for symbol, position in zip(host.species, host.fractional_positions):
                    unit = [float(position[0]) + i, float(position[1]) + j, float(position[2]) + k]
                    key = tuple(round(value % counts[axis], 6) for axis, value in enumerate(unit))
                    shift = moves.get(key, (0.0, 0.0, 0.0))
                    cartesian = [
                        sum(
                            unit[axis] * float(host.lattice_vectors[axis][column])
                            for axis in range(3)
                        )
                        + shift[column]
                        for column in range(3)
                    ]
                    species.append(str(symbol))
                    positions.append(_fractional_in(lattice, cartesian))
    species.append("H:mu")
    positions.append([float(muon_position[axis]) / counts[axis] for axis in range(3)])
    return Structure(
        label=label,
        lattice_vectors=lattice,
        species=species,
        fractional_positions=positions,
        parent_structure_id=host.id,
    )


def rigidly_drifted(structure: Structure, drift_ang: Vector) -> Structure:
    """``structure`` with every atom, its muon included, moved by ``drift_ang`` (Cartesian, Å).

    A relaxation can leave the whole host lattice translated against the pristine
    host; this builds such a cell. Positions are wrapped into the cell.
    """

    lattice = np.asarray(structure.lattice_vectors, dtype=float)
    shift = np.asarray(drift_ang, dtype=float) @ np.linalg.inv(lattice)
    return Structure(
        label=structure.label,
        lattice_vectors=[list(row) for row in structure.lattice_vectors],
        species=list(structure.species),
        fractional_positions=[
            [float(value) for value in np.mod(np.asarray(position, dtype=float) + shift, 1.0)]
            for position in structure.fractional_positions
        ],
        parent_structure_id=structure.parent_structure_id,
        properties=copy.deepcopy(structure.properties),
    )


def host_operation_image(
    structure: Structure,
    repeats: Sequence[int],
    rotation: np.ndarray,
    translation: Vector,
) -> Structure:
    """A diagonal ``repeats`` supercell moved by one host operation, every atom with it.

    ``rotation`` and ``translation`` act on host fractional coordinates; each
    supercell position ``f`` goes to ``(rotation @ (f * repeats) + translation) /
    repeats``, wrapped into the cell. Atoms keep their order.
    """

    counts = np.asarray([float(value) for value in repeats])
    positions = np.asarray(structure.fractional_positions, dtype=float) * counts
    moved = (positions @ np.asarray(rotation, dtype=float).T + np.asarray(translation)) / counts
    return Structure(
        label=structure.label,
        lattice_vectors=[list(row) for row in structure.lattice_vectors],
        species=list(structure.species),
        fractional_positions=[[float(v) for v in row] for row in np.mod(moved, 1.0)],
        parent_structure_id=structure.parent_structure_id,
        properties=copy.deepcopy(structure.properties),
    )


#: A threefold rotation about c of :func:`hexagonal_magnesium_oxide_host` (P3m1).
HEXAGONAL_THREEFOLD = np.array([[0, -1, 0], [1, -1, 0], [0, 0, 1]], dtype=float)
HEXAGONAL_REPEATS = (3, 3, 2)


def hexagonal_cell_relaxed_everywhere() -> tuple[Structure, Structure]:
    """The hexagonal host and a 3×3×2 cell whose muon, at a general site, moved every ion.

    Each ion moves away from the muon by ``0.12 exp(-(r - r_nearest) / 2.5 Å)``, so
    no ion is left at its pristine site.
    """

    host = hexagonal_magnesium_oxide_host()
    cell = relaxed_muon_supercell(
        host, HEXAGONAL_REPEATS, (2.0 / 3.0 + 0.11, 1.0 / 3.0 + 0.05, 0.31)
    )
    return host, pushed_from_muon(cell, nearest_ang=0.12, decay_ang=2.5, least_ang=0.0)


def pushed_from_muon(
    structure: Structure,
    *,
    nearest_ang: float = 0.2,
    decay_ang: float = 1.0,
    least_ang: float = 0.05,
) -> Structure:
    """``structure`` with the host ions near its muon pushed radially away from it.

    The nearest ion moves ``nearest_ang``; farther ions move less, by
    ``exp(-(r - r_nearest) / decay_ang)``, and ions that would move less than
    ``least_ang`` stay put: the local relaxation a muon leaves in a relaxed cell.
    """

    lattice = np.asarray(structure.lattice_vectors, dtype=float)
    positions = np.asarray(structure.fractional_positions, dtype=float)
    muon_rows = [row for row, label in enumerate(structure.species) if is_muon_label(str(label))]
    (muon_row,) = muon_rows
    deltas = positions - positions[muon_row]
    deltas -= np.rint(deltas)
    vectors = deltas @ lattice
    distances = np.linalg.norm(vectors, axis=1)
    host_rows = [row for row in range(len(positions)) if row != muon_row]
    nearest = min(distances[host_rows])
    moved = positions.copy()
    for row in host_rows:
        amount = nearest_ang * np.exp(-(distances[row] - nearest) / decay_ang)
        if amount >= least_ang:
            moved[row] += (amount * vectors[row] / distances[row]) @ np.linalg.inv(lattice)
    return Structure(
        label=structure.label,
        lattice_vectors=[list(row) for row in structure.lattice_vectors],
        species=list(structure.species),
        fractional_positions=[[float(v) for v in row] for row in np.mod(moved, 1.0)],
        parent_structure_id=structure.parent_structure_id,
        properties=copy.deepcopy(structure.properties),
    )


def attach_pristine_relaxation_result(
    document: Any,
    structure: Structure,
    *,
    job: Job | None = None,
    status: JobStatus = JobStatus.COMPLETED,
    convergence_achieved: bool | None = True,
    created_at: datetime | None = None,
) -> tuple[CalculationRun, Result]:
    """Record a pristine-relaxation run and result deriving ``structure`` on ``document``."""

    run = CalculationRun(
        job_id=None if job is None else job.id,
        status=status,
        convergence_achieved=convergence_achieved,
    )
    result = Result(
        calculation_run_id=run.id,
        result_type="castep_pristine_relaxation",
        derived_structure_ids=[structure.id],
    )
    run.result_id = result.id
    if created_at is not None:
        result.created_at = created_at
    document.runs[run.id] = run
    document.results[result.id] = result
    return run, result


def add_relaxed_host(
    document: Any,
    row_label: str = "relax_1",
    *,
    host: Structure | None = None,
    prefix: str = "pristine_relax",
    created_at: datetime | None = None,
    lattice: float = 5.1,
) -> Structure:
    """Add a host relaxed by the Pristine Relaxation row ``row_label`` to ``document``.

    The host is the structure a completed, converged ``<prefix>_<row>`` job
    derived, so the Host Structure page's selector lists it as
    ``Relaxed — <row> (<date>)``, the date that of ``created_at`` (default:
    now). The job's definition takes ``host`` as its input structure, as the
    Pristine Relaxation page's does, or no input without one.
    """

    job = Job(
        label=f"{prefix}_{row_label}",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        calc_type="castep_pristine_relaxation",
    )
    document.jobs[job.id] = job
    definition = CalculationDefinition(
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        calc_type="castep_pristine_relaxation",
        input_structure_ids=[] if host is None else [host.id],
        parameters={"job_ids_by_label": {row_label: str(job.id)}},
    )
    document.calculations[definition.id] = definition
    relaxed = host_structure(
        label=f"{prefix}_{row_label} relaxed",
        lattice=lattice,
        origin="pristine_relaxation",
        properties={"source_job_id": str(job.id)},
    )
    document.structures[relaxed.id] = relaxed
    attach_pristine_relaxation_result(document, relaxed, created_at=created_at)
    return relaxed


def _fractional_in(lattice: Sequence[Vector], cartesian: Vector) -> list[float]:
    return [
        float(value) % 1.0
        for value in np.linalg.solve(np.asarray(lattice, dtype=float).T, cartesian)
    ]


def muon_host_document(service: Any, tmp_path: Any, *, lattice_vectors=None):
    """Create a project with a one-atom Si host structure and set it active."""

    document = service.create_project(tmp_path / "p.mufinder", "P")
    cubic = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]
    host = Structure(
        label="Host",
        lattice_vectors=[list(row) for row in lattice_vectors] if lattice_vectors else cubic,
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(document, host)
    document.project.host_structure_id = host.id
    return document, host
