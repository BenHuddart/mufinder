"""Utilities for parsing CASTEP ``.castep`` output files."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import hypot, isfinite, sqrt
from pathlib import Path
import re
from typing import Literal

from mufinder.castep_io.stoppable_read import (
    StopCheck,
    ask_every_run,
    checked_lines,
    finditer,
    line_runs,
    next_line_index,
    read_text,
    search,
    split_lines,
)
from mufinder.castep_io.types import ValueWithUnit
from mufinder.domain.constants import (
    BOHR_RADIUS_ANGSTROM,
    ELEMENTARY_CHARGE_C,
    HARTREE_EV,
    METRES_PER_ANGSTROM,
    MEV_PER_EV,
)


#: Resolution of the force and stress tables CASTEP writes to ``.castep``, in
#: its default units (``FORCE_UNIT : EV/ANG``, ``PRESSURE_UNIT : GPA``). CASTEP
#: 26.11 prints each force component to five decimal places and each stress
#: component to six. Differences finer than these cannot be read back from the
#: output.
CASTEP_FORCE_PRINT_RESOLUTION_EV_ANG = 1e-5
CASTEP_STRESS_PRINT_RESOLUTION_GPA = 1e-6

_FLOAT_RE = r"[-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?"
_ENERGY_PATTERNS = (
    re.compile(rf"Total\s+energy[^\n=]*=\s*({_FLOAT_RE})\s*eV", re.IGNORECASE),
    re.compile(rf"Final\s+free\s+energy[^\n=]*=\s*({_FLOAT_RE})\s*eV", re.IGNORECASE),
    re.compile(rf"Final\s+energy[^\n=]*=\s*({_FLOAT_RE})\s*eV", re.IGNORECASE),
    re.compile(rf"NB\s+est\.\s+0K\s+energy[^\n=]*=\s*({_FLOAT_RE})\s*eV", re.IGNORECASE),
    re.compile(
        rf"NB\s+dispersion\s+corrected\s+est\.\s+0K\s+energy[^\n=]*=\s*({_FLOAT_RE})\s*eV",
        re.IGNORECASE,
    ),
    re.compile(
        rf"Total\s+energy\s+corrected\s+for\s+finite\s+basis\s+set[^\n=]*=\s*({_FLOAT_RE})\s*eV",
        re.IGNORECASE,
    ),
)
_ENTHALPY_PATTERNS = (
    re.compile(rf"Final\s+enthalpy[^\n=]*=\s*({_FLOAT_RE})\s*eV", re.IGNORECASE),
    re.compile(rf"Enthalpy[^\n=]*=\s*({_FLOAT_RE})\s*eV", re.IGNORECASE),
)
_MAX_FORCE_PATTERNS = (
    re.compile(rf"max\s+force(?:\s*/\s*atom)?[^\n:=]*[:=]\s*({_FLOAT_RE})", re.IGNORECASE),
    re.compile(rf"maximum\s+force[^\n:=]*[:=]\s*({_FLOAT_RE})", re.IGNORECASE),
)
_GEOM_SUCCESS_RE = re.compile(r"Geometry\s+optimization\s+completed\s+successfully", re.IGNORECASE)
_GEOM_FAILURE_RE = re.compile(r"Geometry\s+optimization\s+failed", re.IGNORECASE)
_NEB_CLIMBING_IMAGE_RE = re.compile(r"^\s*Using\s+climbing\s+image\s*:\s*(\d+)\s*$", re.IGNORECASE)
_NEB_CONVERGED_RE = re.compile(
    r"^\s*Convergence\s+achieved\s+in\s+\d+\s+iterations?\b", re.IGNORECASE
)
_FAILURE_MARKERS = (
    re.compile(r"\bERROR\b", re.IGNORECASE),
    re.compile(r"\bFAILED\b", re.IGNORECASE),
    re.compile(r"did\s+not\s+converge", re.IGNORECASE),
    re.compile(r"\bpanic\b", re.IGNORECASE),
)
_WARNING_RE = re.compile(r"\bWARNING\b", re.IGNORECASE)
_EXCLAMATION_RULE_RE = re.compile(r"^!{10,}$")
_WARNING_BOX_RULE_RE = re.compile(r"^\?{10,}$")
# A row of a box with side borders ("? text ?"), and one holding nothing else.
_WARNING_BOX_ROW_RE = re.compile(r"^\?.*\?$")
_WARNING_BOX_PADDING_RE = re.compile(r"^\?\s+\?$")
_WARNING_BOX_HEADING_RE = re.compile(r"^Warning\s+in\s+\S+", re.IGNORECASE)
_SCF_RE = re.compile(r"\bSCF(?:\s+cycle|\s+iteration)?\s*[:#=]?\s*(\d+)\b", re.IGNORECASE)
_WALL_SECONDS_RE = re.compile(
    rf"(?:Total\s+time|Wall\s+time)[^\n=]*=\s*({_FLOAT_RE})\s*s(?:ec(?:onds?)?)?", re.IGNORECASE
)
_WALL_HMS_RE = re.compile(
    r"(?:Total\s+time|Wall\s+time)[^\n]*?([0-9]{1,2}):([0-9]{2}):([0-9]{2}(?:\.\d+)?)",
    re.IGNORECASE,
)
_SPECIES_TOKEN_RE = r"[A-Za-z][A-Za-z0-9_]*(?::[A-Za-z0-9_.+-]+)?"
_FORCE_COMPONENT_RE = rf"({_FLOAT_RE})(?:\s*(\(cons'd\)))?"
_FORCE_BLOCK_HEADER_RE = re.compile(r"\**.*\bForces\b\s*\**", re.IGNORECASE)
_UNCONSTRAINED_TOTAL_FORCE_MODIFIERS = frozenset(
    {
        "unconstrained",
        "total",
        "symmetrised",
        "symmetrized",
        "unsymmetrised",
        "unsymmetrized",
    }
)
_CONSTRAINED_TOTAL_FORCE_MODIFIERS = frozenset(
    {
        "constrained",
        "total",
        "symmetrised",
        "symmetrized",
        "unsymmetrised",
        "unsymmetrized",
    }
)
_TRAILING_HEADER_UNIT_RE = re.compile(r"\s*\(([^)]+)\)\s*$")
_PERTURBATION_BOUNDARY_RE = re.compile(
    r"^\s*(?:[*+=|-]+\s*)?(?:"
    r"(?:(?:Starting|Running|Calculating|Finite[- ]displacement|Phonon)\s+)?Perturbation\b"
    r"|Parallel\s+strategy\s+changed\s+for\s+perturbation\b"
    r"|Finite[- ]displacement\s+phonon\s+requirements\b"
    r")",
    re.IGNORECASE,
)
_PHONON_SUMMARY_BOUNDARY_RE = re.compile(
    r"^\s*(?:[*+=|-]+\s*)?(?:"
    r"Vibrational\s+Frequencies\b"
    r"|(?:(?:Calculating|Computing|Building|Constructing|Diagonalising|Diagonalizing)\s+)?Dynamical\s+Matrix\b"
    r"|Force\s+Constants(?:\s+Matrix)?\b"
    r"|(?:(?:Starting|Running|Calculating|Computing|Finite[- ]displacement)\s+)?Phonon"
    r"(?:\s+(?:Calculation|Parameters|Frequencies|Dispersion|Eigenvectors|Supercell|DOS|Summary)\b|s\b)"
    r")",
    re.IGNORECASE,
)
_FORCE_LINE_RE = re.compile(
    rf"^\s*(?:(\d+)\s+)?({_SPECIES_TOKEN_RE})\s+"
    rf"{_FORCE_COMPONENT_RE}\s+{_FORCE_COMPONENT_RE}\s+{_FORCE_COMPONENT_RE}\s*$",
    re.IGNORECASE,
)
_ASE_FORCE_LINE_RE = re.compile(
    rf"^\s*\*\s*({_SPECIES_TOKEN_RE})\s+(\d+)\s+"
    rf"{_FORCE_COMPONENT_RE}\s+{_FORCE_COMPONENT_RE}\s+{_FORCE_COMPONENT_RE}\s*\*\s*$",
    re.IGNORECASE,
)
_GEOM_STEP_START_RE = re.compile(
    r"^\s*(?:(?:BFGS|LBFGS|TPSD|DI)\s*:\s*(?:starting|improving)\s+iteration\b"
    r"|Starting\s+(?:BFGS|LBFGS|TPSD|DI)\s+iteration\b)",
    re.IGNORECASE,
)
_GEOM_STEP_FINISHED_RE = re.compile(
    rf"^\s*(?P<method>BFGS|LBFGS|TPSD|DI):\s+finished\s+iteration\s+(?P<iteration>\d+)\s+"
    rf"with\s+(?:enthalpy|energy)\s*=\s*(?P<enthalpy>{_FLOAT_RE})\s*(?P<unit>\S+)?",
    re.IGNORECASE,
)
_FINAL_CONFIG_RE = re.compile(r"\bFinal\s+Configuration\b", re.IGNORECASE)
_SCF_SUMMARY_START_RE = re.compile(r"^\s*Final\s+energy\b", re.IGNORECASE)
_SCF_STEP_BOUNDARY_RE = re.compile(
    r"^\s*SCF(?:\s+cycle|\s+iteration)?\s*[:#=]?\s*\d+\b",
    re.IGNORECASE,
)
_SCF_TABLE_ROW_RE = re.compile(r"^\s*(?:Initial|\d+)\s+.*<--\s*SCF\s*$", re.IGNORECASE)
_FORCE_UNIT_LINE_RE = re.compile(r"\bCartesian\s+components\s*\(([^)]+)\)", re.IGNORECASE)
_COMPONENTS_UNIT_LINE_RE = re.compile(r"\bcomponents\s*\(([^)]+)\)", re.IGNORECASE)
_HEADER_UNIT_RE = re.compile(r"\(([^)]+)\)")
_MUON_SPECIES = "H:mu"

_FORCE_UNIT_TO_EV_PER_A: dict[str, float] = {
    "ev/a": 1.0,
    "ev/ang": 1.0,
    "ev/angstrom": 1.0,
    "ev/å": 1.0,
    "mev/a": 1.0 / MEV_PER_EV,
    "mev/ang": 1.0 / MEV_PER_EV,
    "mev/angstrom": 1.0 / MEV_PER_EV,
    "ev/bohr": 1.0 / BOHR_RADIUS_ANGSTROM,
    "ev/a0": 1.0 / BOHR_RADIUS_ANGSTROM,
    "mev/bohr": 1.0 / (MEV_PER_EV * BOHR_RADIUS_ANGSTROM),
    "h/bohr": HARTREE_EV / BOHR_RADIUS_ANGSTROM,
    "ha/bohr": HARTREE_EV / BOHR_RADIUS_ANGSTROM,
    "hartree/bohr": HARTREE_EV / BOHR_RADIUS_ANGSTROM,
    "eh/bohr": HARTREE_EV / BOHR_RADIUS_ANGSTROM,
    "ha/a0": HARTREE_EV / BOHR_RADIUS_ANGSTROM,
    "hartree/a0": HARTREE_EV / BOHR_RADIUS_ANGSTROM,
    "eh/a0": HARTREE_EV / BOHR_RADIUS_ANGSTROM,
    "ha/a": HARTREE_EV,
    "ha/ang": HARTREE_EV,
    "hartree/a": HARTREE_EV,
    "hartree/ang": HARTREE_EV,
    "eh/a": HARTREE_EV,
    "eh/ang": HARTREE_EV,
    "ry/bohr": (0.5 * HARTREE_EV) / BOHR_RADIUS_ANGSTROM,
    "rydberg/bohr": (0.5 * HARTREE_EV) / BOHR_RADIUS_ANGSTROM,
    "ry/a": 0.5 * HARTREE_EV,
    "ry/ang": 0.5 * HARTREE_EV,
    "rydberg/a": 0.5 * HARTREE_EV,
    "rydberg/ang": 0.5 * HARTREE_EV,
    "n": METRES_PER_ANGSTROM / ELEMENTARY_CHARGE_C,
    "nn": 1e-9 * METRES_PER_ANGSTROM / ELEMENTARY_CHARGE_C,
}


def force_unit_to_ev_per_a(unit: str | None) -> float | None:
    """Return the multiplicative factor converting ``unit`` to eV/Å, or ``None`` if unknown.

    ``None`` or blank returns ``1.0`` (CASTEP's default force unit, eV/Å).
    """

    if unit is None or not unit.strip():
        return 1.0
    normalized = "".join(unit.strip().lower().split())
    return _FORCE_UNIT_TO_EV_PER_A.get(normalized)


def force_tolerance_to_ev_per_a(raw: object) -> float | None:
    """Convert a force tolerance (scalar, text or ``ValueWithUnit``) into eV/Å.

    ``None`` when it is not a positive number in a known force unit.
    """

    value: object = raw
    unit: str | None = None
    if isinstance(raw, ValueWithUnit):
        value, unit = raw.value, raw.unit
    elif isinstance(raw, Mapping):
        raw_unit = raw.get("unit")
        value, unit = raw.get("value"), str(raw_unit) if raw_unit is not None else None
    elif isinstance(raw, str):
        value, _space, unit = raw.strip().partition(" ")
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        numeric = float(value)
    except ValueError:
        return None
    scale = force_unit_to_ev_per_a(unit)
    if scale is None or not isfinite(numeric) or numeric <= 0.0:
        return None
    return numeric * scale


_STRESS_BLOCK_HEADER_RE = re.compile(r"\**.*\bStress\s+Tensor\b\s*\**", re.IGNORECASE)


_STRESS_LINE_RE = re.compile(rf"^\s*({_FLOAT_RE})\s+({_FLOAT_RE})\s+({_FLOAT_RE})\s*$")
_ASE_STRESS_LINE_RE = re.compile(
    rf"^\s*\*\s*[xyz]\s+({_FLOAT_RE})\s+({_FLOAT_RE})\s+({_FLOAT_RE})\s+\*\s*$",
    re.IGNORECASE,
)
_LATTICE_HEADER_RE = re.compile(r"\b(?:real\s+)?lattice\b|\bunit\s+cell\b", re.IGNORECASE)
_RUN_STARTED_RE = re.compile(r"^\s*Run started:", re.IGNORECASE)
_STRESS_REQUESTED_RE = re.compile(r"^\s*stress\s+calculation\s*:\s*on\b", re.IGNORECASE)


def _is_force_header(line: str) -> bool:
    r"""Return whether ``line`` opens a forces block.

    The substring test is a pure speed guard, not a second rule: the regex
    requires the letters of "Forces" case-insensitively, so any line it could
    match necessarily contains "orce" once folded. A ``.castep`` runs to tens of
    thousands of lines and this is checked against every one of them, where the
    permissive ``\**.*`` prefix combined with ``IGNORECASE`` costs about a
    second per file; the guard rejects almost every line in nanoseconds and
    leaves the regex to decide the handful that survive.
    """

    return "orce" in line.casefold() and _FORCE_BLOCK_HEADER_RE.search(line) is not None


def _is_stress_header(line: str) -> bool:
    """Return whether ``line`` opens a stress-tensor block. See :func:`_is_force_header`."""

    return "stress" in line.casefold() and _STRESS_BLOCK_HEADER_RE.search(line) is not None


def _force_table_kind(header: str) -> Literal["unconstrained", "constrained", "other"]:
    title = header.strip().strip("*").strip()
    unit_match = _TRAILING_HEADER_UNIT_RE.search(title)
    if unit_match is not None and _force_unit_to_ev_per_a(unit_match.group(1)) is not None:
        title = title[: unit_match.start()].strip()
    words = title.casefold().split()
    if not words or words[-1] != "forces":
        return "other"
    modifiers = words[:-1]
    if "constrained" in modifiers:
        if all(word in _CONSTRAINED_TOTAL_FORCE_MODIFIERS for word in modifiers):
            return "constrained"
        return "other"
    if all(word in _UNCONSTRAINED_TOTAL_FORCE_MODIFIERS for word in modifiers):
        return "unconstrained"
    return "other"


def _is_perturbation_boundary(line: str) -> bool:
    folded = line.casefold()
    if "perturbation" in folded or "phonon requirements" in folded:
        return _PERTURBATION_BOUNDARY_RE.search(line) is not None
    return False


def _is_phonon_summary_boundary(line: str) -> bool:
    folded = line.casefold()
    if (
        "vibrational" in folded
        or "dynamical" in folded
        or "phonon" in folded
        or "force constants" in folded
    ):
        return _PHONON_SUMMARY_BOUNDARY_RE.search(line) is not None
    return False


def _is_geometry_or_run_boundary(line: str) -> bool:
    folded = line.casefold()
    if "run started:" in folded and _RUN_STARTED_RE.search(line) is not None:
        return True
    if "iteration" in folded and _GEOM_STEP_START_RE.search(line) is not None:
        return True
    return False


def _is_step_boundary(line: str) -> bool:
    folded = line.casefold()
    if "run started:" in folded and _RUN_STARTED_RE.search(line) is not None:
        return True
    if "iteration" in folded and _GEOM_STEP_START_RE.search(line) is not None:
        return True
    if "scf" in folded and _SCF_STEP_BOUNDARY_RE.search(line) is not None:
        return True
    if "<-- scf" in folded and _SCF_TABLE_ROW_RE.search(line) is not None:
        return True
    if "energy" in folded and any(pattern.search(line) is not None for pattern in _ENERGY_PATTERNS):
        return True
    if _is_perturbation_boundary(line) or _is_phonon_summary_boundary(line):
        return True
    return False


def _is_final_config_marker(line: str) -> bool:
    return "final configuration" in line.casefold() and _FINAL_CONFIG_RE.search(line) is not None


def _force_unit_to_ev_per_a(raw_unit: str) -> float | None:
    normalized = "".join(raw_unit.strip().lower().split())
    return _FORCE_UNIT_TO_EV_PER_A.get(normalized)


@dataclass(frozen=True, slots=True)
class _ParsedForceRow:
    """One parsed atom row from a CASTEP forces table."""

    species: str
    ion_index: int | None
    fx: float
    fy: float
    fz: float
    constrained: tuple[bool, bool, bool] = (False, False, False)

    @property
    def has_constrained_component(self) -> bool:
        return any(self.constrained)

    @property
    def vector(self) -> tuple[float, float, float]:
        return (self.fx, self.fy, self.fz)

    def as_legacy_tuple(self) -> tuple[str, float, float, float]:
        return (self.species, self.fx, self.fy, self.fz)


@dataclass(frozen=True, slots=True)
class _ParsedForceBlock:
    """One parsed CASTEP forces table with its header classification and step index."""

    table_kind: Literal["unconstrained", "constrained", "other"]
    rows: tuple[_ParsedForceRow, ...]
    step_index: int
    start_line: int
    unit_to_eV_per_A: float | None = 1.0


@dataclass(frozen=True, slots=True)
class CastepResult:
    """Subset of parsed values needed for MuFinder runtime status and analysis."""

    completed: bool
    total_energy: float | None = None
    enthalpy: float | None = None
    forces: tuple[tuple[str, float, float, float], ...] = field(default_factory=tuple)
    stress: tuple[tuple[float, float, float], ...] = field(default_factory=tuple)
    max_force: float | None = None
    max_stress: float | None = None
    num_scf_cycles: int | None = None
    wall_time: float | None = None
    warnings: tuple[str, ...] = field(default_factory=tuple)
    error_message: str | None = None
    geom_converged: bool | None = None
    final_lattice_vectors: tuple[tuple[float, float, float], ...] | None = None
    mulliken_atomic_spins: tuple[float, ...] | None = None
    unconstrained_muon_force_eV_per_A: float | None = None
    unconstrained_muon_force_vector_eV_per_A: tuple[float, float, float] | None = None


def parse_castep_output(path: Path, *, should_stop: StopCheck | None = None) -> CastepResult:
    """Parse a CASTEP output file and extract summary information.

    This parser is intentionally conservative. Unknown lines are ignored.

    **Multi-restart files.** CASTEP appends to an existing ``.castep``, so a
    continued calculation's output holds every restart end to end.

    - ``completed``, ``geom_converged`` and ``error_message`` use the segment
      from the last ``Run started:`` line, or the whole file if it has none.
    - ``total_energy`` and ``enthalpy`` also reset at the earlier
      ``Welcome to … CASTEP version`` line. If a restart stops between these
      lines, both readings are ``None`` while the status fields still describe
      the preceding run. The energy comes from the final SCF summary of the
      last finished geometry iteration, or the final SCF summary when no
      geometry steps are marked. Enthalpy is read separately.
    - ``num_scf_cycles`` is the ``max()`` over the whole file and ``warnings``
      includes boxes and standalone ``WARNING`` lines across all restarts. A
      continued job therefore reports its highest SCF count and its warnings
      from any run, not just the last. This is a known, accepted caveat: they
      are diagnostic values, and a per-restart split would silently drop the
      history a user continuing a calculation wants to see. Do not read them as
      "what the last run did".

    The force, stress and lattice tables take the
    *last* match in the file, which for an appended output is the last restart
    that reported one.

    **Completion.** A run is complete only once CASTEP has written its closing
    timing summary (``Total time``). Lines such as ``Final energy`` and
    ``NB est. 0K energy`` are not completion markers: CASTEP writes them after
    every SCF solve, *before* the forces and stress tensor, so an output cut off
    mid-way through the stress calculation (walltime, out of memory, a node
    failure, or a file read while the job is still running) would otherwise
    read as a finished run with no stress. As a second guard, a restart whose
    parameter echo reports ``stress calculation : on`` is incomplete unless that
    restart printed a stress tensor.

    **Stopping.** ``should_stop`` is asked between pieces of the file as it is
    read and searched (see :mod:`mufinder.castep_io.stoppable_read`); once it
    answers true the parse raises
    :class:`~mufinder.castep_io.stoppable_read.ReadStopped`.
    """

    output_path = Path(path)
    text = read_text(output_path, should_stop)
    lines = split_lines(text, should_stop)

    warnings = _parse_warnings(lines, should_stop)
    num_scf_cycles = _max_scf_cycle(lines, should_stop)
    wall_time = _parse_wall_time(text, should_stop)

    # A continued/resubmitted calculation appends its output to the same
    # ``.castep`` file, so the file can contain several restarts each
    # starting with a "Run started:" banner. Completion/failure and the final
    # geometry step's unconstrained muon force must reflect only the most
    # recent restart.
    final_run_lines = _last_run_segment(lines, should_stop)
    final_run_start = len(lines) - len(final_run_lines)

    force_blocks, final_step_index = _parse_force_blocks(
        lines, should_stop, final_run_start=final_run_start
    )
    forces = tuple(row.as_legacy_tuple() for row in force_blocks[-1].rows) if force_blocks else ()
    stress = _parse_last_stress_block(lines, should_stop)
    max_force = _last_numeric_match(text, _MAX_FORCE_PATTERNS, should_stop)
    if max_force is None:
        max_force = _compute_max_force_magnitude(forces)
    max_stress = _compute_max_abs_component(stress)
    final_lattice_vectors = _parse_final_lattice_vectors(lines, should_stop)
    mulliken_atomic_spins = _mulliken_atomic_spins(lines, should_stop)

    final_run_force_blocks = [
        block for block in force_blocks if block.start_line >= final_run_start
    ]
    unconstrained_muon_force_eV_per_A, unconstrained_muon_force_vector_eV_per_A = (
        _extract_unconstrained_muon_force(final_run_force_blocks, final_step_index)
    )
    final_run_text = "\n".join(final_run_lines)
    total_energy, enthalpy = _final_energies(final_run_lines, should_stop)

    geom_converged = None
    if search(_GEOM_SUCCESS_RE, final_run_text, should_stop):
        geom_converged = True
    elif search(_GEOM_FAILURE_RE, final_run_text, should_stop):
        geom_converged = False

    error_message = _find_error_message(final_run_lines, should_stop)
    completed = _is_complete(final_run_lines, error_message, should_stop)
    if (
        completed
        and _stress_requested(final_run_lines, should_stop)
        and not _parse_last_stress_block(final_run_lines, should_stop)
    ):
        completed = False

    return CastepResult(
        completed=completed,
        total_energy=total_energy,
        enthalpy=enthalpy,
        forces=forces,
        stress=stress,
        max_force=max_force,
        max_stress=max_stress,
        num_scf_cycles=num_scf_cycles,
        wall_time=wall_time,
        warnings=warnings,
        error_message=error_message,
        geom_converged=geom_converged,
        final_lattice_vectors=final_lattice_vectors,
        mulliken_atomic_spins=mulliken_atomic_spins,
        unconstrained_muon_force_eV_per_A=unconstrained_muon_force_eV_per_A,
        unconstrained_muon_force_vector_eV_per_A=unconstrained_muon_force_vector_eV_per_A,
    )


def parse_converged_climbing_image(path: Path) -> int | None:
    """Return the climbing image of a converged NEB run, or ``None`` when it is not shown.

    Images count along the whole band with the reactant as 0, as CASTEP numbers
    them. Only the last restart in the file counts, and it must report both the
    climbing image (always the same one) and that the band converged.
    """

    lines = _last_run_segment(Path(path).read_text(encoding="utf-8", errors="replace").splitlines())
    climbing = {int(match[1]) for line in lines if (match := _NEB_CLIMBING_IMAGE_RE.match(line))}
    if len(climbing) != 1 or not any(_NEB_CONVERGED_RE.match(line) for line in lines):
        return None
    return climbing.pop()


def parse_castep_mulliken_atomic_spins(path: Path) -> tuple[float, ...] | None:
    """Extract per-atom Mulliken spin moments from a CASTEP output when available."""

    return _mulliken_atomic_spins(
        Path(path).read_text(encoding="utf-8", errors="replace").splitlines(), None
    )


def _mulliken_atomic_spins(
    lines: list[str], should_stop: StopCheck | None
) -> tuple[float, ...] | None:
    header_index = None
    for index, line in enumerate(checked_lines(lines, should_stop)):
        if "Atomic Populations (Mulliken)" in line:
            header_index = index

    if header_index is None:
        return None

    spins: list[float] = []
    saw_spin = False
    for line in checked_lines(lines[header_index + 1 :], should_stop):
        stripped = line.strip()
        if not stripped:
            if saw_spin:
                break
            continue
        if stripped.startswith("Bond"):
            break
        if set(stripped) in ({"-"}, {"="}):
            continue
        if stripped.startswith("Species"):
            continue
        tokens = stripped.split()
        if len(tokens) < 3:
            continue
        spin_channel = tokens[2].lower()
        if spin_channel not in {"up:", "dn:"}:
            continue
        if spin_channel == "up:":
            try:
                spins.append(float(tokens[-1]))
                saw_spin = True
            except ValueError:
                continue

    if not saw_spin:
        return None
    return tuple(spins)


def _final_energies(
    lines: list[str], should_stop: StopCheck | None
) -> tuple[float | None, float | None]:
    """Apply energy preference only to the last accepted SCF summary in this run."""

    start = 0
    enthalpy = None
    geometry = False
    accepted: tuple[int, int] | None = None
    for index, line in enumerate(checked_lines(lines, should_stop)):
        folded = line.casefold()
        if "welcome" in folded and _RUN_WELCOME_RE.search(line):
            # An appended run can stop before its Run started: line.
            start = index + 1
            geometry = False
            accepted = enthalpy = None
            continue
        if "enthalpy" in folded:
            value = _last_numeric_match(line, _ENTHALPY_PATTERNS, should_stop)
            if value is not None:
                enthalpy = value
        if "iteration" in folded and _GEOM_STEP_START_RE.match(line):
            # Starting or improving a trial supersedes its predecessor. Only a
            # finished iteration commits it, even if the next trial prints energies.
            geometry = True
            start = index + 1
        elif "iteration" in folded and _GEOM_STEP_FINISHED_RE.match(line):
            geometry = True
            accepted = start, index
            start = index + 1
        elif "scf" in folded and (
            _SCF_STEP_BOUNDARY_RE.match(line) or _SCF_TABLE_ROW_RE.match(line)
        ):
            start = index + 1
        elif "energy" in folded and _SCF_SUMMARY_START_RE.match(line):
            # Some outputs omit the SCF table. A dispersion-corrected final
            # energy belongs to the same summary as the plain Final energy.
            start = index

    if geometry and accepted is None:
        return None, enthalpy
    first, end = accepted if accepted is not None else (start, len(lines))
    energy = _last_numeric_match("\n".join(lines[first:end]), _ENERGY_PATTERNS, should_stop)
    return energy, enthalpy


def _last_numeric_match(
    text: str, patterns: tuple[re.Pattern[str], ...], should_stop: StopCheck | None
) -> float | None:
    values: list[float] = []
    for pattern in patterns:
        for match in finditer(pattern, text, should_stop):
            try:
                values.append(float(match.group(1)))
            except ValueError:
                continue
    return values[-1] if values else None


def _max_scf_cycle(lines: list[str], should_stop: StopCheck | None) -> int | None:
    values: list[int] = []
    for line in checked_lines(lines, should_stop):
        match = _SCF_RE.search(line)
        if match is None:
            continue
        try:
            values.append(int(match.group(1)))
        except ValueError:
            continue
    return max(values) if values else None


def _parse_wall_time(text: str, should_stop: StopCheck | None) -> float | None:
    wall_seconds: list[float] = []
    for match in finditer(_WALL_SECONDS_RE, text, should_stop):
        try:
            wall_seconds.append(float(match.group(1)))
        except ValueError:
            continue
    if wall_seconds:
        return wall_seconds[-1]

    hms_seconds: list[float] = []
    for match in finditer(_WALL_HMS_RE, text, should_stop):
        hours = int(match.group(1))
        minutes = int(match.group(2))
        seconds = float(match.group(3))
        hms_seconds.append((hours * 3600.0) + (minutes * 60.0) + seconds)
    return hms_seconds[-1] if hms_seconds else None


def _parse_force_blocks(
    lines: list[str],
    should_stop: StopCheck | None = None,
    *,
    final_run_start: int = 0,
) -> tuple[list[_ParsedForceBlock], int]:
    blocks: list[_ParsedForceBlock] = []
    step_index = 0
    saw_block_in_step = False
    saw_total_kind_in_step: Literal["unconstrained", "constrained"] | None = None
    in_phonon_perturbation = False
    index = 0
    total = len(lines)
    while index < total:
        ask_every_run(index + 1, should_stop)
        if index == final_run_start and final_run_start > 0:
            step_index = 0
            saw_block_in_step = False
            saw_total_kind_in_step = None
            in_phonon_perturbation = False
        line = lines[index]
        if _is_perturbation_boundary(line):
            in_phonon_perturbation = True
            if saw_block_in_step:
                step_index += 1
                saw_block_in_step = False
                saw_total_kind_in_step = None
            index += 1
            continue
        if _is_final_config_marker(line) or _is_step_boundary(line):
            if (
                _is_final_config_marker(line)
                or _is_phonon_summary_boundary(line)
                or _is_geometry_or_run_boundary(line)
            ):
                in_phonon_perturbation = False
            if saw_block_in_step:
                step_index += 1
                saw_block_in_step = False
                saw_total_kind_in_step = None
            index += 1
            continue
        if _is_force_header(line):
            raw_table_kind = _force_table_kind(line)
            table_kind: Literal["unconstrained", "constrained", "other"] = (
                "other" if in_phonon_perturbation else raw_table_kind
            )
            header_unit_match = _HEADER_UNIT_RE.search(line)
            default_unit_scale = (
                _force_unit_to_ev_per_a(header_unit_match.group(1))
                if header_unit_match is not None
                else 1.0
            )
            rows, unit_to_eV_per_A, next_index = _read_force_block(
                lines,
                index + 1,
                should_stop,
                default_unit_scale=default_unit_scale,
            )
            if rows:
                if table_kind != "other":
                    if saw_total_kind_in_step is not None and not (
                        saw_total_kind_in_step == "unconstrained" and table_kind == "constrained"
                    ):
                        step_index += 1
                    saw_total_kind_in_step = table_kind
                blocks.append(
                    _ParsedForceBlock(
                        table_kind=table_kind,
                        rows=tuple(rows),
                        step_index=step_index,
                        start_line=index,
                        unit_to_eV_per_A=unit_to_eV_per_A,
                    )
                )
                saw_block_in_step = True
            index = next_index
            continue
        index += 1
    return blocks, step_index


def _unconstrained_muon_force_from_block(
    block: _ParsedForceBlock, *, muon_species: str = _MUON_SPECIES
) -> tuple[float, float, float] | None:
    if block.table_kind != "unconstrained" or block.unit_to_eV_per_A is None:
        return None
    muon_rows = [row for row in block.rows if row.species == muon_species]
    if len(muon_rows) != 1:
        return None
    muon_row = muon_rows[0]
    if muon_row.has_constrained_component:
        return None
    scale = block.unit_to_eV_per_A
    fx, fy, fz = muon_row.vector
    return (fx * scale, fy * scale, fz * scale)


def _extract_unconstrained_muon_force(
    blocks: list[_ParsedForceBlock],
    final_step_index: int,
    *,
    muon_species: str = _MUON_SPECIES,
) -> tuple[float | None, tuple[float, float, float] | None]:
    if not blocks:
        return None, None
    final_blocks = [block for block in blocks if block.step_index == final_step_index]
    if not final_blocks:
        return None, None

    vector: tuple[float, float, float] | None = None
    for block in reversed(final_blocks):
        vector = _unconstrained_muon_force_from_block(block, muon_species=muon_species)
        if vector is not None:
            break

    if vector is None:
        return None, None
    fx, fy, fz = vector
    return hypot(fx, fy, fz), vector


def _parse_last_stress_block(
    lines: list[str], should_stop: StopCheck | None = None
) -> tuple[tuple[float, float, float], ...]:
    blocks: list[list[tuple[float, float, float]]] = []
    index = next_line_index(lines, 0, _is_stress_header, should_stop)
    while index < len(lines):
        block, next_index = _read_stress_block(lines, index + 1, should_stop)
        if block:
            blocks.append(block)
        index = next_line_index(lines, next_index, _is_stress_header, should_stop)

    if not blocks:
        return ()
    return tuple(blocks[-1][:3])


def _read_force_block(
    lines: list[str],
    start_index: int,
    should_stop: StopCheck | None,
    *,
    default_unit_scale: float | None = 1.0,
) -> tuple[list[_ParsedForceRow], float | None, int]:
    block: list[_ParsedForceRow] = []
    unit_to_eV_per_A = default_unit_scale
    index = start_index
    while index < len(lines):
        ask_every_run(index - start_index + 1, should_stop)
        line = lines[index]
        if (
            _is_force_header(line)
            or _is_stress_header(line)
            or _is_step_boundary(line)
            or _is_final_config_marker(line)
        ):
            break
        if not block and "components" in line.casefold():
            cartesian_match = _FORCE_UNIT_LINE_RE.search(line)
            if cartesian_match is not None:
                unit_to_eV_per_A = _force_unit_to_ev_per_a(cartesian_match.group(1))
            elif _COMPONENTS_UNIT_LINE_RE.search(line) is not None:
                unit_to_eV_per_A = None
        parsed = _parse_force_row(line)
        if parsed is not None:
            block.append(parsed)
            index += 1
            continue
        if block and not line.strip():
            break
        if block and line.strip().startswith("***"):
            break
        index += 1
    return block, unit_to_eV_per_A, index


def _read_stress_block(
    lines: list[str], start_index: int, should_stop: StopCheck | None
) -> tuple[list[tuple[float, float, float]], int]:
    block: list[tuple[float, float, float]] = []
    index = start_index
    while index < len(lines):
        ask_every_run(index - start_index + 1, should_stop)
        line = lines[index]
        if _is_force_header(line) or _is_stress_header(line):
            break
        parsed = _parse_stress_row(line)
        if parsed is not None:
            block.append(parsed)
            index += 1
            continue
        if block and not line.strip():
            break
        if block and line.strip().startswith("***"):
            break
        index += 1
    return block, index + 1 if index == start_index else index


def _parse_force_row(line: str) -> _ParsedForceRow | None:
    match = _FORCE_LINE_RE.match(line)
    if match is not None:
        return _ParsedForceRow(
            species=match.group(2),
            ion_index=int(match.group(1)) if match.group(1) is not None else None,
            fx=float(match.group(3)),
            fy=float(match.group(5)),
            fz=float(match.group(7)),
            constrained=(
                match.group(4) is not None,
                match.group(6) is not None,
                match.group(8) is not None,
            ),
        )

    match = _ASE_FORCE_LINE_RE.match(line)
    if match is None:
        return None

    return _ParsedForceRow(
        species=match.group(1),
        ion_index=int(match.group(2)),
        fx=float(match.group(3)),
        fy=float(match.group(5)),
        fz=float(match.group(7)),
        constrained=(
            match.group(4) is not None,
            match.group(6) is not None,
            match.group(8) is not None,
        ),
    )


def _parse_stress_row(line: str) -> tuple[float, float, float] | None:
    match = _STRESS_LINE_RE.match(line)
    if match is not None:
        return (float(match.group(1)), float(match.group(2)), float(match.group(3)))

    match = _ASE_STRESS_LINE_RE.match(line)
    if match is None:
        return None
    return (float(match.group(1)), float(match.group(2)), float(match.group(3)))


def _parse_final_lattice_vectors(
    lines: list[str], should_stop: StopCheck | None
) -> tuple[tuple[float, float, float], ...] | None:
    candidates: list[tuple[tuple[float, float, float], ...]] = []
    for index, line in enumerate(checked_lines(lines, should_stop)):
        if _LATTICE_HEADER_RE.search(line) is None:
            continue

        rows: list[tuple[float, float, float]] = []
        for candidate in lines[index + 1 : index + 16]:
            parsed = _parse_three_float_row(candidate)
            if parsed is None:
                if rows:
                    break
                continue
            rows.append(parsed)
            if len(rows) == 3:
                candidates.append((rows[0], rows[1], rows[2]))
                break

    if not candidates:
        return None
    return candidates[-1]


def _parse_three_float_row(line: str) -> tuple[float, float, float] | None:
    stripped = line.strip().replace("*", " ")
    tokens = re.findall(_FLOAT_RE, stripped)
    if len(tokens) < 3:
        return None
    try:
        return (float(tokens[0]), float(tokens[1]), float(tokens[2]))
    except ValueError:
        return None


def _compute_max_force_magnitude(rows: tuple[tuple[str, float, float, float], ...]) -> float | None:
    magnitudes: list[float] = []
    for _species, force_x, force_y, force_z in rows:
        magnitudes.append(sqrt((force_x * force_x) + (force_y * force_y) + (force_z * force_z)))
    if not magnitudes:
        return None
    return max(magnitudes)


_MEMORY_TABLE_HEADER_RE = re.compile(r"MEMORY\s+AND\s+SCRATCH\s+DISK\s+ESTIMATES\s+PER\s+PROCESS")
_MEMORY_BASELINE_ROW_RE = re.compile(r"^\W*Baseline\s+code\b", re.IGNORECASE)
_MEMORY_TOTAL_ROW_RE = re.compile(
    rf"Approx\.\s+total\s+storage\s+required\s+per\s+process\s+({_FLOAT_RE})\s*([KMGT]?B)\b"
)
_KPOINTS_USED_RE = re.compile(r"Number\s+of\s+kpoints\s+used\s*=\s*(\d+)")
_MPI_PROCESSES_RE = re.compile(
    r"^\s*MPI\s+processes:\s*(\d+)\s*$|Calculation\s+parallelised\s+over\s+(\d+)\s+processes"
)
_FARMS_RE = re.compile(r"Calculation\s+is\s+split\s+into\s+(\d+)\s+farms")
#: The welcome line of the banner each run prints before ``Run started:``.
_RUN_WELCOME_RE = re.compile(r"Welcome\s+to\s+.*CASTEP\s+version", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class CastepMemoryReport:
    """What a ``.castep`` output says about the memory its last run needed.

    Every field is ``None`` when the run did not print it.
    ``memory_per_process`` is the memory column of CASTEP's last complete
    estimate table (one with the baseline row), as printed (``780.6 MB``).
    ``kpoint_count`` is the last ``Number of kpoints used``; ``process_count``
    the MPI process count (a run on one core prints none); ``farm_count`` the
    number of task farms, set only when the calculation is split into farms.
    """

    memory_per_process: str | None = None
    kpoint_count: int | None = None
    process_count: int | None = None
    farm_count: int | None = None


def parse_castep_memory_report(path: Path) -> CastepMemoryReport:
    """Read CASTEP's memory estimate and parallel layout from ``path``.

    Only the last run in the file counts: CASTEP appends a continued run's
    output to the same file, so everything before the last run's banner is
    ignored. The boundary is the ``Run started:`` line
    :func:`parse_castep_output` uses for completion, or the banner's earlier
    ``Welcome to … CASTEP version`` line, so a run killed between the two
    does not report the previous run's figures. A run prints a complete estimate table (with the baseline row)
    near its start and may print later partial ones without it (geometry
    steps); partial tables are skipped. The file is read a line at a time so
    a large output is never held in memory.

    Raises :class:`OSError` when the file cannot be read.
    """

    memory: str | None = None
    kpoints: int | None = None
    processes: int | None = None
    farms: int | None = None
    in_table = False
    table_has_baseline = False
    with Path(path).open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if _RUN_STARTED_RE.search(line) or _RUN_WELCOME_RE.search(line):
                memory = kpoints = processes = farms = None
                in_table = table_has_baseline = False
                continue
            if _MEMORY_TABLE_HEADER_RE.search(line):
                in_table, table_has_baseline = True, False
                continue
            if in_table:
                if _MEMORY_BASELINE_ROW_RE.search(line):
                    table_has_baseline = True
                elif match := _MEMORY_TOTAL_ROW_RE.search(line):
                    if table_has_baseline:
                        memory = f"{match.group(1)} {match.group(2)}"
                    in_table = False
                continue
            if match := _KPOINTS_USED_RE.search(line):
                kpoints = int(match.group(1))
            elif match := _MPI_PROCESSES_RE.search(line):
                processes = int(match.group(1) or match.group(2))
            elif match := _FARMS_RE.search(line):
                farms = int(match.group(1))
    return CastepMemoryReport(
        memory_per_process=memory,
        kpoint_count=kpoints,
        process_count=processes,
        farm_count=farms,
    )


def _compute_max_abs_component(rows: tuple[tuple[object, ...], ...]) -> float | None:
    values: list[float] = []
    for row in rows:
        for item in row:
            if isinstance(item, (int, float)):
                values.append(abs(float(item)))
    if not values:
        return None
    return max(values)


def _last_run_segment(lines: list[str], should_stop: StopCheck | None = None) -> list[str]:
    """Return the lines belonging to the most recent ``Run started:`` restart.

    Falls back to all lines when no restart banner is present (single-run
    output).
    """

    boundaries = [
        index
        for index, line in enumerate(checked_lines(lines, should_stop))
        if _RUN_STARTED_RE.search(line)
    ]
    if not boundaries:
        return lines
    return lines[boundaries[-1] :]


def _stress_requested(lines: list[str], should_stop: StopCheck | None) -> bool:
    """Return whether the parameter echo in ``lines`` says a stress calculation is on."""

    return any(_STRESS_REQUESTED_RE.search(line) for line in checked_lines(lines, should_stop))


def _question_box_heading(text: str) -> bool:
    return bool(_WARNING_BOX_HEADING_RE.match(text)) or text.casefold().startswith("warning:")


def _bordered_box_heading(text: str) -> bool:
    return bool(_WARNING_BOX_ROW_RE.match(text)) and _question_box_heading(text.strip("?").strip())


def _bordered_box_stop(lines: list[str], index: int, should_stop: StopCheck | None) -> int | None:
    """Return where the rows of the bordered box headed at ``index`` end, or None if none is."""

    if not _bordered_box_heading(lines[index].strip()):
        return None
    above = index - 1
    while above >= 0 and _WARNING_BOX_PADDING_RE.match(lines[above].strip()):
        above -= 1
    if above < 0 or not _WARNING_BOX_RULE_RE.match(lines[above].strip()):
        return None

    def outside(raw: str) -> bool:
        text = raw.strip()
        return bool(_WARNING_BOX_RULE_RE.match(text)) or not _WARNING_BOX_ROW_RE.match(text)

    return next_line_index(lines, index + 1, outside, should_stop)


def _rule_opens_box(lines: list[str], index: int) -> bool:
    """Return whether the rule at ``index`` is the opening one of a warning box."""

    following = lines[index + 1].strip() if index + 1 < len(lines) else ""
    return bool(
        _question_box_heading(following)
        or _WARNING_BOX_PADDING_RE.match(following)
        or _bordered_box_heading(following)
    )


def _unbordered_box_closed(lines: list[str], index: int, should_stop: StopCheck | None) -> bool:
    """Return whether the next rule closes the box headed at ``index``."""

    stop = next_line_index(
        lines,
        index + 1,
        lambda raw: bool(_WARNING_BOX_RULE_RE.match(raw.strip())),
        should_stop,
    )
    # Without a closing rule, the first rule found can be the next box's opening one.
    return stop < len(lines) and not _rule_opens_box(lines, stop)


def _parse_warnings(lines: list[str], should_stop: StopCheck | None) -> tuple[str, ...]:
    """Keep closed warning boxes together. Fall back to individual lines for broken boxes."""

    warnings = []
    box_stop = 0
    for index, line in enumerate(checked_lines(lines, should_stop)):
        if index < box_stop or not _WARNING_RE.search(line):
            continue
        heading = line.strip()
        bordered_stop = _bordered_box_stop(lines, index, should_stop)
        if bordered_stop is not None:
            box_stop = bordered_stop
            rows = [text.strip() for text in lines[index:box_stop]]
            while _WARNING_BOX_PADDING_RE.match(rows[-1]):
                rows.pop()
            warnings.append("\n".join(rows))
            continue
        previous = lines[index - 1].strip() if index else ""
        if (
            _EXCLAMATION_RULE_RE.fullmatch(previous)
            and heading.startswith("!")
            and heading.endswith("!")
        ):
            rule = _EXCLAMATION_RULE_RE
        elif _WARNING_BOX_RULE_RE.fullmatch(previous) and _question_box_heading(heading):
            rule = _WARNING_BOX_RULE_RE
        else:
            warnings.append(heading)
            continue

        def boundary(raw: str) -> bool:
            text = raw.strip()
            if rule.fullmatch(text) or _WARNING_RE.search(text):
                return True
            if rule is _EXCLAMATION_RULE_RE:
                return not (text.startswith("!") and text.endswith("!"))
            return bool(_RUN_STARTED_RE.match(text) or _WALL_SECONDS_RE.search(text))

        stop = next_line_index(lines, index + 1, boundary, should_stop)
        # A missing closing rule can leave the next box's opening rule as the first match.
        opens_next = rule is _WARNING_BOX_RULE_RE and _rule_opens_box(lines, stop)
        if not opens_next and stop < len(lines) and rule.fullmatch(lines[stop].strip()):
            heading = "\n".join(text.strip() for text in lines[index:stop])
        warnings.append(heading)
    return tuple(warnings)


def _find_error_message(lines: list[str], should_stop: StopCheck | None) -> str | None:
    # CASTEP boxes each warning between rules of "?" under a "Warning in
    # <routine>" heading. A warning's wording ("Failed to identify 3
    # eigenvectors with acoustic character") is not a failure of the run.
    # A warning starts at a heading right after a rule and ends at the next
    # rule, so a stray or missing rule cannot invert the state for the rest
    # of the output. A box with side borders ends with its last bordered row,
    # and one that no rule closes ends at the first blank line.
    after_rule = False
    in_warning = False
    closed = False
    box_stop = 0
    for index, line in enumerate(checked_lines(lines, should_stop)):
        if index < box_stop:
            continue
        trimmed = line.strip()
        if not trimmed:
            in_warning = in_warning and closed
            continue
        if _WARNING_BOX_RULE_RE.match(trimmed):
            after_rule = True
            in_warning = False
            continue
        bordered_stop = _bordered_box_stop(lines, index, should_stop)
        if bordered_stop is not None:
            box_stop = bordered_stop
            after_rule = in_warning = False
            continue
        if after_rule and _WARNING_BOX_HEADING_RE.match(trimmed):
            in_warning = True
            closed = _unbordered_box_closed(lines, index, should_stop)
        after_rule = False
        if in_warning:
            continue
        for marker in _FAILURE_MARKERS:
            if marker.search(trimmed):
                return trimmed
    return None


def _is_complete(
    lines: list[str], error_message: str | None, should_stop: StopCheck | None
) -> bool:
    if error_message is not None:
        return False

    # Only markers CASTEP writes once the whole run has finished. "Final
    # energy", "NB est. 0K energy" and "Geometry optimization completed
    # successfully" are deliberately absent: each is printed before the final
    # forces and stress tensor, so a run cut off after them is not complete.
    completion_markers = (
        "Total time",
        "Calculation complete",
        "Total wall time",
    )
    # No marker holds a line break, so each is found within one line, and
    # lowering a run of lines at a time finds it as lowering the whole text would.
    markers = tuple(marker.lower() for marker in completion_markers)
    for run in line_runs(lines, should_stop):
        lowered = "\n".join(run).lower()
        if any(marker in lowered for marker in markers):
            return True
    return False
