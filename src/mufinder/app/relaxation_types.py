"""Types used by the pristine-relaxation workflow UI and adapter."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal, TypeAlias
from uuid import UUID


SupercellMatrix: TypeAlias = tuple[
    tuple[int, int, int],
    tuple[int, int, int],
    tuple[int, int, int],
]

MuonConstraintMode: TypeAlias = Literal["free", "symmetry", "fixed"]

VALID_MUON_CONSTRAINTS: tuple[MuonConstraintMode, ...] = ("free", "symmetry", "fixed")

MUON_CONSTRAINT_LABELS: dict[MuonConstraintMode, str] = {
    "free": "Free",
    "symmetry": "Constrain to symmetry element",
    "fixed": "Fix muon position",
}


def constraint_continue_note(
    mode: MuonConstraintMode, locus_summary: str, *, changed: bool = False
) -> str:
    """Return the read-only constraint lock notice shown in ``Continue relaxation``.

    ``changed``: the row's constraint differs from the run's, so the
    continuation writes it (or is refused); the note names it without the lock.
    """

    label = MUON_CONSTRAINT_LABELS.get(mode, mode)
    if changed:
        summary = locus_summary.strip()
        return f"Muon constraint: {label} — {summary}." if summary else f"Muon constraint: {label}."
    if mode == "free":
        return (
            f"Muon constraint: {label} — locked when continuing a checkpoint; "
            "configure a fresh run to change Muon constraint."
        )
    summary = locus_summary.strip()
    if summary:
        return (
            f"Muon constraint: {label} — {summary}. Constraint normals and symmetrised "
            "seed geometry are locked when continuing a checkpoint; configure a fresh run "
            "to change Muon constraint."
        )
    return (
        f"Muon constraint: {label}. Constraint normals and symmetrised seed geometry "
        "are locked when continuing a checkpoint; configure a fresh run to change "
        "Muon constraint."
    )


@dataclass(frozen=True, slots=True)
class PristineRelaxationRow:
    """One user-configured pristine-relaxation job row."""

    label: str
    fix_all_cell: bool = False
    supercell_matrix: SupercellMatrix | None = None
    parameter_values: dict[str, object] = field(default_factory=dict)
    added_advanced: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PristineRelaxationConfig:
    """Structured pristine-relaxation configuration payload."""

    name_prefix: str = "pristine_relax"
    rows: tuple[PristineRelaxationRow, ...] = ()


@dataclass(frozen=True, slots=True)
class MuonRelaxationRow:
    """One staged muon structural-relaxation job row.

    ``imported`` marks a row that was ingested from a calculation performed
    outside MuFinder rather than staged and run here. Such a row is read-only:
    its parameters describe a run that has already happened, so editing them
    would misdescribe it, and re-running it would discard the very result the
    import exists to preserve.

    The flag must survive every round trip that touches a row — the widget's
    state collection and restoration, and the configuration serialiser pair.
    Configuring any row re-registers the whole definition from the widget's
    current state, so a flag dropped anywhere in that loop silently unlocks
    every imported row while its entities and files remain.
    """

    site_id: UUID
    label: str
    initial_fractional_position: tuple[float, float, float]
    charge_state: str = "positive_muon"
    supercell_matrix: SupercellMatrix | None = None
    parameter_values: dict[str, object] = field(default_factory=dict)
    added_advanced: tuple[str, ...] = ()
    imported: bool = False
    #: Groups rows ingested by one import, so they can be reported and removed
    #: together. ``None`` on a natively staged row.
    import_batch_id: UUID | None = None
    #: Constrained-relaxation mode: ``"free"`` (equilibrium relaxation),
    #: ``"symmetry"`` (projected onto the site's 0D/1D/2D symmetry locus with
    #: orbit-averaged host coordinates), or ``"fixed"`` (all three muon
    #: Cartesian coordinates fixed with host-centroid anchor).
    muon_constraint: MuonConstraintMode = "free"
    #: Orthonormal Cartesian constraint normals (1 to 3 unit vectors) resolved
    #: for a constrained row, preserved verbatim across ``Continue…``.
    constraint_normals_cartesian: tuple[tuple[float, float, float], ...] = ()
    #: Short human-readable summary of the resolved constraint locus (e.g.
    #: ``"2D plane (8j · m, 1 constraint)"``), persisted for read-only display.
    constraint_locus_summary: str = ""
    #: Deterministic fingerprint of the symmetrised seed geometry and constraint
    #: normals used to generate this row's constrained ``.cell`` inputs.
    constraint_anchor_fingerprint: str | None = None
    #: ``True`` when the workflow itself emitted ``IONIC_CONSTRAINTS`` (and
    #: ``FIX_COM : FALSE``) for this row; ``False`` on ``"free"`` or imported
    #: rows so user-authored ``IONIC_CONSTRAINTS`` are never dropped on readback.
    workflow_owns_ionic_constraints: bool = False
    #: Optional pre-built muonated supercell ``Structure`` id (for example an
    #: NEB peak or off-ridge nudged transition-state seed) that overrides
    #: assembling from pristine host atoms + ``initial_fractional_position``.
    seed_structure_id: UUID | None = None


@dataclass(frozen=True, slots=True)
class MuonRelaxationConfig:
    """Structured muon-relaxation configuration payload."""

    rows: tuple[MuonRelaxationRow, ...] = ()


@dataclass(frozen=True, slots=True)
class RelaxationRunState:
    """Runtime status/result information for one relaxation row."""

    status: str = ""
    total_energy: float | None = None
    max_force: float | None = None
    lattice_a: float | None = None
    lattice_b: float | None = None
    lattice_c: float | None = None
    #: The ``(a, b, c)`` of the structure the row relaxed from, tiled to a
    #: supercell row's cell; ``None`` when there is nothing to compare with.
    host_lattice_lengths: tuple[float, float, float] | None = None
    final_fractional_position: tuple[float, float, float] | None = None
    job_id: UUID | None = None
    job_label: str | None = None
    geom_converged: bool | None = None
    error_message: str | None = None
    #: Recorded settings from the run (rendered ``.cell``/``.param`` on disk,
    #: falling back to the definition row with defaults) when the row is locked
    #: (queued, running or completed), so read-only inspection shows what the
    #: job actually ran with even after project defaults change or draft edits
    #: diverge. ``ran_parameters`` of ``None`` means no recorded settings were
    #: supplied and the widget shows the row's draft.
    ran_supercell_matrix: SupercellMatrix | None = None
    ran_parameters: Mapping[str, object] | None = None
    ran_added_advanced: tuple[str, ...] = ()
    #: Pre-constraint ``|F_mu|`` in eV/Å parsed from CASTEP's unconstr. force
    #: table (``None`` when absent or when only ``(cons'd)`` forces were printed).
    unconstrained_muon_force_eV_per_A: float | None = None
    #: Effective ``GEOM_FORCE_TOL`` in eV/Å for comparing against ``|F_mu|``.
    geom_force_tol_eV_per_A: float | None = None
    #: Relaxed muon fractional coordinate in the drift-removed pristine host frame.
    host_frame_muon_fractional: tuple[float, float, float] | None = None
    #: Unweighted host-ion centroid shift in host fractional coordinates.
    host_centroid_shift_fractional: tuple[float, float, float] | None = None
    #: Cartesian norm of the unweighted host-ion centroid shift in Å.
    host_centroid_shift_ang: float | None = None
    #: Nearest-image Cartesian muon displacement in Å in the drift-removed host frame.
    muon_excursion_ang: float | None = None
    #: Maximum host-ion displacement magnitude in Å after removing rigid cell drift.
    max_host_displacement_ang: float | None = None
    #: Constraint mode that the locked/completed job actually ran with.
    ran_muon_constraint: MuonConstraintMode | None = None
    #: Persisted locus summary for the locked/completed job.
    ran_constraint_locus_summary: str = ""
