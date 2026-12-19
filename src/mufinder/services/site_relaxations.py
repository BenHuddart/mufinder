"""Recording a completed muon relaxation on the site it started from.

A muon site links to one relaxation run (``MuonSite.relaxation_run_id``) and
keeps convenience copies of its energy and relaxed position. A start relaxed in
both charge states has a completed relaxation in each. The charge state the
site is first relaxed in is recorded on the site
(:data:`~mufinder.services.source_candidates.SITE_KEY_CHARGE_STATE_PROPERTY`)
and owns both the link and the bare site-id source key; only a relaxation in
that charge state links the site. The other charge state's relaxation is found
through the muon-relaxation row bound to the site
(:func:`~mufinder.services.source_candidates.site_charge_state_relaxation_jobs`),
so every downstream source key stays with one charge state even when a
relaxation is reset and the other charge state finishes later.

:func:`site_relaxation_line` is the page's read-only answer, for a page that
only reads it (the Energy Barriers step card), to where a site's relaxation in
one charge state stands: every row the page keeps for it, in its form and in
every definition, its job, and the cell a completed relaxation ran in.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from uuid import UUID

import numpy as np

from mufinder.domain.charge_states import (
    POSITIVE_MUON_CHARGE_STATE,
    canonical_charge_state,
    charge_qualified_row_key,
)
from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.models import CalculationRun, Job, MuonSite, Structure, as_aware_utc
from mufinder.domain.text import UNIT_CELL_TEXT, grid_text
from mufinder.domain.workflows import MUON_RELAXATION_DEFINITION_CALC_TYPE
from mufinder.persistence.codec import uuid_or_none
from mufinder.services.job_monitoring import OwnerDisposition, job_status_word
from mufinder.services.project_document import ProjectDocument, definitions_for_stage
from mufinder.services.project_summary import muon_relaxation_job_for_row
from mufinder.services.source_candidates import (
    SITE_KEY_CHARGE_STATE_PROPERTY,
    QuantumSourceCandidate,
    charge_state_for_job,
    muon_relaxation_rows_by_job,
    site_key_charge_state,
)

#: Where ``Muon Sites > Relaxations`` keeps its form (its staged rows) in ``ui_state``.
MUON_RELAXATION_FORM_STATE_KEY = "muon_relaxation_form"


def record_site_relaxation(
    document: ProjectDocument,
    site: MuonSite,
    run: CalculationRun,
    job: Job,
    *,
    total_energy_eV: float | None,
    fractional_position: Iterable[float] | None,
) -> bool:
    """Link ``site`` to ``run`` unless the site belongs to another charge state.

    The link moves when the site has no recorded charge state yet (which
    ``job``'s then becomes) or ``job`` relaxes the recorded charge state (a
    continued or rerun relaxation, or a rerun after that relaxation was reset).
    A relaxation in the other charge state leaves the site unchanged, even
    while the site has no link. Returns whether the site was updated.
    """

    owner = site_key_charge_state(document, site)
    charge_state = charge_state_for_job(job)
    if owner is not None and charge_state is not None and owner != charge_state:
        return False
    if owner is None and charge_state is not None:
        owner = charge_state
    if owner is not None:
        site.properties[SITE_KEY_CHARGE_STATE_PROPERTY] = owner
    site.record_relaxation(
        run.id,
        total_energy_eV=total_energy_eV,
        fractional_position=fractional_position,
    )
    return True


# --- the Muon Sites relaxation of one site, for a page that only reads it ------


#: Why a site's relaxation cannot be staged once its site record is gone.
NO_SITE_RECORD_REASON = "This transition state no longer has a site record to relax."


@dataclass(frozen=True, slots=True)
class OwnerRelaxationRow:
    """One ``Muon Sites > Relaxations`` row for a site in one charge state, where it is kept.

    ``definition_id`` is the muon-relaxation definition holding the row, or
    ``None`` for the page's own form (a row staged and not yet run).
    ``parameter_values`` and ``supercell_matrix`` are the settings the row was
    staged with, as stored.
    """

    row_key: str
    definition_id: UUID | None
    job_id: UUID | None = None
    supercell_matrix: tuple[tuple[int, ...], ...] | None = None
    parameter_values: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SiteRelaxationLine:
    """What ``Muon Sites > Relaxations`` holds for one site's relaxation in one charge state.

    ``disposition`` is one of :class:`~mufinder.services.job_monitoring.OwnerDisposition`
    (never ``stale`` or ``different_scope``: the page has no rule for either).
    ``row_key`` is the charge-qualified key of the row that decides it (``""``
    without one), ``job_id`` its job, ``status`` that job's status word.
    ``supercell_label`` names the relaxed cell of a usable relaxation and
    ``reason`` says why an ineligible one cannot run. ``rows`` lists every row
    the page keeps for the site in this charge state, in its form and in every
    definition, so a reader can compare the settings each was staged with.
    """

    site_id: UUID | None
    charge_state: str
    disposition: OwnerDisposition
    row_key: str = ""
    job_id: UUID | None = None
    status: str = ""
    supercell_label: str = ""
    reason: str = ""
    rows: tuple[OwnerRelaxationRow, ...] = ()

    @property
    def staged_row(self) -> OwnerRelaxationRow | None:
        """The row that decides the line, with the settings it was staged with, if any."""

        if self.job_id is not None:
            bound = next((row for row in self.rows if row.job_id == self.job_id), None)
            if bound is not None:
                return bound
        return next((row for row in self.rows if row.row_key == self.row_key), None)


def integer_supercell_matrix(
    host_lattice: Sequence[Sequence[float]],
    target_lattice: Sequence[Sequence[float]],
) -> list[list[int]] | None:
    """Return the integer matrix tiling ``host_lattice`` into ``target_lattice``, else ``None``."""

    try:
        h = np.asarray(host_lattice, dtype=float)
        t = np.asarray(target_lattice, dtype=float)
        if h.shape != (3, 3) or t.shape != (3, 3):
            return None
        matrix = np.rint(t @ np.linalg.inv(h)).astype(int)
        if not np.allclose(matrix @ h, t, atol=1e-4):
            return None
        return matrix.tolist()
    except (np.linalg.LinAlgError, ValueError):
        return None


def relaxed_supercell_label(host: Structure | None, relaxed: Structure) -> str:
    """Name the cell ``relaxed`` tiles ``host`` into: ``2×2×2``, ``Unit cell``, ``4× supercell``."""

    if host is None:
        return ""
    matrix = integer_supercell_matrix(host.lattice_vectors, relaxed.lattice_vectors)
    if matrix is None:
        return ""
    return supercell_matrix_label(matrix)


def supercell_matrix_label(matrix: Sequence[Sequence[int]] | None) -> str:
    """Name an integer supercell matrix: ``2×2×2``, ``Unit cell`` (also for ``None``), ``4× supercell``."""

    if matrix is None:
        return UNIT_CELL_TEXT
    arr = np.asarray(matrix, dtype=int)
    if np.array_equal(arr, np.eye(3, dtype=int)):
        return UNIT_CELL_TEXT
    if np.array_equal(arr, np.diag(np.diag(arr))) and np.all(np.diag(arr) > 0):
        return grid_text((int(arr[0, 0]), int(arr[1, 1]), int(arr[2, 2])))
    det = abs(int(round(float(np.linalg.det(arr)))))
    return f"{det}× supercell" if det > 1 else UNIT_CELL_TEXT


#: The settings of a relaxation row compared with another relaxation's, in the order they
#: are named: the cell, then the shared parameters that decide whether energies compare.
COMPARED_RELAXATION_SETTINGS = (
    "supercell",
    "cut_off_energy",
    "basis_precision",
    "kpoint_mp_grid",
    "kpoint_mp_spacing",
)


@dataclass(frozen=True, slots=True)
class RelaxationSettingDifference:
    """One setting a relaxation row was staged with that another relaxation does not share.

    ``setting`` is one of :data:`COMPARED_RELAXATION_SETTINGS`; ``row_value``
    and ``reference_value`` are the two values as stored (a supercell as an
    integer matrix, the identity for the unit cell).
    """

    setting: str
    row_value: object
    reference_value: object


def relaxation_quantity(value: object, default_unit: str) -> tuple[float, str] | None:
    """A stored quantity as ``(magnitude, unit)``, the unit case-folded.

    Reads ``400``, ``"400 eV"``, ``{"value": 400, "unit": "eV"}``, a value
    with a unit, and the ``(400.0, "ev")`` pairs comparisons store; a bare
    number is in ``default_unit``. ``None`` for anything else.
    """

    unit: object = default_unit
    raw: object = value
    if isinstance(value, Mapping):
        raw, unit = value.get("value"), value.get("unit") or default_unit
    elif hasattr(value, "value") and hasattr(value, "unit"):
        raw, unit = value.value, value.unit or default_unit  # type: ignore[attr-defined]
    elif isinstance(value, str):
        parts = value.split()
        raw = parts[0] if parts else ""
        unit = parts[1] if len(parts) > 1 else default_unit
    elif isinstance(value, (list, tuple)) and len(value) == 2 and isinstance(value[1], str):
        raw, unit = value
    try:
        return round(float(raw), 6), str(unit).strip().casefold()  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _grid(value: object) -> tuple[int, ...] | None:
    raw = value.split() if isinstance(value, str) else value
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        return None
    try:
        return tuple(int(component) for component in raw)
    except (TypeError, ValueError):
        return None


#: The unit a bare number of each compared quantity is in.
_DEFAULT_UNITS = {"cut_off_energy": "ev", "kpoint_mp_spacing": "1/ang"}


def _same_setting(setting: str, left: object, right: object) -> bool:
    if setting in _DEFAULT_UNITS:
        unit = _DEFAULT_UNITS[setting]
        left_q, right_q = relaxation_quantity(left, unit), relaxation_quantity(right, unit)
        if left_q is not None and right_q is not None:
            return left_q == right_q
    elif setting == "kpoint_mp_grid":
        left_grid, right_grid = _grid(left), _grid(right)
        if left_grid is not None and right_grid is not None:
            return left_grid == right_grid
    return str(left).strip().casefold() == str(right).strip().casefold()


def relaxation_row_differences(
    row: OwnerRelaxationRow,
    *,
    reference_supercell: Sequence[Sequence[int]] | None,
    reference_parameters: Mapping[str, object],
) -> tuple[RelaxationSettingDifference, ...]:
    """The settings ``row`` was staged with that differ from a reference relaxation's.

    ``reference_supercell`` is the cell the reference relaxed in (``None`` for
    the unit cell, as a row stores it) and ``reference_parameters`` the
    settings it ran with (``observed_relaxation_settings``). The cell is
    always compared; a parameter (:data:`COMPARED_RELAXATION_SETTINGS`) only
    where both name it, since a row stores only what it overrides and a value
    it inherits is not known here. Only reads.
    """

    identity = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    row_cell = row.supercell_matrix or identity
    reference_cell = (
        tuple(tuple(int(value) for value in line) for line in reference_supercell)
        if reference_supercell is not None
        else identity
    )
    differences: list[RelaxationSettingDifference] = []
    if row_cell != reference_cell:
        differences.append(RelaxationSettingDifference("supercell", row_cell, reference_cell))
    values = row.parameter_values
    for name in COMPARED_RELAXATION_SETTINGS[1:]:
        row_value, reference_value = values.get(name), reference_parameters.get(name)
        if row_value is None or reference_value is None:
            continue
        if not _same_setting(name, row_value, reference_value):
            differences.append(RelaxationSettingDifference(name, row_value, reference_value))
    return tuple(differences)


def _stored_matrix(raw: object) -> tuple[tuple[int, ...], ...] | None:
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        return None
    try:
        return tuple(tuple(int(value) for value in line) for line in raw)
    except (TypeError, ValueError):
        return None


def _row_matches(entry: object, site_id: UUID, charge_state: str) -> str:
    """The row's label when ``entry`` stages ``site_id`` in ``charge_state``, else ``""``."""

    if not isinstance(entry, Mapping) or uuid_or_none(entry.get("site_id")) != site_id:
        return ""
    row_charge = (
        canonical_charge_state(str(entry.get("charge_state") or "")) or POSITIVE_MUON_CHARGE_STATE
    )
    if row_charge != charge_state:
        return ""
    return str(entry.get("label") or "").strip()


def _owner_row(
    entry: Mapping[str, object], label: str, charge_state: str, definition_id: UUID | None, job
) -> OwnerRelaxationRow:
    raw_values = entry.get("parameter_values", entry.get("params", {}))
    return OwnerRelaxationRow(
        row_key=charge_qualified_row_key(charge_state, label),
        definition_id=definition_id,
        job_id=job.id if job is not None else None,
        supercell_matrix=_stored_matrix(entry.get("supercell_matrix")),
        parameter_values=dict(raw_values) if isinstance(raw_values, Mapping) else {},
    )


def site_relaxation_rows(
    document: ProjectDocument, site_id: UUID, charge_state: str
) -> tuple[tuple[OwnerRelaxationRow, ...], dict[UUID, Job]]:
    """Every Relaxations row that stages ``site_id`` in ``charge_state``, and their jobs.

    The page's form comes first, then each muon-relaxation definition, newest
    first; every match is kept, not only the first. A form row's job is the one
    its stored copy binds, so only the definitions' rows carry jobs.
    """

    rows: list[OwnerRelaxationRow] = []
    jobs: dict[UUID, Job] = {}
    form_state = document.ui_state.get(MUON_RELAXATION_FORM_STATE_KEY)
    form_rows = form_state.get("rows") if isinstance(form_state, Mapping) else None
    for entry in form_rows if isinstance(form_rows, list) else []:
        if label := _row_matches(entry, site_id, charge_state):
            rows.append(_owner_row(entry, label, charge_state, None, None))
    for definition in definitions_for_stage(
        document, WorkflowStage.MUON_RELAXATION, calc_type=MUON_RELAXATION_DEFINITION_CALC_TYPE
    ):
        configuration = definition.parameters.get("configuration")
        raw_rows = configuration.get("rows") if isinstance(configuration, Mapping) else None
        for entry in raw_rows if isinstance(raw_rows, list) else []:
            label = _row_matches(entry, site_id, charge_state)
            if not label:
                continue
            job = muon_relaxation_job_for_row(document, definition, label, charge_state)
            if job is not None:
                jobs[job.id] = job
            rows.append(_owner_row(entry, label, charge_state, definition.id, job))
    return tuple(rows), jobs


def _newest(jobs: Iterable[Job]) -> Job | None:
    return max(jobs, key=lambda job: (as_aware_utc(job.created_at), str(job.id)), default=None)


def site_relaxation_line(
    document: ProjectDocument,
    site_id: UUID | None,
    charge_state: str,
    *,
    relaxed: QuantumSourceCandidate | None,
    relax_rows_by_job: Mapping[UUID, Mapping[str, object]] | None = None,
) -> SiteRelaxationLine:
    """Return where ``Muon Sites > Relaxations`` stands on relaxing ``site_id`` in ``charge_state``.

    ``relaxed`` is the site's completed relaxation in that charge state, or
    ``None`` when it has none; the caller resolves it, as every reader of a
    relaxed source does (a :class:`~mufinder.services.source_candidates.QuantumSourceCandidate`).
    In order: a queued or running job of any of the site's rows is ``active``;
    a completed relaxation is ``usable``, in the cell it relaxed in; a failed,
    stopped or cancelled job (the newest) is ``ended``, as is a job that
    completed without a relaxed structure; a job written but not submitted, or
    a row without a job, is ``staged``; no row at all is ``missing``. A site
    record that is gone is ``ineligible``. ``Muon Sites > Relaxations`` has no
    rule for a relaxation of an earlier geometry or in another scope, so the
    line is never ``stale`` or ``different_scope``. Only reads.
    """

    charge = canonical_charge_state(charge_state) or POSITIVE_MUON_CHARGE_STATE
    site = document.sites.get(site_id) if site_id is not None else None
    if site is None:
        return SiteRelaxationLine(
            site_id, charge, OwnerDisposition.INELIGIBLE, reason=NO_SITE_RECORD_REASON
        )
    rows, jobs = site_relaxation_rows(document, site.id, charge)

    def row_key_for(job: Job) -> str:
        bound = next((row.row_key for row in rows if row.job_id == job.id), "")
        if bound:
            return bound
        entry = (relax_rows_by_job or muon_relaxation_rows_by_job(document)).get(job.id, {})
        label = str(entry.get("label") or "").strip()
        return charge_qualified_row_key(charge, label) if label else ""

    def line(disposition: OwnerDisposition, job: Job | None, **extra: object) -> SiteRelaxationLine:
        return SiteRelaxationLine(
            site_id=site.id,
            charge_state=charge,
            disposition=disposition,
            row_key=row_key_for(job) if job is not None else (rows[0].row_key if rows else ""),
            job_id=job.id if job is not None else None,
            status=job_status_word(job) if job is not None else "",
            rows=rows,
            **extra,  # type: ignore[arg-type]
        )

    active = _newest(job for job in jobs.values() if job.status == JobStatus.ACTIVE)
    if active is not None:
        return line(OwnerDisposition.ACTIVE, active)
    if relaxed is not None:
        host_id = document.project.host_structure_id
        host = document.structures.get(host_id) if host_id is not None else None
        return line(
            OwnerDisposition.USABLE,
            relaxed.job,
            supercell_label=relaxed_supercell_label(host, relaxed.structure),
        )
    ended = _newest(
        job for job in jobs.values() if job.status in (JobStatus.ENDED, JobStatus.COMPLETED)
    )
    if ended is not None:
        return line(OwnerDisposition.ENDED, ended)
    written = _newest(jobs.values())
    if written is not None:
        return line(OwnerDisposition.STAGED, written)
    return line(OwnerDisposition.STAGED if rows else OwnerDisposition.MISSING, None)


__all__ = [
    "COMPARED_RELAXATION_SETTINGS",
    "MUON_RELAXATION_FORM_STATE_KEY",
    "NO_SITE_RECORD_REASON",
    "OwnerRelaxationRow",
    "RelaxationSettingDifference",
    "SiteRelaxationLine",
    "integer_supercell_matrix",
    "record_site_relaxation",
    "relaxation_quantity",
    "relaxation_row_differences",
    "relaxed_supercell_label",
    "site_relaxation_line",
    "site_relaxation_rows",
    "supercell_matrix_label",
]
