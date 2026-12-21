"""Saved workflow supercell assets and each workflow's simulation-cell selection.

A supercell asset is a :class:`~mufinder.domain.models.Structure` built from a
host structure by an integer 3x3 matrix. It records the matrix under
``properties["supercell_asset"]``, with the workflow stage it was saved from
(none when it was saved from the host page), and points at the host through
``parent_structure_id``. Assets are project-wide: the library holds one entry per
cell, and every workflow selects that entry. Each workflow stage persists which
cell it simulates (the single unit cell or one saved asset) in the
``workflow_supercells`` ``ui_state`` entry. An asset referenced by a calculation
definition is frozen: it can be renamed but not regenerated or deleted.

:class:`~mufinder.services.project_service.ProjectService` delegates its
supercell methods to the functions here, under the same names and signatures.
"""

from __future__ import annotations

import copy

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
import re
from typing import Any
from uuid import UUID

from mufinder.domain.charge_states import charge_qualified_row_key
from mufinder.domain.charge_states import (
    POSITIVE_MUON_CHARGE_STATE,
)
from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.magnetic_properties import (
    atomic_spins_from_structure,
    has_nonzero_spins,
    propagation_vector_from_structure,
)
from mufinder.domain.models import CalculationDefinition, Structure, timestamp_after
from mufinder.domain.text import UNIT_CELL_TEXT, grid_text
from mufinder.domain.workflows import MUON_RELAXATION_DEFINITION_CALC_TYPE
from mufinder.persistence.codec import parse_datetime
from mufinder.science.supercell import build_supercell_structure
from mufinder.services.project_document import (
    ProjectDocument,
    active_definition,
    active_host_structure,
    job_for_mapping_key,
    pristine_host_structure,
)
from mufinder.services.uep_sources import selected_uep_source_structure
from mufinder.workflow.muon_site import ACTIVE_MUON_RELAXATION_DEFINITION_KEY

_WORKFLOW_SUPERCELLS_STATE_KEY = "workflow_supercells"
#: Selection mode: simulate the host unit cell.
WORKFLOW_SUPERCELL_UNIT_CELL = "unit_cell"
#: Selection mode: simulate one saved supercell asset.
WORKFLOW_SUPERCELL_SAVED = "saved_supercell"
# Past tense: pages keep showing it after the supercell becomes available again.
_FALLBACK_STATUS = "Using single unit cell: the saved supercell was not available."
_IDENTITY_SUPERCELL: list[list[int]] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
_LOCKED_RELAXATION_JOB_STATUSES = frozenset({JobStatus.ACTIVE, JobStatus.COMPLETED})
_ACTIVE_PRISTINE_DEFINITION_KEY = "active_pristine_relaxation_definition_id"

#: ``ui_state`` form keys for workflows whose rows select a supercell by matrix.
ROW_SUPERCELL_FORM_KEYS: dict[WorkflowStage, str] = {
    WorkflowStage.PRISTINE_RELAXATION: "pristine_relaxation_form",
    WorkflowStage.UEP: "uep_form",
    WorkflowStage.MUON_RELAXATION: "muon_relaxation_form",
}


@dataclass(slots=True, frozen=True)
class WorkflowSupercellSelection:
    """Persisted workflow simulation-cell selection."""

    mode: str = WORKFLOW_SUPERCELL_UNIT_CELL
    structure_id: UUID | None = None


@dataclass(slots=True, frozen=True)
class WorkflowSupercellAsset:
    """Metadata for one saved reusable supercell structure."""

    structure_id: UUID
    label: str
    parent_structure_id: UUID | None
    owner_workflow_stage: WorkflowStage | None
    matrix: list[list[int]]
    source_asset_structure_id: UUID | None = None
    saved_at: datetime | None = None


@dataclass(slots=True)
class WorkflowStructureResolution:
    """Resolved workflow structure plus UI-facing selection state."""

    structure: Structure | None
    available_assets: list[WorkflowSupercellAsset]
    selection: WorkflowSupercellSelection
    normalized_selection: WorkflowSupercellSelection
    selected_asset: WorkflowSupercellAsset | None = None
    status_message: str = ""
    source_workflow_stage: WorkflowStage | None = None

    @property
    def fell_back_to_unit_cell(self) -> bool:
        """Whether a saved selection no longer resolves, so the host unit cell is used."""

        return self.structure is not None and self.normalized_selection != self.selection


def _coerce_supercell_matrix(matrix: Any) -> list[list[int]] | None:
    if not isinstance(matrix, (list, tuple)) or len(matrix) != 3:
        return None
    parsed: list[list[int]] = []
    for row in matrix:
        if not isinstance(row, (list, tuple)) or len(row) != 3:
            return None
        if any(isinstance(value, bool) for value in row):
            return None
        try:
            parsed.append([int(row[0]), int(row[1]), int(row[2])])
        except (TypeError, ValueError):
            return None
    return parsed


def _parse_saved_at(value: Any) -> datetime | None:
    try:
        parsed = parse_datetime(value) if isinstance(value, str) else None
    except ValueError:
        return None
    return parsed if parsed is not None and parsed.tzinfo is not None else None


def _parse_optional_uuid(value: Any) -> UUID | None:
    if value is None:
        return None
    try:
        return UUID(str(value))
    except (TypeError, ValueError):
        return None


def _is_positive_diagonal(matrix: Sequence[Sequence[int]]) -> bool:
    return (
        matrix[0][1] == 0
        and matrix[0][2] == 0
        and matrix[1][0] == 0
        and matrix[1][2] == 0
        and matrix[2][0] == 0
        and matrix[2][1] == 0
        and matrix[0][0] > 0
        and matrix[1][1] > 0
        and matrix[2][2] > 0
    )


def default_supercell_asset_label(matrix: Sequence[Sequence[int]]) -> str:
    """Return the persisted default label for a saved supercell asset (e.g. ``2x2x2 supercell``).

    Positive diagonal scaling matrices use ``NxMxK supercell``; signed or
    general matrices use bracketed row notation ``[a b c; d e f; g h i] supercell``.
    """

    if _is_positive_diagonal(matrix):
        token = f"{matrix[0][0]}x{matrix[1][1]}x{matrix[2][2]}"
    else:
        token = (
            f"[{matrix[0][0]} {matrix[0][1]} {matrix[0][2]}; "
            f"{matrix[1][0]} {matrix[1][1]} {matrix[1][2]}; "
            f"{matrix[2][0]} {matrix[2][1]} {matrix[2][2]}]"
        )
    return f"{token} supercell"


def _supercell_asset_properties(
    matrix: list[list[int]],
    owner_workflow_stage: WorkflowStage | None,
    source_asset_structure_id: UUID | None,
    saved_at: datetime,
) -> dict[str, Any]:
    return {
        "matrix": [list(row) for row in matrix],
        "owner_workflow_stage": (
            owner_workflow_stage.value if owner_workflow_stage is not None else None
        ),
        "source_asset_structure_id": (
            str(source_asset_structure_id) if source_asset_structure_id is not None else None
        ),
        "saved_at": saved_at.isoformat(),
    }


def _workflow_supercells_state(document: ProjectDocument) -> dict[str, Any]:
    raw_state = document.ui_state.get(_WORKFLOW_SUPERCELLS_STATE_KEY)
    if isinstance(raw_state, dict):
        return raw_state
    state: dict[str, Any] = {}
    document.ui_state[_WORKFLOW_SUPERCELLS_STATE_KEY] = state
    return state


def get_workflow_supercell_selection(
    document: ProjectDocument,
    workflow_stage: WorkflowStage,
) -> WorkflowSupercellSelection:
    """Return ``workflow_stage``'s persisted selection; anything malformed reads as the unit cell."""

    raw = _workflow_supercells_state(document).get(workflow_stage.value, {})
    if not isinstance(raw, dict):
        return WorkflowSupercellSelection()

    mode = str(raw.get("mode", WORKFLOW_SUPERCELL_UNIT_CELL)).strip().lower()
    if mode != WORKFLOW_SUPERCELL_SAVED:
        return WorkflowSupercellSelection()

    structure_id = _parse_optional_uuid(raw.get("structure_id"))
    if structure_id is None:
        return WorkflowSupercellSelection()
    return WorkflowSupercellSelection(mode=WORKFLOW_SUPERCELL_SAVED, structure_id=structure_id)


def set_workflow_supercell_selection(
    document: ProjectDocument,
    workflow_stage: WorkflowStage,
    selection: WorkflowSupercellSelection,
) -> None:
    """Persist ``workflow_stage``'s selection; a saved selection without an id stores the unit cell."""

    state = _workflow_supercells_state(document)
    if selection.mode == WORKFLOW_SUPERCELL_SAVED and selection.structure_id is not None:
        state[workflow_stage.value] = {
            "mode": WORKFLOW_SUPERCELL_SAVED,
            "structure_id": str(selection.structure_id),
        }
        return

    state[workflow_stage.value] = {"mode": WORKFLOW_SUPERCELL_UNIT_CELL}


def supercell_asset(structure: Structure) -> WorkflowSupercellAsset | None:
    """Return the asset metadata ``structure`` carries, or ``None`` when it is not a valid asset."""

    raw = structure.properties.get("supercell_asset")
    if not isinstance(raw, dict):
        return None

    matrix = _coerce_supercell_matrix(raw.get("matrix"))
    if matrix is None:
        return None

    owner = raw.get("owner_workflow_stage")
    try:
        owner_stage = WorkflowStage(str(owner)) if owner is not None else None
    except ValueError:
        return None

    return WorkflowSupercellAsset(
        structure_id=structure.id,
        label=structure.label,
        parent_structure_id=structure.parent_structure_id,
        owner_workflow_stage=owner_stage,
        matrix=matrix,
        source_asset_structure_id=_parse_optional_uuid(raw.get("source_asset_structure_id")),
        saved_at=_parse_saved_at(raw.get("saved_at")),
    )


def list_workflow_supercell_assets(
    document: ProjectDocument,
    *,
    host_structure_id: UUID | None,
) -> list[WorkflowSupercellAsset]:
    """Return the assets built from ``host_structure_id``, ordered by label."""

    if host_structure_id is None:
        return []

    assets: list[WorkflowSupercellAsset] = []
    for structure in document.structures.values():
        if structure.parent_structure_id != host_structure_id:
            continue
        asset = supercell_asset(structure)
        if asset is None:
            continue
        assets.append(asset)

    assets.sort(key=lambda asset: (asset.label.casefold(), str(asset.structure_id)))
    return assets


def _next_saved_at(document: ProjectDocument, host_structure_id: UUID | None) -> datetime:
    assets = list_workflow_supercell_assets(document, host_structure_id=host_structure_id)
    return timestamp_after(asset.saved_at for asset in assets if asset.saved_at is not None)


def latest_workflow_supercell_asset(
    document: ProjectDocument,
    *,
    host_structure_id: UUID | None,
    matrix: list[list[int]] | None = None,
) -> WorkflowSupercellAsset | None:
    """Return the last saved asset of ``host_structure_id``, of ``matrix`` when one is given.

    An asset saved before ``saved_at`` was recorded counts as older than any that has it.
    """

    matches = [
        asset
        for asset in list_workflow_supercell_assets(document, host_structure_id=host_structure_id)
        if matrix is None or asset.matrix == matrix
    ]
    oldest = datetime.min.replace(tzinfo=UTC)
    return max(matches, key=lambda asset: asset.saved_at or oldest, default=None)


def supercell_editor_seed_matrix(document: ProjectDocument) -> list[list[int]]:
    """Return the matrix the Supercell Editor opens on when no cell is in use.

    That is the active host's most recently saved supercell. A project
    without one reads its legacy ``Project.supercell_matrix``, which new projects
    leave at the identity.
    """

    host = active_host_structure(document)
    latest = latest_workflow_supercell_asset(
        document, host_structure_id=host.id if host is not None else None
    )
    if latest is not None:
        return [list(row) for row in latest.matrix]
    legacy = _coerce_supercell_matrix(document.project.supercell_matrix)
    return legacy if legacy is not None else [[1, 0, 0], [0, 1, 0], [0, 0, 1]]


def structure_atomic_spins(structure: Structure) -> list[float]:
    """Return numeric per-atom spins for a structure, defaulting missing values to zero."""

    raw = structure.properties.get("atomic_spins")
    if raw is None:
        raw = structure.properties.get("initial_magnetic_moments")

    spins = [0.0] * len(structure.species)
    saw_numeric = False
    if isinstance(raw, list):
        for index, value in enumerate(raw[: len(spins)]):
            try:
                spins[index] = float(value)
                saw_numeric = True
            except (TypeError, ValueError):
                spins[index] = 0.0

    fallback = atomic_spins_from_structure(structure, atom_count=len(spins))
    if saw_numeric:
        if supercell_asset(structure) is not None:
            return spins
        if fallback is not None and not has_nonzero_spins(spins) and has_nonzero_spins(fallback):
            return fallback
        return spins

    if fallback is not None:
        return fallback
    return spins


def _repair_legacy_supercell_asset_spins(
    *,
    host: Structure,
    structure: Structure,
    asset: WorkflowSupercellAsset,
) -> bool:
    host_spins = structure_atomic_spins(host)
    if not has_nonzero_spins(host_spins):
        return False

    raw = structure.properties.get("atomic_spins")
    raw_spins = [0.0] * len(structure.species)
    saw_numeric = False
    if isinstance(raw, list):
        for index, value in enumerate(raw[: len(raw_spins)]):
            try:
                raw_spins[index] = float(value)
                saw_numeric = True
            except (TypeError, ValueError):
                raw_spins[index] = 0.0
    if saw_numeric and has_nonzero_spins(raw_spins):
        return False

    try:
        repaired, expanded_spins = build_supercell_structure(
            host,
            asset.matrix,
            atomic_spins=host_spins,
            propagation_vector=list(propagation_vector_from_structure(host)),
        )
    except ValueError:
        return False

    if not has_nonzero_spins(expanded_spins):
        return False

    structure.lattice_vectors = [list(vector) for vector in repaired.lattice_vectors]
    structure.species = list(repaired.species)
    structure.fractional_positions = [list(position) for position in repaired.fractional_positions]
    repaired_properties = dict(repaired.properties)
    repaired_properties["supercell_asset"] = dict(structure.properties["supercell_asset"])
    structure.properties = repaired_properties
    return True


def repair_supercell_asset_if_needed(
    document: ProjectDocument,
    *,
    structure_id: UUID,
) -> bool:
    """Rebuild an asset that lacks its magnetic host's spins; return whether it was rebuilt."""

    structure = document.structures.get(structure_id)
    if structure is None:
        return False
    asset = supercell_asset(structure)
    if asset is None:
        return False
    parent_id = structure.parent_structure_id
    if parent_id is None:
        return False
    host = document.structures.get(parent_id)
    if host is None:
        return False
    return _repair_legacy_supercell_asset_spins(host=host, structure=structure, asset=asset)


def repaired_supercell_structure(
    document: ProjectDocument,
    *,
    structure_id: UUID,
) -> Structure | None:
    """Return the structure as :func:`repair_supercell_asset_if_needed` would leave it.

    A repaired copy when the asset lacks its magnetic host's spins, otherwise
    the structure itself; ``None`` when there is no such structure. The
    project is not changed, so a submission can describe its jobs before it
    is accepted.
    """

    structure = document.structures.get(structure_id)
    if structure is None:
        return None
    asset = supercell_asset(structure)
    host = (
        document.structures.get(structure.parent_structure_id)
        if structure.parent_structure_id is not None
        else None
    )
    if asset is None or host is None:
        return structure
    candidate = copy.deepcopy(structure)
    copied_asset = supercell_asset(candidate)
    if copied_asset is None or not _repair_legacy_supercell_asset_spins(
        host=host, structure=candidate, asset=copied_asset
    ):
        return structure
    return candidate


def _refresh_supercell_asset_if_needed(
    *,
    host: Structure,
    structure: Structure,
) -> None:
    if structure.parent_structure_id != host.id:
        return
    asset = supercell_asset(structure)
    if asset is None:
        return
    _repair_legacy_supercell_asset_spins(host=host, structure=structure, asset=asset)


def create_workflow_supercell_asset(
    document: ProjectDocument,
    *,
    workflow_stage: WorkflowStage | None,
    host_structure_id: UUID,
    matrix: list[list[int]],
    label: str | None = None,
    source_asset_structure_id: UUID | None = None,
    reuse_existing: bool = True,
) -> Structure:
    """Build and register an asset of ``host_structure_id``, reusing a matching one by default.

    ``workflow_stage`` records the workflow it was saved from, or ``None`` for no
    workflow. By default a saved asset with the same matrix is returned, whichever
    workflow it was saved from.
    """

    host = document.structures.get(host_structure_id)
    if host is None:
        raise ValueError("host_structure_id must reference a known structure.")

    parsed_matrix = _coerce_supercell_matrix(matrix)
    if parsed_matrix is None:
        raise ValueError("Supercell matrix must be a 3x3 integer matrix.")

    if reuse_existing:
        match = latest_workflow_supercell_asset(
            document, host_structure_id=host_structure_id, matrix=parsed_matrix
        )
        if match is not None:
            existing = document.structures[match.structure_id]
            _refresh_supercell_asset_if_needed(host=host, structure=existing)
            return existing

    structure, _expanded_spins = build_supercell_structure(
        host,
        parsed_matrix,
        atomic_spins=structure_atomic_spins(host),
        propagation_vector=list(propagation_vector_from_structure(host)),
    )
    structure.label = str(label or "").strip() or default_supercell_asset_label(parsed_matrix)
    structure.parent_structure_id = host_structure_id
    saved_at = _next_saved_at(document, host_structure_id)
    structure.properties["supercell_asset"] = _supercell_asset_properties(
        parsed_matrix, workflow_stage, source_asset_structure_id, saved_at
    )
    document.structures[structure.id] = structure
    return structure


def _row_workflow_source_structure_id(
    document: ProjectDocument,
    stage: WorkflowStage,
) -> UUID | None:
    if stage == WorkflowStage.UEP:
        source = selected_uep_source_structure(document)
    elif stage == WorkflowStage.PRISTINE_RELAXATION:
        source = pristine_host_structure(document)
    elif stage == WorkflowStage.MUON_RELAXATION:
        source = active_host_structure(document)
    else:
        return None
    return source.id if source is not None else None


def _active_relaxation_lock_context(
    document: ProjectDocument,
    stage: WorkflowStage,
) -> tuple[set[str], UUID | None]:
    """Return ``(locked_row_keys, definition_structure_id)`` for a relaxation stage.

    UEP keeps draft supercell matrices separate from recorded job settings, so
    its form rows are never locked by this check.
    """

    if stage == WorkflowStage.PRISTINE_RELAXATION:
        pristine_host = pristine_host_structure(document)
        definition = active_definition(
            document,
            WorkflowStage.PRISTINE_RELAXATION,
            active_key=_ACTIVE_PRISTINE_DEFINITION_KEY,
            input_structure_id=pristine_host.id if pristine_host is not None else None,
        )
    elif stage == WorkflowStage.MUON_RELAXATION:
        definition = active_definition(
            document,
            WorkflowStage.MUON_RELAXATION,
            calc_type=MUON_RELAXATION_DEFINITION_CALC_TYPE,
            active_key=ACTIVE_MUON_RELAXATION_DEFINITION_KEY,
        )
    else:
        return set(), None
    if definition is None:
        return set(), None
    mapping = definition.parameters.get("job_ids_by_label")
    if not isinstance(mapping, dict):
        return set(), None
    locked_keys: set[str] = set()
    for key in mapping:
        job = job_for_mapping_key(document, definition, str(key))
        if job is not None and job.status in _LOCKED_RELAXATION_JOB_STATUSES:
            locked_keys.add(str(key))
    definition_structure_id = (
        definition.input_structure_ids[0] if definition.input_structure_ids else None
    )
    return locked_keys, definition_structure_id


def _row_is_locked(
    stage: WorkflowStage,
    row: dict[str, Any],
    locked_keys: set[str],
) -> bool:
    if bool(row.get("imported", False)):
        return True
    if not locked_keys:
        return False
    label = str(row.get("label", "")).strip()
    if not label:
        return False
    if stage == WorkflowStage.PRISTINE_RELAXATION:
        return label in locked_keys
    if stage == WorkflowStage.MUON_RELAXATION:
        charge_state = str(row.get("charge_state", POSITIVE_MUON_CHARGE_STATE))
        qualified_key = charge_qualified_row_key(charge_state, label)
        if qualified_key in locked_keys:
            return True
        return charge_state == POSITIVE_MUON_CHARGE_STATE and label in locked_keys
    return False


def _form_row_source_structure_id(
    document: ProjectDocument,
    stage: WorkflowStage,
    row: dict[str, Any],
    *,
    stage_source_id: UUID | None,
    row_locked: bool,
    locked_definition_structure_id: UUID | None,
) -> UUID | None:
    if stage == WorkflowStage.MUON_RELAXATION:
        site_id = _parse_optional_uuid(row.get("site_id"))
        site = document.sites.get(site_id) if site_id is not None else None
        if site is not None and site.source_structure_id is not None:
            return site.source_structure_id
    if row_locked and locked_definition_structure_id is not None:
        return locked_definition_structure_id
    return stage_source_id


def _matching_form_rows(
    document: ProjectDocument,
    stage: WorkflowStage,
    *,
    parent_structure_id: UUID,
    matrix: list[list[int]],
    editable_only: bool,
) -> list[dict[str, Any]]:
    form = document.ui_state.get(ROW_SUPERCELL_FORM_KEYS[stage])
    if not isinstance(form, dict):
        return []
    rows = form.get("rows")
    if not isinstance(rows, list):
        return []
    stage_source_id = _row_workflow_source_structure_id(document, stage)
    locked_keys, locked_definition_structure_id = _active_relaxation_lock_context(document, stage)
    matched: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        row_locked = _row_is_locked(stage, row, locked_keys)
        if editable_only and row_locked:
            continue
        if _coerce_supercell_matrix(row.get("supercell_matrix")) != matrix:
            continue
        row_source_id = _form_row_source_structure_id(
            document,
            stage,
            row,
            stage_source_id=stage_source_id,
            row_locked=row_locked,
            locked_definition_structure_id=locked_definition_structure_id,
        )
        if row_source_id == parent_structure_id:
            matched.append(row)
    return matched


def _rows_with_matrix(raw_container: Any, matrix: list[list[int]]) -> bool:
    if not isinstance(raw_container, dict):
        return False
    rows = raw_container.get("rows")
    if not isinstance(rows, list):
        return False
    return any(
        isinstance(row, dict) and _coerce_supercell_matrix(row.get("supercell_matrix")) == matrix
        for row in rows
    )


def _has_sibling_asset_with_matrix(
    document: ProjectDocument,
    *,
    host_structure_id: UUID | None,
    matrix: list[list[int]],
    exclude_structure_id: UUID | None = None,
) -> bool:
    return any(
        asset.structure_id != exclude_structure_id and asset.matrix == matrix
        for asset in list_workflow_supercell_assets(document, host_structure_id=host_structure_id)
    )


def _definition_uses_supercell_asset(
    definition: CalculationDefinition,
    *,
    asset_structure_id: UUID,
    asset: WorkflowSupercellAsset | None,
) -> bool:
    if asset_structure_id in definition.input_structure_ids:
        return True
    if (
        asset is None
        or asset.parent_structure_id is None
        or definition.workflow_stage not in ROW_SUPERCELL_FORM_KEYS
    ):
        return False
    if asset.parent_structure_id not in definition.input_structure_ids:
        return False
    return _rows_with_matrix(definition.parameters.get("configuration"), asset.matrix)


def _replace_row_form_supercell_matrix(
    document: ProjectDocument,
    *,
    parent_structure_id: UUID | None,
    old_matrix: list[list[int]],
    new_matrix: list[list[int]] | None,
) -> None:
    if parent_structure_id is None:
        return
    if _has_sibling_asset_with_matrix(
        document, host_structure_id=parent_structure_id, matrix=old_matrix
    ):
        return
    for stage in ROW_SUPERCELL_FORM_KEYS:
        for row in _matching_form_rows(
            document,
            stage,
            parent_structure_id=parent_structure_id,
            matrix=old_matrix,
            editable_only=True,
        ):
            row["supercell_matrix"] = (
                [list(vector) for vector in new_matrix] if new_matrix is not None else None
            )


def supercell_display_label(
    document: ProjectDocument | None,
    *,
    host_structure_id: UUID | None,
    matrix: Any,
) -> str:
    """Return a user-facing label for ``matrix`` on ``host_structure_id``.

    Returns ``"Unit cell"`` for ``None`` (or an unreadable matrix). For an
    explicit 3x3 integer matrix, returns the matching saved supercell asset's
    label on ``host_structure_id`` when one exists (using the same
    label-ordered last-match rule as the row supercell picker), ``"Unit cell"``
    for an unsaved identity matrix, ``"Nx×Ny×Nz"`` for positive diagonal
    scaling, and ``"[r0; r1; r2]"`` otherwise.
    """

    parsed = _coerce_supercell_matrix(matrix)
    if parsed is None:
        return UNIT_CELL_TEXT
    if document is not None and host_structure_id is not None:
        matches = [
            asset
            for asset in list_workflow_supercell_assets(
                document, host_structure_id=host_structure_id
            )
            if asset.matrix == parsed
        ]
        if matches:
            return matches[-1].label
    if parsed == _IDENTITY_SUPERCELL:
        return UNIT_CELL_TEXT
    if _is_positive_diagonal(parsed):
        return grid_text((parsed[0][0], parsed[1][1], parsed[2][2]))
    return "[" + "; ".join(",".join(str(value) for value in row) for row in parsed) + "]"


def workflows_affected_by_supercell_asset_change(
    document: ProjectDocument,
    *,
    asset_structure_id: UUID,
    exclude_stage: WorkflowStage | None = None,
    initiating_row_matrix: Any = None,
) -> list[WorkflowStage]:
    """Return workflows whose persisted selections change if ``asset_structure_id`` is edited or deleted.

    Follows the exact rules of :func:`update_workflow_supercell_asset_matrix`
    and :func:`delete_workflow_supercell_asset`:

    - Sweep selections in ``workflow_supercells`` count when the asset belongs
      to the active host and ``stage != exclude_stage``.
    - Row-based forms count only when no sibling saved asset on
      ``asset.parent_structure_id`` retains ``asset.matrix``, ignoring
      ``imported`` rows and locked relaxation rows.
    - When ``exclude_stage`` is a row-based workflow (editing from one row on
      that page), ``exclude_stage`` is still included if rewriting the asset
      would change another editable row on that same page.
    """

    structure = document.structures.get(asset_structure_id)
    if structure is None:
        return []
    asset = supercell_asset(structure)
    host = active_host_structure(document)
    stages: set[WorkflowStage] = set()
    if host is not None and structure.parent_structure_id == host.id:
        for stage in WorkflowStage:
            if (
                stage != exclude_stage
                and get_workflow_supercell_selection(document, stage).structure_id
                == asset_structure_id
            ):
                stages.add(stage)

    if (
        asset is not None
        and asset.parent_structure_id is not None
        and not _has_sibling_asset_with_matrix(
            document,
            host_structure_id=asset.parent_structure_id,
            matrix=asset.matrix,
            exclude_structure_id=asset.structure_id,
        )
    ):
        initiating = _coerce_supercell_matrix(initiating_row_matrix)
        for stage in ROW_SUPERCELL_FORM_KEYS:
            count = len(
                _matching_form_rows(
                    document,
                    stage,
                    parent_structure_id=asset.parent_structure_id,
                    matrix=asset.matrix,
                    editable_only=True,
                )
            )
            if stage == exclude_stage:
                other_rows = count - (1 if initiating == asset.matrix else 0)
                if other_rows > 0:
                    stages.add(stage)
            elif count > 0:
                stages.add(stage)

    return [stage for stage in WorkflowStage if stage in stages]


def supercell_asset_references(
    document: ProjectDocument,
    *,
    asset_structure_id: UUID,
) -> list[str]:
    """Return user-facing references to a saved supercell asset."""

    structure = document.structures.get(asset_structure_id)
    asset = supercell_asset(structure) if structure is not None else None
    references: list[str] = []
    for definition in document.calculations.values():
        if _definition_uses_supercell_asset(
            definition, asset_structure_id=asset_structure_id, asset=asset
        ):
            references.append(
                f"{definition.workflow_stage.value} calculation '{definition.calc_type}'"
            )

    selected_stages: set[str] = set()
    for stage_value, raw in _workflow_supercells_state(document).items():
        if not isinstance(raw, dict):
            continue
        raw_id = _parse_optional_uuid(raw.get("structure_id"))
        if raw_id == asset_structure_id:
            selected_stages.add(stage_value)
            references.append(f"{stage_value} active selection")

    if asset is not None and asset.parent_structure_id is not None:
        for stage in ROW_SUPERCELL_FORM_KEYS:
            if stage.value in selected_stages:
                continue
            if _matching_form_rows(
                document,
                stage,
                parent_structure_id=asset.parent_structure_id,
                matrix=asset.matrix,
                editable_only=False,
            ):
                selected_stages.add(stage.value)
                references.append(f"{stage.value} active selection")

    return references


def workflows_selecting_supercell_asset(
    document: ProjectDocument,
    *,
    asset_structure_id: UUID,
) -> list[WorkflowStage]:
    """Return the workflow stages that simulate the asset, in workflow order.

    Includes sweep workflows selecting ``asset_structure_id`` in
    ``workflow_supercells`` (when it belongs to the active host) and row-based
    workflows whose form rows select ``(source_structure_id, matrix)``.
    """

    structure = document.structures.get(asset_structure_id)
    if structure is None:
        return []
    asset = supercell_asset(structure)
    host = active_host_structure(document)
    stages: set[WorkflowStage] = set()
    if host is not None and structure.parent_structure_id == host.id:
        for stage in WorkflowStage:
            if get_workflow_supercell_selection(document, stage).structure_id == asset_structure_id:
                stages.add(stage)
    if asset is not None and asset.parent_structure_id is not None:
        for stage in ROW_SUPERCELL_FORM_KEYS:
            if _matching_form_rows(
                document,
                stage,
                parent_structure_id=asset.parent_structure_id,
                matrix=asset.matrix,
                editable_only=False,
            ):
                stages.add(stage)
    return [stage for stage in WorkflowStage if stage in stages]


def workflows_with_jobs_using_supercell_asset(
    document: ProjectDocument,
    *,
    asset_structure_id: UUID,
) -> list[WorkflowStage]:
    """Return the workflow stages whose configured calculations froze the asset, in workflow order.

    The one test of a frozen asset: :func:`supercell_asset_is_frozen` asks whether this
    list is empty.
    """

    structure = document.structures.get(asset_structure_id)
    asset = supercell_asset(structure) if structure is not None else None
    stages = {
        definition.workflow_stage
        for definition in document.calculations.values()
        if _definition_uses_supercell_asset(
            definition, asset_structure_id=asset_structure_id, asset=asset
        )
    }
    return [stage for stage in WorkflowStage if stage in stages]


def distinct_supercell_asset_label(
    document: ProjectDocument,
    *,
    host_structure_id: UUID,
    label: str,
) -> str:
    """Return ``label``, with ``copy`` added when a saved asset of the host already has it."""

    taken = {
        asset.label.casefold()
        for asset in list_workflow_supercell_assets(document, host_structure_id=host_structure_id)
    }
    if label.casefold() not in taken:
        return label
    base = re.sub(r" copy( \d+)?$", "", label, flags=re.IGNORECASE)
    candidate = f"{base} copy"
    number = 2
    while candidate.casefold() in taken:
        candidate = f"{base} copy {number}"
        number += 1
    return candidate


def supercell_asset_is_frozen(
    document: ProjectDocument,
    *,
    asset_structure_id: UUID,
) -> bool:
    """Return whether the asset is frozen into a calculation definition.

    That is, whether :func:`workflows_with_jobs_using_supercell_asset` lists a workflow.
    """

    return bool(
        workflows_with_jobs_using_supercell_asset(document, asset_structure_id=asset_structure_id)
    )


def rename_workflow_supercell_asset(
    document: ProjectDocument,
    *,
    asset_structure_id: UUID,
    label: str,
) -> Structure:
    """Rename a saved supercell asset."""

    structure = document.structures.get(asset_structure_id)
    if structure is None or supercell_asset(structure) is None:
        raise ValueError("Selected structure is not a saved supercell asset.")
    cleaned = str(label).strip()
    if not cleaned:
        raise ValueError("Supercell name must not be empty.")
    saved_at = _next_saved_at(document, structure.parent_structure_id)
    structure.label = cleaned
    structure.properties["supercell_asset"]["saved_at"] = saved_at.isoformat()
    return structure


def update_workflow_supercell_asset_matrix(
    document: ProjectDocument,
    *,
    asset_structure_id: UUID,
    matrix: list[list[int]],
    label: str | None = None,
) -> Structure:
    """Regenerate an unfrozen saved supercell asset with a new matrix."""

    structure = document.structures.get(asset_structure_id)
    if structure is None:
        raise ValueError("Selected supercell does not exist in this project.")
    asset = supercell_asset(structure)
    if asset is None:
        raise ValueError("Selected structure is not a saved supercell asset.")
    if supercell_asset_is_frozen(document, asset_structure_id=asset_structure_id):
        raise ValueError(
            "This supercell is already used by configured calculations; save a new copy instead."
        )
    if structure.parent_structure_id is None:
        raise ValueError("Saved supercell is missing its source structure.")
    host = document.structures.get(structure.parent_structure_id)
    if host is None:
        raise ValueError("Saved supercell source structure is no longer available.")

    parsed_matrix = _coerce_supercell_matrix(matrix)
    if parsed_matrix is None:
        raise ValueError("Supercell matrix must be a 3x3 integer matrix.")

    regenerated, _expanded_spins = build_supercell_structure(
        host,
        parsed_matrix,
        atomic_spins=structure_atomic_spins(host),
        propagation_vector=list(propagation_vector_from_structure(host)),
    )
    saved_at = _next_saved_at(document, host.id)
    structure.lattice_vectors = [list(vector) for vector in regenerated.lattice_vectors]
    structure.species = list(regenerated.species)
    structure.fractional_positions = [
        list(position) for position in regenerated.fractional_positions
    ]
    structure.label = (
        str(label or "").strip() or structure.label or default_supercell_asset_label(parsed_matrix)
    )
    structure.properties = dict(regenerated.properties)
    structure.properties["supercell_asset"] = _supercell_asset_properties(
        parsed_matrix, asset.owner_workflow_stage, asset.source_asset_structure_id, saved_at
    )
    structure.parent_structure_id = host.id
    if parsed_matrix != asset.matrix:
        _replace_row_form_supercell_matrix(
            document,
            parent_structure_id=host.id,
            old_matrix=asset.matrix,
            new_matrix=parsed_matrix,
        )
    return structure


def delete_workflow_supercell_asset(
    document: ProjectDocument,
    *,
    asset_structure_id: UUID,
) -> Structure:
    """Delete an unused saved supercell asset and clear stale active selections."""

    structure = document.structures.get(asset_structure_id)
    asset = supercell_asset(structure) if structure is not None else None
    if structure is None or asset is None:
        raise ValueError("Selected structure is not a saved supercell asset.")
    if supercell_asset_is_frozen(document, asset_structure_id=asset_structure_id):
        raise ValueError(
            "This supercell is already used by configured calculations and cannot be deleted."
        )

    removed = document.structures.pop(asset_structure_id)
    state = _workflow_supercells_state(document)
    for stage_value, raw in list(state.items()):
        if not isinstance(raw, dict):
            continue
        if _parse_optional_uuid(raw.get("structure_id")) == asset_structure_id:
            state[stage_value] = {"mode": WORKFLOW_SUPERCELL_UNIT_CELL}
    _replace_row_form_supercell_matrix(
        document,
        parent_structure_id=asset.parent_structure_id,
        old_matrix=asset.matrix,
        new_matrix=None,
    )
    return removed


def use_workflow_supercell_asset(
    document: ProjectDocument,
    *,
    workflow_stage: WorkflowStage,
    asset_structure_id: UUID,
) -> Structure:
    """Select a saved asset for ``workflow_stage``; the asset is shared, not copied."""

    host = active_host_structure(document)
    if host is None:
        raise ValueError("Load a host structure before selecting a saved supercell.")

    asset_structure = document.structures.get(asset_structure_id)
    if asset_structure is None:
        raise ValueError("Selected supercell does not exist in this project.")

    asset = supercell_asset(asset_structure)
    if asset is None:
        raise ValueError("Selected structure is not a saved supercell asset.")
    if asset_structure.parent_structure_id != host.id:
        raise ValueError("Selected supercell does not belong to the active host structure.")

    _refresh_supercell_asset_if_needed(host=host, structure=asset_structure)

    set_workflow_supercell_selection(
        document,
        workflow_stage,
        WorkflowSupercellSelection(
            mode=WORKFLOW_SUPERCELL_SAVED,
            structure_id=asset_structure.id,
        ),
    )
    return asset_structure


def clear_workflow_supercell_selection(
    document: ProjectDocument,
    workflow_stage: WorkflowStage,
) -> None:
    """Reset ``workflow_stage`` to simulate the single unit cell."""

    set_workflow_supercell_selection(document, workflow_stage, WorkflowSupercellSelection())


def resolve_workflow_structure(
    document: ProjectDocument,
    workflow_stage: WorkflowStage,
    *,
    normalize_state: bool = False,
) -> WorkflowStructureResolution:
    """Return the structure ``workflow_stage`` simulates and its selection state.

    A saved selection that no longer resolves to an asset of the active host
    falls back to the host unit cell; ``normalize_state`` also writes that
    fallback back to ``ui_state``.
    """

    host = active_host_structure(document)
    selection = get_workflow_supercell_selection(document, workflow_stage)
    normalized = selection
    available_assets = list_workflow_supercell_assets(
        document,
        host_structure_id=host.id if host is not None else None,
    )

    if host is None:
        normalized = WorkflowSupercellSelection()
        if normalize_state:
            set_workflow_supercell_selection(document, workflow_stage, normalized)
        return WorkflowStructureResolution(
            structure=None,
            available_assets=[],
            selection=selection,
            normalized_selection=normalized,
            status_message="Load a host structure to choose a simulation cell.",
        )

    if selection.mode == WORKFLOW_SUPERCELL_SAVED and selection.structure_id is not None:
        selected_structure = document.structures.get(selection.structure_id)
        selected_asset = (
            supercell_asset(selected_structure) if selected_structure is not None else None
        )
        if (
            selected_structure is not None
            and selected_asset is not None
            and selected_structure.parent_structure_id == host.id
        ):
            _refresh_supercell_asset_if_needed(host=host, structure=selected_structure)
            selected_asset = supercell_asset(selected_structure)
            if selected_asset is None:
                normalized = WorkflowSupercellSelection()
                if normalize_state:
                    set_workflow_supercell_selection(document, workflow_stage, normalized)
                return WorkflowStructureResolution(
                    structure=host,
                    available_assets=available_assets,
                    selection=selection,
                    normalized_selection=normalized,
                    status_message=_FALLBACK_STATUS,
                )
            source_workflow_stage = selected_asset.owner_workflow_stage
            if selected_asset.source_asset_structure_id is not None:
                source_structure = document.structures.get(selected_asset.source_asset_structure_id)
                source_asset = (
                    supercell_asset(source_structure) if source_structure is not None else None
                )
                if source_asset is not None and source_asset.owner_workflow_stage is not None:
                    source_workflow_stage = source_asset.owner_workflow_stage
            return WorkflowStructureResolution(
                structure=selected_structure,
                available_assets=available_assets,
                selection=selection,
                normalized_selection=selection,
                selected_asset=selected_asset,
                status_message=f"Using saved supercell: {selected_structure.label}",
                source_workflow_stage=source_workflow_stage,
            )

        normalized = WorkflowSupercellSelection()
        if normalize_state:
            set_workflow_supercell_selection(document, workflow_stage, normalized)
        return WorkflowStructureResolution(
            structure=host,
            available_assets=available_assets,
            selection=selection,
            normalized_selection=normalized,
            status_message=_FALLBACK_STATUS,
        )

    if normalize_state and normalized != selection:
        set_workflow_supercell_selection(document, workflow_stage, normalized)

    return WorkflowStructureResolution(
        structure=host,
        available_assets=available_assets,
        selection=selection,
        normalized_selection=normalized,
        status_message="Using single unit cell.",
    )
