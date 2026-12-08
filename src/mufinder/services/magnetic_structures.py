"""Durable, host-scoped saved magnetic structures.

Each saved magnetic structure is a
:class:`~mufinder.domain.models.SavedMagneticStructure` stored in
``document.magnetic_structures`` (persisted under
``entities/magnetic_structures/<id>.json``). Its ``model`` field holds a
canonical :class:`~mufinder.science.magnetic_structure.MagneticStructureModel`
JSON payload. Editing a saved magnetic structure's model changes the input
fingerprint of every :class:`~mufinder.domain.models.MagneticFieldRow` that
references it, so completed rows transition to ``edited``.
"""

from __future__ import annotations

from collections.abc import Mapping
import copy
import re
from typing import Any
from uuid import UUID

from mufinder.domain.models import MagneticFieldRow, SavedMagneticStructure, utc_now
from mufinder.domain.text import plural
from mufinder.persistence.codec import to_jsonable
from mufinder.science.magnetic_structure import (
    MagneticStructureModel,
    magnetic_model_from_host_spins,
)
from mufinder.services.project_document import ProjectDocument, active_host_structure

_COPY_SUFFIX_RE = re.compile(r" copy( \d+)?$", re.IGNORECASE)


def _resolved_host_id(document: ProjectDocument, host_structure_id: UUID | None) -> UUID:
    target = (
        host_structure_id if host_structure_id is not None else document.project.host_structure_id
    )
    if target is None or target not in document.structures:
        raise ValueError("Load a host structure before saving a magnetic structure.")
    return target


def canonical_magnetic_structure_model(
    model: MagneticStructureModel | Mapping[str, Any],
) -> dict[str, Any]:
    """Return canonical JSON for a ``MagneticStructureModel`` or JSON mapping."""

    if isinstance(model, MagneticStructureModel):
        parsed = model
    elif isinstance(model, Mapping):
        parsed = MagneticStructureModel.from_json(model)
    else:
        raise ValueError("Magnetic structure model must be a MagneticStructureModel or mapping.")
    encoded = to_jsonable(parsed.to_json())
    if not isinstance(encoded, dict):
        raise ValueError("Magnetic structure model failed to serialize.")
    return encoded


def magnetic_structure_model(entry: SavedMagneticStructure) -> MagneticStructureModel:
    """Decode ``entry.model`` into a :class:`MagneticStructureModel`."""

    return MagneticStructureModel.from_json(entry.model)


def list_magnetic_structures(
    document: ProjectDocument | None,
    *,
    host_structure_id: UUID | None = None,
    all_hosts: bool = False,
) -> list[SavedMagneticStructure]:
    """Return saved magnetic structures for a host (or all hosts), ordered by name."""

    if document is None:
        return []
    if all_hosts:
        items = list(document.magnetic_structures.values())
    else:
        target = (
            host_structure_id
            if host_structure_id is not None
            else document.project.host_structure_id
        )
        if target is None:
            return []
        items = [
            item
            for item in document.magnetic_structures.values()
            if item.host_structure_id == target
        ]
    items.sort(key=lambda item: (item.name.casefold(), item.created_at, str(item.id)))
    return items


def unique_magnetic_structure_name(
    document: ProjectDocument,
    *,
    host_structure_id: UUID | None,
    base_name: str,
    exclude_id: UUID | None = None,
    copy_style: bool = False,
) -> str:
    """Return a case-insensitively unique magnetic-structure name within ``host_structure_id``."""

    cleaned = str(base_name).strip() or "Magnetic structure"
    taken = {
        item.name.casefold()
        for item in list_magnetic_structures(document, host_structure_id=host_structure_id)
        if item.id != exclude_id
    }
    if cleaned.casefold() not in taken:
        return cleaned
    if copy_style:
        stem = _COPY_SUFFIX_RE.sub("", cleaned).strip() or "Magnetic structure"
        candidate = f"{stem} copy"
        number = 2
        while candidate.casefold() in taken:
            candidate = f"{stem} copy {number}"
            number += 1
        return candidate
    number = 2
    while f"{cleaned} {number}".casefold() in taken:
        number += 1
    return f"{cleaned} {number}"


def _validate_unique_name(
    document: ProjectDocument,
    *,
    host_structure_id: UUID | None,
    name: str,
    exclude_id: UUID | None = None,
) -> str:
    cleaned = str(name).strip()
    if not cleaned:
        raise ValueError("Magnetic structure name must not be empty.")
    taken = {
        item.name.casefold()
        for item in list_magnetic_structures(document, host_structure_id=host_structure_id)
        if item.id != exclude_id
    }
    if cleaned.casefold() in taken:
        raise ValueError(f"A magnetic structure named '{cleaned}' already exists for this host.")
    return cleaned


def create_magnetic_structure(
    document: ProjectDocument,
    *,
    name: str,
    model: MagneticStructureModel | Mapping[str, Any],
    host_structure_id: UUID | None = None,
    disambiguate_name: bool = False,
) -> SavedMagneticStructure:
    """Create and persist a host-scoped :class:`SavedMagneticStructure`."""

    host_id = _resolved_host_id(document, host_structure_id)
    cleaned_name = (
        unique_magnetic_structure_name(document, host_structure_id=host_id, base_name=name)
        if disambiguate_name
        else _validate_unique_name(document, host_structure_id=host_id, name=name)
    )
    entry = SavedMagneticStructure(
        name=cleaned_name,
        host_structure_id=host_id,
        model=canonical_magnetic_structure_model(model),
        created_at=utc_now(),
    )
    document.magnetic_structures[entry.id] = entry
    return entry


def update_magnetic_structure(
    document: ProjectDocument,
    structure_id: UUID,
    *,
    model: MagneticStructureModel | Mapping[str, Any],
    name: str | None = None,
) -> SavedMagneticStructure:
    """Update ``structure_id``'s model (and optionally its name)."""

    entry = document.magnetic_structures.get(structure_id)
    if entry is None:
        raise ValueError("Selected magnetic structure does not exist in this project.")
    new_name = (
        _validate_unique_name(
            document,
            host_structure_id=entry.host_structure_id,
            name=name,
            exclude_id=entry.id,
        )
        if name is not None
        else entry.name
    )
    new_model = canonical_magnetic_structure_model(model)
    entry.name = new_name
    entry.model = new_model
    return entry


def rename_magnetic_structure(
    document: ProjectDocument,
    structure_id: UUID,
    *,
    name: str,
) -> SavedMagneticStructure:
    """Rename ``structure_id`` without changing its magnetic model."""

    entry = document.magnetic_structures.get(structure_id)
    if entry is None:
        raise ValueError("Selected magnetic structure does not exist in this project.")
    entry.name = _validate_unique_name(
        document,
        host_structure_id=entry.host_structure_id,
        name=name,
        exclude_id=entry.id,
    )
    return entry


def duplicate_magnetic_structure(
    document: ProjectDocument,
    structure_id: UUID,
    *,
    name: str | None = None,
) -> SavedMagneticStructure:
    """Duplicate ``structure_id`` under the same host with a distinct name."""

    source = document.magnetic_structures.get(structure_id)
    if source is None:
        raise ValueError("Selected magnetic structure does not exist in this project.")
    if name is None:
        target_name = unique_magnetic_structure_name(
            document,
            host_structure_id=source.host_structure_id,
            base_name=source.name or "Magnetic structure",
            copy_style=True,
        )
    else:
        target_name = _validate_unique_name(
            document,
            host_structure_id=source.host_structure_id,
            name=name,
        )
    duplicate = SavedMagneticStructure(
        name=target_name,
        host_structure_id=source.host_structure_id,
        model=copy.deepcopy(source.model),
        created_at=utc_now(),
    )
    document.magnetic_structures[duplicate.id] = duplicate
    return duplicate


def rows_using_magnetic_structure(
    document: ProjectDocument | None,
    structure_id: UUID,
) -> list[MagneticFieldRow]:
    """Return every :class:`MagneticFieldRow` referencing ``structure_id``, in row order."""

    if document is None:
        return []
    rows = [
        row
        for row in document.magnetic_field_rows.values()
        if row.magnetic_structure_id == structure_id
    ]
    rows.sort(key=lambda row: (row.position, row.created_at, str(row.id)))
    return rows


def magnetic_structure_usage_count(
    document: ProjectDocument | None,
    structure_id: UUID,
) -> int:
    """Return how many :class:`MagneticFieldRow` records reference ``structure_id``."""

    return len(rows_using_magnetic_structure(document, structure_id))


def delete_magnetic_structure(
    document: ProjectDocument,
    structure_id: UUID,
    *,
    clear_in_use: bool = False,
) -> SavedMagneticStructure:
    """Delete ``structure_id``.

    Refuses with ``ValueError`` when any calculation row references it unless
    ``clear_in_use=True``, in which case dependent rows have their
    ``magnetic_structure_id`` cleared to ``None``.
    """

    entry = document.magnetic_structures.get(structure_id)
    if entry is None:
        raise ValueError("Selected magnetic structure does not exist in this project.")
    dependents = rows_using_magnetic_structure(document, structure_id)
    if dependents and not clear_in_use:
        raise ValueError(
            f"Magnetic structure '{entry.name}' is used by "
            f"{plural(len(dependents), 'calculation row')} and cannot be deleted."
        )
    removed = document.magnetic_structures.pop(structure_id)
    for row in dependents:
        row.magnetic_structure_id = None
    return removed


def build_magnetic_structure_from_host_spins(
    document: ProjectDocument,
    *,
    host_structure_id: UUID | None = None,
    name: str | None = None,
    save: bool = True,
) -> SavedMagneticStructure:
    """Build (and optionally save) a :class:`SavedMagneticStructure` from host spins/MCIF data."""

    host = (
        document.structures.get(host_structure_id)
        if host_structure_id is not None
        else active_host_structure(document)
    )
    if host is None:
        raise ValueError("Load a host structure before building a magnetic structure from spins.")
    model = magnetic_model_from_host_spins(host)
    if not model.components:
        raise ValueError("The host structure has no non-zero magnetic moments or spins.")
    default_base = f"{host.label} spins" if host.label.strip() else "Host spins"
    if not save:
        label = (
            str(name).strip()
            if name is not None and str(name).strip()
            else unique_magnetic_structure_name(
                document, host_structure_id=host.id, base_name=default_base
            )
        )
        return SavedMagneticStructure(
            name=label,
            host_structure_id=host.id,
            model=canonical_magnetic_structure_model(model),
            created_at=utc_now(),
        )
    if name is None:
        resolved_name = unique_magnetic_structure_name(
            document, host_structure_id=host.id, base_name=default_base
        )
        return create_magnetic_structure(
            document,
            name=resolved_name,
            model=model,
            host_structure_id=host.id,
        )
    return create_magnetic_structure(
        document,
        name=name,
        model=model,
        host_structure_id=host.id,
    )


__all__ = [
    "build_magnetic_structure_from_host_spins",
    "canonical_magnetic_structure_model",
    "create_magnetic_structure",
    "delete_magnetic_structure",
    "duplicate_magnetic_structure",
    "list_magnetic_structures",
    "magnetic_structure_model",
    "magnetic_structure_usage_count",
    "rename_magnetic_structure",
    "rows_using_magnetic_structure",
    "unique_magnetic_structure_name",
    "update_magnetic_structure",
]
