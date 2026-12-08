"""Durable, host-scoped saved demagnetizing sample geometries.

Each saved sample is a :class:`~mufinder.domain.models.SavedSample` stored in
``document.magnetic_samples`` (persisted under
``entities/magnetic_samples/<id>.json``). Its ``sample`` field holds a
canonical :class:`~mufinder.science.demagnetization.DemagnetizingSample` JSON
payload for any non-``none`` geometry (``sphere``, ``infinite_plate``,
``ellipsoid``, ``rectangular_prism``, ``image_plate``, ``voxel_grid``) with
optional orientation. Editing a saved sample changes the input fingerprint of
every :class:`~mufinder.domain.models.MagneticFieldRow` assigned to it, so
completed rows transition to ``edited``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
import math
import re
from typing import Any
from uuid import UUID

import numpy as np

from mufinder.domain.models import MagneticFieldRow, SavedSample, Structure, utc_now
from mufinder.domain.text import plural
from mufinder.persistence.codec import to_jsonable
from mufinder.science.demagnetization import DemagnetizingSample
from mufinder.services.project_document import ProjectDocument

#: Shapes that can be persisted as a :class:`SavedSample` (``"none"`` is ``sample_id = None``).
VALID_SAMPLE_SHAPES: frozenset[str] = frozenset(
    {
        "sphere",
        "infinite_plate",
        "ellipsoid",
        "rectangular_prism",
        "image_plate",
        "voxel_grid",
    }
)
_VALID_PLATE_AXES: frozenset[str] = frozenset({"a", "b", "c", "x", "y", "z"})
_COPY_SUFFIX_RE = re.compile(r" copy( \d+)?$", re.IGNORECASE)


def _resolved_host_id(document: ProjectDocument, host_structure_id: UUID | None) -> UUID:
    target = (
        host_structure_id if host_structure_id is not None else document.project.host_structure_id
    )
    if target is None or target not in document.structures:
        raise ValueError("Load a host structure before saving a sample.")
    return target


def _validate_positive_values(values: tuple[float, ...], label: str) -> None:
    if any(not math.isfinite(val) or val <= 0.0 for val in values):
        raise ValueError(f"{label} must be finite and positive.")


def _validate_strict_sequence(
    value: object,
    *,
    length: int,
    label: str,
    positive: bool = False,
    nonzero: bool = False,
) -> tuple[float, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != length:
        raise ValueError(f"{label} must be a sequence of {length} numbers.")
    parsed: list[float] = []
    for item in value:
        if isinstance(item, bool):
            raise ValueError(f"{label} must contain finite numbers.")
        try:
            num = float(item)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label} must contain finite numbers.") from exc
        if not math.isfinite(num):
            raise ValueError(f"{label} must contain finite numbers.")
        parsed.append(num)
    result = tuple(parsed)
    if positive:
        _validate_positive_values(result, label)
    if nonzero and not any(abs(val) > 1e-12 for val in result):
        raise ValueError(f"{label} must be a non-zero vector.")
    return result


def _validate_strict_positive_float(value: object, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be finite and positive.")
    try:
        num = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be finite and positive.") from exc
    if not math.isfinite(num) or num <= 0.0:
        raise ValueError(f"{label} must be finite and positive.")
    return num


def _validate_strict_rotation(value: object) -> None:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 3:
        raise ValueError("Sample rotation must be a 3x3 proper rotation matrix.")
    rows: list[list[float]] = []
    for row in value:
        if not isinstance(row, Sequence) or isinstance(row, (str, bytes)) or len(row) != 3:
            raise ValueError("Sample rotation must be a 3x3 proper rotation matrix.")
        parsed_row: list[float] = []
        for item in row:
            if isinstance(item, bool):
                raise ValueError("Sample rotation must contain finite numbers.")
            try:
                num = float(item)
            except (TypeError, ValueError) as exc:
                raise ValueError("Sample rotation must contain finite numbers.") from exc
            if not math.isfinite(num):
                raise ValueError("Sample rotation must contain finite numbers.")
            parsed_row.append(num)
        rows.append(parsed_row)
    matrix = np.asarray(rows, dtype=float)
    if not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-4):
        raise ValueError("Sample rotation must be orthogonal (R^T R = I).")
    if not math.isclose(float(np.linalg.det(matrix)), 1.0, abs_tol=1e-4):
        raise ValueError("Sample rotation must be proper (det(R) = +1).")


def _validate_strict_mapping_fields(mapping: Mapping[str, Any]) -> None:
    if mapping.get("semi_axes") is not None:
        _validate_strict_sequence(
            mapping["semi_axes"], length=3, label="Ellipsoid semi-axes", positive=True
        )
    if mapping.get("prism_lengths") is not None:
        _validate_strict_sequence(
            mapping["prism_lengths"], length=3, label="Rectangular prism lengths", positive=True
        )
    if mapping.get("voxel_spacing") is not None:
        _validate_strict_sequence(
            mapping["voxel_spacing"], length=3, label="Voxel spacing", positive=True
        )
    if mapping.get("plate_size") is not None:
        _validate_strict_sequence(
            mapping["plate_size"], length=2, label="Plate size", positive=True
        )
    if mapping.get("plate_thickness") is not None:
        _validate_strict_positive_float(mapping["plate_thickness"], "Plate thickness")
    if mapping.get("plate_normal_axis") is not None:
        raw_axis = mapping["plate_normal_axis"]
        if not isinstance(raw_axis, str) or raw_axis.strip().lower() not in _VALID_PLATE_AXES:
            raise ValueError(f"Unsupported plate normal axis: {raw_axis!r}.")
    if mapping.get("rotation") is not None:
        _validate_strict_rotation(mapping["rotation"])
    if mapping.get("normal_hkl") is not None:
        _validate_strict_sequence(
            mapping["normal_hkl"], length=3, label="Sample normal (h k l)", nonzero=True
        )
    if mapping.get("in_plane_uvw") is not None:
        _validate_strict_sequence(
            mapping["in_plane_uvw"], length=3, label="Sample in-plane axis [u v w]", nonzero=True
        )


def canonical_sample_payload(
    sample: DemagnetizingSample | Mapping[str, Any],
) -> dict[str, Any]:
    """Validate and serialize a :class:`DemagnetizingSample` or JSON mapping."""

    if isinstance(sample, DemagnetizingSample):
        if sample.rotation is not None:
            _validate_strict_rotation(sample.rotation)
        if sample.normal_hkl is not None:
            _validate_strict_sequence(
                sample.normal_hkl, length=3, label="Sample normal (h k l)", nonzero=True
            )
        if sample.in_plane_uvw is not None:
            _validate_strict_sequence(
                sample.in_plane_uvw, length=3, label="Sample in-plane axis [u v w]", nonzero=True
            )
        parsed = sample
    elif isinstance(sample, Mapping):
        _validate_strict_mapping_fields(sample)
        raw_shape = str(sample.get("shape", "")).strip().lower()
        normalized_mapping = dict(sample)
        normalized_mapping["shape"] = "infinite_plate" if raw_shape == "plate" else raw_shape
        if isinstance(normalized_mapping.get("plate_normal_axis"), str):
            normalized_mapping["plate_normal_axis"] = (
                normalized_mapping["plate_normal_axis"].strip().lower()
            )
        parsed = DemagnetizingSample.from_json(normalized_mapping)
    else:
        raise ValueError("Sample must be a DemagnetizingSample or mapping.")

    shape = str(parsed.shape).strip().lower()
    if shape == "plate":
        shape = "infinite_plate"
    if shape not in VALID_SAMPLE_SHAPES:
        raise ValueError(
            f"Saved sample shape must be one of {sorted(VALID_SAMPLE_SHAPES)}, got {parsed.shape!r}."
        )
    axis = str(parsed.plate_normal_axis).strip().lower()
    if shape == "infinite_plate" and axis not in _VALID_PLATE_AXES:
        raise ValueError(f"Unsupported plate normal axis: {parsed.plate_normal_axis!r}.")
    if parsed.shape != shape or (shape == "infinite_plate" and parsed.plate_normal_axis != axis):
        parsed = DemagnetizingSample.from_json(
            {**parsed.to_json(), "shape": shape, "plate_normal_axis": axis}
        )
    if shape == "ellipsoid":
        _validate_positive_values(parsed.semi_axes, "Ellipsoid semi-axes")
    elif shape == "rectangular_prism":
        _validate_positive_values(parsed.prism_lengths, "Rectangular prism lengths")
    elif shape == "image_plate":
        if parsed.plate_mask is None or len(parsed.plate_mask.shape) != 2:
            raise ValueError("Plate-from-photo sample requires a 2-D outline mask.")
        _validate_positive_values(parsed.plate_size, "Plate size")
        _validate_positive_values((parsed.plate_thickness,), "Plate thickness")
    elif shape == "voxel_grid":
        if parsed.voxels is None or len(parsed.voxels.shape) != 3:
            raise ValueError("Voxel-grid sample requires a 3-D voxel mask.")
        _validate_positive_values(parsed.voxel_spacing, "Voxel spacing")

    encoded = to_jsonable(parsed.to_json())
    if not isinstance(encoded, dict):
        raise ValueError("Sample failed to serialize.")
    return encoded


def demagnetizing_sample(
    entry: SavedSample,
    *,
    host_structure: Structure | None = None,
) -> DemagnetizingSample:
    """Decode ``entry.sample`` into a :class:`DemagnetizingSample`, resolving orientation if given."""

    parsed = DemagnetizingSample.from_json(entry.sample)
    if host_structure is not None and host_structure.lattice_vectors:
        return parsed.resolve_orientation(host_structure.lattice_vectors)
    return parsed


def list_samples(
    document: ProjectDocument | None,
    *,
    host_structure_id: UUID | None = None,
    all_hosts: bool = False,
) -> list[SavedSample]:
    """Return saved samples for a host (or all hosts), ordered by name."""

    if document is None:
        return []
    if all_hosts:
        items = list(document.magnetic_samples.values())
    else:
        target = (
            host_structure_id
            if host_structure_id is not None
            else document.project.host_structure_id
        )
        if target is None:
            return []
        items = [
            item for item in document.magnetic_samples.values() if item.host_structure_id == target
        ]
    items.sort(key=lambda item: (item.name.casefold(), item.created_at, str(item.id)))
    return items


def unique_sample_name(
    document: ProjectDocument,
    *,
    host_structure_id: UUID | None,
    base_name: str,
    exclude_id: UUID | None = None,
    copy_style: bool = False,
) -> str:
    """Return a case-insensitively unique sample name within ``host_structure_id``."""

    cleaned = str(base_name).strip() or "Sample"
    taken = {
        item.name.casefold()
        for item in list_samples(document, host_structure_id=host_structure_id)
        if item.id != exclude_id
    }
    if cleaned.casefold() not in taken:
        return cleaned
    if copy_style:
        stem = _COPY_SUFFIX_RE.sub("", cleaned).strip() or "Sample"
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
        raise ValueError("Sample name must not be empty.")
    taken = {
        item.name.casefold()
        for item in list_samples(document, host_structure_id=host_structure_id)
        if item.id != exclude_id
    }
    if cleaned.casefold() in taken:
        raise ValueError(f"A sample named '{cleaned}' already exists for this host.")
    return cleaned


def create_sample(
    document: ProjectDocument,
    *,
    name: str,
    sample: DemagnetizingSample | Mapping[str, Any],
    host_structure_id: UUID | None = None,
    disambiguate_name: bool = False,
) -> SavedSample:
    """Create and persist a host-scoped :class:`SavedSample`."""

    host_id = _resolved_host_id(document, host_structure_id)
    cleaned_name = (
        unique_sample_name(document, host_structure_id=host_id, base_name=name)
        if disambiguate_name
        else _validate_unique_name(document, host_structure_id=host_id, name=name)
    )
    entry = SavedSample(
        name=cleaned_name,
        host_structure_id=host_id,
        sample=canonical_sample_payload(sample),
        created_at=utc_now(),
    )
    document.magnetic_samples[entry.id] = entry
    return entry


def update_sample(
    document: ProjectDocument,
    sample_id: UUID,
    *,
    sample: DemagnetizingSample | Mapping[str, Any],
    name: str | None = None,
) -> SavedSample:
    """Update ``sample_id``'s geometry payload (and optionally its name)."""

    entry = document.magnetic_samples.get(sample_id)
    if entry is None:
        raise ValueError("Selected sample does not exist in this project.")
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
    new_sample = canonical_sample_payload(sample)
    entry.name = new_name
    entry.sample = new_sample
    return entry


def rename_sample(
    document: ProjectDocument,
    sample_id: UUID,
    *,
    name: str,
) -> SavedSample:
    """Rename ``sample_id`` without changing its sample geometry."""

    entry = document.magnetic_samples.get(sample_id)
    if entry is None:
        raise ValueError("Selected sample does not exist in this project.")
    entry.name = _validate_unique_name(
        document,
        host_structure_id=entry.host_structure_id,
        name=name,
        exclude_id=entry.id,
    )
    return entry


def duplicate_sample(
    document: ProjectDocument,
    sample_id: UUID,
    *,
    name: str | None = None,
) -> SavedSample:
    """Duplicate ``sample_id`` under the same host with a distinct name."""

    source = document.magnetic_samples.get(sample_id)
    if source is None:
        raise ValueError("Selected sample does not exist in this project.")
    if name is None:
        target_name = unique_sample_name(
            document,
            host_structure_id=source.host_structure_id,
            base_name=source.name or "Sample",
            copy_style=True,
        )
    else:
        target_name = _validate_unique_name(
            document,
            host_structure_id=source.host_structure_id,
            name=name,
        )
    duplicate = SavedSample(
        name=target_name,
        host_structure_id=source.host_structure_id,
        sample=copy.deepcopy(source.sample),
        created_at=utc_now(),
    )
    document.magnetic_samples[duplicate.id] = duplicate
    return duplicate


def rows_using_sample(
    document: ProjectDocument | None,
    sample_id: UUID,
) -> list[MagneticFieldRow]:
    """Return every :class:`MagneticFieldRow` referencing ``sample_id``, in row order."""

    if document is None:
        return []
    rows = [row for row in document.magnetic_field_rows.values() if row.sample_id == sample_id]
    rows.sort(key=lambda row: (row.position, row.created_at, str(row.id)))
    return rows


def sample_usage_count(
    document: ProjectDocument | None,
    sample_id: UUID,
) -> int:
    """Return how many :class:`MagneticFieldRow` records reference ``sample_id``."""

    return len(rows_using_sample(document, sample_id))


def delete_sample(
    document: ProjectDocument,
    sample_id: UUID,
    *,
    clear_in_use: bool = False,
) -> SavedSample:
    """Delete ``sample_id``.

    Refuses with ``ValueError`` when any calculation row references it unless
    ``clear_in_use=True``, in which case dependent rows have ``sample_id``
    cleared to ``None`` (no demagnetizing field).
    """

    entry = document.magnetic_samples.get(sample_id)
    if entry is None:
        raise ValueError("Selected sample does not exist in this project.")
    dependents = rows_using_sample(document, sample_id)
    if dependents and not clear_in_use:
        raise ValueError(
            f"Sample '{entry.name}' is used by "
            f"{plural(len(dependents), 'calculation row')} and cannot be deleted."
        )
    removed = document.magnetic_samples.pop(sample_id)
    for row in dependents:
        row.sample_id = None
    return removed


__all__ = [
    "VALID_SAMPLE_SHAPES",
    "canonical_sample_payload",
    "create_sample",
    "delete_sample",
    "demagnetizing_sample",
    "duplicate_sample",
    "list_samples",
    "rename_sample",
    "rows_using_sample",
    "sample_usage_count",
    "unique_sample_name",
    "update_sample",
]
