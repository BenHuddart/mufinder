"""Durable Magnetic Fields calculation rows, status projection, and calculation bridge.

Each calculation row is a :class:`~mufinder.domain.models.MagneticFieldRow`
stored in ``document.magnetic_field_rows`` (persisted under
``entities/magnetic_field_rows/<id>.json``). A row targets either a catalogue
:class:`~mufinder.domain.models.StoppingSite` or manual fractional coordinates,
paired with a :class:`~mufinder.domain.models.SavedMagneticStructure`, an
optional :class:`~mufinder.domain.models.SavedSample`, and dipolar calculation
parameters. Owned ``Result`` records carry
``data["owner"] == magnetic_field_row_owner(row.id)``.

Strict ``relaxed_structure`` invariant: :func:`row_has_relaxed_structure`
returns ``True`` if and only if the row is backed by a structural-relaxation
``StoppingSite`` (``cluster`` or ``single_relaxation``, never ``uep`` and never
manual) whose derived relaxed ``Structure`` exists in the project. Setting
``include_distortion=True`` on a UEP or manual row is refused.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
import copy
from dataclasses import dataclass, replace
from enum import StrEnum
import json
import math
import re
from typing import Any, Literal
from uuid import UUID

from mufinder.domain.magnetic_properties import is_built_magnetic_model
from mufinder.domain.models import (
    DEFAULT_CONTACT_COUPLING_UNIT,
    MAGNETIC_FIELD_ROW_OWNER_PREFIX,
    STOPPING_SITE_CLUSTER_ORIGIN,
    STOPPING_SITE_SINGLE_RELAXATION_ORIGIN,
    STOPPING_SITE_UEP_ORIGIN,
    MagneticFieldRow,
    Result,
    StoppingSite,
    Structure,
    canonical_contact_coupling_unit,
    magnetic_field_row_owner,
    utc_now,
)
from mufinder.domain.text import plural
from mufinder.persistence.codec import float_triplet_or_none, to_jsonable, uuid_or_none
from mufinder.science.demagnetization import DemagnetizingSample
from mufinder.science.magnetic_fields import (
    MagneticFieldError,
    MagneticFieldOptions,
    contact_coupling_to_angstrom_minus3,
    muon_site_clearance_error,
)
from mufinder.science.magnetic_structure import (
    MagneticStructureError,
    enabled_magnetic_components,
    host_spin_moments_moved_by_label,
    magnetic_model_from_host_spins,
)
from mufinder.services.magnetic_field_calculation import (
    MagneticFieldCalculationRequest,
    prepare_magnetic_field_calculation,
)
from mufinder.services.magnetic_field_results import (
    CALCULATION_METHOD_VERSION,
    CALCULATION_VERSION_KEY,
    HOST_MOMENT_METHOD_VERSION,
    HOST_MOMENT_METHOD_VERSION_KEY,
    MAGNETIC_DIPOLAR_TENSOR_RESULT_TYPE,
    MAGNETIC_FIELD_RESULT_TYPE,
    NUCLEAR_RELAXATION_RESULT_TYPE,
    OLDER_METHOD_RESULTS_NOTE,
    PLATE_METHOD_VERSION,
    PLATE_METHOD_VERSION_KEY,
    SPHERE_METHOD_VERSION,
    SPHERE_METHOD_VERSION_KEY,
    TRANSLATION_METHOD_VERSION,
    TRANSLATION_METHOD_VERSION_KEY,
    UEP_SITE_SOURCE,
    UNRELAXED_SITE_NOTE,
    _field_calculated_record,
    field_result_uses_older_method,
    is_unrelaxed_site_source,
    magnetic_field_owner_form,
    magnetic_field_owner_model,
    magnetic_field_result,
    magnetic_field_results,
    owner_host_moments_moved,
    recorded_host_moment_method_version,
    remove_magnetic_field_results,
    tensor_rows_with_host_moment_versions,
    translation_method_applies,
)
from mufinder.services.magnetic_field_settings import (
    CONTACT_RADIUS_DECIMALS,
    MAX_CONTACT_NEIGHBOURS,
    MAX_CONTACT_RADIUS_ANG,
    MIN_CONTACT_RADIUS_ANG,
)
from mufinder.services.magnetic_field_sites import (
    CUSTOM_SITE_SOURCE,
    RELAXATION_SITE_SOURCE,
    MagneticMuonSiteOption,
    site_cartesian_position,
)
from mufinder.services.magnetic_samples import demagnetizing_sample
from mufinder.services.magnetic_structures import (
    canonical_magnetic_structure_model,
    magnetic_structure_model,
)
from mufinder.services.project_document import ProjectDocument
from mufinder.services.quantum_results import WARNING_MARK
from mufinder.services.study_findings import input_fingerprint, record_finding
from mufinder.services.uep_results import uep_positions_close

_RELAXED_STOPPING_ORIGINS = frozenset(
    {STOPPING_SITE_CLUSTER_ORIGIN, STOPPING_SITE_SINGLE_RELAXATION_ORIGIN}
)
_DEFAULT_OPTIONS = MagneticFieldOptions()
_COPY_SUFFIX_RE = re.compile(r" copy( \d+)?$", re.IGNORECASE)
_UNSET = object()


class MagneticFieldRowStatus(StrEnum):
    """Projected calculation status of one :class:`MagneticFieldRow`."""

    INCOMPLETE = "incomplete"
    READY = "ready"
    COMPLETED = "completed"
    EDITED = "edited"
    STALE = "stale"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class MagneticFieldRowStatusInfo:
    """Projected status of a row together with the user-facing reason when not ready/completed."""

    status: MagneticFieldRowStatus
    reason: str = ""


def row_id_from_owner(owner: str) -> UUID | None:
    """Parse a row UUID from ``magnetic_field_row:<uuid>``, or ``None`` otherwise."""

    if not isinstance(owner, str) or not owner.startswith(MAGNETIC_FIELD_ROW_OWNER_PREFIX):
        return None
    return uuid_or_none(owner[len(MAGNETIC_FIELD_ROW_OWNER_PREFIX) :])


def list_magnetic_field_rows(
    document: ProjectDocument | None,
    *,
    host_structure_id: UUID | None = None,
    all_hosts: bool = False,
) -> list[MagneticFieldRow]:
    """Return calculation rows for a host (or all hosts), ordered by position."""

    if document is None:
        return []
    if all_hosts:
        rows = list(document.magnetic_field_rows.values())
    else:
        target = (
            host_structure_id
            if host_structure_id is not None
            else document.project.host_structure_id
        )
        if target is None:
            return []
        rows = [
            row for row in document.magnetic_field_rows.values() if row.host_structure_id == target
        ]
    rows.sort(key=lambda row: (row.position, row.created_at, str(row.id)))
    return rows


def unique_row_label(
    document: ProjectDocument,
    *,
    host_structure_id: UUID | None,
    base_label: str,
    exclude_id: UUID | None = None,
    copy_style: bool = False,
) -> str:
    """Return a case-insensitively unique row label within ``host_structure_id``."""

    cleaned = str(base_label).strip() or "Muon site"
    taken = {
        row.label.casefold()
        for row in list_magnetic_field_rows(document, host_structure_id=host_structure_id)
        if row.id != exclude_id
    }
    if cleaned.casefold() not in taken:
        return cleaned
    if copy_style:
        stem = _COPY_SUFFIX_RE.sub("", cleaned).strip() or "Muon site"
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


def _validate_unique_row_label(
    document: ProjectDocument,
    *,
    host_structure_id: UUID | None,
    label: str,
    exclude_id: UUID | None = None,
) -> str:
    cleaned = str(label).strip()
    if not cleaned:
        raise ValueError("Calculation row label must not be empty.")
    taken = {
        row.label.casefold()
        for row in list_magnetic_field_rows(document, host_structure_id=host_structure_id)
        if row.id != exclude_id
    }
    if cleaned.casefold() in taken:
        raise ValueError(f"A calculation row named '{cleaned}' already exists for this host.")
    return cleaned


def _derived_relaxed_structure_id_for_stopping_site(
    document: ProjectDocument, site: StoppingSite
) -> UUID | None:
    if site.origin_kind not in _RELAXED_STOPPING_ORIGINS:
        return None
    if site.representative_job_id is not None:
        runs = sorted(
            (run for run in document.runs.values() if run.job_id == site.representative_job_id),
            key=lambda run: (run.run_index, str(run.id)),
            reverse=True,
        )
        for run in runs:
            result = document.results.get(run.result_id) if run.result_id is not None else None
            if result is None:
                result = next(
                    (res for res in document.results.values() if res.calculation_run_id == run.id),
                    None,
                )
            if result is None:
                continue
            for structure_id in result.derived_structure_ids:
                if structure_id in document.structures:
                    return structure_id
    if site.representative_site_id is not None:
        muon_site = document.sites.get(site.representative_site_id)
        if muon_site is not None and muon_site.relaxation_run_id is not None:
            run = document.runs.get(muon_site.relaxation_run_id)
            result = (
                document.results.get(run.result_id)
                if run is not None and run.result_id is not None
                else next(
                    (
                        res
                        for res in document.results.values()
                        if res.calculation_run_id == muon_site.relaxation_run_id
                    ),
                    None,
                )
            )
            if result is not None:
                for structure_id in result.derived_structure_ids:
                    if structure_id in document.structures:
                        return structure_id
    return None


def row_relaxed_structure_id(
    document: ProjectDocument | None, row: MagneticFieldRow
) -> UUID | None:
    """Return the derived relaxed ``Structure.id`` backing ``row``, or ``None``.

    Returns a UUID if and only if ``row`` is backed by a structural-relaxation
    :class:`StoppingSite` (``cluster`` or ``single_relaxation``, never ``uep``
    and never manual) whose derived relaxed ``Structure`` exists in
    ``document.structures``.
    """

    if document is None or row.stopping_site_id is None:
        return None
    site = document.stopping_sites.get(row.stopping_site_id)
    if site is None:
        return None
    return _derived_relaxed_structure_id_for_stopping_site(document, site)


def row_relaxed_structure(
    document: ProjectDocument | None, row: MagneticFieldRow
) -> Structure | None:
    """Return the derived relaxed :class:`Structure` backing ``row``, or ``None``."""

    structure_id = row_relaxed_structure_id(document, row)
    if document is None or structure_id is None:
        return None
    return document.structures.get(structure_id)


def row_has_relaxed_structure(document: ProjectDocument | None, row: MagneticFieldRow) -> bool:
    """Return ``True`` iff ``row`` has a live structural-relaxation ``Structure``."""

    return row_relaxed_structure_id(document, row) is not None


def row_fractional_position(
    document: ProjectDocument | None, row: MagneticFieldRow
) -> tuple[float, float, float] | None:
    """Return the resolved host-cell fractional position for ``row``, or ``None``."""

    if row.stopping_site_id is not None:
        if document is None:
            return None
        site = document.stopping_sites.get(row.stopping_site_id)
        if site is None:
            return None
        triplet = float_triplet_or_none(site.fractional_position)
        if triplet is None or not all(math.isfinite(val) for val in triplet):
            return None
        return triplet
    if row.manual_fractional_position is not None:
        triplet = float_triplet_or_none(row.manual_fractional_position)
        if triplet is None or not all(math.isfinite(val) for val in triplet):
            return None
        return triplet
    return None


def row_site_text(document: ProjectDocument | None, row: MagneticFieldRow) -> str:
    """Return the concise user-facing site label for ``row``."""

    if row.stopping_site_id is not None:
        site = document.stopping_sites.get(row.stopping_site_id) if document is not None else None
        if site is None:
            return "Missing site"
        name = site.name.strip() or "Muon site"
        is_uep = site.origin_kind == STOPPING_SITE_UEP_ORIGIN
        return f"{name} (UEP)" if is_uep and "uep" not in name.casefold() else name
    pos = row_fractional_position(document, row)
    if pos is None:
        return "Manual unavailable"
    return f"Manual ({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f})"


def row_site_source(document: ProjectDocument | None, row: MagneticFieldRow) -> str:
    """Return the calculation site source key for ``row``."""

    if row.stopping_site_id is not None:
        site = document.stopping_sites.get(row.stopping_site_id) if document is not None else None
        if site is not None and site.origin_kind == STOPPING_SITE_UEP_ORIGIN:
            return UEP_SITE_SOURCE
        return RELAXATION_SITE_SOURCE
    return CUSTOM_SITE_SOURCE


def _validated_fractional_triplet(value: Sequence[float], label: str) -> tuple[float, float, float]:
    triplet = float_triplet_or_none(value)
    if triplet is None or not all(math.isfinite(item) for item in triplet):
        raise ValueError(f"{label} must be three finite numbers.")
    return triplet


def _validated_contact_coupling(value: float) -> float:
    if isinstance(value, bool):
        raise ValueError("Contact coupling must be a finite number.")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError("Contact coupling must be a finite number.")
    return parsed


def _validated_contact_unit(unit: str) -> str:
    return canonical_contact_coupling_unit(unit, strict=True)


def _validated_contact_nnn(value: int | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("Contact neighbours must be an integer.")
    if not (1 <= value <= MAX_CONTACT_NEIGHBOURS):
        raise ValueError(f"Contact neighbours must be between 1 and {MAX_CONTACT_NEIGHBOURS}.")
    return int(value)


def _validated_measured_magnetization(
    use_measured: bool,
    measured: Sequence[float] | None,
) -> tuple[float, float, float] | None:
    parsed = (
        None
        if measured is None
        else _validated_fractional_triplet(measured, "Measured magnetization")
    )
    if use_measured and parsed is None:
        raise ValueError("Enter a measured magnetization vector when using measured magnetization.")
    return parsed


def _validated_contact_rcont(value: float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("Contact radius must be a finite number.")
    parsed = float(value)
    if not math.isfinite(parsed) or not (
        MIN_CONTACT_RADIUS_ANG <= parsed <= MAX_CONTACT_RADIUS_ANG
    ):
        raise ValueError(
            f"Contact radius must be between {MIN_CONTACT_RADIUS_ANG} and "
            f"{MAX_CONTACT_RADIUS_ANG} Å."
        )
    return round(parsed, CONTACT_RADIUS_DECIMALS)


def _validate_structure_and_sample_refs(
    document: ProjectDocument,
    *,
    host_structure_id: UUID,
    magnetic_structure_id: UUID | None,
    sample_id: UUID | None,
) -> None:
    if magnetic_structure_id is not None:
        saved_struct = document.magnetic_structures.get(magnetic_structure_id)
        if saved_struct is None:
            raise ValueError("Selected magnetic structure does not exist in this project.")
        if (
            saved_struct.host_structure_id is not None
            and saved_struct.host_structure_id != host_structure_id
        ):
            raise ValueError(
                "Selected magnetic structure does not belong to this row's host structure."
            )
    if sample_id is not None:
        saved_sample = document.magnetic_samples.get(sample_id)
        if saved_sample is None:
            raise ValueError("Selected sample does not exist in this project.")
        if (
            saved_sample.host_structure_id is not None
            and saved_sample.host_structure_id != host_structure_id
        ):
            raise ValueError("Selected sample does not belong to this row's host structure.")


def _next_row_position(document: ProjectDocument, host_structure_id: UUID) -> int:
    rows = list_magnetic_field_rows(document, host_structure_id=host_structure_id)
    if not rows:
        return 0
    return max(row.position for row in rows) + 1


def add_row_from_stopping_site(
    document: ProjectDocument,
    stopping_site_id: UUID,
    *,
    label: str | None = None,
    magnetic_structure_id: UUID | None = None,
    sample_id: UUID | None = None,
    include_equivalent_sites: bool = True,
    include_distortion: bool = False,
    contact_coupling: float = 0.0,
    contact_coupling_unit: str = DEFAULT_CONTACT_COUPLING_UNIT,
    contact_nnn: int | None = None,
    contact_rcont: float | None = None,
    use_measured_magnetization: bool = False,
    measured_magnetization: Sequence[float] | None = None,
    host_structure_id: UUID | None = None,
    disambiguate_label: bool = True,
) -> MagneticFieldRow:
    """Create and persist a :class:`MagneticFieldRow` backed by ``stopping_site_id``."""

    site = document.stopping_sites.get(stopping_site_id)
    if site is None:
        raise ValueError("Selected stopping site does not exist in this project.")
    if host_structure_id is not None:
        host_id = host_structure_id
    elif (
        document.project.host_structure_id is not None
        and document.project.host_structure_id in document.structures
    ):
        host_id = document.project.host_structure_id
    else:
        host_id = site.host_structure_id
    if host_id is None or host_id not in document.structures:
        raise ValueError("Load a host structure before adding a field calculation row.")
    _validate_structure_and_sample_refs(
        document,
        host_structure_id=host_id,
        magnetic_structure_id=magnetic_structure_id,
        sample_id=sample_id,
    )
    has_relaxed = _derived_relaxed_structure_id_for_stopping_site(document, site) is not None
    if include_distortion and not has_relaxed:
        raise ValueError("Muon-induced distortion correction requires a relaxed structure.")

    base_label = site.name or "Muon site" if label is None else str(label).strip()
    if not base_label:
        raise ValueError("Calculation row label must not be empty.")
    resolved_label = (
        unique_row_label(document, host_structure_id=host_id, base_label=base_label)
        if disambiguate_label
        else _validate_unique_row_label(document, host_structure_id=host_id, label=base_label)
    )
    use_measured = bool(use_measured_magnetization)
    validated_measured = _validated_measured_magnetization(use_measured, measured_magnetization)
    row = MagneticFieldRow(
        label=resolved_label,
        host_structure_id=host_id,
        stopping_site_id=site.id,
        manual_fractional_position=None,
        magnetic_structure_id=magnetic_structure_id,
        sample_id=sample_id,
        include_equivalent_sites=bool(include_equivalent_sites),
        include_distortion=bool(include_distortion),
        contact_coupling=_validated_contact_coupling(contact_coupling),
        contact_coupling_unit=_validated_contact_unit(contact_coupling_unit),
        contact_nnn=_validated_contact_nnn(contact_nnn),
        contact_rcont=_validated_contact_rcont(contact_rcont),
        use_measured_magnetization=use_measured,
        measured_magnetization=validated_measured,
        position=_next_row_position(document, host_id),
        created_at=utc_now(),
    )
    document.magnetic_field_rows[row.id] = row
    return row


def add_manual_row(
    document: ProjectDocument,
    fractional_position: Sequence[float],
    *,
    label: str = "Custom site",
    host_structure_id: UUID | None = None,
    magnetic_structure_id: UUID | None = None,
    sample_id: UUID | None = None,
    include_equivalent_sites: bool = True,
    include_distortion: bool = False,
    contact_coupling: float = 0.0,
    contact_coupling_unit: str = DEFAULT_CONTACT_COUPLING_UNIT,
    contact_nnn: int | None = None,
    contact_rcont: float | None = None,
    use_measured_magnetization: bool = False,
    measured_magnetization: Sequence[float] | None = None,
    disambiguate_label: bool = True,
) -> MagneticFieldRow:
    """Create and persist a :class:`MagneticFieldRow` at manual fractional coordinates."""

    if include_distortion:
        raise ValueError(
            "Muon-induced distortion correction is not available for manual muon sites."
        )
    host_id = (
        host_structure_id if host_structure_id is not None else document.project.host_structure_id
    )
    if host_id is None or host_id not in document.structures:
        raise ValueError("Load a host structure before adding a field calculation row.")
    _validate_structure_and_sample_refs(
        document,
        host_structure_id=host_id,
        magnetic_structure_id=magnetic_structure_id,
        sample_id=sample_id,
    )
    coords = _validated_fractional_triplet(fractional_position, "Manual fractional position")
    cleaned = str(label).strip()
    if not cleaned:
        raise ValueError("Calculation row label must not be empty.")
    resolved_label = (
        unique_row_label(document, host_structure_id=host_id, base_label=cleaned)
        if disambiguate_label
        else _validate_unique_row_label(document, host_structure_id=host_id, label=cleaned)
    )
    use_measured = bool(use_measured_magnetization)
    validated_measured = _validated_measured_magnetization(use_measured, measured_magnetization)
    row = MagneticFieldRow(
        label=resolved_label,
        host_structure_id=host_id,
        stopping_site_id=None,
        manual_fractional_position=coords,
        magnetic_structure_id=magnetic_structure_id,
        sample_id=sample_id,
        include_equivalent_sites=bool(include_equivalent_sites),
        include_distortion=False,
        contact_coupling=_validated_contact_coupling(contact_coupling),
        contact_coupling_unit=_validated_contact_unit(contact_coupling_unit),
        contact_nnn=_validated_contact_nnn(contact_nnn),
        contact_rcont=_validated_contact_rcont(contact_rcont),
        use_measured_magnetization=use_measured,
        measured_magnetization=validated_measured,
        position=_next_row_position(document, host_id),
        created_at=utc_now(),
    )
    document.magnetic_field_rows[row.id] = row
    return row


def duplicate_row(
    document: ProjectDocument,
    row_id: UUID,
    *,
    label: str | None = None,
) -> MagneticFieldRow:
    """Duplicate ``row_id``'s configuration as a fresh row without copying stored results."""

    source = document.magnetic_field_rows.get(row_id)
    if source is None:
        raise ValueError("Selected calculation row does not exist in this project.")
    if label is None:
        resolved_label = unique_row_label(
            document,
            host_structure_id=source.host_structure_id,
            base_label=source.label or "Muon site",
            copy_style=True,
        )
    else:
        resolved_label = _validate_unique_row_label(
            document,
            host_structure_id=source.host_structure_id,
            label=label,
        )
    next_pos = (
        _next_row_position(document, source.host_structure_id)
        if source.host_structure_id is not None
        else source.position + 1
    )
    include_distortion = source.include_distortion and row_has_relaxed_structure(document, source)
    copy_row = MagneticFieldRow(
        label=resolved_label,
        host_structure_id=source.host_structure_id,
        stopping_site_id=source.stopping_site_id,
        manual_fractional_position=source.manual_fractional_position,
        magnetic_structure_id=source.magnetic_structure_id,
        sample_id=source.sample_id,
        include_equivalent_sites=source.include_equivalent_sites,
        include_distortion=include_distortion,
        contact_coupling=source.contact_coupling,
        contact_coupling_unit=source.contact_coupling_unit,
        contact_nnn=source.contact_nnn,
        contact_rcont=source.contact_rcont,
        use_measured_magnetization=source.use_measured_magnetization,
        measured_magnetization=source.measured_magnetization,
        calculated_fingerprint=None,
        last_error="",
        position=next_pos,
        legacy_owner="",
        dipolar_tensor_selector=copy.deepcopy(source.dipolar_tensor_selector),
        nuclear_relaxation_options=copy.deepcopy(source.nuclear_relaxation_options),
        created_at=utc_now(),
    )
    document.magnetic_field_rows[copy_row.id] = copy_row
    return copy_row


@dataclass(frozen=True, slots=True)
class _ValidatedRowUpdate:
    label: str
    stopping_site_id: UUID | None
    manual_fractional_position: tuple[float, float, float] | None
    magnetic_structure_id: UUID | None
    sample_id: UUID | None
    include_equivalent_sites: bool
    include_distortion: bool
    contact_coupling: float
    contact_coupling_unit: str
    contact_nnn: int | None
    contact_rcont: float | None
    use_measured_magnetization: bool
    measured_magnetization: tuple[float, float, float] | None
    inputs_changed: bool
    has_last_error: bool
    last_error: str


def _prepare_row_update(
    document: ProjectDocument,
    row_id: UUID,
    *,
    label: Any = _UNSET,
    stopping_site_id: Any = _UNSET,
    manual_fractional_position: Any = _UNSET,
    magnetic_structure_id: Any = _UNSET,
    sample_id: Any = _UNSET,
    include_equivalent_sites: Any = _UNSET,
    include_distortion: Any = _UNSET,
    contact_coupling: Any = _UNSET,
    contact_coupling_unit: Any = _UNSET,
    contact_nnn: Any = _UNSET,
    contact_rcont: Any = _UNSET,
    use_measured_magnetization: Any = _UNSET,
    measured_magnetization: Any = _UNSET,
    last_error: Any = _UNSET,
) -> tuple[MagneticFieldRow, _ValidatedRowUpdate]:
    """Validate one row update without mutating ``row_id``."""

    row = document.magnetic_field_rows.get(row_id)
    if row is None:
        raise ValueError("Selected calculation row does not exist in this project.")

    new_label = row.label
    if label is not _UNSET:
        new_label = _validate_unique_row_label(
            document,
            host_structure_id=row.host_structure_id,
            label=str(label),
            exclude_id=row.id,
        )

    new_stopping_site_id = row.stopping_site_id
    new_manual_pos = row.manual_fractional_position
    if stopping_site_id is not _UNSET and manual_fractional_position is not _UNSET:
        if stopping_site_id is not None and manual_fractional_position is not None:
            raise ValueError(
                "A calculation row cannot specify both a stopping site and manual coordinates."
            )
    if stopping_site_id is not _UNSET:
        if stopping_site_id is not None:
            site = document.stopping_sites.get(stopping_site_id)
            if site is None:
                raise ValueError("Selected stopping site does not exist in this project.")
            if (
                row.host_structure_id is not None
                and site.host_structure_id is not None
                and site.host_structure_id != row.host_structure_id
            ):
                raise ValueError(
                    "Selected stopping site does not belong to this row's host structure."
                )
            new_stopping_site_id = site.id
            new_manual_pos = None
        else:
            new_stopping_site_id = None
    if manual_fractional_position is not _UNSET:
        if manual_fractional_position is not None:
            new_manual_pos = _validated_fractional_triplet(
                manual_fractional_position, "Manual fractional position"
            )
            new_stopping_site_id = None
        else:
            new_manual_pos = None

    new_mag_struct_id = (
        row.magnetic_structure_id if magnetic_structure_id is _UNSET else magnetic_structure_id
    )
    new_sample_id = row.sample_id if sample_id is _UNSET else sample_id
    if row.host_structure_id is not None:
        _validate_structure_and_sample_refs(
            document,
            host_structure_id=row.host_structure_id,
            magnetic_structure_id=new_mag_struct_id,
            sample_id=new_sample_id,
        )

    probe = MagneticFieldRow(
        id=row.id,
        host_structure_id=row.host_structure_id,
        stopping_site_id=new_stopping_site_id,
        manual_fractional_position=new_manual_pos,
    )
    has_relaxed = row_has_relaxed_structure(document, probe)
    if include_distortion is not _UNSET:
        requested_distortion = bool(include_distortion)
        if requested_distortion and not has_relaxed:
            raise ValueError("Muon-induced distortion correction requires a relaxed structure.")
        new_include_distortion = requested_distortion
    else:
        # Clamping when a row switches to an unrelaxed UEP or manual site.
        new_include_distortion = row.include_distortion and has_relaxed

    new_equiv = (
        row.include_equivalent_sites
        if include_equivalent_sites is _UNSET
        else bool(include_equivalent_sites)
    )
    new_coupling = (
        row.contact_coupling
        if contact_coupling is _UNSET
        else _validated_contact_coupling(contact_coupling)
    )
    new_unit = (
        row.contact_coupling_unit
        if contact_coupling_unit is _UNSET
        else _validated_contact_unit(contact_coupling_unit)
    )
    new_nnn = row.contact_nnn if contact_nnn is _UNSET else _validated_contact_nnn(contact_nnn)
    new_rcont = (
        row.contact_rcont if contact_rcont is _UNSET else _validated_contact_rcont(contact_rcont)
    )
    new_use_meas = (
        row.use_measured_magnetization
        if use_measured_magnetization is _UNSET
        else bool(use_measured_magnetization)
    )
    if measured_magnetization is _UNSET:
        new_meas = row.measured_magnetization
    elif measured_magnetization is None:
        new_meas = None
    else:
        new_meas = _validated_fractional_triplet(measured_magnetization, "Measured magnetization")
    if new_use_meas and new_meas is None:
        raise ValueError("Enter a measured magnetization vector when using measured magnetization.")

    inputs_changed = (
        new_stopping_site_id != row.stopping_site_id
        or new_manual_pos != row.manual_fractional_position
        or new_mag_struct_id != row.magnetic_structure_id
        or new_sample_id != row.sample_id
        or new_equiv != row.include_equivalent_sites
        or new_include_distortion != row.include_distortion
        or new_coupling != row.contact_coupling
        or new_unit != row.contact_coupling_unit
        or new_nnn != row.contact_nnn
        or new_rcont != row.contact_rcont
        or new_use_meas != row.use_measured_magnetization
        or new_meas != row.measured_magnetization
    )

    return row, _ValidatedRowUpdate(
        label=new_label,
        stopping_site_id=new_stopping_site_id,
        manual_fractional_position=new_manual_pos,
        magnetic_structure_id=new_mag_struct_id,
        sample_id=new_sample_id,
        include_equivalent_sites=new_equiv,
        include_distortion=new_include_distortion,
        contact_coupling=new_coupling,
        contact_coupling_unit=new_unit,
        contact_nnn=new_nnn,
        contact_rcont=new_rcont,
        use_measured_magnetization=new_use_meas,
        measured_magnetization=new_meas,
        inputs_changed=inputs_changed,
        has_last_error=last_error is not _UNSET,
        last_error=str(last_error) if last_error is not _UNSET and last_error is not None else "",
    )


def _commit_row_update(row: MagneticFieldRow, validated: _ValidatedRowUpdate) -> MagneticFieldRow:
    row.label = validated.label
    row.stopping_site_id = validated.stopping_site_id
    row.manual_fractional_position = validated.manual_fractional_position
    row.magnetic_structure_id = validated.magnetic_structure_id
    row.sample_id = validated.sample_id
    row.include_equivalent_sites = validated.include_equivalent_sites
    row.include_distortion = validated.include_distortion
    row.contact_coupling = validated.contact_coupling
    row.contact_coupling_unit = validated.contact_coupling_unit
    row.contact_nnn = validated.contact_nnn
    row.contact_rcont = validated.contact_rcont
    row.use_measured_magnetization = validated.use_measured_magnetization
    row.measured_magnetization = validated.measured_magnetization
    if validated.has_last_error:
        row.last_error = validated.last_error
    elif validated.inputs_changed:
        row.last_error = ""
    return row


def update_row(
    document: ProjectDocument,
    row_id: UUID,
    *,
    label: Any = _UNSET,
    stopping_site_id: Any = _UNSET,
    manual_fractional_position: Any = _UNSET,
    magnetic_structure_id: Any = _UNSET,
    sample_id: Any = _UNSET,
    include_equivalent_sites: Any = _UNSET,
    include_distortion: Any = _UNSET,
    contact_coupling: Any = _UNSET,
    contact_coupling_unit: Any = _UNSET,
    contact_nnn: Any = _UNSET,
    contact_rcont: Any = _UNSET,
    use_measured_magnetization: Any = _UNSET,
    measured_magnetization: Any = _UNSET,
    last_error: Any = _UNSET,
) -> MagneticFieldRow:
    """Update one or more fields of ``row_id`` while enforcing row invariants."""

    row, validated = _prepare_row_update(
        document,
        row_id,
        label=label,
        stopping_site_id=stopping_site_id,
        manual_fractional_position=manual_fractional_position,
        magnetic_structure_id=magnetic_structure_id,
        sample_id=sample_id,
        include_equivalent_sites=include_equivalent_sites,
        include_distortion=include_distortion,
        contact_coupling=contact_coupling,
        contact_coupling_unit=contact_coupling_unit,
        contact_nnn=contact_nnn,
        contact_rcont=contact_rcont,
        use_measured_magnetization=use_measured_magnetization,
        measured_magnetization=measured_magnetization,
        last_error=last_error,
    )
    return _commit_row_update(row, validated)


@dataclass(frozen=True, slots=True)
class MagneticFieldRowPatch:
    """Only the fields edited for one or more :class:`MagneticFieldRow` records.

    Fields not named in ``changed_fields`` are left untouched when applied to rows,
    preserving per-row values for any ``<mixed>`` multi-row field left unedited.
    ``measured_magnetization_components`` tracks per-component ``(Mx, My, Mz)``
    overrides independently so editing one component preserves untouched components
    on each row without coercing blanks to zeros.
    """

    manual_fractional_position: tuple[float, float, float] | None = None
    include_equivalent_sites: bool | None = None
    include_distortion: bool | None = None
    contact_coupling: float | None = None
    contact_coupling_unit: str | None = None
    contact_nnn: int | None = None
    contact_rcont: float | None = None
    use_measured_magnetization: bool | None = None
    measured_magnetization: tuple[float, float, float] | None = None
    measured_magnetization_components: tuple[float | None, float | None, float | None] = (
        None,
        None,
        None,
    )
    changed_fields: frozenset[str] = frozenset()

    def resolved_measured_magnetization_for_row(
        self, row: MagneticFieldRow
    ) -> tuple[float, float, float] | None:
        """Merge component overrides onto ``row.measured_magnetization`` without inventing zeros."""

        if "measured_magnetization" not in self.changed_fields:
            return row.measured_magnetization
        if self.measured_magnetization is not None:
            return self.measured_magnetization
        existing = row.measured_magnetization
        merged: list[float] = []
        for index, override in enumerate(self.measured_magnetization_components):
            if override is not None:
                merged.append(float(override))
            elif existing is not None:
                merged.append(float(existing[index]))
            else:
                return None
        return (merged[0], merged[1], merged[2])

    def update_kwargs_for_row(self, row: MagneticFieldRow) -> tuple[dict[str, Any], bool]:
        """Return ``(update_row_kwargs, skipped_measured_magnetization)`` for ``row``.

        Measured-magnetisation changes are applied only to rows with an assigned
        sample (``row.sample_id is not None``); unsampled rows are skipped and
        reported via ``skipped_measured_magnetization=True``.
        """

        kwargs: dict[str, Any] = {}
        for field_name in (
            "manual_fractional_position",
            "include_equivalent_sites",
            "include_distortion",
            "contact_coupling",
            "contact_coupling_unit",
            "contact_nnn",
            "contact_rcont",
        ):
            if field_name in self.changed_fields:
                kwargs[field_name] = getattr(self, field_name)

        measured_changed = bool(
            {"use_measured_magnetization", "measured_magnetization"} & self.changed_fields
        )
        skipped_measured = False
        if measured_changed:
            if row.sample_id is None:
                skipped_measured = True
            else:
                if "use_measured_magnetization" in self.changed_fields:
                    kwargs["use_measured_magnetization"] = self.use_measured_magnetization
                if "measured_magnetization" in self.changed_fields:
                    merged = self.resolved_measured_magnetization_for_row(row)
                    will_use = (
                        bool(kwargs["use_measured_magnetization"])
                        if "use_measured_magnetization" in kwargs
                        else bool(row.use_measured_magnetization)
                    )
                    if merged is not None:
                        kwargs["measured_magnetization"] = merged
                    elif will_use:
                        raise ValueError(
                            "Enter all three measured magnetization components (Mx, My, Mz)."
                        )
                    else:
                        skipped_measured = True
        return kwargs, skipped_measured

    def update_kwargs(self) -> dict[str, Any]:
        """Return unconditional keyword arguments for single-row callers without per-row merging."""

        kwargs: dict[str, Any] = {}
        for field_name in self.changed_fields:
            if field_name == "measured_magnetization":
                if self.measured_magnetization is not None:
                    kwargs[field_name] = self.measured_magnetization
                elif all(comp is not None for comp in self.measured_magnetization_components):
                    x, y, z = self.measured_magnetization_components
                    assert x is not None and y is not None and z is not None
                    kwargs[field_name] = (float(x), float(y), float(z))
            else:
                kwargs[field_name] = getattr(self, field_name)
        return kwargs


@dataclass(frozen=True, slots=True)
class MagneticFieldConfigurePatchOutcome:
    """Result of applying a :class:`MagneticFieldRowPatch` across one or more rows."""

    updated_rows: tuple[MagneticFieldRow, ...]
    skipped_measured_magnetization_row_ids: tuple[UUID, ...] = ()
    skipped_measured_magnetization_labels: tuple[str, ...] = ()
    skipped_unsampled_row_ids: tuple[UUID, ...] = ()
    skipped_incomplete_vector_row_ids: tuple[UUID, ...] = ()

    @property
    def skipped_measured_magnetization_message(self) -> str:
        """Plain-language summary of rows skipped for measured magnetisation, or ``""``."""

        count = len(self.skipped_measured_magnetization_row_ids)
        if not count:
            return ""
        if self.skipped_unsampled_row_ids and self.skipped_incomplete_vector_row_ids:
            return (
                f"Skipped measured bulk magnetisation on {plural(count, 'row')} "
                "without an assigned sample or saved magnetisation vector."
            )
        if self.skipped_incomplete_vector_row_ids and not self.skipped_unsampled_row_ids:
            return (
                f"Skipped partial measured bulk magnetisation edit on {plural(count, 'row')} "
                "with no saved magnetisation vector."
            )
        return (
            f"Skipped measured bulk magnetisation on {plural(count, 'row')} "
            "with no assigned sample."
        )


def apply_magnetic_field_configure_patch(
    document: ProjectDocument,
    row_ids: Sequence[UUID],
    patch: MagneticFieldRowPatch,
) -> MagneticFieldConfigurePatchOutcome:
    """Validate and atomically apply ``patch`` to every row in ``row_ids``.

    Every targeted row is validated before any row is mutated so a validation
    failure on a later row never leaves earlier rows partially modified.
    Measured-magnetisation edits are applied only to rows with an assigned
    sample and a resolvable three-component vector; rows that cannot accept the
    measured-magnetisation change keep their other patched fields and are
    reported in :attr:`MagneticFieldConfigurePatchOutcome.skipped_measured_magnetization_row_ids`.
    """

    plan: list[tuple[MagneticFieldRow, _ValidatedRowUpdate | None, bool, bool]] = []
    for row_id in row_ids:
        row = document.magnetic_field_rows.get(row_id)
        if row is None:
            continue
        kwargs, skipped_measured = patch.update_kwargs_for_row(row)
        validated: _ValidatedRowUpdate | None = None
        if kwargs:
            _, validated = _prepare_row_update(document, row_id, **kwargs)
        plan.append((row, validated, skipped_measured, row.sample_id is None))

    updated: list[MagneticFieldRow] = []
    skipped_ids: list[UUID] = []
    skipped_labels: list[str] = []
    skipped_unsampled: list[UUID] = []
    skipped_incomplete: list[UUID] = []
    for row, validated, skipped_measured, is_unsampled in plan:
        if skipped_measured:
            skipped_ids.append(row.id)
            skipped_labels.append(row.label or str(row.id))
            if is_unsampled:
                skipped_unsampled.append(row.id)
            else:
                skipped_incomplete.append(row.id)
        if validated is not None:
            updated.append(_commit_row_update(row, validated))
        else:
            updated.append(row)
    return MagneticFieldConfigurePatchOutcome(
        updated_rows=tuple(updated),
        skipped_measured_magnetization_row_ids=tuple(skipped_ids),
        skipped_measured_magnetization_labels=tuple(skipped_labels),
        skipped_unsampled_row_ids=tuple(skipped_unsampled),
        skipped_incomplete_vector_row_ids=tuple(skipped_incomplete),
    )


def remove_rows(
    document: ProjectDocument,
    row_ids: Sequence[UUID],
) -> list[MagneticFieldRow]:
    """Remove rows in ``row_ids`` together with their owned ``Result`` records."""

    removed: list[MagneticFieldRow] = []
    affected_hosts: set[UUID | None] = set()
    for row_id in row_ids:
        row = document.magnetic_field_rows.get(row_id)
        if row is None:
            continue
        remove_magnetic_field_results(document, magnetic_field_row_owner(row.id))
        document.magnetic_field_rows.pop(row.id, None)
        removed.append(row)
        affected_hosts.add(row.host_structure_id)
    for host_id in affected_hosts:
        remaining = [
            row for row in document.magnetic_field_rows.values() if row.host_structure_id == host_id
        ]
        remaining.sort(key=lambda item: (item.position, item.created_at, str(item.id)))
        for index, row in enumerate(remaining):
            row.position = index
    return removed


def reorder_rows(
    document: ProjectDocument,
    ordered_row_ids: Sequence[UUID],
    *,
    host_structure_id: UUID | None = None,
) -> list[MagneticFieldRow]:
    """Set sequential ``position`` values for a host's rows following ``ordered_row_ids``."""

    current = list_magnetic_field_rows(document, host_structure_id=host_structure_id)
    by_id = {row.id: row for row in current}
    reordered: list[MagneticFieldRow] = []
    seen: set[UUID] = set()
    for row_id in ordered_row_ids:
        if row_id in by_id and row_id not in seen:
            reordered.append(by_id[row_id])
            seen.add(row_id)
    for row in current:
        if row.id not in seen:
            reordered.append(row)
    for index, row in enumerate(reordered):
        row.position = index
    return reordered


def _structure_geometry_digest(structure: Structure | None) -> dict[str, Any] | None:
    if structure is None:
        return None
    return {
        "lattice_vectors": [
            [float(coord) for coord in vector] for vector in structure.lattice_vectors
        ],
        "species": list(structure.species),
        "fractional_positions": [
            [float(coord) for coord in pos] for pos in structure.fractional_positions
        ],
    }


def magnetic_field_row_fingerprint(
    document: ProjectDocument,
    row: MagneticFieldRow,
) -> str:
    """Return a deterministic SHA-256 digest of every calculation input for ``row``."""

    host = (
        document.structures.get(row.host_structure_id)
        if row.host_structure_id is not None
        else None
    )
    pos = row_fractional_position(document, row)
    distorted_id = row_relaxed_structure_id(document, row) if row.include_distortion else None
    distorted_struct = document.structures.get(distorted_id) if distorted_id is not None else None
    saved_struct = (
        document.magnetic_structures.get(row.magnetic_structure_id)
        if row.magnetic_structure_id is not None
        else None
    )
    saved_sample = (
        document.magnetic_samples.get(row.sample_id) if row.sample_id is not None else None
    )
    coupling_key: object = (
        0.0
        if abs(float(row.contact_coupling)) <= 1e-15
        else (
            float(row.contact_coupling),
            canonical_contact_coupling_unit(row.contact_coupling_unit, strict=False),
        )
    )
    payload = {
        "host_structure_id": None if row.host_structure_id is None else str(row.host_structure_id),
        "host_geometry": _structure_geometry_digest(host),
        "stopping_site_id": None if row.stopping_site_id is None else str(row.stopping_site_id),
        "fractional_position": None if pos is None else [float(val) for val in pos],
        "include_distortion": bool(row.include_distortion),
        "distorted_structure_id": None if distorted_id is None else str(distorted_id),
        "distorted_geometry": _structure_geometry_digest(distorted_struct),
        "magnetic_structure_model": None if saved_struct is None else saved_struct.model,
        "sample": None if saved_sample is None else saved_sample.sample,
        "include_equivalent_sites": bool(row.include_equivalent_sites),
        "contact_coupling": coupling_key,
        "contact_nnn": (_DEFAULT_OPTIONS.nnn if row.contact_nnn is None else int(row.contact_nnn)),
        "contact_rcont": (
            float(_DEFAULT_OPTIONS.rcont) if row.contact_rcont is None else float(row.contact_rcont)
        ),
        "use_measured_magnetization": bool(row.use_measured_magnetization),
        "measured_magnetization": (
            [float(val) for val in row.measured_magnetization]
            if row.use_measured_magnetization and row.measured_magnetization is not None
            else None
        ),
    }
    return input_fingerprint(payload)


def magnetic_field_row_status_detail(
    document: ProjectDocument,
    row: MagneticFieldRow,
) -> MagneticFieldRowStatusInfo:
    """Return ``row``'s projected status and user-facing reason."""

    host = (
        document.structures.get(row.host_structure_id)
        if row.host_structure_id is not None
        else None
    )
    if host is None:
        return MagneticFieldRowStatusInfo(
            MagneticFieldRowStatus.STALE,
            "Host structure is no longer available.",
        )

    if row.stopping_site_id is not None:
        site = document.stopping_sites.get(row.stopping_site_id)
        if site is None:
            return MagneticFieldRowStatusInfo(
                MagneticFieldRowStatus.STALE,
                "The selected stopping site is no longer in the project.",
            )
        if site.stale_reason:
            return MagneticFieldRowStatusInfo(
                MagneticFieldRowStatus.STALE,
                site.stale_reason,
            )

    if row.include_distortion and not row_has_relaxed_structure(document, row):
        return MagneticFieldRowStatusInfo(
            MagneticFieldRowStatus.STALE,
            "The relaxed structure for the muon-induced distortion correction is no longer available.",
        )

    if row.sample_id is not None and row.sample_id not in document.magnetic_samples:
        return MagneticFieldRowStatusInfo(
            MagneticFieldRowStatus.STALE,
            "The selected sample is no longer in the project.",
        )

    pos = row_fractional_position(document, row)
    if pos is None:
        return MagneticFieldRowStatusInfo(
            MagneticFieldRowStatus.INCOMPLETE,
            "Choose a muon site or enter fractional coordinates.",
        )

    if host.species and host.lattice_vectors:
        clearance_error = muon_site_clearance_error(host, pos, label=row.label or "The muon site")
        if clearance_error is not None:
            return MagneticFieldRowStatusInfo(
                MagneticFieldRowStatus.INCOMPLETE,
                clearance_error,
            )

    saved_struct = (
        document.magnetic_structures.get(row.magnetic_structure_id)
        if row.magnetic_structure_id is not None
        else None
    )
    if saved_struct is None:
        return MagneticFieldRowStatusInfo(
            MagneticFieldRowStatus.INCOMPLETE,
            "Assign a magnetic structure.",
        )
    try:
        model = magnetic_structure_model(saved_struct)
    except (MagneticStructureError, TypeError, ValueError):
        return MagneticFieldRowStatusInfo(
            MagneticFieldRowStatus.INCOMPLETE,
            "The assigned magnetic structure is invalid.",
        )
    if not enabled_magnetic_components(model):
        return MagneticFieldRowStatusInfo(
            MagneticFieldRowStatus.INCOMPLETE,
            "The assigned magnetic structure has no enabled magnetic components.",
        )

    if row.use_measured_magnetization and row.measured_magnetization is None:
        return MagneticFieldRowStatusInfo(
            MagneticFieldRowStatus.INCOMPLETE,
            "Enter a measured magnetization vector.",
        )

    if row.last_error.strip():
        return MagneticFieldRowStatusInfo(
            MagneticFieldRowStatus.FAILED,
            row.last_error.strip(),
        )

    field_record = magnetic_field_row_result(document, row.id, MAGNETIC_FIELD_RESULT_TYPE)
    if field_record is not None:
        current_fp = magnetic_field_row_fingerprint(document, row)
        if row.calculated_fingerprint is not None and row.calculated_fingerprint == current_fp:
            return MagneticFieldRowStatusInfo(MagneticFieldRowStatus.COMPLETED)
        return MagneticFieldRowStatusInfo(
            MagneticFieldRowStatus.EDITED,
            "Inputs changed since the last calculation.",
        )

    return MagneticFieldRowStatusInfo(MagneticFieldRowStatus.READY)


def magnetic_field_row_status(
    document: ProjectDocument,
    row: MagneticFieldRow,
) -> MagneticFieldRowStatus:
    """Return ``row``'s projected status."""

    return magnetic_field_row_status_detail(document, row).status


def magnetic_field_row_results(document: ProjectDocument, row_id: UUID) -> list[Result]:
    """Return all ``Result`` records owned by ``row_id``, oldest first."""

    return magnetic_field_results(document, magnetic_field_row_owner(row_id))


def magnetic_field_row_result(
    document: ProjectDocument,
    row_id: UUID,
    result_type: str,
) -> Result | None:
    """Return ``row_id``'s ``Result`` of ``result_type``, or ``None``."""

    return magnetic_field_result(document, magnetic_field_row_owner(row_id), result_type)


def _replace_row_result(
    document: ProjectDocument,
    row_id: UUID,
    result_type: str,
    data: dict[str, Any],
) -> Result:
    owner = magnetic_field_row_owner(row_id)
    payload = {"owner": owner, **data}
    existing = magnetic_field_result(document, owner, result_type)
    if existing is not None:
        if existing.data == payload:
            return existing
        del document.results[existing.id]
    record = Result(result_type=result_type, data=payload)
    document.results[record.id] = record
    return record


def store_row_field_result(
    document: ProjectDocument,
    row_id: UUID,
    *,
    kind: str,
    results: Sequence[object],
    request: MagneticFieldCalculationRequest | None = None,
    site_source: str | None = None,
    calculated_fingerprint: str | None = None,
    uses_image_plate: bool | None = None,
    source_job_id: UUID | None = None,
    calculation_version: int = CALCULATION_METHOD_VERSION,
    plate_method_version: int | None = None,
    translation_method_version: int | None = None,
    host_moment_method_version: int = HOST_MOMENT_METHOD_VERSION,
    sphere_method_version: int = SPHERE_METHOD_VERSION,
    record_journal: bool = False,
) -> Result:
    """Store dipolar-field ``results`` on ``row_id``, stamping its fingerprint.

    Callers committing a background worker outcome should pass ``request`` (from
    :func:`prepare_magnetic_field_calculation_for_row`) so the prepared
    ``input_fingerprint``, ``site_source``, ``uses_image_plate`` flag, and
    ``source_job_id`` are recorded even if the live row was edited while the
    worker ran.
    """

    row = document.magnetic_field_rows.get(row_id)
    if row is None:
        raise ValueError("Selected calculation row does not exist in this project.")
    serialized_results: list[dict[str, Any]] = []
    for entry in results:
        raw = entry.to_json() if hasattr(entry, "to_json") else entry
        jsonable = to_jsonable(raw)
        if isinstance(jsonable, Mapping):
            serialized_results.append(dict(jsonable))
    if not serialized_results:
        raise ValueError("Field result must contain at least one entry.")
    resolved_source = (
        site_source
        or (
            request.site_source if request is not None and request.site_source is not None else None
        )
        or row_site_source(document, row)
    )
    data: dict[str, Any] = {
        "kind": str(kind),
        "results": serialized_results,
        "site_source": resolved_source,
        CALCULATION_VERSION_KEY: int(calculation_version),
        HOST_MOMENT_METHOD_VERSION_KEY: int(host_moment_method_version),
        SPHERE_METHOD_VERSION_KEY: int(sphere_method_version),
    }
    if source_job_id is not None:
        resolved_job_id: UUID | None = source_job_id
    elif request is not None:
        resolved_job_id = request.source_job_id
    elif (
        row.stopping_site_id is not None
        and (stop := document.stopping_sites.get(row.stopping_site_id)) is not None
    ):
        resolved_job_id = stop.representative_job_id
    else:
        resolved_job_id = None
    if resolved_job_id is not None:
        data["source_job_id"] = str(resolved_job_id)

    if plate_method_version is not None:
        data[PLATE_METHOD_VERSION_KEY] = int(plate_method_version)
    else:
        if uses_image_plate is not None:
            is_image_plate = uses_image_plate
        elif request is not None and request.uses_image_plate is not None:
            is_image_plate = request.uses_image_plate
        else:
            saved_sample = (
                document.magnetic_samples.get(row.sample_id) if row.sample_id is not None else None
            )
            is_image_plate = (
                saved_sample is not None and saved_sample.sample.get("shape") == "image_plate"
            )
        if is_image_plate:
            data[PLATE_METHOD_VERSION_KEY] = PLATE_METHOD_VERSION
    if translation_method_version is not None:
        data[TRANSLATION_METHOD_VERSION_KEY] = int(translation_method_version)
    elif translation_method_applies(data):
        data[TRANSLATION_METHOD_VERSION_KEY] = TRANSLATION_METHOD_VERSION

    owner = magnetic_field_row_owner(row_id)
    previous = magnetic_field_result(document, owner, MAGNETIC_FIELD_RESULT_TYPE)
    record = _replace_row_result(document, row_id, MAGNETIC_FIELD_RESULT_TYPE, data)
    resolved_fingerprint = (
        calculated_fingerprint
        if calculated_fingerprint is not None
        else (
            request.input_fingerprint
            if request is not None and request.input_fingerprint is not None
            else magnetic_field_row_fingerprint(document, row)
        )
    )
    row.calculated_fingerprint = resolved_fingerprint
    row.last_error = ""
    if record_journal and (
        previous is None or previous.data.get("results") != record.data.get("results")
    ):
        form_proxy: dict[str, object] = {
            "selected_muon_site": {
                "label": row.label,
                "include_distortion": bool(row.include_distortion),
            },
            "include_equivalent_sites": bool(row.include_equivalent_sites),
        }
        record_finding(
            document,
            _field_calculated_record(
                document,
                owner,
                row.label or "Magnetic Fields",
                record.data,
                form_proxy,
            ),
        )
    return record


def store_row_dipolar_tensor_result(
    document: ProjectDocument,
    row_id: UUID,
    *,
    results: Sequence[object],
    site_source: str | None = None,
) -> Result:
    """Store dipolar-tensor ``results`` on ``row_id``."""

    row = document.magnetic_field_rows.get(row_id)
    if row is None:
        raise ValueError("Selected calculation row does not exist in this project.")
    serialized: list[dict[str, Any]] = []
    for entry in results:
        raw = entry.to_json() if hasattr(entry, "to_json") else entry
        jsonable = to_jsonable(raw)
        if isinstance(jsonable, Mapping):
            serialized.append(dict(jsonable))
    if not serialized:
        raise ValueError("Dipolar tensor result must contain at least one entry.")
    data: dict[str, Any] = {
        "results": serialized,
        "site_source": site_source or row_site_source(document, row),
        CALCULATION_VERSION_KEY: CALCULATION_METHOD_VERSION,
        HOST_MOMENT_METHOD_VERSION_KEY: HOST_MOMENT_METHOD_VERSION,
        SPHERE_METHOD_VERSION_KEY: SPHERE_METHOD_VERSION,
    }
    return _replace_row_result(document, row_id, MAGNETIC_DIPOLAR_TENSOR_RESULT_TYPE, data)


def store_row_nuclear_relaxation_result(
    document: ProjectDocument,
    row_id: UUID,
    *,
    result: object,
    site_source: str | None = None,
) -> Result:
    """Store a nuclear-relaxation ``result`` on ``row_id``."""

    row = document.magnetic_field_rows.get(row_id)
    if row is None:
        raise ValueError("Selected calculation row does not exist in this project.")
    raw = result.to_json() if hasattr(result, "to_json") else result
    jsonable = to_jsonable(raw)
    if not isinstance(jsonable, Mapping) or not jsonable:
        raise ValueError("Nuclear relaxation result must be a non-empty mapping.")
    data: dict[str, Any] = {
        "result": dict(jsonable),
        "site_source": site_source or row_site_source(document, row),
        CALCULATION_VERSION_KEY: CALCULATION_METHOD_VERSION,
    }
    return _replace_row_result(document, row_id, NUCLEAR_RELAXATION_RESULT_TYPE, data)


def record_row_calculation_error(
    document: ProjectDocument,
    row_id: UUID,
    error_message: str,
) -> MagneticFieldRow:
    """Record a calculation failure message on ``row_id``."""

    row = document.magnetic_field_rows.get(row_id)
    if row is None:
        raise ValueError("Selected calculation row does not exist in this project.")
    row.last_error = str(error_message).strip() or "Calculation failed."
    return row


def row_muon_site_option(
    document: ProjectDocument,
    row: MagneticFieldRow,
) -> MagneticMuonSiteOption:
    """Build a :class:`MagneticMuonSiteOption` from ``row`` for calculation workers."""

    host = (
        document.structures.get(row.host_structure_id)
        if row.host_structure_id is not None
        else None
    )
    if host is None:
        raise MagneticFieldError("the row's host structure is no longer available")
    pos = row_fractional_position(document, row)
    if pos is None:
        raise MagneticFieldError("the row has no valid muon site position")
    distorted_id = row_relaxed_structure_id(document, row)
    if row.include_distortion and distorted_id is None:
        raise MagneticFieldError(
            "the relaxed structure for the muon-induced distortion correction is no longer available"
        )
    cartesian = site_cartesian_position(pos, host) if host.lattice_vectors else None
    site_source = row_site_source(document, row)
    return MagneticMuonSiteOption(
        source=site_source,
        label=row.label or "Muon site",
        fractional_position=pos,
        cartesian_position=cartesian,
        distortion_structure_id=distorted_id,
        include_distortion=bool(row.include_distortion and distorted_id is not None),
    )


def row_field_options(
    document: ProjectDocument,
    row: MagneticFieldRow,
) -> MagneticFieldOptions:
    """Build :class:`MagneticFieldOptions` from ``row``'s parameters and assigned sample."""

    host = (
        document.structures.get(row.host_structure_id)
        if row.host_structure_id is not None
        else None
    )
    demag_shape = "none"
    demag_sample: DemagnetizingSample | None = None
    if row.sample_id is not None:
        saved_sample = document.magnetic_samples.get(row.sample_id)
        if saved_sample is None:
            raise MagneticFieldError("the selected sample is no longer available")
        resolved = demagnetizing_sample(saved_sample, host_structure=host)
        demag_shape = str(resolved.shape)
        if demag_shape in {"ellipsoid", "rectangular_prism", "image_plate", "voxel_grid"} or (
            demag_shape == "infinite_plate" and resolved.is_oriented
        ):
            demag_sample = resolved
        elif demag_shape == "infinite_plate":
            demag_sample = resolved
    contact_ang3: float | None = None
    if abs(float(row.contact_coupling)) > 1e-15:
        contact_ang3 = contact_coupling_to_angstrom_minus3(
            float(row.contact_coupling), row.contact_coupling_unit
        )
    if row.use_measured_magnetization and row.measured_magnetization is None:
        raise MagneticFieldError("measured magnetization is enabled without a magnetization vector")
    measured = row.measured_magnetization if row.use_measured_magnetization else None
    return MagneticFieldOptions(
        demag_shape=demag_shape,
        demag_sample=demag_sample,
        measured_magnetization=measured,
        find_equivalent_sites=bool(row.include_equivalent_sites),
        contact_coupling=contact_ang3,
        nnn=_DEFAULT_OPTIONS.nnn if row.contact_nnn is None else int(row.contact_nnn),
        rcont=(
            float(_DEFAULT_OPTIONS.rcont) if row.contact_rcont is None else float(row.contact_rcont)
        ),
    )


def row_has_custom_parameters(row: MagneticFieldRow) -> bool:
    """Return whether ``row`` overrides any per-row calculation parameter from defaults."""

    return (
        not row.include_equivalent_sites
        or bool(row.include_distortion)
        or abs(float(row.contact_coupling)) > 1e-15
        or row.contact_nnn is not None
        or row.contact_rcont is not None
        or bool(row.use_measured_magnetization)
    )


def _entry_multiplicity(payload: Mapping[str, object]) -> int:
    raw = payload.get("multiplicity", 1)
    if isinstance(raw, bool) or not isinstance(raw, int):
        return 1
    return max(1, int(raw))


@dataclass(frozen=True, slots=True)
class _DistributionStats:
    """Summary statistics extracted from one persisted distribution entry."""

    kind: Literal["exact_mean", "approx_mean", "rms", "vector_mean"]
    value: float
    min_mag: float | None
    max_mag: float | None


def _distribution_magnitude_bounds(
    payload: Mapping[str, object],
) -> _DistributionStats | None:
    """Return distribution magnitude statistics without decoding compact samples.

    Prefers exact sample statistics when plain raw ``fields_T`` are stored;
    otherwise summarizes persisted compact distributions from histogram bin
    edges (marked approximate) or distinct scalar ``total_rms_T`` / vector-mean
    metadata so listing or summarizing compact harmonic or factorised
    distributions stays O(metadata) with zero sample reconstruction.
    """

    import numpy as np

    # 1. Exact statistics when plain raw fields_T are already stored directly.
    raw_fields = payload.get("fields_T")
    if raw_fields is not None:
        try:
            fields = np.asarray(raw_fields, dtype=float)
        except (TypeError, ValueError):
            fields = np.zeros((0, 3), dtype=float)
        if fields.ndim == 2 and fields.shape[1] == 3 and fields.size:
            mags = np.linalg.norm(fields, axis=1)
            finite = mags[np.isfinite(mags)]
            if finite.size:
                return _DistributionStats(
                    kind="exact_mean",
                    value=float(np.mean(finite)),
                    min_mag=float(np.min(finite)),
                    max_mag=float(np.max(finite)),
                )

    # 2. Compact distribution with valid histogram metadata (outer occupied bin edges).
    try:
        counts = np.asarray(payload.get("histogram_counts", ()), dtype=float)
    except (TypeError, ValueError):
        counts = np.zeros(0, dtype=float)

    try:
        edges = np.asarray(payload.get("histogram_edges_T", ()), dtype=float)
    except (TypeError, ValueError):
        edges = np.zeros(0, dtype=float)
    if edges.ndim == 1 and edges.size >= 2 and counts.ndim == 1 and edges.size == counts.size + 1:
        mask = np.isfinite(edges[:-1]) & np.isfinite(edges[1:]) & np.isfinite(counts) & (counts > 0)
        if np.any(mask):
            edge_centres = 0.5 * (edges[:-1] + edges[1:])
            c = edge_centres[mask]
            w = counts[mask]
            return _DistributionStats(
                kind="approx_mean",
                value=float(np.sum(c * w) / float(np.sum(w))),
                min_mag=float(np.min(edges[:-1][mask])),
                max_mag=float(np.max(edges[1:][mask])),
            )

    try:
        centres = np.asarray(payload.get("histogram_centres_T", ()), dtype=float)
    except (TypeError, ValueError):
        centres = np.zeros(0, dtype=float)
    if centres.ndim == 1 and centres.size and centres.shape == counts.shape:
        mask = np.isfinite(centres) & np.isfinite(counts) & (counts > 0)
        if np.any(mask):
            occ = np.flatnonzero(mask)
            c = centres[mask]
            w = counts[mask]
            if centres.size >= 2 and np.all(np.isfinite(centres)):
                diffs = np.diff(centres)
                half_left = np.empty(centres.size, dtype=float)
                half_right = np.empty(centres.size, dtype=float)
                half_left[0] = 0.5 * abs(float(diffs[0]))
                half_left[1:] = 0.5 * np.abs(diffs)
                half_right[:-1] = 0.5 * np.abs(diffs)
                half_right[-1] = 0.5 * abs(float(diffs[-1]))
                min_edge = max(0.0, float(np.min(centres[occ] - half_left[occ])))
                max_edge = float(np.max(centres[occ] + half_right[occ]))
            else:
                min_edge = float(np.min(c))
                max_edge = float(np.max(c))
            return _DistributionStats(
                kind="approx_mean",
                value=float(np.sum(c * w) / float(np.sum(w))),
                min_mag=min_edge,
                max_mag=max_edge,
            )

    # 3. Distinct scalar fallbacks when neither raw fields nor valid histograms exist.
    raw_rms = payload.get("total_rms_T")
    if isinstance(raw_rms, (int, float)) and not isinstance(raw_rms, bool):
        val = float(raw_rms)
        if math.isfinite(val) and val >= 0.0:
            return _DistributionStats(kind="rms", value=val, min_mag=None, max_mag=None)
    raw_mag = payload.get("magnitude_T")
    if isinstance(raw_mag, (int, float)) and not isinstance(raw_mag, bool):
        val = float(raw_mag)
        if math.isfinite(val) and val >= 0.0:
            return _DistributionStats(kind="exact_mean", value=val, min_mag=None, max_mag=None)
    for vec_key in ("total_T", "mean_T"):
        vec = float_triplet_or_none(payload.get(vec_key))
        if vec is not None and all(math.isfinite(coord) for coord in vec):
            return _DistributionStats(
                kind="vector_mean",
                value=math.sqrt(sum(coord * coord for coord in vec)),
                min_mag=None,
                max_mag=None,
            )
    return None


@dataclass(frozen=True, slots=True)
class RowFieldSummary:
    """Inline ``|B| (T)`` cell summary, warnings, and tooltip for one calculation row."""

    text: str
    warnings: tuple[str, ...]
    tooltip: str


def summarize_row_field_result(
    document: ProjectDocument,
    row: MagneticFieldRow,
    *,
    missing_text: str = "–",
) -> RowFieldSummary:
    """Format the inline ``|B| (T)`` cell text, warning flags, and tooltip for ``row``."""

    record = magnetic_field_row_result(document, row.id, MAGNETIC_FIELD_RESULT_TYPE)
    if record is None or not isinstance(record.data, Mapping):
        return RowFieldSummary(text=missing_text, warnings=(), tooltip="")
    return summarize_field_result_data(
        document,
        magnetic_field_row_owner(row.id),
        record.data,
        missing_text=missing_text,
    )


def summarize_field_result_data(
    document: ProjectDocument,
    owner: str,
    data: Mapping[str, Any],
    *,
    missing_text: str = "–",
) -> RowFieldSummary:
    """Format the inline ``|B| (T)`` summary, warning flags, and tooltip for one field record."""

    kind = str(data.get("kind", "")).strip()
    raw_entries = data.get("results")
    entries = (
        [entry for entry in raw_entries if isinstance(entry, Mapping)]
        if isinstance(raw_entries, list)
        else []
    )
    if not entries:
        return RowFieldSummary(text=missing_text, warnings=(), tooltip="")

    warnings: list[str] = []
    if is_unrelaxed_site_source(data.get("site_source")):
        warnings.append(UNRELAXED_SITE_NOTE)
    if field_result_uses_older_method(
        data,
        magnetic_field_owner_form(document, owner),
        magnetic_field_owner_model(document, owner),
        host_moments_moved=owner_host_moments_moved(document, owner),
    ):
        warnings.append(OLDER_METHOD_RESULTS_NOTE)
    for entry in entries:
        params = entry.get("calculation_parameters")
        raw_contact = params.get("contact_shell_warnings") if isinstance(params, Mapping) else None
        if isinstance(raw_contact, Sequence) and not isinstance(raw_contact, (str, bytes)):
            for warning in raw_contact:
                if isinstance(warning, str) and warning.strip():
                    text = f"Contact shell: {warning.strip()}"
                    if text not in warnings:
                        warnings.append(text)
        raw_checks = entry.get("convergence")
        if isinstance(raw_checks, Sequence) and not isinstance(raw_checks, (str, bytes)):
            for check in raw_checks:
                if isinstance(check, Mapping) and not check.get("converged", True):
                    label = str(check.get("label", check.get("setting", "Convergence"))).strip()
                    msg = str(check.get("message", "Not converged")).strip()
                    line = f"{label}: {msg}" if msg else f"{label}: needs attention"
                    if line not in warnings:
                        warnings.append(line)

    tooltip_lines: list[str] = []
    if kind == "commensurate":
        raw_groups: list[tuple[float, int, str]] = []
        for idx, entry in enumerate(entries, start=1):
            raw_mag = entry.get("magnitude_T")
            if isinstance(raw_mag, (int, float)) and not isinstance(raw_mag, bool):
                mag = float(raw_mag)
            else:
                total = float_triplet_or_none(entry.get("total_T"))
                mag = math.sqrt(sum(c * c for c in total)) if total is not None else 0.0
            mult = _entry_multiplicity(entry)
            site_label = str(entry.get("site_label") or f"Group {idx}")
            raw_groups.append((mag, mult, site_label))

        # Merge entries whose |B| matches within 1e-4 T (preserving pre-grouped multiplicity too).
        groups: list[tuple[float, int, str]] = []
        for mag, mult, site_label in raw_groups:
            merged = False
            for g_idx, (g_mag, g_mult, g_label) in enumerate(groups):
                if abs(g_mag - mag) <= 1e-4:
                    total_mult = g_mult + mult
                    weighted_mag = (g_mag * g_mult + mag * mult) / total_mult
                    groups[g_idx] = (weighted_mag, total_mult, g_label)
                    merged = True
                    break
            if not merged:
                groups.append((mag, mult, site_label))

        def _fmt_group(mag: float, mult: int) -> str:
            return f"{mag:.4f}" if mult == 1 else f"{mag:.4f} (×{mult})"

        if len(groups) == 1:
            base_text = _fmt_group(groups[0][0], groups[0][1])
        elif len(groups) == 2:
            base_text = ", ".join(_fmt_group(mag, mult) for mag, mult, _ in groups)
        else:
            mags = [mag for mag, _, _ in groups]
            base_text = f"{min(mags):.4f}–{max(mags):.4f} ({len(groups)} groups)"
        for mag, mult, site_label in groups:
            tooltip_lines.append(f"{site_label}: {_fmt_group(mag, mult)} T")
    elif kind == "distribution":
        stats: list[tuple[_DistributionStats, int, str]] = []
        for idx, entry in enumerate(entries, start=1):
            stat = _distribution_magnitude_bounds(entry)
            if stat is None:
                continue
            mult = _entry_multiplicity(entry)
            site_label = str(entry.get("site_label") or f"Group {idx}")
            stats.append((stat, mult, site_label))
        if not stats:
            return RowFieldSummary(text=missing_text, warnings=tuple(warnings), tooltip="")

        def _format_single_dist(stat: _DistributionStats) -> str:
            if stat.kind == "exact_mean":
                if stat.min_mag is not None and stat.max_mag is not None:
                    return f"{stat.value:.4f} ({stat.min_mag:.3f}–{stat.max_mag:.3f})"
                return f"{stat.value:.4f}"
            if stat.kind == "approx_mean":
                if stat.min_mag is not None and stat.max_mag is not None:
                    return f"~{stat.value:.4f} ({stat.min_mag:.3f}–{stat.max_mag:.3f})"
                return f"~{stat.value:.4f}"
            if stat.kind == "rms":
                return f"RMS {stat.value:.4f} T"
            return f"|⟨B⟩| {stat.value:.4f} T"

        if len(stats) == 1:
            base_text = _format_single_dist(stats[0][0])
        else:
            kinds = {item[0].kind for item in stats}
            total_mult = sum(item[1] for item in stats)
            if kinds <= {"exact_mean", "approx_mean"}:
                weighted_mean = sum(item[0].value * item[1] for item in stats) / max(1, total_mult)
                prefix = "~" if "approx_mean" in kinds else ""
                mins = [item[0].min_mag for item in stats if item[0].min_mag is not None]
                maxs = [item[0].max_mag for item in stats if item[0].max_mag is not None]
                if len(mins) == len(stats) and len(maxs) == len(stats):
                    base_text = f"{prefix}{weighted_mean:.4f} ({min(mins):.3f}–{max(maxs):.3f})"
                else:
                    base_text = f"{prefix}{weighted_mean:.4f}"
            elif kinds == {"rms"}:
                weighted_rms = math.sqrt(
                    sum((item[0].value ** 2) * item[1] for item in stats) / max(1, total_mult)
                )
                base_text = f"RMS {weighted_rms:.4f} T"
            elif kinds == {"vector_mean"}:
                vals = [item[0].value for item in stats]
                if max(vals) - min(vals) <= 1e-4:
                    base_text = f"|⟨B⟩| {vals[0]:.4f} T"
                else:
                    base_text = f"|⟨B⟩| {min(vals):.4f}–{max(vals):.4f} T"
            elif len(stats) == 2:
                base_text = ", ".join(_format_single_dist(item[0]) for item in stats)
            else:
                base_text = f"{len(stats)} distributions"

        for stat, mult, site_label in stats:
            mult_suffix = f" (×{mult})" if mult > 1 else ""
            if stat.kind == "exact_mean" and stat.min_mag is not None and stat.max_mag is not None:
                tooltip_lines.append(
                    f"{site_label}{mult_suffix}: mean {stat.value:.4f} T, "
                    f"range {stat.min_mag:.3f}–{stat.max_mag:.3f} T"
                )
            elif (
                stat.kind == "approx_mean" and stat.min_mag is not None and stat.max_mag is not None
            ):
                tooltip_lines.append(
                    f"{site_label}{mult_suffix}: ~mean {stat.value:.4f} T, "
                    f"bin range {stat.min_mag:.3f}–{stat.max_mag:.3f} T"
                )
            elif stat.kind == "rms":
                tooltip_lines.append(f"{site_label}{mult_suffix}: RMS {stat.value:.4f} T")
            elif stat.kind == "vector_mean":
                tooltip_lines.append(f"{site_label}{mult_suffix}: |⟨B⟩| {stat.value:.4f} T")
            else:
                tooltip_lines.append(f"{site_label}{mult_suffix}: {stat.value:.4f} T")
    else:
        return RowFieldSummary(text=missing_text, warnings=tuple(warnings), tooltip="")

    display_text = f"{base_text} {WARNING_MARK}" if warnings else base_text
    if warnings:
        tooltip_lines.extend(f"{WARNING_MARK} {warning}" for warning in warnings)
    return RowFieldSummary(
        text=display_text,
        warnings=tuple(warnings),
        tooltip="\n".join(tooltip_lines),
    )


def prepare_magnetic_field_calculation_for_row(
    document: ProjectDocument,
    row_id: UUID,
) -> MagneticFieldCalculationRequest:
    """Validate ``row_id`` and prepare a worker-safe :class:`MagneticFieldCalculationRequest`."""

    row = document.magnetic_field_rows.get(row_id)
    if row is None:
        raise MagneticFieldError("selected calculation row does not exist in this project")
    info = magnetic_field_row_status_detail(document, row)
    if info.status in {MagneticFieldRowStatus.STALE, MagneticFieldRowStatus.INCOMPLETE}:
        raise MagneticFieldError(info.reason or "calculation row is not ready")
    host = document.structures[row.host_structure_id]  # type: ignore[index]
    saved_struct = document.magnetic_structures[row.magnetic_structure_id]  # type: ignore[index]
    model = magnetic_structure_model(saved_struct)
    site = row_muon_site_option(document, row)
    options = row_field_options(document, row)
    fingerprint = magnetic_field_row_fingerprint(document, row)
    prepared_site_source = row_site_source(document, row)
    saved_sample = (
        document.magnetic_samples.get(row.sample_id) if row.sample_id is not None else None
    )
    prepared_uses_image_plate = (
        saved_sample is not None and saved_sample.sample.get("shape") == "image_plate"
    )
    prepared_source_job_id = (
        stop.representative_job_id
        if row.stopping_site_id is not None
        and (stop := document.stopping_sites.get(row.stopping_site_id)) is not None
        else None
    )
    request = prepare_magnetic_field_calculation(document, host, model, site, options)
    return replace(
        request,
        input_fingerprint=fingerprint,
        site_source=prepared_site_source,
        uses_image_plate=prepared_uses_image_plate,
        source_job_id=prepared_source_job_id,
    )


# --- Post-load Schema 10 -> 11 migration finalization ------------------------


def _periodic_close(
    left: tuple[float, float, float],
    right: tuple[float, float, float],
    *,
    atol: float = 1e-5,
) -> bool:
    for a, b in zip(left, right, strict=True):
        if abs((a - b + 0.5) % 1.0 - 0.5) > atol:
            return False
    return True


def _resolve_stopping_site_for_legacy_site(
    document: ProjectDocument,
    raw_site: Mapping[str, object],
    *,
    host_structure_id: UUID | None,
) -> StoppingSite | None:
    source = str(raw_site.get("source", "")).strip()
    if source == CUSTOM_SITE_SOURCE:
        return None
    if source == UEP_SITE_SOURCE:
        from mufinder.services.stopping_sites import (
            resolve_uep_stopping_site_for_magnetic_field_site,
        )

        return resolve_uep_stopping_site_for_magnetic_field_site(
            document, raw_site, host_structure_id=host_structure_id
        )
    fractional = float_triplet_or_none(raw_site.get("fractional_position"))
    properties = raw_site.get("properties")
    props = properties if isinstance(properties, Mapping) else {}
    candidates = [
        site
        for site in document.stopping_sites.values()
        if host_structure_id is None
        or site.host_structure_id is None
        or site.host_structure_id == host_structure_id
    ]
    if not candidates:
        return None

    relaxed_sites = [site for site in candidates if site.origin_kind in _RELAXED_STOPPING_ORIGINS]
    if not relaxed_sites:
        return None
    cluster = props.get("cluster") if isinstance(props.get("cluster"), Mapping) else {}
    workspace = props.get("workspace") if isinstance(props.get("workspace"), Mapping) else {}
    rep_job = uuid_or_none(cluster.get("representative_job_id"))
    ws_id = uuid_or_none(workspace.get("id"))
    if rep_job is not None:
        if ws_id is not None:
            for site in relaxed_sites:
                if site.workspace_id == ws_id and site.representative_job_id == rep_job:
                    return site
        job_matches = [site for site in relaxed_sites if site.representative_job_id == rep_job]
        if job_matches:
            job_matches.sort(
                key=lambda item: (not item.pinned, bool(item.stale_reason), str(item.id))
            )
            return job_matches[0]
    if fractional is not None:
        pos_matches = [
            site
            for site in relaxed_sites
            if (site_pos := float_triplet_or_none(site.fractional_position)) is not None
            and _periodic_close(site_pos, fractional)
        ]
        if pos_matches:
            pos_matches.sort(
                key=lambda item: (not item.pinned, bool(item.stale_reason), str(item.id))
            )
            return pos_matches[0]
    return None


def _canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(to_jsonable(payload), sort_keys=True, separators=(",", ":"))


def _host_copy_with_raw_spin_record(host: Structure, raw_model: Mapping[str, Any]) -> Structure:
    """Return a shallow copy of ``host`` whose spin metadata comes solely from ``raw_model``."""

    host_copy = copy.copy(host)
    raw_props = dict(host.properties)
    if raw_model.get("source") == "host_spins":
        raw_props.pop("magnetic_structure", None)
        if "atomic_spins" in raw_model:
            raw_props["atomic_spins"] = copy.deepcopy(raw_model["atomic_spins"])
            raw_props.pop("initial_magnetic_moments", None)
        elif "initial_magnetic_moments" in raw_model:
            raw_props["initial_magnetic_moments"] = copy.deepcopy(
                raw_model["initial_magnetic_moments"]
            )
            raw_props.pop("atomic_spins", None)
    else:
        raw_props["magnetic_structure"] = copy.deepcopy(dict(raw_model))
        if "moments" in raw_model:
            raw_props.pop("atomic_spins", None)
            raw_props.pop("initial_magnetic_moments", None)
    if "propagation_vector" in raw_model:
        raw_props["propagation_vector"] = copy.deepcopy(raw_model["propagation_vector"])
    else:
        raw_props.pop("propagation_vector", None)
    host_copy.properties = raw_props
    return host_copy


def finalize_migrated_magnetic_field_entities(
    document: ProjectDocument,
    *,
    skip_fingerprint_row_ids: Collection[str] = (),
) -> set[tuple[str, str]]:
    """Finalize Schema 10 -> 11 magnetic-field entities after ``StoppingSite`` reconciliation.

    1. Converts any raw host-spin ``SavedMagneticStructure.model`` into canonical
       ``MagneticStructureModel`` JSON (using that record's own moments, preserving
       legacy host-moment method versions on results first, and leaving records
       untouched if no host exists) and deduplicates identical structures.
    2. Normalizes ``SavedSample.sample`` payloads via ``DemagnetizingSample``
       and deduplicates identical samples.
    3. Resolves migrated rows' ``selected_muon_site`` against the now-reconciled
       ``document.stopping_sites`` and enforces the ``relaxed_structure``
       invariant on ``include_distortion``.
    4. Stamps ``calculated_fingerprint`` on migrated rows that already own a
       ``magnetic_field`` ``Result`` so they project ``completed``.

    Malformed individual structures, samples, or rows are isolated so they never
    abort finalization for the remaining records.

    Returns ``(entity_type, entity_id)`` keys for every entity added, modified,
    or deduplicated.
    """

    touched: set[tuple[str, str]] = set()

    # 1. Normalize SavedMagneticStructure models and deduplicate.
    struct_by_key: dict[tuple[UUID | None, str], UUID] = {}
    struct_remap: dict[UUID, UUID] = {}
    for entry in sorted(
        document.magnetic_structures.values(),
        key=lambda item: (item.created_at, str(item.id)),
    ):
        host = (
            document.structures.get(entry.host_structure_id)
            if entry.host_structure_id is not None
            else None
        )
        raw_model = entry.model
        if not is_built_magnetic_model(raw_model):
            if host is not None and isinstance(raw_model, Mapping):
                host_with_raw = _host_copy_with_raw_spin_record(host, raw_model)
                # Preserve host-moment version on any keyless results before converting raw spins.
                moved = host_spin_moments_moved_by_label(raw_model, host_with_raw)
                for row in document.magnetic_field_rows.values():
                    if row.magnetic_structure_id != entry.id:
                        continue
                    owner = magnetic_field_row_owner(row.id)
                    for result in magnetic_field_results(document, owner):
                        if not isinstance(result.data, dict):
                            continue
                        if (
                            result.result_type == MAGNETIC_FIELD_RESULT_TYPE
                            and HOST_MOMENT_METHOD_VERSION_KEY not in result.data
                        ):
                            result.data[HOST_MOMENT_METHOD_VERSION_KEY] = (
                                recorded_host_moment_method_version(result.data, moved)
                            )
                            touched.add(("results", str(result.id)))
                        elif (
                            result.result_type == MAGNETIC_DIPOLAR_TENSOR_RESULT_TYPE
                            and isinstance(result.data.get("results"), list)
                            and HOST_MOMENT_METHOD_VERSION_KEY not in result.data
                        ):
                            form = magnetic_field_owner_form(document, owner)
                            selector = form.get("dipolar_tensor_selector") if form else None
                            result.data["results"] = tensor_rows_with_host_moment_versions(
                                result.data["results"], selector, host_moments_moved=moved
                            )
                            touched.add(("results", str(result.id)))
                try:
                    converted = canonical_magnetic_structure_model(
                        magnetic_model_from_host_spins(host_with_raw)
                    )
                except (MagneticStructureError, TypeError, ValueError, KeyError):
                    converted = raw_model
                if converted != entry.model:
                    entry.model = converted
                    touched.add(("magnetic_structures", str(entry.id)))
        else:
            try:
                normalized = canonical_magnetic_structure_model(raw_model)
            except (MagneticStructureError, TypeError, ValueError, KeyError):
                normalized = raw_model
            if normalized != entry.model:
                entry.model = normalized
                touched.add(("magnetic_structures", str(entry.id)))

        try:
            dedup_key = (entry.host_structure_id, _canonical_json(entry.model))
        except (TypeError, ValueError):
            continue
        existing_id = struct_by_key.get(dedup_key)
        if existing_id is not None and existing_id != entry.id:
            struct_remap[entry.id] = existing_id
        else:
            struct_by_key[dedup_key] = entry.id

    for old_id, keep_id in struct_remap.items():
        document.magnetic_structures.pop(old_id, None)
        touched.add(("magnetic_structures", str(old_id)))
        for row in document.magnetic_field_rows.values():
            if row.magnetic_structure_id == old_id:
                row.magnetic_structure_id = keep_id
                touched.add(("magnetic_field_rows", str(row.id)))

    # 2. Normalize SavedSample payloads and deduplicate.
    sample_by_key: dict[tuple[UUID | None, str], UUID] = {}
    sample_remap: dict[UUID, UUID] = {}
    for entry in sorted(
        document.magnetic_samples.values(),
        key=lambda item: (item.created_at, str(item.id)),
    ):
        try:
            normalized_sample = to_jsonable(DemagnetizingSample.from_json(entry.sample).to_json())
        except (TypeError, ValueError, KeyError):
            normalized_sample = None
        if isinstance(normalized_sample, dict) and normalized_sample != entry.sample:
            entry.sample = normalized_sample
            touched.add(("magnetic_samples", str(entry.id)))
        try:
            dedup_key = (entry.host_structure_id, _canonical_json(entry.sample))
        except (TypeError, ValueError):
            continue
        existing_id = sample_by_key.get(dedup_key)
        if existing_id is not None and existing_id != entry.id:
            sample_remap[entry.id] = existing_id
        else:
            sample_by_key[dedup_key] = entry.id

    for old_id, keep_id in sample_remap.items():
        document.magnetic_samples.pop(old_id, None)
        touched.add(("magnetic_samples", str(old_id)))
        for row in document.magnetic_field_rows.values():
            if row.sample_id == old_id:
                row.sample_id = keep_id
                touched.add(("magnetic_field_rows", str(row.id)))

    # 3. Resolve StoppingSite references, enforce relaxed_structure, stamp fingerprints.
    for row in document.magnetic_field_rows.values():
        row_changed = False
        try:
            legacy_form = (
                magnetic_field_owner_form(document, row.legacy_owner) if row.legacy_owner else None
            )
            raw_site = (
                legacy_form.get("selected_muon_site") if isinstance(legacy_form, Mapping) else None
            )
            if row.legacy_owner and row.stopping_site_id is None and isinstance(raw_site, Mapping):
                matched = _resolve_stopping_site_for_legacy_site(
                    document, raw_site, host_structure_id=row.host_structure_id
                )
                if matched is not None:
                    bind_site = True
                    if str(raw_site.get("source", "")).strip() == UEP_SITE_SOURCE:
                        saved_pos = float_triplet_or_none(raw_site.get("fractional_position"))
                        matched_pos = float_triplet_or_none(matched.fractional_position)
                        if saved_pos is not None and (
                            matched_pos is None or not uep_positions_close(matched_pos, saved_pos)
                        ):
                            # Preserve the exact calculation coordinate rather than replacing it
                            # with a distinct asymmetric-unit or nearby-tolerance UEP position.
                            bind_site = False
                    if bind_site:
                        row.stopping_site_id = matched.id
                        row.manual_fractional_position = None
                        if raw_site.get("include_distortion") is True and row_has_relaxed_structure(
                            document, row
                        ):
                            row.include_distortion = True
                        row_changed = True
                if row.stopping_site_id is None:
                    repaired_pos = float_triplet_or_none(raw_site.get("fractional_position"))
                    if repaired_pos is not None and repaired_pos != row.manual_fractional_position:
                        row.manual_fractional_position = repaired_pos
                        row_changed = True
            if row.include_distortion and not row_has_relaxed_structure(document, row):
                row.include_distortion = False
                row_changed = True
            distortion_mismatch = False
            if row.include_distortion and isinstance(raw_site, Mapping):
                saved_dist_id = uuid_or_none(raw_site.get("distortion_structure_id"))
                current_dist_id = row_relaxed_structure_id(document, row)
                if saved_dist_id is not None and saved_dist_id != current_dist_id:
                    distortion_mismatch = True
            if (
                row.calculated_fingerprint is None
                and not distortion_mismatch
                and str(row.id) not in skip_fingerprint_row_ids
            ):
                field_record = magnetic_field_row_result(
                    document, row.id, MAGNETIC_FIELD_RESULT_TYPE
                )
                if field_record is not None:
                    row.calculated_fingerprint = magnetic_field_row_fingerprint(document, row)
                    row_changed = True
        except (MagneticFieldError, MagneticStructureError, TypeError, ValueError, KeyError):
            continue
        if row_changed:
            touched.add(("magnetic_field_rows", str(row.id)))

    return touched


__all__ = [
    "MAGNETIC_FIELD_ROW_OWNER_PREFIX",
    "MagneticFieldConfigurePatchOutcome",
    "MagneticFieldRowPatch",
    "MagneticFieldRowStatus",
    "MagneticFieldRowStatusInfo",
    "RowFieldSummary",
    "add_manual_row",
    "add_row_from_stopping_site",
    "apply_magnetic_field_configure_patch",
    "duplicate_row",
    "finalize_migrated_magnetic_field_entities",
    "list_magnetic_field_rows",
    "magnetic_field_row_fingerprint",
    "magnetic_field_row_owner",
    "magnetic_field_row_result",
    "magnetic_field_row_results",
    "magnetic_field_row_status",
    "magnetic_field_row_status_detail",
    "prepare_magnetic_field_calculation_for_row",
    "record_row_calculation_error",
    "remove_rows",
    "reorder_rows",
    "row_field_options",
    "row_fractional_position",
    "row_has_custom_parameters",
    "row_has_relaxed_structure",
    "row_id_from_owner",
    "row_muon_site_option",
    "row_relaxed_structure",
    "row_relaxed_structure_id",
    "row_site_source",
    "row_site_text",
    "store_row_dipolar_tensor_result",
    "store_row_field_result",
    "store_row_nuclear_relaxation_result",
    "summarize_field_result_data",
    "summarize_row_field_result",
    "unique_row_label",
    "update_row",
]
