"""Decode persisted project JSON payloads into domain records.

Encoding is :func:`mufinder.persistence.codec.to_jsonable`: every project
entity is a dataclass that serializes field by field. The decoders here are its
inverse for each entity type. They also own the read-side repairs for projects
saved by older versions (renamed keys, legacy statuses, missing job creation
timestamps); each repair has an entry in the compatibility ledger
(``docs/compatibility_policy.rst``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta
import math
from typing import Any
from uuid import UUID

from mufinder._version import current_version
from mufinder.domain.charge_states import POSITIVE_MUON_CHARGE_STATE
from mufinder.domain.enums import EndReason, JobActivity, JobStatus, WorkflowStage
from mufinder.domain.models import (
    CONTACT_RADIUS_DECIMALS,
    MAX_CONTACT_NEIGHBOURS,
    MAX_CONTACT_RADIUS_ANG,
    MIN_CONTACT_RADIUS_ANG,
    as_aware_utc,
    canonical_contact_coupling_unit,
    CalculationDefinition,
    CalculationRun,
    ComparisonTable,
    GenerationRun,
    GenerationRunMove,
    Job,
    MagneticFieldRow,
    MuonSite,
    Project,
    ProvenanceRecord,
    RelaxationAnalysisWorkspace,
    Result,
    SavedMagneticStructure,
    SavedSample,
    STOPPING_SITE_CLUSTER_ORIGIN,
    STOPPING_SITE_UEP_ORIGIN,
    StoppingSite,
    Structure,
    normalize_default_method,
    utc_now,
)
from mufinder.domain.photos import Photo
from mufinder.persistence.codec import (
    float_or_none,
    float_triplet_or_none,
    int_or_none,
    parse_datetime,
    parse_uuid,
    uuid_or_none,
)

#: Status a freshly generated muon site loads with.
_GENERATED_SITE_STATUS = "generated"
#: Status older projects stored for freshly generated sites; loads as generated.
_LEGACY_CANDIDATE_SITE_STATUS = "candidate"


def normalized_xc_functional(value: object) -> str | None:
    """Return an uppercase XC functional name, or ``None`` when unset/blank."""

    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip().upper()


def _job_status_from_payload(payload: dict[str, Any], *, kind: str = "Job") -> JobStatus:
    """Parse a persisted job or run state; one this build does not know cannot be loaded."""

    value = payload.get("status")
    try:
        return JobStatus(value)
    except ValueError:
        raise ValueError(
            f"{kind} {payload.get('label') or payload.get('id')} has state {value!r}, which "
            "this version of MuFinder does not know. It was probably saved by a newer version."
        ) from None


def _activity_from_payload(status: JobStatus, value: object) -> JobActivity | None:
    """Parse an active job's activity; any other job, or an unknown value, has none."""

    if status != JobStatus.ACTIVE or not isinstance(value, str):
        return None
    try:
        return JobActivity(value)
    except ValueError:
        return None


def _end_reason_from_payload(status: JobStatus, value: object) -> EndReason | None:
    """Parse an ended job's reason; a missing or unknown one loads as ``UNKNOWN``."""

    if status != JobStatus.ENDED:
        return None
    try:
        return EndReason(value)
    except ValueError:
        return EndReason.UNKNOWN


def project_from_dict(payload: dict[str, Any]) -> Project:
    """Decode the project manifest; malformed recommended defaults load as ``None``."""

    raw_recommended_cutoff = payload.get("recommended_cutoff_energy")
    try:
        recommended_cutoff = (
            float(raw_recommended_cutoff) if raw_recommended_cutoff is not None else None
        )
    except (TypeError, ValueError):
        recommended_cutoff = None

    recommended_method = normalize_default_method(payload.get("recommended_cutoff_method"))

    raw_energy_threshold = payload.get("recommended_cutoff_energy_threshold")
    try:
        recommended_energy_threshold = (
            float(raw_energy_threshold) if raw_energy_threshold is not None else None
        )
    except (TypeError, ValueError):
        recommended_energy_threshold = None

    raw_force_threshold = payload.get("recommended_cutoff_force_threshold")
    try:
        recommended_force_threshold = (
            float(raw_force_threshold) if raw_force_threshold is not None else None
        )
    except (TypeError, ValueError):
        recommended_force_threshold = None

    raw_stress_threshold = payload.get("recommended_cutoff_stress_threshold")
    try:
        recommended_stress_threshold = (
            float(raw_stress_threshold) if raw_stress_threshold is not None else None
        )
    except (TypeError, ValueError):
        recommended_stress_threshold = None

    raw_recommended_cutoff_cell_id = payload.get("recommended_cutoff_cell_id")
    recommended_cutoff_cell_id = None
    if isinstance(raw_recommended_cutoff_cell_id, str) and raw_recommended_cutoff_cell_id.strip():
        recommended_cutoff_cell_id = raw_recommended_cutoff_cell_id.strip()

    raw_recommended_kpoint_grid = payload.get("recommended_kpoint_grid")
    recommended_kpoint_grid: tuple[int, int, int] | None = None
    if isinstance(raw_recommended_kpoint_grid, list) and len(raw_recommended_kpoint_grid) == 3:
        try:
            recommended_kpoint_grid = (
                int(raw_recommended_kpoint_grid[0]),
                int(raw_recommended_kpoint_grid[1]),
                int(raw_recommended_kpoint_grid[2]),
            )
        except (TypeError, ValueError):
            recommended_kpoint_grid = None

    raw_recommended_kpoint_lattice = payload.get("recommended_kpoint_lattice")
    recommended_kpoint_lattice: list[list[float]] | None = None
    if (
        isinstance(raw_recommended_kpoint_lattice, list)
        and len(raw_recommended_kpoint_lattice) == 3
    ):
        parsed_lattice: list[list[float]] = []
        valid_lattice = True
        for row in raw_recommended_kpoint_lattice:
            if not isinstance(row, list) or len(row) != 3:
                valid_lattice = False
                break
            try:
                parsed_lattice.append([float(row[0]), float(row[1]), float(row[2])])
            except (TypeError, ValueError):
                valid_lattice = False
                break
        if valid_lattice:
            recommended_kpoint_lattice = parsed_lattice

    recommended_kpoint_method = normalize_default_method(payload.get("recommended_kpoint_method"))

    raw_kpoint_energy_threshold = payload.get("recommended_kpoint_energy_threshold")
    try:
        recommended_kpoint_energy_threshold = (
            float(raw_kpoint_energy_threshold) if raw_kpoint_energy_threshold is not None else None
        )
    except (TypeError, ValueError):
        recommended_kpoint_energy_threshold = None

    raw_kpoint_force_threshold = payload.get("recommended_kpoint_force_threshold")
    try:
        recommended_kpoint_force_threshold = (
            float(raw_kpoint_force_threshold) if raw_kpoint_force_threshold is not None else None
        )
    except (TypeError, ValueError):
        recommended_kpoint_force_threshold = None

    raw_kpoint_stress_threshold = payload.get("recommended_kpoint_stress_threshold")
    try:
        recommended_kpoint_stress_threshold = (
            float(raw_kpoint_stress_threshold) if raw_kpoint_stress_threshold is not None else None
        )
    except (TypeError, ValueError):
        recommended_kpoint_stress_threshold = None

    raw_recommended_kpoint_cell_id = payload.get("recommended_kpoint_cell_id")
    recommended_kpoint_cell_id = None
    if isinstance(raw_recommended_kpoint_cell_id, str) and raw_recommended_kpoint_cell_id.strip():
        recommended_kpoint_cell_id = raw_recommended_kpoint_cell_id.strip()

    raw_muon_sites_summary = payload.get("muon_sites_summary")
    muon_sites_summary: dict[str, dict[str, Any]] = (
        {
            str(charge_state): dict(snapshot)
            for charge_state, snapshot in raw_muon_sites_summary.items()
            if isinstance(snapshot, dict)
        }
        if isinstance(raw_muon_sites_summary, dict)
        else {}
    )

    return Project(
        recommended_cutoff_xc_functional=normalized_xc_functional(
            payload.get("recommended_cutoff_xc_functional")
        ),
        recommended_kpoint_xc_functional=normalized_xc_functional(
            payload.get("recommended_kpoint_xc_functional")
        ),
        recommended_xc_functional=normalized_xc_functional(
            payload.get("recommended_xc_functional")
        ),
        id=UUID(payload["id"]),
        name=payload["name"],
        schema_version=payload["schema_version"],
        app_version=payload.get("app_version", current_version()),
        created_at=parse_datetime(payload["created_at"]) or utc_now(),
        modified_at=parse_datetime(payload["modified_at"]) or utc_now(),
        host_structure_id=parse_uuid(payload.get("host_structure_id")),
        magnetic_structure=payload.get("magnetic_structure"),
        supercell_matrix=payload.get("supercell_matrix", [[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
        recommended_cutoff_energy=recommended_cutoff,
        recommended_cutoff_method=recommended_method,
        recommended_cutoff_energy_threshold=recommended_energy_threshold,
        recommended_cutoff_force_threshold=recommended_force_threshold,
        recommended_cutoff_stress_threshold=recommended_stress_threshold,
        recommended_cutoff_cell_id=recommended_cutoff_cell_id,
        recommended_kpoint_grid=recommended_kpoint_grid,
        recommended_kpoint_lattice=recommended_kpoint_lattice,
        recommended_kpoint_method=recommended_kpoint_method,
        recommended_kpoint_energy_threshold=recommended_kpoint_energy_threshold,
        recommended_kpoint_force_threshold=recommended_kpoint_force_threshold,
        recommended_kpoint_stress_threshold=recommended_kpoint_stress_threshold,
        recommended_kpoint_cell_id=recommended_kpoint_cell_id,
        muon_sites_summary=muon_sites_summary,
        notes=payload.get("notes", ""),
    )


def structure_from_dict(payload: dict[str, Any]) -> Structure:
    """Decode one structure entity."""

    return Structure(
        id=UUID(payload["id"]),
        label=payload.get("label", ""),
        origin=payload.get("origin", "imported"),
        lattice_vectors=payload.get("lattice_vectors", []),
        species=payload.get("species", []),
        fractional_positions=payload.get("fractional_positions", []),
        source_file=payload.get("source_file"),
        parent_structure_id=parse_uuid(payload.get("parent_structure_id")),
        properties=payload.get("properties", {}),
    )


def calculation_from_dict(payload: dict[str, Any]) -> CalculationDefinition:
    """Decode one calculation definition entity."""

    return CalculationDefinition(
        id=UUID(payload["id"]),
        workflow_stage=WorkflowStage(payload["workflow_stage"]),
        calc_type=payload.get("calc_type", ""),
        parameters=payload.get("parameters", {}),
        input_structure_ids=[UUID(v) for v in payload.get("input_structure_ids", [])],
        input_site_ids=[UUID(v) for v in payload.get("input_site_ids", [])],
        custom_param_text=payload.get("custom_param_text"),
        created_at=parse_datetime(payload.get("created_at")) or utc_now(),
    )


def run_from_dict(payload: dict[str, Any]) -> CalculationRun:
    """Decode one calculation run entity."""

    return CalculationRun(
        id=UUID(payload["id"]),
        definition_id=parse_uuid(payload.get("definition_id")),
        job_id=parse_uuid(payload.get("job_id")),
        run_index=int(payload.get("run_index", 1)),
        status=_job_status_from_payload(
            {"status": JobStatus.DEFINED.value, **payload}, kind="Calculation run"
        ),
        started_at=parse_datetime(payload.get("started_at")),
        completed_at=parse_datetime(payload.get("completed_at")),
        result_id=parse_uuid(payload.get("result_id")),
        warnings=payload.get("warnings", []),
        convergence_achieved=payload.get("convergence_achieved"),
    )


def result_from_dict(payload: dict[str, Any]) -> Result:
    """Decode one result entity."""

    return Result(
        id=UUID(payload["id"]),
        calculation_run_id=parse_uuid(payload.get("calculation_run_id")),
        result_type=payload.get("result_type", ""),
        data=payload.get("data", {}),
        output_files=payload.get("output_files", []),
        derived_structure_ids=[UUID(v) for v in payload.get("derived_structure_ids", [])],
        created_at=parse_datetime(payload.get("created_at")) or utc_now(),
    )


def comparison_table_from_dict(payload: dict[str, Any]) -> ComparisonTable:
    """Decode one comparison table entity."""

    return ComparisonTable(
        id=UUID(payload["id"]),
        label=payload.get("label", ""),
        experimental_structure_id=parse_uuid(payload.get("experimental_structure_id")),
        dft_structure_ids=[UUID(v) for v in payload.get("dft_structure_ids", [])],
        dft_labels=[str(label) for label in payload.get("dft_labels", [])],
        result_data=payload.get("result_data", {}),
        created_at=parse_datetime(payload.get("created_at")) or utc_now(),
    )


def generation_run_from_dict(payload: dict[str, Any]) -> GenerationRun:
    """Decode one muon generation run; malformed optional values load as ``None``."""

    raw_parameters = payload.get("parameters")
    raw_moves = payload.get("moves")
    return GenerationRun(
        id=UUID(payload["id"]),
        method=str(payload.get("method", "")),
        parameters=dict(raw_parameters) if isinstance(raw_parameters, dict) else {},
        seed=int_or_none(payload.get("seed")),
        uses_symmetry=bool(payload.get("uses_symmetry", False)),
        symmetry_tolerance_ang=float_or_none(payload.get("symmetry_tolerance_ang")),
        space_group_symbol=(
            str(payload["space_group_symbol"]) if payload.get("space_group_symbol") else None
        ),
        space_group_number=int_or_none(payload.get("space_group_number")),
        symmetry_operation_count=int_or_none(payload.get("symmetry_operation_count")),
        site_ids=[
            site_id
            for site_id in map(uuid_or_none, _list_or_empty(payload.get("site_ids")))
            if site_id is not None
        ],
        requested_count=int_or_none(payload.get("requested_count")),
        distinct_site_count=int_or_none(payload.get("distinct_site_count")),
        min_muon_muon_ang=float_or_none(payload.get("min_muon_muon_ang")),
        attempts_used=int_or_none(payload.get("attempts_used")),
        retries=int_or_none(payload.get("retries")),
        source_structure_id=uuid_or_none(payload.get("source_structure_id")),
        created_at=_datetime_or_now(payload.get("created_at")),
        moves=[
            _generation_run_move_from_dict(move)
            for move in (raw_moves if isinstance(raw_moves, list) else [])
            if isinstance(move, dict)
        ],
    )


def has_valid_created_at(payload: Mapping[str, Any]) -> bool:
    """Return whether ``payload['created_at']`` parses as an ISO-8601 datetime."""

    raw = payload.get("created_at")
    if not isinstance(raw, str) or not raw.strip():
        return False
    try:
        return parse_datetime(raw) is not None
    except ValueError:
        return False


def decode_preserved_site_annotations(raw: object) -> list[dict[str, Any]]:
    """Decode and normalize remembered custom site annotations; malformed entries are skipped."""

    if not isinstance(raw, list):
        return []
    decoded: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for entry in raw:
        if not isinstance(entry, Mapping):
            continue
        site_id = uuid_or_none(entry.get("site_id"))
        if site_id is None:
            continue
        site_id_text = str(site_id)
        if site_id_text in seen_ids:
            continue
        position = _finite_triplet_or_none(entry.get("fractional_position"))
        if position is None:
            continue
        raw_name = _text(entry.get("name"))
        name_is_custom = entry.get("name_is_custom") is True and bool(raw_name)
        name = raw_name if name_is_custom else ""
        raw_notes = entry.get("notes")
        notes = raw_notes if isinstance(raw_notes, str) else ""
        if not name_is_custom and not notes.strip():
            continue
        rep_id = uuid_or_none(entry.get("representative_job_id"))
        member_ids: list[str] = []
        seen_members: set[str] = set()
        for raw_member in _list_or_empty(entry.get("member_job_ids")):
            member_uuid = uuid_or_none(raw_member)
            if member_uuid is None:
                continue
            member_text = str(member_uuid)
            if member_text not in seen_members:
                seen_members.add(member_text)
                member_ids.append(member_text)
        if not member_ids and rep_id is not None:
            member_ids.append(str(rep_id))
        seen_ids.add(site_id_text)
        decoded.append(
            {
                "site_id": site_id_text,
                "name": name,
                "name_is_custom": name_is_custom,
                "notes": notes if notes.strip() else "",
                "representative_job_id": str(rep_id) if rep_id is not None else None,
                "member_job_ids": member_ids,
                "fractional_position": [float(value) for value in position],
            }
        )
    return decoded


def analysis_workspace_from_dict(payload: dict[str, Any]) -> RelaxationAnalysisWorkspace:
    """Decode one relaxation-analysis workspace; malformed optional values use safe defaults."""

    raw_clustering = payload.get("clustering")
    raw_name = payload.get("name")
    name = raw_name.strip() if isinstance(raw_name, str) else ""
    raw_charge = payload.get("charge_state")
    charge_state = (
        raw_charge.strip()
        if isinstance(raw_charge, str) and raw_charge.strip()
        else POSITIVE_MUON_CHARGE_STATE
    )
    position = int_or_none(payload.get("position"))
    return RelaxationAnalysisWorkspace(
        id=UUID(payload["id"]),
        name=name or "Relaxation analysis",
        charge_state=charge_state,
        host_structure_id=uuid_or_none(payload.get("host_structure_id")),
        job_ids=[
            job_id
            for job_id in map(uuid_or_none, _list_or_empty(payload.get("job_ids")))
            if job_id is not None
        ],
        clustering=dict(raw_clustering) if isinstance(raw_clustering, dict) else {},
        position=position if position is not None else 0,
        preserved_site_annotations=decode_preserved_site_annotations(
            payload.get("preserved_site_annotations")
        ),
        created_at=as_aware_utc(_datetime_or_now(payload.get("created_at"))),
    )


def stopping_site_from_dict(payload: dict[str, Any]) -> StoppingSite:
    """Decode one stopping-site record; malformed optional values use safe defaults."""

    raw_origin = payload.get("origin_kind")
    origin_kind = (
        raw_origin.strip()
        if isinstance(raw_origin, str) and raw_origin.strip()
        else STOPPING_SITE_CLUSTER_ORIGIN
    )
    raw_charge = payload.get("charge_state")
    charge_state = (
        raw_charge.strip()
        if isinstance(raw_charge, str) and raw_charge.strip()
        else ("" if origin_kind == STOPPING_SITE_UEP_ORIGIN else POSITIVE_MUON_CHARGE_STATE)
    )
    position = float_triplet_or_none(payload.get("fractional_position"))
    raw_grouping = payload.get("grouping")
    raw_notes = payload.get("notes")
    rank = int_or_none(payload.get("rank"))
    return StoppingSite(
        id=UUID(payload["id"]),
        name=_text(payload.get("name")),
        name_is_custom=payload.get("name_is_custom") is True,
        charge_state=charge_state,
        host_structure_id=uuid_or_none(payload.get("host_structure_id")),
        fractional_position=list(position) if position is not None else [0.0, 0.0, 0.0],
        wyckoff_label=_text(payload.get("wyckoff_label")),
        multiplicity=int_or_none(payload.get("multiplicity")),
        relative_energy_ev=float_or_none(payload.get("relative_energy_ev")),
        rank=rank if rank is not None else 0,
        origin_kind=origin_kind,
        workspace_id=uuid_or_none(payload.get("workspace_id")),
        cluster_index=int_or_none(payload.get("cluster_index")),
        grouping=dict(raw_grouping) if isinstance(raw_grouping, dict) else {},
        representative_site_id=uuid_or_none(payload.get("representative_site_id")),
        representative_job_id=uuid_or_none(payload.get("representative_job_id")),
        source_key=_text(payload.get("source_key")),
        member_job_ids=[
            job_id
            for job_id in map(uuid_or_none, _list_or_empty(payload.get("member_job_ids")))
            if job_id is not None
        ],
        position_spread_ang=float_or_none(payload.get("position_spread_ang")),
        pinned=payload.get("pinned") is True,
        stale_reason=_text(payload.get("stale_reason")),
        notes=raw_notes if isinstance(raw_notes, str) else "",
        created_at=as_aware_utc(_datetime_or_now(payload.get("created_at"))),
    )


def _nonbool_int_or_none(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    return int_or_none(value)


def _finite_float_or_none(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    parsed = float_or_none(value)
    if parsed is None or not math.isfinite(parsed):
        return None
    return parsed


def _finite_triplet_or_none(value: object) -> tuple[float, float, float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    if any(isinstance(item, bool) for item in value):
        return None
    try:
        triplet = float_triplet_or_none(value)
    except OverflowError:
        return None
    if triplet is None or not all(math.isfinite(item) for item in triplet):
        return None
    return triplet


def magnetic_structure_from_dict(payload: dict[str, Any]) -> SavedMagneticStructure:
    """Decode one saved magnetic structure; malformed optional fields use safe defaults."""

    raw_model = payload.get("model")
    return SavedMagneticStructure(
        id=UUID(payload["id"]),
        name=_text(payload.get("name")),
        host_structure_id=uuid_or_none(payload.get("host_structure_id")),
        model=dict(raw_model) if isinstance(raw_model, dict) else {},
        created_at=as_aware_utc(_datetime_or_now(payload.get("created_at"))),
    )


def magnetic_sample_from_dict(payload: dict[str, Any]) -> SavedSample:
    """Decode one saved demagnetizing sample; malformed optional fields use safe defaults."""

    raw_sample = payload.get("sample")
    return SavedSample(
        id=UUID(payload["id"]),
        name=_text(payload.get("name")),
        host_structure_id=uuid_or_none(payload.get("host_structure_id")),
        sample=dict(raw_sample) if isinstance(raw_sample, dict) else {},
        created_at=as_aware_utc(_datetime_or_now(payload.get("created_at"))),
    )


def magnetic_field_row_from_dict(payload: dict[str, Any]) -> MagneticFieldRow:
    """Decode one magnetic-field calculation row; malformed optional fields use safe defaults."""

    raw_include_equiv = payload.get("include_equivalent_sites")
    include_equivalent_sites = raw_include_equiv if isinstance(raw_include_equiv, bool) else True
    coupling = _finite_float_or_none(payload.get("contact_coupling"))
    unit = canonical_contact_coupling_unit(payload.get("contact_coupling_unit"), strict=False)
    raw_nnn = _nonbool_int_or_none(payload.get("contact_nnn"))
    contact_nnn = (
        raw_nnn if raw_nnn is not None and 1 <= raw_nnn <= MAX_CONTACT_NEIGHBOURS else None
    )
    raw_rcont = _finite_float_or_none(payload.get("contact_rcont"))
    contact_rcont = (
        round(raw_rcont, CONTACT_RADIUS_DECIMALS)
        if raw_rcont is not None and MIN_CONTACT_RADIUS_ANG <= raw_rcont <= MAX_CONTACT_RADIUS_ANG
        else None
    )
    position = _nonbool_int_or_none(payload.get("position"))
    raw_fingerprint = payload.get("calculated_fingerprint")
    calculated_fingerprint = (
        raw_fingerprint.strip()
        if isinstance(raw_fingerprint, str) and raw_fingerprint.strip()
        else None
    )
    raw_error = payload.get("last_error")
    raw_tensor_selector = payload.get("dipolar_tensor_selector")
    raw_nuclear_options = payload.get("nuclear_relaxation_options")
    return MagneticFieldRow(
        id=UUID(payload["id"]),
        label=_text(payload.get("label")),
        host_structure_id=uuid_or_none(payload.get("host_structure_id")),
        stopping_site_id=uuid_or_none(payload.get("stopping_site_id")),
        manual_fractional_position=_finite_triplet_or_none(
            payload.get("manual_fractional_position")
        ),
        magnetic_structure_id=uuid_or_none(payload.get("magnetic_structure_id")),
        sample_id=uuid_or_none(payload.get("sample_id")),
        include_equivalent_sites=include_equivalent_sites,
        include_distortion=payload.get("include_distortion") is True,
        contact_coupling=0.0 if coupling is None else coupling,
        contact_coupling_unit=unit,
        contact_nnn=contact_nnn,
        contact_rcont=contact_rcont,
        use_measured_magnetization=payload.get("use_measured_magnetization") is True,
        measured_magnetization=_finite_triplet_or_none(payload.get("measured_magnetization")),
        calculated_fingerprint=calculated_fingerprint,
        last_error=raw_error if isinstance(raw_error, str) else "",
        position=position if position is not None else 0,
        legacy_owner=_text(payload.get("legacy_owner")),
        dipolar_tensor_selector=(
            dict(raw_tensor_selector) if isinstance(raw_tensor_selector, dict) else {}
        ),
        nuclear_relaxation_options=(
            dict(raw_nuclear_options) if isinstance(raw_nuclear_options, dict) else {}
        ),
        created_at=as_aware_utc(_datetime_or_now(payload.get("created_at"))),
    )


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def _list_or_empty(value: object) -> list[Any]:
    return value if isinstance(value, list) else []


def _datetime_or_now(value: object) -> datetime:
    try:
        return parse_datetime(value) or utc_now()  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return utc_now()


def _position_or_none(value: object) -> list[float] | None:
    triplet = float_triplet_or_none(value)
    return None if triplet is None else list(triplet)


def _generation_run_move_from_dict(payload: dict[str, Any]) -> GenerationRunMove:
    """Decode one Cluster Positions step; a malformed position is left out, never fatal."""

    raw_positions = payload.get("original_positions")
    positions = {
        str(site_id): position
        for site_id, raw in (raw_positions.items() if isinstance(raw_positions, dict) else ())
        if (position := _position_or_none(raw)) is not None
    }
    return GenerationRunMove(
        anchor_fractional=_position_or_none(payload.get("anchor_fractional")) or [0.0, 0.0, 0.0],
        original_positions=positions,
        moved_at=_datetime_or_now(payload.get("moved_at")),
    )


def jobs_in_creation_order(
    payloads: list[dict[str, Any]],
    provenance: Sequence[ProvenanceRecord],
) -> dict[UUID, Job]:
    """Build the ``jobs`` mapping from job payloads, ordered by creation.

    Job files are read back sorted by filename, which is the job's random
    UUID, so the on-disk order carries no meaning. Sorting by
    ``(created_at, id)`` restores the order the jobs were created in, which
    is the order the dashboard shows them in during a session.

    Payloads saved before ``created_at`` existed get it backfilled by
    ``_legacy_job_created_at``; the next save persists the value.
    """

    jobs = [job_from_dict(payload) for payload in payloads]
    legacy_ids = {
        job.id for job, payload in zip(jobs, payloads) if payload.get("created_at") is None
    }
    if legacy_ids:
        first_mentioned = _job_first_mentions(legacy_ids, provenance)
        for job in jobs:
            if job.id in legacy_ids:
                job.created_at = _legacy_job_created_at(job, first_mentioned.get(job.id))
    jobs.sort(key=lambda job: (job.created_at, str(job.id)))
    return {job.id: job for job in jobs}


def _job_first_mentions(
    job_ids: set[UUID],
    provenance: Sequence[ProvenanceRecord],
) -> dict[UUID, datetime]:
    """Return when each job in ``job_ids`` first appears in provenance.

    The provenance log is append-only, so its records are chronological.
    A batch ``submit_jobs`` record lists its jobs in submission order under
    one timestamp; each job's position in that list is added as
    microseconds so the batch keeps its order instead of tying.
    """

    first_mentioned: dict[UUID, datetime] = {}
    for record in provenance:
        mentioned = [*record.output_entity_ids, *record.input_entity_ids]
        if record.job_id is not None:
            mentioned.append(record.job_id)
        for position, entity_id in enumerate(mentioned):
            if entity_id in job_ids and entity_id not in first_mentioned:
                first_mentioned[entity_id] = as_aware_utc(record.timestamp) + timedelta(
                    microseconds=position
                )
    return first_mentioned


def _legacy_job_created_at(job: Job, first_mentioned: datetime | None) -> datetime:
    """Estimate ``created_at`` for a job saved before the field existed.

    Prefers the job's first provenance mention, then its earliest lifecycle
    timestamp. A job with neither (never submitted, no provenance) sorts
    after every dated job; ties fall back to the job id, which is stable.
    """

    if first_mentioned is not None:
        return first_mentioned
    lifecycle = [
        as_aware_utc(stamp)
        for stamp in (job.submitted_at, job.started_at, job.completed_at, job.dismissed_at)
        if stamp is not None
    ]
    if lifecycle:
        return min(lifecycle)
    return job.created_at


def job_from_dict(payload: dict[str, Any]) -> Job:
    """Decode one job entity; a non-positive process count loads as ``None``."""

    raw_num_processes = payload.get("num_processes")
    num_processes = None
    if raw_num_processes is not None:
        try:
            parsed_num_processes = int(raw_num_processes)
        except (TypeError, ValueError):
            parsed_num_processes = 0
        if parsed_num_processes > 0:
            num_processes = parsed_num_processes
    status = _job_status_from_payload(payload)
    return Job(
        id=UUID(payload["id"]),
        label=payload.get("label", ""),
        workflow_stage=WorkflowStage(payload["workflow_stage"]),
        calc_type=payload.get("calc_type", ""),
        status=status,
        activity=_activity_from_payload(status, payload.get("activity")),
        execution_target=payload.get("execution_target", "local"),
        created_at=as_aware_utc(parse_datetime(payload.get("created_at")) or utc_now()),
        submitted_at=parse_datetime(payload.get("submitted_at")),
        started_at=parse_datetime(payload.get("started_at")),
        completed_at=parse_datetime(payload.get("completed_at")),
        remote_job_id=payload.get("remote_job_id"),
        remote_directory=payload.get("remote_directory"),
        num_processes=num_processes,
        tags=payload.get("tags", []),
        error_message=payload.get("error_message"),
        end_reason=_end_reason_from_payload(status, payload.get("end_reason")),
        last_checked_at=parse_datetime(payload.get("last_checked_at")),
        last_status_source=payload.get("last_status_source"),
        last_status_message=payload.get("last_status_message"),
        dismissed_at=parse_datetime(payload.get("dismissed_at")),
    )


def site_from_dict(payload: dict[str, Any]) -> MuonSite:
    """Decode one muon site entity, applying the legacy status and energy-key repairs."""

    return MuonSite(
        id=UUID(payload["id"]),
        label=payload.get("label", ""),
        status=_site_status_from_payload(payload),
        initial_fractional_position=payload.get("initial_fractional_position", [0.0, 0.0, 0.0]),
        initial_cartesian_position=payload.get("initial_cartesian_position", [0.0, 0.0, 0.0]),
        relaxed_fractional_position=payload.get("relaxed_fractional_position"),
        generation_method=payload.get("generation_method"),
        source_generation_batch_id=parse_uuid(payload.get("source_generation_batch_id")),
        source_structure_id=parse_uuid(payload.get("source_structure_id")),
        relaxation_run_id=parse_uuid(payload.get("relaxation_run_id")),
        total_energy_eV=_site_total_energy_from_payload(payload),
        host_displacement_max=payload.get("host_displacement_max"),
        cluster_id=parse_uuid(payload.get("cluster_id")),
        symmetry_label=payload.get("symmetry_label"),
        properties=payload.get("properties", {}),
    )


def _site_total_energy_from_payload(payload: dict[str, Any]) -> float | None:
    """Read a site's relaxation total energy, accepting the pre-rename key.

    Projects saved before the field was renamed stored the same absolute
    total energy under ``relative_energy_eV``; see the compatibility ledger.
    """

    if "total_energy_eV" in payload:
        return payload["total_energy_eV"]
    return payload.get("relative_energy_eV")


def _site_status_from_payload(payload: dict[str, Any]) -> str:
    status = str(payload.get("status", _GENERATED_SITE_STATUS) or _GENERATED_SITE_STATUS)
    if status == _LEGACY_CANDIDATE_SITE_STATUS:
        return _GENERATED_SITE_STATUS
    return status


def provenance_from_dict(payload: dict[str, Any]) -> ProvenanceRecord:
    """Decode one provenance log record."""

    workflow_stage = payload.get("workflow_stage")
    return ProvenanceRecord(
        id=UUID(payload["id"]),
        timestamp=parse_datetime(payload.get("timestamp")) or utc_now(),
        action=payload.get("action", ""),
        workflow_stage=WorkflowStage(workflow_stage) if workflow_stage else None,
        actor=payload.get("actor", "system"),
        description=payload.get("description", ""),
        parameters=payload.get("parameters", {}),
        input_entity_ids=[UUID(v) for v in payload.get("input_entity_ids", [])],
        output_entity_ids=[UUID(v) for v in payload.get("output_entity_ids", [])],
        job_id=parse_uuid(payload.get("job_id")),
    )


#: Decoder for each entity directory whose files load independently, keyed by
#: directory name. Jobs are absent: :func:`jobs_in_creation_order` decodes them
#: together with the provenance log.
def photo_from_dict(payload: dict[str, Any]) -> Photo:
    """Decode one photo of the album. Its figure is read only when the photo opens."""

    figure = payload.get("figure")
    created_at = parse_datetime(payload["created_at"])
    return Photo(
        id=UUID(payload["id"]),
        name=_text(payload.get("name")),
        figure=figure if isinstance(figure, dict) else {},
        source_name=_text(payload.get("source_name")),
        source_route=_text(payload.get("source_route")),
        created_at=created_at,
        modified_at=parse_datetime(payload.get("modified_at")) or created_at,
    )


ENTITY_DECODERS: dict[str, Callable[[dict[str, Any]], Any]] = {
    "structures": structure_from_dict,
    "sites": site_from_dict,
    "calculations": calculation_from_dict,
    "runs": run_from_dict,
    "results": result_from_dict,
    "comparison_tables": comparison_table_from_dict,
    "generation_runs": generation_run_from_dict,
    "analysis_workspaces": analysis_workspace_from_dict,
    "stopping_sites": stopping_site_from_dict,
    "magnetic_structures": magnetic_structure_from_dict,
    "magnetic_samples": magnetic_sample_from_dict,
    "magnetic_field_rows": magnetic_field_row_from_dict,
    "photos": photo_from_dict,
}
